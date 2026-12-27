"""Evader installation and a multi-graph vectorized env.

``install_evader`` replaces the env's ``flee`` targets with a stronger evader
from ``extensions.strong_evader.evaders``. With ``p_strong < 1`` every episode
draws its evader independently (strong with probability ``p_strong``, else
``flee``), redrawn whenever the env resets that episode, so a curriculum can
raise ``env._strong_p`` during training without changing evaders mid-episode.

``ConcatEnv`` presents ``G`` sub-envs, each bound to its own graph, as one
vectorized env with ``G * B_g`` rows. Observation tensors are concatenated
along their leading (env or env-major ``env * pursuer``) dimension, so the
rollout buffer and models see exactly the layout of a single env.
"""

from __future__ import annotations

import types

import torch

from extensions.strong_evader import evaders as _ev
from graph_pe_env import VecGraphPursuitEvasionEnv

TIE_SUFFIX = ":rt"
LEARNED_PREFIX = "learned:"   # learned:DIR = a trained evader team (extensions.learned_evader)
STRONG_KINDS = tuple(k for k in _ev.EVADERS if k != "flee")


def parse_evader_spec(spec: str) -> tuple[str, float]:
    """Parse ``kind`` or ``kind@p`` into ``(kind, p_strong)``.

    ``flee`` gives ``("flee", 0.0)``; ``core_spread`` gives
    ``("core_spread", 1.0)``; ``core_spread@0.5`` mixes per episode. A trailing
    ``:rt`` (random tie-break, see :func:`install_random_ties`) is ignored here.
    """
    if spec.endswith(TIE_SUFFIX):
        spec = spec[: -len(TIE_SUFFIX)]
    if "@" in spec:
        kind, p = spec.split("@", 1)
        p_strong = float(p)
    else:
        kind, p_strong = spec, (0.0 if spec == "flee" else 1.0)
    if kind not in _ev.EVADERS:
        raise ValueError(f"unknown evader {kind!r}; choose from {_ev.EVADERS}")
    if kind == "flee":
        p_strong = 0.0
    if not 0.0 <= p_strong <= 1.0:
        raise ValueError(f"p_strong must be in [0, 1], got {p_strong}")
    return kind, p_strong


def install_random_ties(env: VecGraphPursuitEvasionEnv, seed: int = 0) -> None:
    """Break the evader's ties between equally good moves uniformly at random.

    The rule evaders take an argmax over integer scores, so by default a tie
    goes to staying and then to the lowest node id. With this hook every score
    gets ``U[0, 0.5)`` noise from a private generator (``env._tie_gen``;
    reseed it with :func:`reseed_evader` for matched evaluations), which keeps
    strict preferences and randomises ties only. The generator lives on the
    CPU, so CPU and GPU workers draw the same noise.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) + 104729)
    env._tie_gen = gen
    env._evader_tie_noise = lambda shape: 0.5 * torch.rand(
        shape, generator=gen).to(env.device)


def reseed_evader(env: VecGraphPursuitEvasionEnv, seed: int) -> None:
    """Reseed every private evader generator installed in ``env``.

    Covers the random tie-break noise (:func:`install_random_ties`), the
    per-episode draw of a ``kind@p`` mixture and a ``learned:DIR`` team's move
    sampling. Matched evaluations call this once per (policy, city), next to the
    reseed of the start generator, so all policies meet the same evader
    randomness.
    """
    gen = getattr(env, "_tie_gen", None)
    if gen is not None:
        gen.manual_seed(int(seed) + 104729)
    gen = getattr(env, "_mix_gen", None)
    if gen is not None:
        gen.manual_seed(int(seed) + 7919)
    hook = getattr(env, "_learned_evader", None)
    if hook is not None:
        hook.reseed(seed)


def reseed_ties(env: VecGraphPursuitEvasionEnv, seed: int) -> None:
    """Backward-compatible alias of :func:`reseed_evader`."""
    reseed_evader(env, seed)


def install_evader(env: VecGraphPursuitEvasionEnv, spec: str, seed: int = 0) -> None:
    """Install evader ``spec`` (see :func:`parse_evader_spec`) into ``env``.

    Args:
        env: env built with ``evader_strategy="flee"``.
        spec: ``flee``, a strong kind, or ``kind@p`` for a per-episode
            mixture; a trailing ``:rt`` breaks ties at random
            (:func:`install_random_ties`), e.g. ``core_spread:rt``.
        seed: seed of the generators that draw per-episode evader kinds, ties and
            a learned team's moves. ``learned:DIR`` installs a trained evader
            team (``extensions.learned_evader``) that samples its moves from a
            private CPU generator. All three generators are reseeded by
            :func:`reseed_evader`.
    """
    if spec.startswith(LEARNED_PREFIX):
        from extensions.learned_evader.policy import install_learned_evader, load_evader
        model = load_evader(spec[len(LEARNED_PREFIX):], env.device)
        install_learned_evader(env, model, seed=seed)
        env._evader_spec = spec
        return
    if spec.endswith(TIE_SUFFIX):
        install_random_ties(env, seed)
        spec = spec[: -len(TIE_SUFFIX)]
    kind, p_strong = parse_evader_spec(spec)
    env._evader_spec = spec + (TIE_SUFFIX if getattr(env, "_tie_gen", None) is not None else "")
    if kind == "flee":
        return
    if p_strong >= 1.0:
        _ev.install(env, kind)
        env._strong_p = 1.0
        return
    flee_fn = types.MethodType(VecGraphPursuitEvasionEnv._compute_flee_targets, env)
    _ev.install(env, kind)                 # sets the strong targets and core data
    strong_fn = env._compute_flee_targets
    gen = torch.Generator(device="cpu")             # device-independent draws
    gen.manual_seed(int(seed) + 7919)
    env._mix_gen = gen
    env._strong_p = float(p_strong)
    env._strong_mask = torch.zeros(env.n_envs, dtype=torch.bool, device=env.device)
    orig_reset = env.reset

    def reset(env_indices=None):
        obs = orig_reset(env_indices)
        if env_indices is None:
            idx = torch.arange(env.n_envs, device=env.device)
        else:
            idx = torch.as_tensor(env_indices, device=env.device).reshape(-1)
        draw = torch.rand(idx.numel(), generator=gen).to(env.device)
        env._strong_mask[idx] = draw < env._strong_p
        return obs

    def targets():
        t_strong = strong_fn()
        t_flee = flee_fn()
        m = env._strong_mask.repeat_interleave(env.n_evaders)
        return torch.where(m, t_strong, t_flee)

    env.reset = reset
    env._compute_flee_targets = targets


def set_raw_distances(env: VecGraphPursuitEvasionEnv) -> None:
    """Feed the agent-distance columns as raw hop counts (no diameter scaling).

    Only the four aggregate agent-distance columns are affected (the anchor
    block is stripped by the anchor-free wrapper). Persists across
    ``rebind_graph`` because the per-graph normaliser checks the flag.
    """
    env.normalize_distances = False
    env._recompute_agent_dist_norm()


_TERMINAL_FROM_OBS = {
    "terminal_agent_features": "agent_features",
    "terminal_agent_ids": "agent_ids",
    "terminal_agent_mask": "agent_mask",
    "terminal_neighbor_features": "neighbor_features",
    "terminal_neighbor_agent_ids": "neighbor_agent_ids",
    "terminal_neighbor_mask": "neighbor_mask",
}
_TERMINAL_FROM_STATE = {
    "terminal_pursuer_pos": "pursuer_pos",
    "terminal_evader_pos": "evader_pos",
    "terminal_captured": "captured",
}
_DONE_ROWS = ("episode_reward", "episode_length", "all_captured")


def _cat_obs(obs_list: list[dict]) -> dict:
    out = {}
    for key, v0 in obs_list[0].items():
        if torch.is_tensor(v0):
            out[key] = torch.cat([o[key] for o in obs_list], dim=0)
        elif v0 is None:
            if any(o[key] is not None for o in obs_list):
                raise ValueError(f"obs key {key!r} is None in some sub-envs only")
            out[key] = None
        else:
            if any(o[key] != v0 for o in obs_list):
                raise ValueError(f"obs key {key!r} differs across sub-envs")
            out[key] = v0
    return out


class ConcatEnv:
    """``G`` sub-envs (one graph each) presented as one vectorized env.

    Args:
        subs: sub-envs with identical agent counts, feature width, action
            width and horizon. Each keeps its own graph until
            :meth:`rebind_sub` swaps it.
    """

    _SAME = ("n_pursuers", "n_evaders", "n_agents", "feat_dim", "max_actions",
             "max_steps", "d_anchor", "capture_reward", "step_penalty",
             "all_captured_bonus")

    def __init__(self, subs: list[VecGraphPursuitEvasionEnv]):
        if not subs:
            raise ValueError("ConcatEnv needs at least one sub-env")
        self.subs = list(subs)
        s0 = self.subs[0]
        for s in self.subs[1:]:
            for a in self._SAME + ("n_envs",):
                if getattr(s, a) != getattr(s0, a):
                    raise ValueError(f"sub-envs differ in {a}")
        self.n_pursuers: int = s0.n_pursuers
        self.n_evaders: int = s0.n_evaders
        self.n_agents: int = s0.n_agents
        self.feat_dim: int = s0.feat_dim
        self.max_actions: int = s0.max_actions
        self.max_steps: int = s0.max_steps
        self.d_anchor: int = s0.d_anchor
        self.capture_reward: float = float(s0.capture_reward)
        self.step_penalty: float = float(s0.step_penalty)
        self.all_captured_bonus: float = float(s0.all_captured_bonus)
        self.G = len(self.subs)
        self.Bg = s0.n_envs
        self.n_envs = self.G * self.Bg
        self.device = s0.device
        self.n_obs_slots = getattr(s0, "n_obs_slots", s0.n_agents)
        self.uses_agent_mask = getattr(s0, "uses_agent_mask", False)
        self._obs: list[dict | None] = [None] * self.G

    # -- state views -------------------------------------------------------
    @property
    def captured(self) -> torch.Tensor:
        return torch.cat([s.captured for s in self.subs], dim=0)

    def graph_names(self) -> list[str]:
        return [getattr(s, "_graph_name", "?") for s in self.subs]

    # -- API ---------------------------------------------------------------
    def reset(self) -> dict:
        self._obs = [s.reset() for s in self.subs]
        return _cat_obs(self._obs)

    def rebind_sub(self, g: int, entry: dict) -> dict | None:
        """Bind sub-env ``g`` to ``entry`` and start fresh episodes there.

        Returns the concatenated observation, or ``None`` while some sub-env
        has not been reset yet.
        """
        sub = self.subs[g]
        sub.rebind_graph(entry)
        sub._graph_name = entry.get("name", entry.get("graph_seed", "?"))
        self._obs[g] = sub.reset()
        if any(o is None for o in self._obs):
            return None
        return _cat_obs([o for o in self._obs if o is not None])

    def step(self, actions: torch.Tensor):
        n_p = self.n_pursuers
        chunks = actions.reshape(self.G, self.Bg * n_p)
        outs = [s.step(chunks[g]) for g, s in enumerate(self.subs)]
        obs_list = [o[0] for o in outs]
        self._obs = obs_list
        rewards = torch.cat([o[1] for o in outs], dim=0)
        dones = torch.cat([o[2] for o in outs], dim=0)
        infos_list = [o[3] for o in outs]
        infos: dict = {
            "terminated": torch.cat([i["terminated"] for i in infos_list]),
            "truncated": torch.cat([i["truncated"] for i in infos_list]),
            "done_index": torch.where(dones)[0],
        }
        for key in _DONE_ROWS:
            parts = [i[key] for i in infos_list if i[key] is not None]
            infos[key] = torch.cat(parts) if parts else None
        any_done = any(i["episode_reward"] is not None for i in infos_list)
        for key, okey in _TERMINAL_FROM_OBS.items():
            if not any_done or all(o[okey] is None for o in obs_list):
                infos[key] = None
                continue
            infos[key] = torch.cat([
                i[key] if i[key] is not None else o[okey]
                for i, o in zip(infos_list, obs_list)], dim=0)
        for key, skey in _TERMINAL_FROM_STATE.items():
            if not any_done:
                infos[key] = None
                continue
            infos[key] = torch.cat([
                i[key] if i[key] is not None else getattr(s, skey)
                for i, s in zip(infos_list, self.subs)], dim=0)
        return _cat_obs(obs_list), rewards, dones, infos

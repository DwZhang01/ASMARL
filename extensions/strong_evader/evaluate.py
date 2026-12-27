"""Matched-start evaluation of pursuers against a chosen evader.

Every policy sees the same initial states on each graph (the env RNG is
reseeded with ``rng_base + gi`` before each policy) and the same evader.
Learned-policy sampling is seeded per graph (``policy_seed + gi``) and the
heuristic samplers get per-graph seeds too, so a rerun reproduces the numbers.
One run to ``--horizon`` records, for every episode, the all-capture time and
the number of captured evaders at each ``--marks`` step, so results at shorter
horizons come from the same episodes (an episode cleared at step 700 counts as
cleared at mark 1000 but not at mark 500).

Policies (``--policy NAME=SPEC``, repeatable):

* ``ckpt:DIR`` or ``ckpt:DIR:FILE``: an AS-MARL checkpoint, AS-MAT (enc-dec),
  AS-MAT (joint) or AS-GNN, picked from ``config.json`` in ``DIR``; ``FILE``
  defaults to ``ckpt_final.pt``.
* ``softspd``: Soft-SPD exactly as in the paper (joint prior, beta 1, M 64,
  floor 0.05, tau 0.5, including the ``int(64 ** (1/3)) = 3`` per-pursuer cut).
* ``softspd_exact``: the same with the intended integer cut (4 for 3 pursuers).
* ``factsoftspd``: factorized Soft-SPD (tau 0.5, no joint truncation or floor).
* ``greedy``: Greedy-SPD.  ``random``: uniform legal moves.
* ``puct`` or ``puct:SIMS``: PUCT-H as in the paper (compiled planner, 512
  simulations, visit-count root sampling with tau 0.7, paranoid opponent).

Modifiers append to a spec: ``@grouped`` gives either AS-MAT variant trained-size
groups on larger teams. The enc-dec variant still chooses moves in parallel.
``@CF`` adds index-ordered vertex reservation
(no two pursuers on one vertex; enc-dec); ``@T0.5`` samples a learned enc-dec policy from
``softmax(logits / 0.5)`` (deployment temperature); ``@N27`` evaluates with the
agent-distance columns normalised by 27 hops instead of the graph diameter;
``@C45`` normalises by ``min(diameter, 45)``. For ``puct`` / ``nroot``, ``@KO`` gives
the tree the evader's exact rule (oracle diagnostic), ``@R96`` sets the rollout
length at each leaf (half-moves, default 24) and ``@G0.99`` the discount per
round (default 0.97); these rows also record the search-tree depth.

    CUDA_VISIBLE_DEVICES=1 python -m extensions.strong_evader.evaluate \\
        --split val --evader core_spread --horizon 5000 \\
        --policy flee_s0=ckpt:checkpoints/osm_aiayn_rel_noid_s0 \\
        --policy softspd=softspd --out results/strong_evader/val_x.json
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from compare_strategies import (
    all_pairs_bfs,
    make_greedy_strategy,
    make_model_strategy,
    policy_only_kwargs,
    make_random_strategy,
)
from experiments.arch_compare_500 import common
from experiments.arch_compare_500.eval_arch import build_eval_env
from experiments.real_networks.osm_traintest.eval_osm import pad_entries_to_k
from extensions.agent_dist_only.env_wrap import make_anchor_free
from extensions.puct_baseline.env_adapter import make_puct_strategy, puct_pursuer_from_env
from extensions.puct_baseline.puct_multi import PUCTConfig, _apply_floor
from extensions.puct_baseline.puct_pe import _softmax
from extensions.puct_baseline.soft_spd import FactorizedSoftSPDPursuer, SoftSPDPursuer
from extensions.strong_evader.envs import install_evader, reseed_evader
from extensions.strong_evader.variants import (
    colocated,
    install_simultaneous,
    make_conflict_free_strategy,
    sample_tempered_logits,
)
from mat_score import aiayn_norm_style_from_config, build_aiayn_from_config

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FT_CACHE = os.environ.get(
    "ASMARL_FT_CACHE", os.path.join(REPO, "experiments/real_networks/dataset_finaltest/.cache"))
HEADLINE_ENV_CFG = {  # env fields of the headline checkpoints (osm_aiayn_rel_noid_s*)
    "fixed_n_map_slots": 0, "obs_radius": 0, "evader_avoid_pendant": True,
    "step_penalty": 0.02, "capture_reward": 10.0, "all_captured_bonus": 5.0,
    "agent_dist_features": True, "staleness_features": False, "features": "agent_dist_only",
}


# --------------------------------------------------------------------------
# Pools
# --------------------------------------------------------------------------

def low_memory_dist_norm(env) -> None:
    """Make ``env``'s per-graph diameter normaliser chunked (same value).

    The core env computes it as ``apd[apd < n].max()``, a full boolean index of
    the all-pairs matrix that needs ~1.2 GB of temporaries on a 7k-vertex graph.
    """
    def recompute():
        if not env.agent_dist_features:
            return
        if not env.normalize_distances:
            env._agent_dist_norm = 1.0
            return
        apd, n, mx = env.all_pairs_dist, int(env.n_nodes), 0
        for i in range(0, apd.shape[0], 512):
            blk = apd[i:i + 512]
            mx = max(mx, int(torch.where(blk < n, blk, torch.zeros_like(blk)).max()))
        env._agent_dist_norm = float(mx) if mx > 0 else 1.0
    env._recompute_agent_dist_norm = recompute


def load_split(split: str, device):
    """Return ``(build_pool, K, test_entries, names)`` for ``split``.

    ``val`` is the 54-graph Small validation split of ``dataset/``;
    ``val_medium``/``val_large`` are the 22-city Medium/Large validation pools
    (``dataset_large``/``dataset_huge``); ``ft_small``/``ft_medium``/``ft_large``
    are the frozen final-test cities.
    """
    import experiments.real_networks.osm_traintest.osm_pool as op
    if split == "val":
        test_pool, ktest = op.build_osm_pool("test", n_landmarks=common.N_LANDMARKS, device="cpu")
        train_pool, ktrain = op.build_osm_pool("train", n_landmarks=common.N_LANDMARKS, device="cpu")
        K = max(37, ktrain, ktest)
        build_pool = train_pool
    elif split in ("val_medium", "val_large"):
        tag = {"val_medium": "large", "val_large": "huge"}[split]   # legacy dataset names
        real = os.path.join(REPO, "experiments/real_networks")
        d = os.path.join(real, f"dataset_{tag}")
        op.DATASET_DIR = d
        op.MANIFEST = os.path.join(d, "manifest.csv")
        op.GRAPHS_DIR = os.path.join(d, "graphs")
        cache = os.path.join(real, f"osm_{tag}", "cache", f"osm_{tag}_pool_test_L50.pt")
        test_pool, ktest = op.build_osm_pool("test", n_landmarks=common.N_LANDMARKS,
                                             device="cpu", cache_path=cache)
        K = ktest
        build_pool = test_pool
    elif split.startswith("synth_"):
        # Leaf-free ER/BA/WS graphs (n=2000, mean degree ~4, 15 graphs, seeds
        # 1000-1014) cached by experiments.synthetic_transfer.
        fam = split[len("synth_"):]
        cache = os.path.join(REPO, "experiments/synthetic_transfer/cache",
                             f"{fam}_n2000_d4_g15_L50.pt")
        from experiments.synthetic_transfer.eval_synth_transfer import build_family_pool
        test_pool = build_family_pool(fam, 2000, 15, 50, 4, cache)
        for e in test_pool:
            e.setdefault("native_max_actions", int(e["padded_adj"].shape[1]))
        K = max(int(e["native_max_actions"]) for e in test_pool)
        build_pool = test_pool
    elif split.startswith("ft_"):
        scale = split[3:]
        d = os.path.join(REPO, "experiments/real_networks/dataset_finaltest", scale)
        op.DATASET_DIR = d
        op.MANIFEST = os.path.join(d, "manifest.csv")
        op.GRAPHS_DIR = os.path.join(d, "graphs")
        cache = os.path.join(FT_CACHE, f"{scale}_pool_test_L50.pt")
        test_pool, ktest = op.build_osm_pool("test", n_landmarks=common.N_LANDMARKS,
                                             device="cpu", cache_path=cache)
        K = ktest   # the env is built on the widest test graph (as eval_aiayn does)
        build_pool = test_pool
    else:
        raise ValueError(f"unknown split {split!r}")
    names = [str(e.get("name", e.get("graph_seed", i))) for i, e in enumerate(test_pool)]
    build_pool = common.entries_to(build_pool, device)
    # Test graphs stay on the CPU and move to the device one at a time: the
    # Large pools' all-pairs distances alone take ~12 GB of device memory.
    test_entries = pad_entries_to_k(test_pool, K)
    return build_pool, K, test_entries, names


# --------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------

def _joint_topk_exact(per_moves, per_prior, max_joint: int):
    """``puct_multi._joint_topk`` with the integer root computed exactly."""
    import itertools
    m = len(per_moves)
    total = 1
    for ms in per_moves:
        total *= len(ms)
    if total > max_joint:
        kper = 1
        while (kper + 1) ** m <= max_joint:
            kper += 1
        kper = max(2, kper)
        keep = [np.argsort(-pp)[:min(kper, len(pp))] for pp in per_prior]
        per_moves = [np.asarray(mv)[i] for mv, i in zip(per_moves, keep)]
        per_prior = [pp[i] / pp[i].sum() for pp, i in zip(per_prior, keep)]
    joints = list(itertools.product(*[np.asarray(mv).tolist() for mv in per_moves]))
    P = np.array([1.0])
    for pp in per_prior:
        P = np.outer(P, pp).ravel()
    if len(joints) > max_joint:
        top = np.argsort(-P)[:max_joint]
        joints = [joints[j] for j in top]
        P = P[top]
    return joints, P


class SoftSPDExact(SoftSPDPursuer):
    """Soft-SPD whose per-pursuer cut is ``max k with k ** m <= M`` (4 for m=3)."""

    def distribution(self, pursuers, evaders, captured, t):
        g = self.mgame
        s = g.initial_state(pursuers, evaders, captured, t, "P")
        if g.terminal_value(s) is not None:
            return [tuple(int(p) for p in pursuers)], np.ones(1, dtype=np.float64)
        e_arr = g.uncaptured_pos(s)
        per_moves, per_prior = [], []
        for p in s[0]:
            ms = g.moves[p]
            d = g.D[np.ix_(ms, e_arr)].min(axis=1).astype(np.float64)
            per_moves.append(ms)
            per_prior.append(_softmax(-d, self.cfg.beta_p))
        joints, P = _joint_topk_exact(per_moves, per_prior, self.cfg.max_joint)
        prior = _apply_floor(P / P.sum(), self.cfg.prior_floor)
        logits = np.log(np.maximum(prior, np.finfo(np.float64).tiny)) / self.temperature
        logits -= logits.max()
        probs = np.exp(logits)
        return joints, probs / probs.sum()


def make_tempered_strategy(model, temperature: float):
    """Sample enc-dec actions from ``softmax(logits / T)`` (``T == 0``: argmax)."""

    def wrap(obs):
        with torch.no_grad():
            _v, logits, _probs = model.forward(
                obs["agent_features"], obs["agent_ids"], obs["neighbor_features"],
                obs["neighbor_agent_ids"], obs["n_pursuers"], obs.get("agent_mask"),
                obs.get("neighbor_mask"))
            return sample_tempered_logits(logits, temperature)

    return wrap


def load_learned(ckpt_dir: str, ckpt_file: str, env, device):
    """Rebuild an AS-MARL model from ``config.json`` and load a weight file.

    Supports the three headline variants: ``encdec_aiayn`` (AS-MAT enc-dec),
    ``joint_all`` (AS-MAT joint) and ``gnn_pointer`` (AS-GNN), with the same
    constructors as their own evaluators. Returns ``(model, cfg)``.
    """
    with open(os.path.join(ckpt_dir, "config.json")) as f:
        cfg = json.load(f)
    variant = cfg.get("variant")
    if variant == "encdec_aiayn":
        aiayn_norm_style_from_config(cfg)
        model = build_aiayn_from_config(cfg, env, device)
    elif variant == "joint_all":
        if cfg.get("separate_critic"):
            from extensions.joint_all.model_sepcritic_ar import JointAllARSepCriticModel as Cls
        elif cfg.get("ar"):
            from extensions.joint_all.model_ar import JointAllARModel as Cls
        else:
            from extensions.joint_all.model import JointAllModel as Cls
        model = Cls(
            d_anchor=env.d_anchor, d_model=cfg["d_model"], n_heads=cfg["n_heads"],
            n_layers=cfg["n_layers"], max_agents=env.n_agents + 16,
            agent_dist_features=cfg.get("features", "agent_dist_only") == "agent_dist_only",
            zero_occupant_id=cfg.get("zero_occupant_id", False),
            zero_agent_id=cfg.get("zero_agent_id", False),
            **({"score_head": cfg["score_head"]} if cfg.get("score_head", "mlp") != "mlp" else {}),
        ).to(device)
    elif variant == "gnn_pointer":
        if cfg.get("separate_critic"):
            from extensions.gnn_pointer.model_sepcritic import GNNSepCriticModel as Cls
        else:
            from extensions.gnn_pointer.model import GNNPointerModel as Cls
        model = Cls(d_anchor=0 if cfg.get("anchor_free") else env.d_anchor,
                    d_model=cfg["d_model"], n_layers=cfg["n_layers"],
                    agent_dist_features=cfg.get("agent_dist_features", False),
                    backbone=cfg.get("backbone", "sage"),
                    **({"score_head": cfg["score_head"]}
                       if cfg.get("score_head", "mlp") != "mlp" else {})).to(device)
    else:
        raise ValueError(f"{ckpt_dir}: unsupported variant {variant!r}")
    if cfg.get("embed_ln"):
        from extensions.strong_evader.embed_ln import add_embed_ln
        add_embed_ln(model)
    if cfg.get("norm_style") == "post" and variant != "encdec_aiayn":
        from extensions.strong_evader.post_norm import set_post_norm
        set_post_norm(model)
    blob = torch.load(os.path.join(ckpt_dir, ckpt_file), map_location=device,
                      weights_only=False)
    model.load_state_dict(match_id_table(model, blob["model_state_dict"]))
    model.eval()
    return model, cfg


def match_id_table(model, state: dict) -> dict:
    """Keep the model's own agent-ID table when the team size differs from training.

    The table (``agent_id_enc.pe``) is a fixed sinusoidal buffer sized by team
    size, so a checkpoint trained at 3v5 does not load strictly at 3v7. Its rows
    depend only on the row index; the shared rows are checked to be identical and
    the model's table is kept.

    Args:
        model: Freshly built model for the evaluation team size.
        state: Checkpoint ``model_state_dict``.

    Returns:
        ``state`` itself, or a shallow copy with the resized tables swapped in.

    Raises:
        RuntimeError: If the shared rows of a resized table differ.
    """
    own = model.state_dict()
    out = state
    for key, saved in state.items():
        if not key.endswith("agent_id_enc.pe") or key not in own:
            continue
        mine = own[key]
        if mine.shape == saved.shape:
            continue
        n = min(mine.shape[0], saved.shape[0])
        if mine.shape[1:] != saved.shape[1:] or not torch.allclose(
                mine[:n], saved[:n].to(mine.device), atol=1e-6):
            raise RuntimeError(f"{key}: checkpoint table is not a prefix of the model's")
        if out is state:
            out = dict(state)
        out[key] = mine
    return out


def install_dist_clip(env, hops: float):
    """Saturate the four agent-distance maps at ``hops`` (in hops, before scaling).

    Deployment-time diagnostic (``@K<hops>``) for the Transformer instances, whose
    observations come from ``env._agent_dist_node_maps``. Returns a function
    that restores the previous maps.
    """
    had = "_agent_dist_node_maps" in env.__dict__
    prev = env.__dict__.get("_agent_dist_node_maps")
    inner = env._agent_dist_node_maps

    def clipped(active_evader_mask, evader_pos=None):
        cap = hops / env._agent_dist_norm
        return tuple(m.clamp(max=cap) for m in inner(active_evader_mask, evader_pos))

    env._agent_dist_node_maps = clipped

    def restore():
        if had:
            env._agent_dist_node_maps = prev
        else:
            del env._agent_dist_node_maps
    return restore


def make_gnn_clip_strategy(env, model, hops: float, strip_anchor: bool):
    """AS-GNN strategy with its agent-distance node columns saturated at ``hops``.

    AS-GNN builds its node features from ``env.all_pairs_dist`` instead of
    ``env._agent_dist_node_maps``, so ``install_dist_clip`` does not reach it.
    This applies the same ``@K<hops>`` diagnostic to the last four node columns
    (``d_min`` and ``d_mean`` of each team, the quantities the Transformer
    variant clamps).

    Args:
        env: The evaluation environment; must use the agent-distance features.
        model: The AS-GNN policy.
        hops: Saturation value in hops, before the distance scaling.
        strip_anchor: Whether the checkpoint is anchor-free.

    Returns:
        ``fn(obs) -> actions`` that samples from the policy.
    """
    from extensions.gnn_pointer.gnn_obs import build_gnn_obs
    if not getattr(env, "agent_dist_features", False):
        raise ValueError("@K needs the agent-distance features")

    def act(_obs):
        obs = build_gnn_obs(env, strip_anchor=strip_anchor)
        feats = obs["node_features"]
        cap = hops / env._agent_dist_norm
        obs["node_features"] = torch.cat([feats[..., :-4], feats[..., -4:].clamp(max=cap)],
                                         dim=-1)
        with torch.no_grad():
            actions, _, _, _ = model.act(obs, deterministic=False, **policy_only_kwargs(model))
        return actions
    return act


class PolicySpec:
    """One ``NAME=SPEC`` entry; builds a per-graph strategy closure."""

    def __init__(self, name: str, spec: str):
        self.name, self.spec = name, spec
        base, *mods = spec.split("@")
        self.temperature = 1.0      # learned policies: sample from softmax(logits / T)
        self.dist_norm = None       # override the per-graph agent-distance normaliser
        self.conflict_free = False  # index-ordered vertex reservation (enc-dec)
        self.grouped = False
        self.dist_cap = None        # normaliser min(diameter, cap)
        self.dist_clip = None       # saturate agent distances at this many hops
        self.dist_floor = None      # normaliser max(diameter, floor); with @C: clamp to a range
        self.neural_weight = 0.75   # nroot: weight of the learned prior at the root (frozen in July)
        self.known_opponent = False  # puct / nroot @KO: the tree plays the evader's exact rule
        self.rollout_cap = 24       # puct / nroot @R: rollout half-moves at each leaf
        self.gamma = 0.97           # puct / nroot @G: discount per round
        for m in mods:
            if m == "grouped":
                self.grouped = True
            elif m == "CF":
                self.conflict_free = True
            elif m == "KO":
                self.known_opponent = True
            elif m.startswith("R"):
                self.rollout_cap = int(m[1:])
            elif m.startswith("G"):
                self.gamma = float(m[1:])
            elif m.startswith("L"):
                self.neural_weight = float(m[1:])
            elif m.startswith("T"):
                self.temperature = float(m[1:])
            elif m.startswith("N"):
                self.dist_norm = float(m[1:])
            elif m.startswith("C"):
                self.dist_cap = float(m[1:])
            elif m.startswith("K"):
                self.dist_clip = float(m[1:])
            elif m.startswith("F"):
                self.dist_floor = float(m[1:])
            else:
                raise ValueError(f"unknown policy modifier @{m} in {spec!r}")
        self.kind = base.split(":", 1)[0]
        if self.grouped:
            if self.kind != "ckpt":
                raise ValueError("@grouped requires an AS-MAT checkpoint")
            if self.conflict_free or self.temperature != 1.0:
                raise ValueError("@grouped uses standard sampling without @CF or temperature changes")
        self.model = None
        self.cfg: dict = {}
        if self.kind == "ckpt":
            parts = base.split(":")
            self.ckpt_dir = parts[1]
            self.ckpt_file = parts[2] if len(parts) > 2 else "ckpt_final.pt"
        elif self.kind == "nroot":
            # nroot:DIR[:SIMS] = learned policy as the real-root prior of PUCT-H
            parts = base.split(":")
            self.ckpt_dir = parts[1]
            self.ckpt_file = "ckpt_final.pt"
            self.sims = int(parts[2]) if len(parts) > 2 else 512
        elif self.kind == "puct":
            parts = base.split(":")
            self.sims = int(parts[1]) if len(parts) > 1 else 512
        elif self.kind not in ("softspd", "softspd_exact", "factsoftspd", "greedy", "random"):
            raise ValueError(f"unknown policy spec {spec!r}")
        if (self.rollout_cap != 24 or self.gamma != 0.97) and self.kind not in ("puct", "nroot"):
            raise ValueError(f"@R / @G apply to puct and nroot only, not {spec!r}")

    def describe(self) -> dict:
        d = {"name": self.name, "spec": self.spec}
        if self.kind in ("ckpt", "nroot"):
            d["ckpt"] = os.path.join(self.ckpt_dir, self.ckpt_file)
        return d

    def prepare(self, env, device):
        if self.kind in ("ckpt", "nroot"):
            self.model, self.cfg = load_learned(self.ckpt_dir, self.ckpt_file, env, device)
            if self.grouped:
                from extensions.joint_all.group_decode import GroupDecodeModel
                if self.cfg.get("variant") not in ("joint_all", "encdec_aiayn"):
                    raise ValueError("@grouped requires an AS-MAT (joint or enc-dec) checkpoint")
                k, m = self.cfg["n_pursuers"], self.cfg["n_evaders"]
                if env.n_pursuers <= k and env.n_evaders <= m:
                    raise ValueError("@grouped requires a team larger than in training")
                self.model = GroupDecodeModel(self.model, k0=k, m0=m)
            if (self.cfg.get("normalize_distances", True) is False
                    and self.dist_norm is None and self.dist_cap is None
                    and self.dist_floor is None):
                self.dist_norm = 1.0   # trained on raw hop counts

    def strategy(self, env, entry, gi: int, seed: int):
        """Return ``fn(obs, active) -> actions`` for graph ``gi``."""
        if self.kind == "ckpt":
            assert self.model is not None, "call prepare() before strategy()"
            torch.manual_seed(seed)
            if self.cfg.get("variant") == "gnn_pointer":
                if self.temperature != 1.0:
                    raise ValueError("@T is implemented for the Transformer variants only")
                from extensions.gnn_pointer.eval_gnn import make_gnn_strategy
                strip = bool(self.cfg.get("anchor_free", False))
                if self.dist_clip is not None:
                    base = make_gnn_clip_strategy(env, self.model, self.dist_clip, strip)
                else:
                    base = make_gnn_strategy(env, self.model, strip_anchor=strip)
            elif self.conflict_free:
                if self.cfg.get("variant") != "encdec_aiayn":
                    raise ValueError("@CF is implemented for AS-MAT (enc-dec) only")
                base = make_conflict_free_strategy(env, self.model, self.temperature)
            elif self.temperature != 1.0:
                if self.cfg.get("variant") != "encdec_aiayn":
                    raise ValueError("@T is implemented for AS-MAT (enc-dec) only")
                base = make_tempered_strategy(self.model, self.temperature)
            else:
                base = make_model_strategy(env, self.model, deterministic=False)
            return lambda obs, active=None: base(obs)
        if self.kind == "greedy":
            dist_mat, next_step = all_pairs_bfs(entry["adjacency"])
            base = make_greedy_strategy(env, dist_mat, next_step)
            return lambda obs, active=None: base(obs)
        if self.kind == "random":
            base = make_random_strategy(env)
            return lambda obs, active=None: base(obs)
        if self.kind in ("puct", "nroot"):
            # Paper protocol: compiled planner, visit-count root sampling (tau 0.7),
            # paranoid opponent model, mixed leaf evaluation, 24-half-move rollouts.
            from extensions.puct_baseline.fast_planner import FastMultiPUCTPursuer
            cfg = PUCTConfig(n_sims=self.sims, eval_mode="mixed", rollout_cap=self.rollout_cap,
                             gamma=self.gamma, max_joint=64, seed=seed)
            g = puct_pursuer_from_env(env, cfg).game
            ko = {}
            if self.known_opponent:
                # Oracle diagnostic (@KO): the search is given the evader's exact
                # deterministic rule instead of the paranoid Flee-prior model.
                rule = getattr(env, "_evader_kind", None) or "flee"
                if (rule not in ("flee", "core_spread") or getattr(env, "_tie_gen", None) is not None
                        or getattr(env, "_learned_evader", None) is not None):
                    raise ValueError(f"{self.name}: @KO supports the deterministic flee and "
                                     f"core_spread evaders, not {getattr(env, '_evader_spec', rule)!r}")
                ko = {"known_opponent": True, "known_rule": rule}
                if rule == "core_spread":
                    cd = env._core_data
                    ko.update(core_in=cd.in_core.cpu().numpy(), core_phi=cd.phi.cpu().numpy(),
                              core_d2h=cd.dist_to_core.cpu().numpy())
            pol = FastMultiPUCTPursuer(g.padded_adj, g.valid_mask, g.D, g.T, g.r, cfg,
                                       g.avoid_pendant, g.in_2core, g.dist_to_2core,
                                       select="temp", root_temp=0.7,
                                       **({"known_opponent": False} | ko))
            # per-city row extras: mean / max leaf depth and most-visited line
            self.record_extras = lambda: {"search_depth": pol.depth_diagnostics()}
            if self.kind == "puct":
                fn, _timing = make_puct_strategy(env, pol)
            else:
                torch.manual_seed(seed)
                fn = self._neural_root_strategy(env, pol)
            return fn
        if self.kind == "factsoftspd":
            cfg = PUCTConfig(beta_p=1.0, prior_floor=0.0, seed=seed)
            g = puct_pursuer_from_env(env, cfg).game
            pol = FactorizedSoftSPDPursuer(g.padded_adj, g.valid_mask, g.D, g.T, g.r, cfg,
                                           temperature=0.5)
        else:
            cfg = PUCTConfig(beta_p=1.0, max_joint=64, prior_floor=0.05, seed=seed)
            g = puct_pursuer_from_env(env, cfg).game
            cls = SoftSPDPursuer if self.kind == "softspd" else SoftSPDExact
            pol = cls(g.padded_adj, g.valid_mask, g.D, g.T, g.r, cfg, temperature=0.5)
        fn, _timing = make_puct_strategy(env, pol)
        return fn

    def _neural_root_strategy(self, env, pol):
        """Learned root prior mixed with SPD (weight ``@L``); internal tree unchanged.

        Same adapters as ``extensions.puct_baseline.eval_neural_root``; the
        caller seeds torch first.
        """
        assert self.model is not None, "call prepare() before strategy()"
        model, variant = self.model, self.cfg.get("variant")
        if self.temperature != 1.0:
            raise ValueError(f"{self.name}: @T is not applied to a neural-root prior")
        if variant == "joint_all" and not self.cfg.get("ar"):
            raise ValueError(f"{self.name}: the joint neural root needs the autoregressive "
                             "actor (--ar)")
        if variant == "joint_all":
            from extensions.puct_baseline.joint_neural_root import (
                make_joint_neural_root_puct_strategy)
            fn, _t = make_joint_neural_root_puct_strategy(
                env, pol, model, neural_weight=self.neural_weight)
            return fn
        from extensions.puct_baseline.neural_root import make_neural_root_puct_strategy
        if variant == "gnn_pointer":
            from extensions.gnn_pointer.gnn_obs import build_gnn_obs
            strip = bool(self.cfg.get("anchor_free", False))

            def probs_fn(_obs):
                gobs = build_gnn_obs(env, strip_anchor=strip)
                if hasattr(model, "_logits"):          # separate critic: actor only
                    logits = model._logits(gobs)
                else:
                    _h, _v, logits = model._forward(gobs)
                return torch.softmax(logits, dim=-1)
        else:
            def probs_fn(obs):
                _v, _logits, probs = model(**obs)
                return probs
        fn, _t = make_neural_root_puct_strategy(
            env, pol, neural_weight=self.neural_weight, network_probs_fn=probs_fn)
        return fn


# --------------------------------------------------------------------------
# Episodes
# --------------------------------------------------------------------------

def run_episodes(env, fn, horizon: int, marks: list[int]):
    """Run one episode per env row to the first termination or ``horizon``.

    Returns ``(clear_t, caps_at)``: per episode the all-capture step (``-1`` if
    not cleared) and ``{mark: captured count at that step}``.
    """
    B, n_e, dev = env.n_envs, env.n_evaders, env.device
    obs = env.reset()
    co_steps = torch.zeros(B, dtype=torch.long, device=dev)
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    caps = torch.zeros(B, dtype=torch.long, device=dev)
    clear_t = torch.full((B,), -1, dtype=torch.long, device=dev)
    marks = sorted(marks)
    caps_at, mi = {}, 0
    for t in range(horizon):
        actions = fn(obs, ~done)
        obs, _rew, dones, infos = env.step(actions)
        newly = dones & ~done
        pp = env.pursuer_pos
        if bool(newly.any()) and infos["terminal_pursuer_pos"] is not None:
            pp = torch.where(newly.unsqueeze(-1), infos["terminal_pursuer_pos"], pp)
        co_steps += (colocated(pp) & ~done).long()
        if bool(newly.any()):
            tc = infos["terminal_captured"].sum(dim=-1)
            caps = torch.where(newly, tc, caps)
            cleared = newly & (tc == n_e)
            clear_t = torch.where(cleared, torch.full_like(clear_t, t + 1), clear_t)
        live = ~(done | dones)
        caps = torch.where(live, env.captured.sum(dim=-1), caps)
        done = done | dones
        while mi < len(marks) and marks[mi] == t + 1:
            caps_at[marks[mi]] = caps.clone()
            mi += 1
        if bool(done.all()):
            break
    for m in marks[mi:]:
        caps_at[m] = caps.clone()
    run_episodes.last_coloc_steps = co_steps.cpu().numpy()
    return clear_t.cpu().numpy(), {m: v.cpu().numpy() for m, v in caps_at.items()}


def summarize(per_graph: list[dict], marks: list[int], n_e: int) -> dict:
    """Graph-averaged FC / Frac / Len at each mark (Len counts misses as the mark).

    ``FC_graph_std`` is the sample standard deviation (``ddof=1``) of the
    per-graph FC. Co-location (steps whose pursuers share a vertex, the step that
    ends an episode included) is reported two ways: ``coloc_step_frac`` pools
    steps over all episodes, so long unfinished episodes weigh more;
    ``coloc_episode_mean`` averages each episode's fraction, then the graphs.
    """
    out = {}
    for m in marks:
        fc, fr, ln = [], [], []
        for g in per_graph:
            ct = np.asarray(g["clear_t"])
            ok = (ct > 0) & (ct <= m)
            fc.append(ok.mean())
            fr.append(np.asarray(g["caps_at"][str(m)]).mean() / n_e)
            ln.append(np.where(ok, ct, m).mean())
        out[str(m)] = {"FC": 100 * float(np.mean(fc)), "Frac": 100 * float(np.mean(fr)),
                       "Len": float(np.mean(ln)),
                       "FC_graph_std": 100 * float(np.std(fc, ddof=1)) if len(fc) > 1 else 0.0}
    if per_graph and "coloc_steps" in per_graph[0]:
        horizon = max(marks)
        co = sum(float(np.sum(g["coloc_steps"])) for g in per_graph)
        steps = sum(float(np.sum(np.where(np.asarray(g["clear_t"]) > 0,
                                          np.asarray(g["clear_t"]), horizon)))
                    for g in per_graph)
        out["coloc_step_frac"] = co / max(steps, 1.0)
        per_ep = []
        for g in per_graph:
            ct = np.asarray(g["clear_t"])
            n_steps = np.where(ct > 0, ct, horizon)
            per_ep.append(np.mean(np.asarray(g["coloc_steps"]) / np.maximum(n_steps, 1)))
        out["coloc_episode_mean"] = float(np.mean(per_ep))
    return out


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="val",
                   choices=["val", "val_medium", "val_large", "ft_small", "ft_medium",
                            "ft_large", "synth_er", "synth_ba", "synth_ws"])
    p.add_argument("--policy", action="append", required=True, help="NAME=SPEC")
    p.add_argument("--evader", default="core_spread")
    p.add_argument("--rules", default="sequential", choices=["sequential", "simultaneous"],
                   help="sequential = pursuers move, captures, evaders react (default); "
                        "simultaneous = both teams move on the pre-move state")
    p.add_argument("--horizon", type=int, default=5000)
    p.add_argument("--marks", default="500,1000,2000,5000")
    p.add_argument("--n_episodes", type=int, default=16)
    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=5)
    p.add_argument("--graphs", default=None, help="slice a:b[:step] of the split")
    p.add_argument("--rng_base", type=int, default=12345)
    p.add_argument("--policy_seed", type=int, default=20261108)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    marks = sorted({int(x) for x in args.marks.split(",")} | {args.horizon})
    marks = [m for m in marks if m <= args.horizon]
    specs = [PolicySpec(*s.split("=", 1)) for s in args.policy]

    # build_eval_env moves the widest graph to the device. Stream the other
    # graphs below instead of keeping the entire Large pool on the GPU.
    build_pool, K, entries, names = load_split(args.split, "cpu")
    idx = list(range(len(entries)))
    if args.graphs:                     # a:b or a:b:step (e.g. 0:64:4 = every 4th city)
        idx = idx[slice(*(int(x) if x else None for x in args.graphs.split(":")))]
    cfg_env = dict(HEADLINE_ENV_CFG, max_steps=args.horizon)
    if args.split.startswith("synth_"):
        cfg_env["evader_avoid_pendant"] = False   # leaf-free graphs (as Appendix K)
    env = build_eval_env(build_pool, K, cfg_env, n_pursuers=args.n_pursuers,
                         n_evaders=args.n_evaders, n_envs=args.n_episodes,
                         test_entries=[entries[i] for i in idx], device=device)
    # Matched starts across devices: spawns come from a CPU generator (seeded per
    # city below), so CPU workers (search baselines) and GPU workers (learned
    # policies) begin every episode of a city from the same positions. The env's
    # default device generator gives different starts on CPU and CUDA.
    env._rng = torch.Generator(device="cpu")
    make_anchor_free(env)
    low_memory_dist_norm(env)
    install_evader(env, args.evader)
    if args.rules == "simultaneous":
        install_simultaneous(env)
    for s in specs:
        s.prepare(env, device)

    partial = args.out + ".partial.jsonl"
    done_keys, rows = set(), []
    if os.path.exists(partial):
        with open(partial) as f:
            for line in f:
                r = json.loads(line)
                rows.append(r)
                done_keys.add((r["policy"], r["gi"]))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t0 = time.time()
    with open(partial, "a") as fout:
        for gi in idx:
            if all((s.name, gi) in done_keys for s in specs):
                continue
            entry = common.entries_to([dict(entries[gi])], device)[0]   # copy: in-place move
            env.rebind_graph(entry)
            for s in specs:
                if (s.name, gi) in done_keys:
                    continue
                ts = time.time()
                fn = s.strategy(env, entry, gi, args.policy_seed + gi)
                env._rng.manual_seed(args.rng_base + gi)
                reseed_evader(env, args.rng_base + gi)   # ties, kind@p draws, learned evader
                norm0 = getattr(env, "_agent_dist_norm", None)
                if s.dist_norm is not None:
                    env._agent_dist_norm = s.dist_norm
                elif norm0 is not None and (s.dist_cap is not None or s.dist_floor is not None):
                    v = norm0 if s.dist_floor is None else max(norm0, s.dist_floor)
                    env._agent_dist_norm = v if s.dist_cap is None else min(v, s.dist_cap)
                restore_maps = install_dist_clip(env, s.dist_clip) if s.dist_clip is not None else None
                try:
                    clear_t, caps_at = run_episodes(env, fn, args.horizon, marks)
                finally:
                    if norm0 is not None:
                        env._agent_dist_norm = norm0
                    if restore_maps is not None:
                        restore_maps()
                r = {"policy": s.name, "gi": gi, "graph": names[gi],
                     "n_nodes": int(entry["n_nodes"]),
                     "clear_t": clear_t.tolist(),
                     "coloc_steps": run_episodes.last_coloc_steps.tolist(),
                     "caps_at": {str(m): v.tolist() for m, v in caps_at.items()},
                     "sec": round(time.time() - ts, 2)}
                extras = getattr(s, "record_extras", None)     # e.g. slot counts
                if extras is not None:
                    r.update(extras())
                fout.write(json.dumps(r) + "\n")
                fout.flush()
                rows.append(r)
                fc = float(np.mean((clear_t > 0)))
                print(f"[{time.time()-t0:7.0f}s] g{gi:02d} {names[gi][:28]:28s} n={entry['n_nodes']:5d} "
                      f"{s.name:14s} FC@{args.horizon}={100*fc:5.1f} "
                      f"Frac={100*np.mean(caps_at[args.horizon])/args.n_evaders:5.1f} "
                      f"({r['sec']:.1f}s)", flush=True)

    result = {"meta": {"split": args.split, "evader": args.evader, "rules": args.rules,
                       "horizon": args.horizon,
                       "marks": marks, "n_episodes": args.n_episodes,
                       "n_pursuers": args.n_pursuers, "n_evaders": args.n_evaders,
                       "graphs": idx, "rng_base": args.rng_base,
                       "policy_seed": args.policy_seed, "start_rng": "cpu",
                       "policies": [s.describe() for s in specs]},
              "summary": {}, "per_graph": {}}
    for s in specs:
        pg = sorted((r for r in rows if r["policy"] == s.name and r["gi"] in idx),
                    key=lambda r: r["gi"])
        result["per_graph"][s.name] = pg
        result["summary"][s.name] = summarize(pg, marks, args.n_evaders)
    with open(args.out, "w") as f:
        json.dump(result, f)
    print("\n== summary (FC / Frac / Len) ==")
    for s in specs:
        cells = "  ".join(f"@{m}: {v['FC']:5.1f}/{v['Frac']:5.1f}/{v['Len']:6.0f}"
                          for m, v in result["summary"][s.name].items() if m.isdigit())
        print(f"{s.name:16s} {cells}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()

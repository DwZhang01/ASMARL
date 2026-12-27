"""Evader network and its installation as the environment's evader rule.

The environment moves the evaders inside ``step`` by calling
``env._compute_flee_targets()`` after the pursuers have moved (the Voronoi
evader plugs in the same way). ``LearnedEvader`` replaces that call: it builds
the evader view of the current state, samples one move per evader from the
action-scoring model and returns the target vertices. During training it also
keeps the last decision (observation, action, log-probability, value and the
capture flags at decision time) so the trainer can assign the decision its
reward once the pursuers have replied.

At evaluation the moves are sampled from a private CPU generator
(``reseed``; :func:`extensions.strong_evader.envs.reseed_evader` reseeds it
per city), so every pursuer policy meets the same evader random numbers
whatever its device and its own use of the global torch RNG.
"""

from __future__ import annotations

import json
import os

import torch

from extensions.learned_evader.obs import EXTRA_FEATS, evader_obs
from mat_score import MATScoreAIAYN

MODEL_DEFAULTS = {"d_model": 128, "n_heads": 4, "n_encoder_layers": 2, "n_decoder_layers": 1}


def build_evader_model(n_pursuers: int, n_evaders: int, device, **overrides) -> MATScoreAIAYN:
    """AS-MAT (enc-dec) with the evader feature width and no agent IDs.

    Args:
        n_pursuers: Pursuer team size (only sizes the unused ID table).
        n_evaders: Evader team size.
        device: Torch device.
        **overrides: Any of ``MODEL_DEFAULTS``.

    Returns:
        A post-norm ``MATScoreAIAYN`` on ``device``.
    """
    cfg = dict(MODEL_DEFAULTS, **overrides)
    return MATScoreAIAYN(
        d_anchor=0, d_model=cfg["d_model"], n_heads=cfg["n_heads"],
        n_encoder_layers=cfg["n_encoder_layers"], n_decoder_layers=cfg["n_decoder_layers"],
        norm_first=False, max_agents=n_pursuers + n_evaders + 16, disable_agent_id=True,
        zero_local_occupancy=False, agent_dist_features=True, mlp_head=False,
        fixed_action_slots=None, extra_feats=EXTRA_FEATS,
    ).to(device)


class LearnedEvader:
    """Callable that replaces ``env._compute_flee_targets``.

    Args:
        env: The environment; its ``evader_strategy`` must be ``"flee"`` so
            ``step`` calls the evader rule.
        model: Evader ``MATScoreAIAYN``.
        deterministic: Take the argmax move instead of sampling.
        record: Keep the last decision in ``self.last`` (training). Training
            samples with ``model.act`` (global torch RNG, seeded by the
            trainer); evaluation samples with the private generator.
        seed: Seed of the private evaluation generator.
    """

    def __init__(self, env, model, deterministic: bool = False, record: bool = False,
                 seed: int = 0):
        if env.evader_strategy != "flee":
            raise ValueError("install on an env built with evader_strategy='flee'")
        self.env, self.model = env, model
        self.deterministic, self.record = deterministic, record
        self.gen = torch.Generator(device="cpu")
        self.reseed(seed)
        self.last: dict | None = None

    def reseed(self, seed: int) -> None:
        """Restart the private evaluation generator from ``seed``."""
        self.gen.manual_seed(int(seed) + 15485863)

    def __call__(self) -> torch.Tensor:
        env = self.env
        obs = evader_obs(env)
        log_probs = v_sum = None
        with torch.no_grad():
            if self.record or self.deterministic:
                actions, log_probs, _ent, v_sum = self.model.act(
                    **obs, deterministic=self.deterministic)
            else:
                _v, _logits, probs = self.model(**obs)
                actions = torch.multinomial(probs.float().cpu(), 1, generator=self.gen)
                actions = actions.squeeze(-1).to(env.device)
        if self.record:
            self.last = {"obs": obs, "actions": actions, "log_probs": log_probs,
                         "values": v_sum, "captured": env.captured.clone()}
        flat = env.evader_pos.reshape(-1)
        target = env.padded_adj[flat, actions]
        return torch.where(target < 0, flat, target)               # (B * n_e,)


def install_learned_evader(env, model, deterministic: bool = False,
                           record: bool = False, seed: int = 0) -> LearnedEvader:
    """Makes ``model`` the evader rule of ``env`` and returns the hook.

    The hook is also kept as ``env._learned_evader`` so that
    :func:`extensions.strong_evader.envs.reseed_evader` can reseed it.
    """
    hook = LearnedEvader(env, model, deterministic=deterministic, record=record, seed=seed)
    env._compute_flee_targets = hook
    env._learned_evader = hook
    return hook


def load_evader(ckpt_dir: str, device, ckpt_file: str = "ckpt_final.pt") -> MATScoreAIAYN:
    """Rebuilds a trained evader from ``config.json`` and its weights."""
    with open(os.path.join(ckpt_dir, "config.json")) as f:
        cfg = json.load(f)
    if cfg.get("variant") != "learned_evader":
        raise ValueError(f"{ckpt_dir} is not a learned-evader run")
    model = build_evader_model(cfg["n_pursuers"], cfg["n_evaders"], device,
                               **{k: cfg[k] for k in MODEL_DEFAULTS})
    blob = torch.load(os.path.join(ckpt_dir, ckpt_file), map_location=device,
                      weights_only=False)
    model.load_state_dict(blob["model_state_dict"])
    model.eval()
    return model

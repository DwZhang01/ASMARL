"""Run the headline AS-GNN trainer with raw hop-count agent-distance features.

Wraps ``extensions.gnn_pointer.train_gnn`` unchanged except that every env it
builds feeds the agent-distance columns in raw hops (``normalize_distances``
off) and, with ``--evader SPEC`` (see :func:`envs.parse_evader_spec`), uses that
evader instead of Flee. ``--dist_norm diameter`` keeps the headline scaling
(distances divided by the graph diameter), so only the evader changes. Every
``config.json`` it writes records both, so evaluators apply the same scaling
(the final config is marked again on exit). ``--embed_ln`` adds a LayerNorm
after the input projections (see ``embed_ln.py``) and is recorded as well.

    CUDA_VISIBLE_DEVICES=1 python -m extensions.strong_evader.train_gnn_raw \\
        --save_dir checkpoints/strong/gnn_raw_s0 --seed 0 --agent_dist_features \\
        --anchor_free --separate_critic --minibatch_size 2048 --total_timesteps 50000000
"""

from __future__ import annotations

import json
import os
import sys

from experiments.arch_compare_500 import common
import extensions.strong_evader.train_joint_raw as _raw


def _mark_config(save_dir: str) -> None:
    path = os.path.join(save_dir, "config.json")
    if os.path.exists(path):
        with open(path) as f:
            cfg = json.load(f)
        cfg.update(_raw.config_marks())
        with open(path, "w") as f:
            json.dump(cfg, f, indent=2)


def main():
    _raw.EVADER = _raw.pop_arg("--evader", "flee")
    _raw.DIST_NORM = _raw.pop_dist_norm()
    _raw.EMBED_LN = _raw.pop_flag("--embed_ln")
    _raw.POST_NORM = _raw.pop_flag("--post_norm")
    common.build_env = _raw.build_env_raw
    from extensions.gnn_pointer import train_gnn
    if train_gnn.common is not common:
        raise RuntimeError("train_gnn imports a different common module")
    if _raw.EMBED_LN:
        if "--separate_critic" not in sys.argv:
            raise SystemExit("--embed_ln is wired for the headline --separate_critic model only.")
        from extensions.gnn_pointer.model_sepcritic import GNNSepCriticModel
        from extensions.strong_evader.embed_ln import patch_class
        patch_class(GNNSepCriticModel)
    if _raw.POST_NORM:
        if "--separate_critic" not in sys.argv:
            raise SystemExit("--post_norm is wired for the headline --separate_critic model only.")
        from extensions.gnn_pointer.model_sepcritic import GNNSepCriticModel
        from extensions.strong_evader.post_norm import patch_class as patch_post
        patch_post(GNNSepCriticModel)
    if hasattr(train_gnn, "json"):
        train_gnn.json = _raw.RawConfigJson()
    save_dir = sys.argv[sys.argv.index("--save_dir") + 1]
    try:
        train_gnn.main()
    finally:
        _mark_config(save_dir)


if __name__ == "__main__":
    main()

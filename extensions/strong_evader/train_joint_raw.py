"""Run the headline AS-MAT (joint) trainer with raw hop-count agent distances.

Wraps ``extensions.joint_all.train_jointall`` unchanged except that every env
it builds feeds the agent-distance columns in raw hops (``normalize_distances``
off) and, with ``--evader SPEC`` (see :func:`envs.parse_evader_spec`), uses that
evader instead of Flee. ``--dist_norm diameter`` keeps the headline scaling
(distances divided by the graph diameter), so only the evader changes. Every
``config.json`` it writes (at start, on resume and at the end) records both,
so evaluators apply the same scaling to mid-run snapshots too. ``--embed_ln``
adds a LayerNorm after the input projections (see ``embed_ln.py``) and
``--post_norm`` switches the residual layers to post-norm (see
``post_norm.py``); both are recorded in the config as well.

    CUDA_VISIBLE_DEVICES=1 python -m extensions.strong_evader.train_joint_raw \\
        --save_dir checkpoints/strong/joint_raw_spread_s0 --seed 0 --evader core_spread \\
        --features agent_dist_only --ar --separate_critic --zero_agent_id \\
        --minibatch_size 2048 --total_timesteps 50000000 --resume
"""

from __future__ import annotations

import json as _json
import sys

from experiments.arch_compare_500 import common
from extensions.strong_evader.envs import install_evader, set_raw_distances

_orig_build_env = common.build_env
EVADER = "flee"
DIST_NORM = "raw"
DIST_NORMS = ("raw", "diameter")
EMBED_LN = False
POST_NORM = False


def pop_arg(name: str, default: str) -> str:
    """Remove ``name VALUE`` from ``sys.argv`` and return ``VALUE``."""
    if name in sys.argv:
        i = sys.argv.index(name)
        value = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return value
    return default


def pop_flag(name: str) -> bool:
    """Remove the switch ``name`` from ``sys.argv`` and return whether it was given."""
    if name in sys.argv:
        sys.argv.remove(name)
        return True
    return False


def pop_dist_norm() -> str:
    """Remove ``--dist_norm VALUE`` from ``sys.argv`` and return ``VALUE``.

    Returns:
        ``"raw"`` (the default) or ``"diameter"``.

    Raises:
        SystemExit: If the value is not one of ``DIST_NORMS``.
    """
    value = pop_arg("--dist_norm", "raw")
    if value not in DIST_NORMS:
        raise SystemExit(f"--dist_norm must be one of {DIST_NORMS}, got {value!r}")
    return value


def build_env_raw(*args, **kwargs):
    env = _orig_build_env(*args, **kwargs)
    if DIST_NORM == "raw":
        set_raw_distances(env)
    if EVADER != "flee":
        install_evader(env, EVADER, seed=int(kwargs.get("seed", 0)))
    return env


def config_marks() -> dict:
    """Config fields that record the distance scaling and evader of this run.

    ``embed_ln`` is written only when the switch is on, so configs of runs
    without it keep their earlier content.
    """
    marks = {"normalize_distances": DIST_NORM == "diameter", "dist_norm": DIST_NORM,
             "strong_evader": EVADER}
    if EMBED_LN:
        marks["embed_ln"] = True
    if POST_NORM:
        marks["norm_style"] = "post"
    return marks


class RawConfigJson:
    """``json`` stand-in whose ``dump`` marks run configs with :func:`config_marks`."""

    def __getattr__(self, name):
        return getattr(_json, name)

    @staticmethod
    def dump(obj, fp, *args, **kwargs):
        if isinstance(obj, dict) and "normalize_distances" in obj:
            obj = dict(obj, **config_marks())
        return _json.dump(obj, fp, *args, **kwargs)


def main():
    global EVADER, DIST_NORM, EMBED_LN, POST_NORM
    EVADER = pop_arg("--evader", "flee")
    DIST_NORM = pop_dist_norm()
    EMBED_LN = pop_flag("--embed_ln")
    POST_NORM = pop_flag("--post_norm")
    from extensions.joint_all import train_jointall
    if train_jointall.common is not common:
        raise RuntimeError("train_jointall imports a different common module")
    if EMBED_LN:
        if not ("--ar" in sys.argv and "--separate_critic" in sys.argv):
            raise SystemExit("--embed_ln is wired for the headline --ar --separate_critic model only.")
        from extensions.joint_all.model_sepcritic_ar import JointAllARSepCriticModel
        from extensions.strong_evader.embed_ln import patch_class
        patch_class(JointAllARSepCriticModel)
    if POST_NORM:
        if not ("--ar" in sys.argv and "--separate_critic" in sys.argv):
            raise SystemExit("--post_norm is wired for the headline --ar --separate_critic model only.")
        from extensions.joint_all.model_sepcritic_ar import JointAllARSepCriticModel
        from extensions.strong_evader.post_norm import patch_class as patch_post
        patch_post(JointAllARSepCriticModel)
    common.build_env = build_env_raw
    train_jointall.json = RawConfigJson()
    train_jointall.main()


if __name__ == "__main__":
    main()

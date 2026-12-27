"""Thin re-export shim: the AIAYN enc-dec now lives in the CORE (mat_score.py).

The classes were developed here (2026-07-13) and promoted into mat_score.py on
2026-07-14 when the AIAYN layout became the paper's AS-MAT (enc-dec) instance.
This shim keeps every existing import path (train_aiayn / eval_aiayn /
fold_aiayn / ft_aiayn / test_smoke) working unchanged; state_dict keys are
unaffected by the move (module paths are not part of state_dict keys, and all
attribute names are identical).

See mat_score.py for the implementation and the delta-vs-two-stage notes.
"""
from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from mat_score import (  # noqa: F401, E402
    AIAYNDecoder,
    AIAYNEncoder,
    FixedSlotActionHead,
    MATScoreAIAYN,
    PreNormDecoderLayer,
    PreNormEncoderLayer,
    PostNormDecoderLayer,
    PostNormEncoderLayer,
    aiayn_norm_style_from_config,
    build_aiayn_from_config,
    model_from_config,
)

__all__ = [
    "AIAYNDecoder",
    "AIAYNEncoder",
    "FixedSlotActionHead",
    "MATScoreAIAYN",
    "PreNormDecoderLayer",
    "PreNormEncoderLayer",
    "PostNormDecoderLayer",
    "PostNormEncoderLayer",
    "aiayn_norm_style_from_config",
    "build_aiayn_from_config",
    "model_from_config",
]

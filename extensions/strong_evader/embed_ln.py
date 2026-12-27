"""Embedding LayerNorm for the pre-norm AS-MARL instances (pilot switch).

AS-GNN and AS-MAT (joint) add the input projection to a residual stream that is
normalised only where it is read (pre-norm layers and the LN-first score head).
With raw hop-count features the projection grows with the distance to the
agents and swamps the layer updates far from the evaders. ``add_embed_ln``
places a LayerNorm directly after every input projection, so the stream stays
bounded whatever the input scale. The model files are not edited: each
projection is replaced by ``Sequential(Linear, LayerNorm)``, which the models
only ever call. LayerNorm initialisation draws no random numbers, so a run with
the switch starts from the same weights as the run without it.

The trainers of this package turn it on with ``--embed_ln`` and record
``"embed_ln": true`` in ``config.json``; ``evaluate.load_learned`` applies the
same wrapping before loading weights.
"""

from __future__ import annotations

import torch.nn as nn

PROJ_NAMES = ("input_proj", "actor_proj", "critic_proj")


def add_embed_ln(model: nn.Module) -> list[str]:
    """Wraps every input projection of ``model`` with a LayerNorm, in place.

    Args:
        model: An AS-GNN or AS-MAT (joint) model. Its projections are the
            attributes named in ``PROJ_NAMES`` that hold an ``nn.Linear``.

    Returns:
        The names of the attributes that were wrapped.

    Raises:
        ValueError: If the model has no input projection to wrap.
    """
    wrapped = []
    for name in PROJ_NAMES:
        proj = getattr(model, name, None)
        if isinstance(proj, nn.Linear):
            norm = nn.LayerNorm(proj.out_features).to(proj.weight.device)
            setattr(model, name, nn.Sequential(proj, norm))
            wrapped.append(name)
    if not wrapped:
        raise ValueError(f"{type(model).__name__} has no input projection among {PROJ_NAMES}")
    return wrapped


def patch_class(cls: type) -> None:
    """Makes every new instance of ``cls`` carry the embedding LayerNorm.

    The trainers build their model inside ``main``, so the wrapping is attached
    to the constructor instead. Patching the same class twice is a no-op.

    Args:
        cls: Model class whose constructor is extended.
    """
    if getattr(cls, "_embed_ln_patched", False):
        return
    orig_init = cls.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        add_embed_ln(self)

    cls.__init__ = __init__
    cls._embed_ln_patched = True

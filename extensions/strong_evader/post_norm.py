"""Post-norm variant of the pre-norm AS-MARL instances (AS-GNN, AS-MAT joint).

AS-GNN and AS-MAT (joint) use pre-norm residual layers: the input projection
enters the residual stream unnormalised and each layer adds f(LN(h)). With raw
hop-count features the projection grows with the distance to the agents and
swamps the layer updates far from the evaders. AS-MAT (enc-dec) is post-norm
(h = LN(h + f(h))) and does not show this. ``set_post_norm`` switches a model
to the post-norm order in place; the parameters and their initialisation are
unchanged, so a post-norm run starts from the same weights as its pre-norm
counterpart. The final LayerNorm of each score/value head is kept as is.

Trainers turn it on with ``--post_norm`` and record ``"norm_style": "post"`` in
``config.json``; ``evaluate.load_learned`` applies the same switch.
"""

from __future__ import annotations

import torch.nn as nn

from mat_score import TransformerBlock


def set_post_norm(model: nn.Module) -> int:
    """Switches every residual layer of ``model`` to post-norm, in place.

    Args:
        model: An AS-GNN (sage backbone) or AS-MAT (joint) model.

    Returns:
        The number of switched components (Transformer blocks plus GNN trunks).

    Raises:
        ValueError: If the model has nothing to switch.
    """
    n = 0
    for m in model.modules():
        if isinstance(m, TransformerBlock):
            m.norm_first = False
            n += 1
    if hasattr(model, "backbone"):          # AS-GNN: flag read by its encoders
        if model.backbone != "sage":
            raise ValueError("post-norm is implemented for the sage backbone only")
        model.norm_first = False
        n += 1
    if n == 0:
        raise ValueError(f"{type(model).__name__} has no residual layer to switch")
    return n


def patch_class(cls: type) -> None:
    """Makes every new instance of ``cls`` post-norm (trainers build models in ``main``).

    Args:
        cls: Model class whose constructor is extended. Patching twice is a no-op.
    """
    if getattr(cls, "_post_norm_patched", False):
        return
    orig_init = cls.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        set_post_norm(self)

    cls.__init__ = __init__
    cls._post_norm_patched = True

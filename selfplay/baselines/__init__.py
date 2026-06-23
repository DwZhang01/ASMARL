"""Learned baselines for ablation against the main MAT-Score architecture.

This package contains the two baseline architectures and their training
driver. Both reuse the MAT-Score ``CentralizedEncoder`` unchanged, the
same observation features, and the same PPO recipe; the only differences
are in the actor head.

  * ``AutoregressiveMATScore`` (Path B): same parallel pointer decoder as
    the main model, but pursuers decode SEQUENTIALLY. Each new pursuer's
    cross-attention KV is augmented with the post-decoder embedding of
    the previous pursuers' chosen-neighbor slots (with the deciding
    pursuer's agent-ID encoding added explicitly), so the embedding lives
    in the same d_model semantic space as the encoder tokens.

  * ``MaskedMAPPOModel`` (Path C): the standard "masked MAPPO" baseline.
    Reuses the encoder, then applies a per-pursuer MLP head that emits a
    fixed K-way logit vector (K = global max_actions). Invalid actions
    are masked to ``-inf``. The model never sees the neighbor features —
    by design, because that would defeat the point of the comparison
    (peeking at neighbor features is exactly the pointer-decoder
    advantage we are isolating).

All baseline checkpoints, logs, and wandb runs use the prefix
``baseline_<variant>_*`` so they are never confused with the main
``newflee_*`` / ``selfplay_*`` runs.
"""

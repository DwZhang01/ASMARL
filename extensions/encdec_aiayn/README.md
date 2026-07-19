# AS-MAT encoder–decoder

This directory contains the training and evaluation entry points for the
encoder–decoder instance adopted in the paper. The implementation itself is
now part of the core [`mat_score.py`](../../mat_score.py); `model.py` is a
compatibility re-export so existing checkpoints and command lines continue to
work.

## Architecture

The model follows the original Transformer ordering:

- a post-norm encoder over agent tokens;
- a centralized value head that sums masked per-agent contributions;
- one decoder sequence per pursuer;
- interleaved candidate self-attention, cross-attention to the encoder memory,
  and a feed-forward sublayer;
- one shared linear action scorer followed by a masked softmax over
  `{stay} ∪ neighbors`.

The paper's adopted configuration uses relative agent-distance features,
local occupancy indicators, no agent-ID encoding, and `obs_radius=0`.
Optional landmark features, map tokens, an MLP scoring head, and a fixed-slot
control remain available for the component study.

## Files

| File | Purpose |
|---|---|
| `model.py` | Re-export of the core AIAYN-style model classes |
| `train_aiayn.py` | Small-OSM graph-pool training |
| `eval_aiayn.py` | Held-out OSM evaluation |
| `ft_aiayn.py` | Frozen final-test queue |
| `fold_aiayn.py` | Legacy team-ID folding diagnostics |
| `test_smoke.py` | Structure, masking, gradients, and environment smoke tests |

## Train

```bash
python -m extensions.encdec_aiayn.train_aiayn \
  --features relative --no_agent_id \
  --save_dir checkpoints/osm_aiayn_rel_noid_s0 \
  --seed 0 --device cuda
```

The defaults reproduce the paper protocol: 3v5, deterministic 2-core
`Flee`, horizon 500, 50M environment steps, and PPO minibatches of 2048.

## Evaluate

```bash
# Held-out Small OSM pool
python -m extensions.encdec_aiayn.eval_aiayn \
  --ckpt_dir checkpoints/osm_aiayn_rel_noid_s0 --n_episodes 16 --gen

# Frozen final-test jobs
python -m extensions.encdec_aiayn.ft_aiayn --only rel_s0
```

Run `python -m extensions.encdec_aiayn.test_smoke` for a CPU-only
integration check.

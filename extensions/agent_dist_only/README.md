# Anchor-free (agent-distance-only) feature variant

Drops the anchor (landmark-distance) block from the per-vertex features, keeping
only **type + nearby + aggregate agent-distance** = **8 dims**:

```
[ is_pursuer, is_evader,          # type one-hot        (cols 0:2)
  pursuer_nearby, evader_nearby,  # local occupancy     (cols 2:4)
  d_min_p, d_min_e, d_mean_p, d_mean_e ]  # agent-distance (cols 4:8)
```

## Why

Anchor features are the graph-agnostic positional code that lets one policy serve
mixed graphs, but they are the suspected cause of the **size-generalization
collapse** (max-normalization makes the per-hop signal vanish ~1/diameter; see the
project's size-generalization notes). The aggregate agent-distance columns are
also fixed-width and composition-agnostic, but encode distance-to-agents directly.
This variant tests whether anchors are needed **at all** once agent-distance is
present. It complements the existing "anchor only" row (agent-distance removed) and
the headline "anchor + agent-distance" model:

| features                    | where                              |
|-----------------------------|------------------------------------|
| anchor + agent-distance     | headline (Table 2/3 main model)    |
| anchor only                 | Table 3 "anchor only" ablation     |
| **agent-distance only**     | **this variant**                   |

## How it works (core untouched)

`env_wrap.make_anchor_free(env)` patches a base env (built with
`agent_dist_features=True`) in place: it wraps `_build_obs` to strip the leading
`d_anchor` columns from every emitted feature tensor and reports `d_anchor=0` /
`feat_dim=8`. Then `common.build_model("asmat", env)` builds
`MATScore(d_anchor=0, agent_dist_features=True)` = `Linear(8)`, and the whole
`PPOTrainer` / `train_multigraph_loop` / eval pipeline is reused unchanged.
Verified: `self.d_anchor` is unused inside `_build_obs` (forcing it to 0 leaves
the obs byte-identical), so stripping on the way out is exact. The terminal
bootstrap features come from the same `_build_obs`, so they are stripped too.

## Follow-up ablations (compose freely)

Remove type or nearby, at the obs level (no model change):

- `--zero_type`   -> zero cols 0:2 (is_pursuer, is_evader)
- `--zero_nearby` -> zero cols 2:4 (pursuer_nearby, evader_nearby)

## Files

- `env_wrap.py` -- `make_anchor_free(env, zero_type=, zero_nearby=)`
- `train_adonly.py` -- Table 2 training driver (Small OSM pool, 3v5 Flee, T=500)
- `eval_adonly.py` -- three-scale eval (`--dataset heldout|large|huge`, `--gen`)
- `test_adonly_smoke.py` -- correctness + smoke test (obs == base stripped, 8-dim,
  ablation zeroing, model Linear(8) fwd/bwd)

`obs_radius` defaults to **0** (isolates the feature change; matches the GNN
experiments). Pass `--obs_radius 1` to match the ASMAT (parallel) headline exactly
(map tokens then also lose their anchor block).

## Commands

```bash
# smoke / correctness
python -m extensions.agent_dist_only.test_adonly_smoke

# train (Table 2 protocol, 50M; pick an idle GPU)
CUDA_VISIBLE_DEVICES=3 python -m extensions.agent_dist_only.train_adonly \
    --save_dir checkpoints/osm_adonly_s0 --seed 0 --total_timesteps 50000000

# ablations
#   ... --zero_nearby        (agent-distance + type only)
#   ... --zero_type          (agent-distance + nearby only)

# eval on the three scales (Small / Medium / Large), all compositions
CUDA_VISIBLE_DEVICES=3 python -m extensions.agent_dist_only.eval_adonly \
    --ckpt_dir checkpoints/osm_adonly_s0 --dataset heldout --gen
CUDA_VISIBLE_DEVICES=3 python -m extensions.agent_dist_only.eval_adonly \
    --ckpt_dir checkpoints/osm_adonly_s0 --dataset large --gen
CUDA_VISIBLE_DEVICES=3 python -m extensions.agent_dist_only.eval_adonly \
    --ckpt_dir checkpoints/osm_adonly_s0 --dataset huge --gen
```

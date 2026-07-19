# Lifelong pursuit

This extension turns the episodic pursuit game into a streaming task. Whenever
an evader is captured, a replacement spawns after an optional delay at a
vertex outside every pursuer's capture range. The pass continues to a fixed
horizon, so performance is measured by sustained capture throughput rather
than by one-shot clearance.

The protocol is analogous to lifelong MAPF's task stream and throughput
metric; it does not add MAPF's cooperative goal-reaching or collision
constraints.

## Metrics

- **Throughput:** captures per 100 environment steps, the primary metric.
- **Mean TTC:** time to capture over captured spawns only. Surviving spawns
  are censored, so TTC must be read together with throughput.
- **Respawn distance:** hop distance from a new spawn to its nearest pursuer,
  used as a spawn-difficulty covariate.

The paper evaluates unchanged episodic AS-MAT and AS-GNN checkpoints. It uses
3 pursuers, 5 concurrent `Flee` evaders, a 500-step pass, immediate respawn,
matched starts, and a shared spawn stream. No lifelong fine-tuning is applied.

## Usage

```bash
# CPU regression tests
python -m extensions.lifelong_pe.test_lifelong

# Small final-test tier
python -m extensions.lifelong_pe.eval_lifelong \
  --ckpt_dir checkpoints/osm_aiayn_rel_noid_s0 \
  --horizon 500 --respawn_delay 0 \
  --n_episodes 16 --device cuda

# Medium final-test tier
python -m extensions.lifelong_pe.eval_lifelong \
  --ckpt_dir checkpoints/osm_gnn_af_sepcrit_mb2048_s0 \
  --dataset_dir experiments/real_networks/dataset_finaltest/medium \
  --horizon 500 --respawn_delay 0 \
  --n_episodes 16 --device cuda

# Aggregate a five-seed campaign
python -m extensions.lifelong_pe.aggregate_lifelong \
  --pattern "osm_aiayn_rel_noid_s*_h500_d0.json"
```

## Files

| File | Purpose |
|---|---|
| `lifelong_env.py` | Streaming respawn semantics and accounting |
| `eval_lifelong.py` | Resume-safe OSM throughput evaluation |
| `aggregate_lifelong.py` | Cross-seed summaries |
| `render_lifelong.py` | Animated episodes |
| `make_lifelong_strip.py` | Paper snapshot strip |
| `run_noid_refresh.sh` | Paper campaign for adopted checkpoints |
| `test_lifelong.py` | Core-equivalence, respawn, RNG, and accounting tests |

The environment is trajectory-identical to the episodic core until the first
capture. Spawn randomness is consumed only when a respawn is due, which keeps
matched comparisons reproducible.

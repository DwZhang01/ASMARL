# Dynamic road networks

This extension evaluates static-graph AS-MARL checkpoints on road networks
whose edges or junctions close and reopen during pursuit. The learned policy
is unchanged: legal candidate sets and graph-derived features are recomputed
on the current snapshot.

## Environment

`DynVecGraphPursuitEvasionEnv` overlays an independent two-state Markov
process on every base edge, or on every vertex in the junction-closure
variant. For each environment step:

1. the observation is built on the current snapshot \(G_t\);
2. actions execute on \(G_t\);
3. captures and evader movement resolve;
4. the closure process advances to \(G_{t+1}\) when due.

Selected actions therefore never become invalid in flight. Disconnected
snapshots are allowed. Unreachable distances are clamped to the base-graph
diameter, while the feature normalizers and landmark set remain fixed to keep
inputs within the range seen during training.

The evaluator supports the adopted enc-dec AS-MAT, joint AS-MAT, and AS-GNN
checkpoints. At equal seeds, all strategies receive the same initial positions
and the same closure trajectory.

## Information protocols

- `--feature_graph current`: policies and heuristics receive live snapshot
  distances.
- `--feature_graph base`: the global distance map is stale, while local
  action legality, occupancy, and dynamics remain live.
- `--pendant_ref snapshot`: the `Flee` opponent recomputes its 2-core rule
  on the current graph.
- `--pendant_ref base`: only base-graph dead ends affect that rule.

The paper uses the live-map, snapshot-core protocol and reports both edge and
junction closures. Because closures can shrink the evader's safe 2-core, the
study measures a combined environment–opponent change rather than a
constant-difficulty perturbation.

## Usage

```bash
# CPU regression tests
python -m extensions.dynagraph.test_dynagraph

# Small-tier edge closures
python -m extensions.dynagraph.eval_dynamic \
  --ckpt_dir checkpoints/osm_aiayn_rel_noid_s0 \
  --settings 0:1,0.02:8,0.05:8,0.1:8 \
  --change_every 10 \
  --strategies model,hungarian,greedy \
  --n_episodes 16 --device cuda

# Junction closures
python -m extensions.dynagraph.eval_dynamic \
  --ckpt_dir checkpoints/osm_gnn_af_sepcrit_mb2048_s0 \
  --settings 0:1 \
  --node_off_frac 0.05 --node_dwell_off 8 \
  --change_every 10 --strategies model --device cuda

# Render a real-city episode
python -m extensions.dynagraph.render_dynamic \
  --ckpt_dir checkpoints/osm_aiayn_rel_noid_s0 \
  --cities vienna_innere \
  --node_off_frac 0.08 --node_dwell_off 8 --change_every 10
```

Use `--dataset_dir experiments/real_networks/dataset_finaltest/medium` or
`.../large` for the larger frozen tiers.

## Files

| File | Purpose |
|---|---|
| `dyn_env.py` | Edge/junction process and snapshot rebinding |
| `eval_dynamic.py` | Resume-safe matched-trajectory evaluation |
| `render_dynamic.py` | Animated OSM episodes |
| `make_fig_frames.py` | Paper snapshot strip |
| `run_noid_refresh.sh` | Multi-model paper campaign |
| `test_dynagraph.py` | Determinism, timing, and observation regression tests |

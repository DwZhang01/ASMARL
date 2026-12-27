# AS-MARL model card

## Choosing a checkpoint

The [main archive](https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3/asmarl-v3-checkpoints-main.tar.gz) contains 30 final checkpoints. Append a seed from `0, 1, 3, 42, 99` to the following paths under `checkpoints/`. For example, `strong/encdec_raw_flee_s0` drives the Nagoya replays.

| Model | Flee training | Voronoi training |
|---|---|---|
| AS-MAT (enc-dec) | `strong/encdec_raw_flee_s` | `strong/encdec_raw_spread_s` |
| AS-MAT (joint) | `strong/joint_raw_post_flee_s` | `strong/joint_raw_post_spread_s` |
| AS-GNN | `osm_gnn_af_sepcrit_mb2048_s` | `strong/gnn_diam_spread_s` |

Each directory has a `config.json` and `ckpt_final.pt`. The attention models use raw hop counts and post-normalization. AS-GNN divides distances by graph diameter and has separate actor and critic stacks. All use relative agent-distance and local occupancy features with no agent IDs. The code calls Voronoi `core_spread` and Territory `core_territory`. In a configuration with an evader wrapper, check `strong_evader` for the training opponent. The base environment can still list `evader_strategy: flee`.

The models train at 3v5 on 254 Small OSM graphs with a 500-step episode limit and a 50M-step budget. For an evaluation, use [the shared loader](../extensions/strong_evader/evaluate.py) and the [CPU example](../README.md#quick-start). Set `--split ft_medium` or `--split ft_large` and drop `--graphs 0:1` for all 64 cities. Use 16 episodes and all seeds for the main comparison. Set `--horizon 2000 --marks 500,1000,2000` for Voronoi and Territory at Medium and Large scales.

## Train one seed

These commands train the three Flee policies into separate directories. They are full training runs. Use a suitable GPU. For the Voronoi policies set `opponent=core_spread` before running the same commands.

```bash
seed=0
opponent=flee
run=checkpoints/retrained/${opponent}_s${seed}

python -m extensions.strong_evader.train \
  --save_dir "$run/encdec" --seed "$seed" --evader "$opponent" \
  --dist_norm raw --n_sub 1 --swap_every 1 --max_steps 500 \
  --n_envs 64 --rollout_length 256 --total_timesteps 50000000

python -m extensions.strong_evader.train_joint_raw \
  --save_dir "$run/joint" --seed "$seed" --evader "$opponent" \
  --features agent_dist_only --ar --separate_critic --zero_agent_id --post_norm \
  --minibatch_size 2048 --total_timesteps 50000000

python -m extensions.strong_evader.train_gnn_raw \
  --save_dir "$run/gnn" --seed "$seed" --evader "$opponent" --dist_norm diameter \
  --agent_dist_features --anchor_free --separate_critic \
  --minibatch_size 2048 --total_timesteps 50000000
```

The original Flee AS-GNN run used `extensions.gnn_pointer.train_gnn` directly with the last two lines of model flags, the seed and an output directory. The wrapper above records the opponent and distance convention explicitly. Training time depends on the hardware and load. Small numerical differences can change sampled rollouts.

## Intended use and limits

The policies support noncommercial research on graph pursuit, transfer and opponent behavior. They operate in a simulator with known agent locations in the base game. Performance depends on the opponent, visibility, horizon, graph and team ratio. An adaptive evader can exploit a policy trained against a scripted opponent. The experiments establish neither safety for physical deployment nor a guarantee of capture.

See [download and integrity instructions](ARTIFACTS.md). The [v3 license](../LICENSE) applies to new model contributions. Identical copies of the 20 weights already released in v2 retain [MIT](../LICENSE-MIT) permissions, including all five Flee AS-GNN seeds. The [training data](OSM_DATA_LICENSE.md) are derived from © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) under ODbL 1.0.

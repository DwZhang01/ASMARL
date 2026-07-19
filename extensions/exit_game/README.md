# Pursuit with escape vertices

This extension changes the game objective by designating exit vertices. An
active evader that reaches an exit after both capture phases escapes
permanently. Pursuers must therefore balance chasing with exit denial.

Unlike the limited-sensing, dynamic-road, and lifelong studies, the paper
trains a policy for this modified objective and then evaluates it on held-out
Small cities and zero-shot Medium road networks.

## Rules

| Event | Outcome |
|---|---|
| A pursuer reaches capture range before escape resolution | Capture wins |
| An uncaptured evader stands on an exit | It escapes and leaves play |
| Every evader is captured or escaped | The episode terminates |
| Every evader is captured and none escapes | The all-capture bonus applies |

Exits are selected farthest-first from the graph periphery, making them
spatially separated and deterministic per graph. Evaders spawn at least two
hops from every exit.

## Observation and opponent

Two per-vertex columns are appended to the normal feature layout:

- normalized distance to the nearest exit;
- an exit indicator.

Every agent and candidate token inherits these columns without an architectural
change. The deterministic `exit_flee` opponent commits to an exit when it
strictly wins the race against the nearest pursuer; otherwise it falls back to
the standard 2-core `Flee` rule.

## Train and evaluate

```bash
# CPU regression tests
python -m extensions.exit_game.test_exit_env

# OSM graph-pool training: 3v3, two exits
python -m extensions.exit_game.train_exit_osm \
  --save_dir extensions/exit_game/checkpoints/exit_osm_x2_p3e3_s0 \
  --seed 0 --device cuda

# Held-out Small cities
python -m extensions.exit_game.eval_osm_zeroshot \
  --ckpt_dir extensions/exit_game/checkpoints/exit_osm_x2_p3e3_s0 \
  --dataset heldout --n_cities 10 --n_episodes 100 --device cuda

# Zero-shot Medium road networks
python -m extensions.exit_game.eval_osm_zeroshot \
  --ckpt_dir extensions/exit_game/checkpoints/exit_osm_x2_p3e3_s0 \
  --dataset medium --n_cities 8 --n_episodes 100 --device cuda
```

The comparison harness includes Random, Greedy, Hungarian, and a static
`ExitGuard` policy that assigns two pursuers to exits and one to chase.

## Files

| File | Purpose |
|---|---|
| `exit_env.py` | Exit selection, escape resolution, and feature columns |
| `train_exit_osm.py` | OSM graph-pool training used in the paper |
| `eval_osm_zeroshot.py` | Small/Medium matched-start evaluation |
| `compare_exit.py` | Learned and heuristic strategies |
| `render_exit.py` | Animated episodes |
| `make_exit_strip.py` | Paper snapshot strip |
| `test_exit_env.py` | Reward, termination, observation, and PPO tests |

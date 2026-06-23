# Self-Play (Phase 1: fixed pursuer, learning evader)

Self-contained package for training an **evader** policy against a fixed
pretrained **pursuer** checkpoint. Reuses the project's MATScore
architecture and PPOTrainer without modifying them.

## Files

| file | purpose |
|------|---------|
| `env.py` | `SelfPlayEnv` — wraps `VecGraphPursuitEvasionEnv`. Pursuer is queried via the fixed model; evaders supply their own actions. Reward is zero-sum (evader = -pursuer). |
| `train.py` | Training driver. Loads pursuer ckpt + config, builds env + fresh evader model, runs PPO. |
| `eval.py` | Compares trained evader vs heuristic flee/random/stationary, all against the same fixed pursuer. |

## Design summary

* `SelfPlayEnv` is a **wrapper**, not a subclass — it exposes
  `n_pursuers = n_evaders` (the decoding-agent count from PPO's POV)
  while delegating all base graph state to the wrapped
  `VecGraphPursuitEvasionEnv`.
* The model is unchanged: MATScore's action-scoring decoder is permutation-
  invariant in the decoding agents, so it works for evaders just as it
  did for pursuers.
* Reward is a sign-flip of the pursuer's per-env scalar reward
  (zero-sum). Per-evader rewards are a planned extension.
* The fixed pursuer samples actions stochastically by default so the
  evader sees the full pursuer distribution rather than overfitting to
  one argmax path.

## Usage

```bash
# Phase 1 from scratch (single graph = the one the pursuer was trained on)
python -m selfplay.train \
    --pursuer_ckpt checkpoints/newflee_p3e10_n2000_mix721_ft_s0/BEST.pt \
    --total_timesteps 100000000 \
    --n_envs 32 --rollout_length 1024 --minibatch_size 4096 \
    --device cuda --seed 0 --wandb \
    --save_dir checkpoints/selfplay_evader_vs_mix721_s0

# Resume an earlier evader checkpoint (e.g., to extend a run)
python -m selfplay.train \
    --pursuer_ckpt checkpoints/newflee_p3e10_n2000_mix721_ft_s0/BEST.pt \
    --resume checkpoints/selfplay_evader_vs_mix721_s0/ckpt_final.pt \
    --total_timesteps 50000000 \
    --device cuda --seed 0 --wandb \
    --save_dir checkpoints/selfplay_evader_vs_mix721_s0_cont

# Evaluate a trained evader vs all baselines
python -m selfplay.eval \
    --evader_ckpt_dir checkpoints/selfplay_evader_vs_mix721_s0 \
    --n_episodes 500 --device cuda --eval_seed 1000
```

## Reading the eval output

`all_cap%` is the percentage of episodes in which **all** evaders were
caught. **Lower is better for the evader**:

* Trained evader < heuristic flee → self-play discovered patterns the
  heuristic doesn't have.
* Trained evader ≈ heuristic flee → evader didn't learn anything
  meaningful (likely PPO setup or reward problem).
* Trained evader > heuristic flee → evader is *worse* than greedy
  fleeing; should never happen if training converged.

Episode length is the dual signal: longer = evaders surviving more
steps before the pursuer catches them.

## What this is *not*

* Not symmetric self-play — only the evader learns. Pursuer is frozen.
* Not multi-graph — single graph only. Run one self-play per graph if
  you want graph-specific evaders.
* Reward is shared across all evaders (per-env scalar). A planned
  Phase 1.5 will add per-evader rewards for finer credit assignment.

## Phase plan

| Phase | Status | Description |
|-------|--------|-------------|
| 1 | implemented | Fix pursuer, train evader from scratch. |
| 1.5 | planned | Per-evader rewards (`+1`/step alive, `-10` on capture). |
| 2 | planned | Fix the trained evader, fine-tune pursuer against it. Iterate. |
| 3 | planned | Alternate roles (every N iter switch). |
| 4 | planned | Train both simultaneously (two PPO loops, two buffers). |

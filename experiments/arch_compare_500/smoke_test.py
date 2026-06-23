"""Fast correctness smoke test for the arch_compare_500 pipeline.

Builds a tiny 8-graph pool (n=500, leaves kept), then for each of the three
variants: builds the obs_radius=1 / evader_avoid_pendant env, the model, and runs
a few PPO iterations through train_multigraph_loop (which swaps graphs, so this
also exercises rebind_graph + the agent_mask buffer path). No checkpoints, no cache.

    CUDA_VISIBLE_DEVICES=2 python -m experiments.arch_compare_500.smoke_test
"""
from __future__ import annotations

import torch

from experiments.arch_compare_500 import common
from ppo_trainer import PPOConfig, PPOTrainer
from train_multigraph import build_graph_pool, train_multigraph_loop


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")
    torch.manual_seed(0)

    pool, gmax = build_graph_pool(
        n_nodes_list=[common.N_NODES], seeds_per_size=8, edge_prob=common.EDGE_PROB,
        graph_seed_start=0, n_landmarks=common.N_LANDMARKS,
        landmark_strategy=common.LANDMARK_STRATEGY, normalize_distances=True,
        allow_stay=True, device=device, remove_leaves=False,
    )
    deg = common.report_pool_degree(pool)
    print(f"pool degree mean={deg['mean']:.3f} range={deg['min']:.2f}-{deg['max']:.2f} "
          f"K={gmax} native_max_actions={deg['max_actions_range']}")
    n_agents = 3 + 5
    n_map = common.pool_n_map_slots(pool, n_agents, 1)
    print(f"n_map_slots={n_map}")

    for variant in common.VARIANTS:
        print(f"\n--- {variant} ---")
        env = common.build_env(
            pool, gmax, n_pursuers=3, n_evaders=5, n_envs=8, max_steps=40,
            device=device, obs_radius=1, evader_avoid_pendant=True,
            fixed_n_map_slots=n_map, seed=0,
        )
        assert env.evader_avoid_pendant, "evader_avoid_pendant disabled!"
        assert env.uses_agent_mask, "obs_radius=1 should enable agent_mask"
        model = common.build_model(
            variant, env, d_model=64, n_heads=4, n_encoder_layers=2,
            n_decoder_sa_layers=1, n_decoder_ca_layers=1, max_agents=24, device=device,
        )
        # 3 iterations: batch = 8 envs * 16 rollout = 128
        config = PPOConfig(
            rollout_length=16, n_envs=8, n_epochs=2, minibatch_size=64,
            gamma=0.995, lr=3e-4, total_timesteps=128 * 3, log_interval=1,
            save_interval=0, anneal_lr=True,
        )
        trainer = PPOTrainer(model=model, env=env, config=config, device=device)
        train_multigraph_loop(
            trainer=trainer, pool=pool, swap_every=1, wandb_log=False,
            save_dir="/tmp/smoke_arch500", save_interval=0, log_interval=1,
        )
        print(f"  {variant}: OK ({sum(p.numel() for p in model.parameters()):,} params)")

    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()

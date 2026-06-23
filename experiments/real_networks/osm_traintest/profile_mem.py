"""Measure peak training GPU memory for each model at the OSM Table-3 config.

Builds the env + model + PPO trainer exactly as train_osm.py does (obs_radius=1,
3v5, n_envs=64, rollout 256), runs a few PPO iterations, and reports
torch.cuda.max_memory_allocated(). Used to fill the Peak-mem column of Table 3.

    CUDA_VISIBLE_DEVICES=2 python -m experiments.real_networks.osm_traintest.profile_mem
"""
from __future__ import annotations

import torch

from experiments.arch_compare_500 import common
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool
from ppo_trainer import PPOConfig, PPOTrainer

device = torch.device("cuda")
pool, gmax = build_osm_pool("train", n_landmarks=common.N_LANDMARKS, device="cpu")
split = common.entries_to(pool, device)
n_map = min(common.pool_n_map_slots(split, 8, 1), 152)
RESULTS = {}


def profile(label, variant, agent_dist=False, minibatch=2048):
    base = common.build_env(
        split, gmax, n_pursuers=3, n_evaders=5, n_envs=64, max_steps=500, device=device,
        obs_radius=1, evader_avoid_pendant=True, evader_strategy="flee",
        step_penalty=0.02, capture_reward=10.0, all_captured_bonus=5.0,
        fixed_n_map_slots=n_map, agent_dist_features=agent_dist, seed=0)
    model = common.build_model(
        variant, base, d_model=128, n_heads=4, n_encoder_layers=2,
        n_decoder_sa_layers=1, n_decoder_ca_layers=1, max_agents=24, device=device,
        agent_dist_features=agent_dist)
    cfg = PPOConfig(
        rollout_length=256, n_envs=64, n_epochs=4, minibatch_size=minibatch,
        total_timesteps=256 * 64 * 3, gamma=0.995, gae_lambda=0.95, lr=3e-4,
        log_interval=100)
    trainer = PPOTrainer(model=model, env=base, config=cfg, device=device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak = torch.cuda.max_memory_allocated() / 1e9
    RESULTS[label] = peak
    print(f"  [{label}] peak GPU memory = {peak:.2f} GB", flush=True)
    del trainer, model, base
    torch.cuda.empty_cache()


if __name__ == "__main__":
    profile("ASMAT (parallel)", "asmat")
    profile("ASMAT (autoregressive)", "mat")
    profile("Masked MAPPO", "mappo_mask")
    profile("+ agent-dist", "asmat", agent_dist=True)
    print("\n=== peak GPU memory (GB) at OSM Table-3 training config ===")
    for k, v in RESULTS.items():
        print(f"  {k:24s} {v:.2f}")

"""Diagnose flee-evader behavior against the trained pursuer on held-out cities.

Question: does the greedy flee heuristic make evaders run to a corner and then
freeze (stay put) for the last steps before capture? Greedy flee maximizes the
shortest-path distance to the nearest pursuer over {stay} U neighbors, so once
every neighbor is closer to a pursuer than the current node, the evader stays.

Metrics (over uncaptured evaders):
  - stay_rate          : fraction of alive steps with no move (pos unchanged).
  - precap_stay_rate   : stay rate over each captured evader's last K alive steps.
  - frozen_at_capture  : fraction of captured evaders stationary for the final
                         >=K consecutive steps before capture.
  - peripherality      : normalized distance-from-centroid (coords), start vs end.
  - node_degree        : evader node degree, start vs end (corners are low-degree).

    CUDA_VISIBLE_DEVICES=0 python -m experiments.real_networks.osm_traintest.analyze_evader \\
        --ckpt_dir checkpoints/osm_asmat_s0 --n_episodes 16
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from experiments.arch_compare_500 import common
from experiments.arch_compare_500.eval_arch import load_model_and_config
from experiments.real_networks.osm_traintest.osm_pool import GRAPHS_DIR

CITIES = ["barcelona_eixample", "berlin_mitte", "tokyo_shibuya",
          "vienna_innere", "toronto_downtown", "singapore_chinatown"]
K = 5  # window of "last steps before capture"


def run_city(name, model, cfg, device, n_episodes):
    rec = json.load(open(os.path.join(GRAPHS_DIR, f"{name}.json")))
    adj = {int(k): list(v) for k, v in rec["adjacency"].items()}
    xy = np.array(rec["coords"], dtype=np.float64)
    n = len(adj)
    deg = np.array([len(adj[i]) for i in range(n)], dtype=np.float64)
    centroid = xy.mean(0)
    d_cen = np.linalg.norm(xy - centroid, axis=1)
    d_cen_norm = d_cen / (d_cen.max() + 1e-9)            # 0=center, 1=most peripheral

    from graph_pe_env import VecGraphPursuitEvasionEnv
    env = VecGraphPursuitEvasionEnv(
        adjacency=adj, n_landmarks=cfg["n_landmarks"], n_pursuers=cfg["n_pursuers"],
        n_evaders=cfg["n_evaders"], n_envs=n_episodes, max_steps=cfg["max_steps"],
        capture_reward=cfg["capture_reward"], step_penalty=cfg["step_penalty"],
        all_captured_bonus=cfg["all_captured_bonus"], allow_stay=True,
        evader_strategy="flee", evader_avoid_pendant=cfg["evader_avoid_pendant"],
        obs_radius=cfg["obs_radius"], landmark_strategy=cfg["landmark_strategy"],
        normalize_distances=True, device=device, seed=12345)

    obs = env.reset()
    B, n_e = env.n_envs, env.n_evaders
    pos_hist, cap_hist = [env.evader_pos.clone().cpu().numpy()], \
                         [env.captured.clone().cpu().numpy()]
    for _ in range(cfg["max_steps"]):
        with torch.no_grad():
            actions, _, _, _ = model.act(**obs, deterministic=False)
        obs, _, dones, _ = env.step(actions)
        pos_hist.append(env.evader_pos.clone().cpu().numpy())
        cap_hist.append(env.captured.clone().cpu().numpy())
        if dones.all():
            break
    P = np.stack(pos_hist)        # (T+1, B, n_e)
    C = np.stack(cap_hist)        # (T+1, B, n_e) bool
    T = P.shape[0]

    stays = moves = 0
    precap_stays = precap_total = 0
    frozen = ncap = 0
    start_periph, end_periph, start_deg, end_deg = [], [], [], []
    for b in range(B):
        for j in range(n_e):
            # alive while not captured; capture step = first True
            cap_t = next((t for t in range(T) if C[t, b, j]), None)
            last_alive = (cap_t - 1) if cap_t is not None else (T - 1)
            if last_alive < 1:
                continue
            start_periph.append(d_cen_norm[P[0, b, j]]); start_deg.append(deg[P[0, b, j]])
            end_periph.append(d_cen_norm[P[last_alive, b, j]]); end_deg.append(deg[P[last_alive, b, j]])
            # per-step movement while alive (t-1 -> t for t in 1..last_alive)
            seq = P[:last_alive + 1, b, j]
            mv = (seq[1:] != seq[:-1])
            moves += int(mv.sum()); stays += int((~mv).sum())
            # last-K alive transitions
            kmv = mv[-K:]
            precap_stays += int((~kmv).sum()); precap_total += len(kmv)
            if cap_t is not None:
                ncap += 1
                tail = mv[-3:] if len(mv) >= 3 else mv
                if len(tail) >= 1 and (~tail).all():
                    frozen += 1
    return dict(name=name, n=n, stays=stays, moves=moves,
                precap_stays=precap_stays, precap_total=precap_total,
                frozen=frozen, ncap=ncap,
                start_periph=np.mean(start_periph), end_periph=np.mean(end_periph),
                start_deg=np.mean(start_deg), end_deg=np.mean(end_deg))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--n_episodes", type=int, default=16)
    p.add_argument("--cities", nargs="+", default=CITIES)
    args = p.parse_args()
    device = torch.device(args.device)

    # Build a throwaway env just to load the model (d_anchor / max_actions).
    rec = json.load(open(os.path.join(GRAPHS_DIR, f"{args.cities[0]}.json")))
    adj0 = {int(k): list(v) for k, v in rec["adjacency"].items()}
    from graph_pe_env import VecGraphPursuitEvasionEnv
    with open(os.path.join(args.ckpt_dir, "config.json")) as f:
        cfg = json.load(f)
    loader = VecGraphPursuitEvasionEnv(
        adjacency=adj0, n_landmarks=cfg["n_landmarks"], n_pursuers=cfg["n_pursuers"],
        n_evaders=cfg["n_evaders"], n_envs=2, max_steps=10, allow_stay=True,
        evader_strategy="flee", evader_avoid_pendant=cfg["evader_avoid_pendant"],
        obs_radius=cfg["obs_radius"], landmark_strategy=cfg["landmark_strategy"],
        normalize_distances=True, device=device, seed=0)
    model, cfg = load_model_and_config(args.ckpt_dir, loader, device)
    print(f"[analyze] {cfg['variant']} obs_radius={cfg['obs_radius']}, "
          f"{cfg['n_pursuers']}v{cfg['n_evaders']}, flee + 2-core\n")

    tot = dict(stays=0, moves=0, precap_stays=0, precap_total=0, frozen=0, ncap=0)
    print(f"{'city':<22}{'stay%':>7}{'precapStay%':>13}{'frozen@cap%':>13}"
          f"{'periph 0->end':>16}{'deg 0->end':>14}")
    for name in args.cities:
        r = run_city(name, model, cfg, device, args.n_episodes)
        for k in tot:
            tot[k] += r[k]
        sr = 100 * r["stays"] / max(1, r["stays"] + r["moves"])
        ps = 100 * r["precap_stays"] / max(1, r["precap_total"])
        fz = 100 * r["frozen"] / max(1, r["ncap"])
        print(f"{name:<22}{sr:>7.1f}{ps:>13.1f}{fz:>13.1f}"
              f"{r['start_periph']:>8.2f}->{r['end_periph']:<6.2f}"
              f"{r['start_deg']:>7.2f}->{r['end_deg']:<5.2f}")
    print("-" * 85)
    SR = 100 * tot["stays"] / max(1, tot["stays"] + tot["moves"])
    PS = 100 * tot["precap_stays"] / max(1, tot["precap_total"])
    FZ = 100 * tot["frozen"] / max(1, tot["ncap"])
    print(f"{'OVERALL':<22}{SR:>7.1f}{PS:>13.1f}{FZ:>13.1f}")
    print(f"\nInterpretation: stay% = fraction of alive steps an evader stays put; "
          f"precapStay% = stays in the last {K} steps before capture; "
          f"frozen@cap% = captured evaders motionless for the final >=3 steps.")


if __name__ == "__main__":
    main()

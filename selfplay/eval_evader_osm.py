"""Evaluate a learned evader (round-1 self-play) against the FIXED agent-distance
pursuer on the 54 held-out OSM cities, and compare to the flee heuristic.

Reports the PURSUER's all-capture rate (Cap), mean captured fraction (Frac), and
mean episode length (Len) when facing each evader. A better evader DROPS the
pursuer's Cap/Frac and RAISES Len. The flee baseline (pursuer vs flee) is read
from the pursuer's own eval_osm_results.json (Table-3 numbers).

    CUDA_VISIBLE_DEVICES=1 python -m selfplay.eval_evader_osm \
        --pursuer_ckpt checkpoints/osm_asmat_agentdist_s0 \
        --evader_ckpt checkpoints/selfplay_evader_r1_s0 --n_episodes 16
"""
from __future__ import annotations

import argparse
import json
import os

import torch
import torch.nn.functional as F

from experiments.arch_compare_500 import common
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool, report
from mat_score import MATScore
from selfplay.env import SelfPlayEnv
from selfplay.train_evader_osm import load_fixed_pursuer, MAP_SLOT_CAP


def load_evader(ckpt_dir, device):
    cfg = json.load(open(os.path.join(ckpt_dir, "config.json")))
    blob = torch.load(os.path.join(ckpt_dir, "ckpt_final.pt"),
                      map_location=device, weights_only=False)
    max_agents = blob["model_state_dict"]["encoder.agent_id_enc.pe"].shape[0]
    m = MATScore(
        d_anchor=cfg["n_landmarks"], d_model=cfg["d_model"], n_heads=cfg["n_heads"],
        n_encoder_layers=cfg["n_encoder_layers"],
        n_decoder_self_attn_layers=cfg["n_decoder_sa_layers"],
        n_decoder_cross_attn_layers=cfg["n_decoder_ca_layers"],
        max_agents=max_agents, agent_dist_features=cfg.get("agent_dist_features", False),
    ).to(device)
    m.load_state_dict(blob["model_state_dict"])
    m.eval()
    return m, cfg


def pad_to_k(entries, K):
    for e in entries:
        cur = e["padded_adj"].shape[1]
        if cur < K:
            e["padded_adj"] = F.pad(e["padded_adj"], (0, K - cur), value=-1)
            e["valid_mask"] = F.pad(e["valid_mask"], (0, K - cur), value=False)
    return entries


@torch.no_grad()
def eval_city(env: SelfPlayEnv, evader, max_steps):
    """One matched episode per parallel env; return (all_cap, frac, length) means."""
    B, n_e, dev = env.n_envs, env.n_evaders, env.device
    obs = env.reset()
    rec = torch.zeros(B, dtype=torch.bool, device=dev)
    allcap = torch.zeros(B, device=dev)
    frac = torch.zeros(B, device=dev)
    length = torch.full((B,), max_steps, dtype=torch.float, device=dev)
    for t in range(max_steps):
        acts, _, _, _ = evader.act(**obs)
        obs, _, dones, infos = env.step(acts)
        cc = infos.get("terminal_captured")
        cc = env.base.captured if cc is None else cc            # (B, n_e) at done
        new = dones & ~rec
        if new.any():
            allcap[new] = cc[new].all(dim=1).float()
            frac[new] = cc[new].float().mean(dim=1)
            length[new] = t + 1
        rec |= dones
        if bool(rec.all()):
            break
    return float(allcap.mean()), float(frac.mean()), float(length.mean())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pursuer_ckpt", default="checkpoints/osm_asmat_agentdist_s0")
    p.add_argument("--evader_ckpt", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--n_episodes", type=int, default=16)
    args = p.parse_args()
    device = torch.device(args.device)

    pcfg = json.load(open(os.path.join(args.pursuer_ckpt, "config.json")))
    n_p, n_e = pcfg["n_pursuers"], pcfg["n_evaders"]
    train_pool, ktr = build_osm_pool("train", n_landmarks=common.N_LANDMARKS, device="cpu")
    test_pool, kte = build_osm_pool("test", n_landmarks=common.N_LANDMARKS, device="cpu")
    K = max(int(pcfg["global_max_actions"]), ktr, kte)
    print(f"[eval] OSM test pool: {report(test_pool)} | K={K}")
    train_split = common.entries_to(train_pool, device)
    test_entries = common.entries_to(pad_to_k(test_pool, K), device)

    pursuer, _ = load_fixed_pursuer(args.pursuer_ckpt, device)
    evader, ecfg = load_evader(args.evader_ckpt, device)
    # Build base env at the K-width init graph; rebind test cities into it.
    init_idx = max(range(len(train_split)), key=lambda i: train_split[i]["native_max_actions"])
    n_map = min(common.pool_n_map_slots(test_entries, n_p + n_e, pcfg["obs_radius"]), MAP_SLOT_CAP)
    base = common.build_env(
        [train_split[init_idx]], K, n_pursuers=n_p, n_evaders=n_e, n_envs=args.n_episodes,
        max_steps=pcfg["max_steps"], device=device, obs_radius=pcfg["obs_radius"],
        evader_avoid_pendant=True, evader_strategy="flee",
        step_penalty=pcfg["step_penalty"], capture_reward=pcfg["capture_reward"],
        all_captured_bonus=pcfg["all_captured_bonus"], fixed_n_map_slots=n_map,
        agent_dist_features=True, seed=0)
    env = SelfPlayEnv(base, pursuer)

    caps, fracs, lens = [], [], []
    for gi, entry in enumerate(test_entries):
        env.rebind_graph(entry)
        torch.manual_seed(1000 + gi)              # matched starts across cities
        base._rng = torch.Generator(device=device).manual_seed(1000 + gi)
        c, f, l = eval_city(env, evader, pcfg["max_steps"])
        caps.append(c); fracs.append(f); lens.append(l)
    import statistics as st
    Cap, Frac, Len = st.mean(caps) * 100, st.mean(fracs) * 100, st.mean(lens)

    # flee baseline = pursuer vs flee, from the pursuer's Table-3 eval JSON.
    flee = None
    pj = os.path.join(args.pursuer_ckpt, "eval_osm_results.json")
    if os.path.exists(pj):
        d = json.load(open(pj))["base_3v5"]["Trained"]
        flee = (d["full_clear_mean"] * 100, d["capture_rate_mean"] * 100, d["mean_length"])

    print(f"\n=== Pursuer (agent-dist) capture stats on {len(caps)} held-out cities "
          f"({n_p}v{n_e}) ===")
    print(f"{'evader':>16} | {'Cap(all)':>9} {'Frac':>7} {'Len':>7}")
    print(f"{'learned (round 1)':>16} | {Cap:8.1f}% {Frac:6.1f}% {Len:7.1f}")
    if flee:
        print(f"{'flee (baseline)':>16} | {flee[0]:8.1f}% {flee[1]:6.1f}% {flee[2]:7.1f}")
    print("\n(lower Cap/Frac and higher Len vs flee => the learned evader evades better.)")
    out = os.path.join(args.evader_ckpt, "eval_evader_results.json")
    json.dump({"learned": {"Cap": Cap, "Frac": Frac, "Len": Len},
               "flee_baseline": flee, "n_cities": len(caps)}, open(out, "w"), indent=2)
    print(f"[eval] -> {out}")


if __name__ == "__main__":
    main()

"""Render episodes of self-play (fixed pursuer + learned evader) as GIFs.

Reuses ``visualize.render_frame`` and ``visualize.get_color`` for the
drawing, but drives the episode through ``SelfPlayEnv`` so the evader's
actions come from a trained MATScore policy rather than a heuristic.

Usage::

    # Render 3 episodes of the trained evader vs the fixed pursuer used
    # for its training. Output written to selfplay_demo.gif.
    python -m selfplay.visualize \\
        --evader_ckpt_dir checkpoints/selfplay_evader_vs_mix721_s0 \\
        --n_episodes 3 --seed 42 --output selfplay_demo.gif

    # Force argmax actions (deterministic) for both sides.
    python -m selfplay.visualize \\
        --evader_ckpt_dir checkpoints/selfplay_evader_vs_mix721_s0 \\
        --deterministic --output selfplay_det.gif
"""
from __future__ import annotations

import argparse
import json
import os
import random

import matplotlib
matplotlib.use("Agg")
import networkx as nx
import torch
from PIL import Image

from mat_score import MATScore
from graph_pe_env import (
    VecGraphPursuitEvasionEnv,
    create_grid_graph,
    create_random_graph,
)

from selfplay.env import SelfPlayEnv
from visualize import render_frame  # reuse the canvas helper


def parse_args():
    p = argparse.ArgumentParser(description="Visualize self-play episodes")
    p.add_argument("--evader_ckpt_dir", required=True,
                   help="Directory containing the trained evader (BEST.pt + config.json)")
    p.add_argument("--evader_ckpt", default=None,
                   help="Explicit evader .pt path (overrides ckpt_dir/BEST.pt)")
    p.add_argument("--output", default="selfplay_demo.gif")
    p.add_argument("--n_episodes", type=int, default=1)
    p.add_argument("--seed", type=int, default=42,
                   help="Seed for initial positions (different episodes use seed, seed+1, ...)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--layout", default="kamada_kawai",
                   choices=["kamada_kawai", "spring", "spectral"])
    p.add_argument("--deterministic", action="store_true",
                   help="Argmax actions for both pursuer and evader")
    p.add_argument("--fps", type=int, default=4,
                   help="GIF frame rate")
    p.add_argument("--max_steps", type=int, default=None,
                   help="Override max_steps from config (smaller = shorter GIF)")
    return p.parse_args()


def _pick_evader_ckpt(args):
    if args.evader_ckpt:
        return args.evader_ckpt
    for cand in ["BEST.pt", "ckpt_final.pt"]:
        p_ = os.path.join(args.evader_ckpt_dir, cand)
        if os.path.exists(p_):
            return p_
    files = sorted([f for f in os.listdir(args.evader_ckpt_dir)
                    if f.startswith("ckpt_iter")])
    if not files:
        raise FileNotFoundError(f"No checkpoint in {args.evader_ckpt_dir}")
    return os.path.join(args.evader_ckpt_dir, files[-1])


def main():
    args = parse_args()
    device = torch.device(args.device)

    # Load evader's run config (knows the graph + pursuer to use)
    with open(os.path.join(args.evader_ckpt_dir, "config.json")) as f:
        run_cfg = json.load(f)
    resolved = run_cfg["_resolved"]
    pursuer_ckpt = run_cfg["pursuer_ckpt"]
    pursuer_cfg_path = (run_cfg.get("pursuer_config")
                        or os.path.join(os.path.dirname(pursuer_ckpt), "config.json"))
    with open(pursuer_cfg_path) as f:
        pursuer_cfg = json.load(f)

    max_steps = args.max_steps or resolved["max_steps"]
    n_p = resolved["n_pursuers"]
    n_e = resolved["n_evaders"]

    # --- Graph ---
    if resolved["graph_type"] == "grid":
        adj = create_grid_graph(resolved["grid_size"], resolved["grid_size"])
        graph_desc = f"{resolved['grid_size']}x{resolved['grid_size']} grid"
    else:
        adj = create_random_graph(resolved["n_nodes"], resolved["edge_prob"],
                                   seed=resolved["graph_seed"])
        graph_desc = f"random({resolved['n_nodes']}, p={resolved['edge_prob']}, seed={resolved['graph_seed']})"
    print(f"Graph: {graph_desc}, {len(adj)} nodes")

    # NetworkX object + layout (computed once, reused across episodes)
    G = nx.Graph()
    for u, nbrs in adj.items():
        for v in nbrs:
            G.add_edge(u, v)
    print(f"Computing {args.layout} layout...")
    if args.layout == "kamada_kawai":
        pos = nx.kamada_kawai_layout(G)
    elif args.layout == "spring":
        pos = nx.spring_layout(G, seed=42, iterations=100)
    else:
        pos = nx.spectral_layout(G)

    # --- Models ---
    train_max_agents = pursuer_cfg["n_pursuers"] + pursuer_cfg["n_evaders"] + 16
    pursuer = MATScore(
        d_anchor=pursuer_cfg["n_landmarks"],
        d_model=pursuer_cfg["d_model"],
        n_heads=pursuer_cfg["n_heads"],
        n_encoder_layers=pursuer_cfg["n_encoder_layers"],
        n_decoder_self_attn_layers=pursuer_cfg.get("n_decoder_sa_layers", 1),
        n_decoder_cross_attn_layers=pursuer_cfg.get("n_decoder_ca_layers", 1),
        max_agents=train_max_agents,
    ).to(device)
    pstate = torch.load(pursuer_ckpt, map_location=device, weights_only=False)
    pursuer.load_state_dict(pstate["model_state_dict"])
    pursuer.eval()
    print(f"Loaded pursuer: {pursuer_ckpt}")

    evader_ckpt = _pick_evader_ckpt(args)
    evader = MATScore(
        d_anchor=resolved["n_landmarks"],
        d_model=resolved["d_model"],
        n_heads=resolved["n_heads"],
        n_encoder_layers=resolved["n_encoder_layers"],
        n_decoder_self_attn_layers=resolved["n_decoder_sa_layers"],
        n_decoder_cross_attn_layers=resolved["n_decoder_ca_layers"],
        max_agents=n_p + n_e + 16,
    ).to(device)
    estate = torch.load(evader_ckpt, map_location=device, weights_only=False)
    evader.load_state_dict(estate["model_state_dict"])
    evader.eval()
    print(f"Loaded evader: {evader_ckpt}")

    # --- Render N episodes ---
    all_frames: list[Image.Image] = []
    for ep in range(args.n_episodes):
        ep_seed = args.seed + ep
        random.seed(ep_seed)
        torch.manual_seed(ep_seed)

        base = VecGraphPursuitEvasionEnv(
            adjacency=adj,
            n_landmarks=resolved["n_landmarks"],
            n_pursuers=n_p,
            n_evaders=n_e,
            n_envs=1,
            max_steps=max_steps,
            capture_reward=10.0,
            step_penalty=0.1,
            all_captured_bonus=5.0,
            allow_stay=True,
            evader_strategy="stationary",   # placeholder, SelfPlayEnv overrides
            normalize_distances=True,
            device=device,
            seed=ep_seed,
        )
        env = SelfPlayEnv(
            base, pursuer,
            deterministic_pursuer=args.deterministic,
        )

        obs = env.reset()
        title = (f"Self-play episode {ep+1}/{args.n_episodes}  "
                 f"(seed={ep_seed}, "
                 f"{'argmax' if args.deterministic else 'sampled'})")

        # initial frame
        all_frames.append(render_frame(
            G, pos,
            pursuer_positions=base.pursuer_pos[0].tolist(),
            evader_positions=base.evader_pos[0].tolist(),
            captured=base.captured[0].tolist(),
            step=0, total_reward=0.0, max_steps=max_steps, title=title,
        ))

        ev_total_reward = 0.0
        for step in range(1, max_steps + 1):
            with torch.no_grad():
                actions, _, _, _ = evader.act(**obs, deterministic=args.deterministic)
            obs, rew, dones, infos = env.step(actions)
            ev_total_reward += rew[0].item()

            if dones[0]:
                # Use terminal state (before auto-reset) for the final frame
                p_term = infos["terminal_pursuer_pos"][0].tolist()
                e_term = infos["terminal_evader_pos"][0].tolist()
                cap_term = infos["terminal_captured"][0].tolist()
                all_frames.append(render_frame(
                    G, pos, p_term, e_term, cap_term,
                    step=step, total_reward=ev_total_reward,
                    max_steps=max_steps,
                    title=title + f"  -> ended step={step}",
                ))
                # Hold final frame
                for _ in range(5):
                    all_frames.append(all_frames[-1])
                break

            all_frames.append(render_frame(
                G, pos,
                pursuer_positions=base.pursuer_pos[0].tolist(),
                evader_positions=base.evader_pos[0].tolist(),
                captured=base.captured[0].tolist(),
                step=step, total_reward=ev_total_reward,
                max_steps=max_steps, title=title,
            ))
        else:
            # Hit max_steps without termination
            for _ in range(5):
                all_frames.append(all_frames[-1])

        n_cap = sum(base.captured[0].tolist())
        print(f"  episode {ep+1}: reward(evader)={ev_total_reward:7.2f}  "
              f"captured={n_cap}/{n_e}  frames={len(all_frames)}")

    # --- Save GIF ---
    duration_ms = int(1000 / max(1, args.fps))
    print(f"Writing GIF: {args.output} ({len(all_frames)} frames @ {args.fps} fps)")
    all_frames[0].save(
        args.output, save_all=True, append_images=all_frames[1:],
        duration=duration_ms, loop=0, optimize=True,
    )
    print("Done.")


if __name__ == "__main__":
    main()

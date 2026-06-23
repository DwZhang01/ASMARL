r"""
Visualize Graph Pursuit-Evasion
================================

Load a trained checkpoint, run one (or more) episodes, render as GIF.

Usage:
    # From a checkpoint directory (reads config.json automatically)
    python visualize.py --ckpt_dir checkpoints

    # Or specify everything manually
    python visualize.py --ckpt checkpoints/ckpt_final.pt \
        --graph_type random --n_nodes 100 --edge_prob 0.03 \
        --n_landmarks 12 --n_pursuers 3 --n_evaders 2

    python visualize.py --ckpt checkpoints/random\(2000\,p\=0.001\)_p3e10_stationary_s42/ckpt_final.pt \
        --graph_type random --n_nodes 2000 --edge_prob 0.001 \
        --n_landmarks 20 --n_pursuers 3 --n_evaders 10

    # Random policy baseline (no checkpoint)
    python visualize.py --random_policy --graph_type random --n_nodes 50 \
        --edge_prob 0.1 --n_landmarks 8 --n_pursuers 3 --n_evaders 2

    # Multiple episodes
    python visualize.py --ckpt_dir checkpoints --n_episodes 3
"""

import argparse
import json
import os
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np
import torch
from PIL import Image

from mat_score import MATScore
from graph_builder import build_graph  # single source of truth, same as train/eval
from graph_pe_env import VecGraphPursuitEvasionEnv, connect_leaves


# =============================================================================
# Color schemes (ported from run_vis.py — full light + dark palettes)
#
# The whole palette is kept here (including escaped / exit / path_* / grid) so
# future visualizations can reuse it, even though the pursuit-evasion GIFs only
# draw the pursuer / evader / captured roles.
# =============================================================================

COLOR_SCHEMES = {
    "light": {
        "background": "#ffffff",
        "node_empty": "#e8e8e8",
        "node_edge": "#333333",
        "pursuer": "#2196F3",
        "evader": "#F44336",
        "captured": "#F1C40F",
        "escaped": "#2ECC71",
        "exit": "#16A085",
        "edge": "#cccccc",
        "text": "#333333",
        "path_pursuer": "#64B5F6",
        "path_evader": "#E57373",
        "grid": "#e5e5e5",
    },
    "dark": {
        "background": "#1e1e1e",
        "node_empty": "#3d3d3d",
        "node_edge": "#ffffff",
        "pursuer": "#64B5F6",
        "evader": "#EF5350",
        "captured": "#FBC02D",
        "escaped": "#58D68D",
        "exit": "#1ABC9C",
        "edge": "#555555",
        "text": "#ffffff",
        "path_pursuer": "#2196F3",
        "path_evader": "#F44336",
        "grid": "#4a4a4a",
    },
}


# =============================================================================
# Rendering
# =============================================================================

def render_frame(
    G: nx.Graph,
    pos: dict,
    pursuer_positions: list[int],
    evader_positions: list[int],
    captured: list[bool],
    step: int,
    total_reward: float,
    max_steps: int,
    figsize: tuple = (12, 10),
    title: str = "",
    colors: dict | None = None,
    node_size: int = 300,
) -> Image.Image:
    """Render one frame as a PIL Image.

    Pursuers / evaders are drawn as ordinary graph nodes recolored by role
    (and labeled P0.., E0..), not as oversized markers — matching the
    run_vis.py look. ``colors`` is one entry of ``COLOR_SCHEMES`` (defaults to
    the light scheme).
    """
    if colors is None:
        colors = COLOR_SCHEMES["light"]

    fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=120)
    fig.patch.set_facecolor(colors["background"])
    ax.set_facecolor(colors["background"])

    # Draw edges
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=colors["edge"],
                           width=1.0, alpha=0.5)

    # Color every node by role: empty < captured < active evader < pursuer.
    # All nodes share one size, so agents are just recolored graph nodes.
    node_list = list(G.nodes())
    color_of = {n: colors["node_empty"] for n in node_list}
    for j, e_pos in enumerate(evader_positions):
        if captured[j]:
            color_of[e_pos] = colors["captured"]
    for j, e_pos in enumerate(evader_positions):
        if not captured[j]:
            color_of[e_pos] = colors["evader"]
    for p_pos in pursuer_positions:
        color_of[p_pos] = colors["pursuer"]

    nx.draw_networkx_nodes(G, pos, nodelist=node_list, ax=ax,
                           node_color=[color_of[n] for n in node_list],
                           edgecolors=colors["node_edge"],
                           node_size=node_size, linewidths=1.0)

    # Agent labels (drawn on top of the recolored nodes)
    for i, p_pos in enumerate(pursuer_positions):
        x, y = pos[p_pos]
        ax.annotate(f"P{i}", (x, y), fontsize=7, fontweight="bold",
                    color="white", ha="center", va="center")
    for j, e_pos in enumerate(evader_positions):
        if captured[j]:
            continue
        x, y = pos[e_pos]
        ax.annotate(f"E{j}", (x, y), fontsize=7, fontweight="bold",
                    color="white", ha="center", va="center")

    # Info text
    n_pursuers = len(pursuer_positions)
    status = f"Step {step}/{max_steps}   Pursuers: {n_pursuers}   Reward: {total_reward:.1f}"
    n_captured = sum(captured)
    n_total = len(captured)
    status += f"   Captured: {n_captured}/{n_total}"

    # Title: larger, sits inside the reserved top margin (not flush to the edge)
    ax.set_title(title, fontsize=16, color=colors["text"], pad=12, fontweight="medium")
    # Status line: figure-level text, larger and inset up from the bottom edge
    fig.text(0.5, 0.04, status, fontsize=13, color=colors["text"],
             ha="center", va="center", fontfamily="monospace")

    # Legend — round colored markers, larger font, nudged inward from the corner
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", label="Pursuer",
               markerfacecolor=colors["pursuer"], markersize=13,
               markeredgecolor=colors["node_edge"]),
        Line2D([0], [0], marker="o", color="w", label="Evader",
               markerfacecolor=colors["evader"], markersize=13,
               markeredgecolor=colors["node_edge"]),
        Line2D([0], [0], marker="o", color="w", label="Captured",
               markerfacecolor=colors["captured"], markersize=13,
               markeredgecolor=colors["node_edge"]),
    ]
    ax.legend(handles=legend_elements, loc="upper right",
              bbox_to_anchor=(0.97, 0.97), fontsize=13,
              framealpha=0.9, facecolor=colors["background"],
              labelcolor=colors["text"], borderpad=0.8, labelspacing=0.6)

    ax.set_xlim(ax.get_xlim()[0] - 0.05, ax.get_xlim()[1] + 0.08)
    ax.set_ylim(ax.get_ylim()[0] - 0.08, ax.get_ylim()[1] + 0.10)
    ax.axis("off")
    # Reserve top/bottom margins so the title and status aren't flush to the edges
    fig.subplots_adjust(left=0.03, right=0.97, top=0.91, bottom=0.08)

    # Convert to PIL Image
    fig.canvas.draw()
    buf = fig.canvas.buffer_rgba()
    w, h = fig.canvas.get_width_height()
    img = Image.frombuffer("RGBA", (w, h), buf).convert("RGB")
    plt.close(fig)
    return img


# =============================================================================
# Run episode and collect frames
# =============================================================================

def run_episode(
    model: MATScore | None,
    env: VecGraphPursuitEvasionEnv,
    G: nx.Graph,
    pos: dict,
    max_steps: int,
    deterministic: bool = False,
    title: str = "Trained Policy",
    colors: dict | None = None,
    node_size: int = 300,
    figsize: tuple = (12, 10),
) -> tuple[list[Image.Image], float, int]:
    """
    Run one episode in env_index=0 of the vectorized env.
    Collect rendered frames.

    Returns: (frames, total_reward, episode_length)
    """
    obs = env.reset()
    frames = []
    total_reward = 0.0

    # Render initial state
    p_pos = env.pursuer_pos[0].tolist()
    e_pos = env.evader_pos[0].tolist()
    captured = env.captured[0].tolist()
    frames.append(render_frame(G, pos, p_pos, e_pos, captured,
                               step=0, total_reward=0, max_steps=max_steps,
                               title=title, colors=colors, node_size=node_size,
                               figsize=figsize))

    for step in range(1, max_steps + 1):
        with torch.no_grad():
            if model is not None:
                actions, _, _, _ = model.act(**obs, deterministic=deterministic)
            else:
                # Random policy
                valid = ~obs["neighbor_mask"]
                actions = torch.zeros(env.n_envs * env.n_pursuers,
                                      dtype=torch.long, device=env.device)
                for i in range(actions.shape[0]):
                    valid_idx = torch.where(valid[i])[0]
                    actions[i] = valid_idx[torch.randint(len(valid_idx), (1,))]

        obs, rewards, dones, infos = env.step(actions)
        total_reward += rewards[0].item()

        if dones[0]:
            # Use terminal state (before auto-reset) for the final frame
            p_pos = infos["terminal_pursuer_pos"][0].tolist()
            e_pos = infos["terminal_evader_pos"][0].tolist()
            captured = infos["terminal_captured"][0].tolist()
            frames.append(render_frame(G, pos, p_pos, e_pos, captured,
                                       step=step, total_reward=total_reward,
                                       max_steps=max_steps, title=title,
                                       colors=colors, node_size=node_size,
                                       figsize=figsize))
            # Hold final frame so it's visible in the GIF
            for _ in range(5):
                frames.append(frames[-1])
            return frames, total_reward, step

        # Normal frame: env state is valid (no reset happened)
        p_pos = env.pursuer_pos[0].tolist()
        e_pos = env.evader_pos[0].tolist()
        captured = env.captured[0].tolist()
        frames.append(render_frame(G, pos, p_pos, e_pos, captured,
                                   step=step, total_reward=total_reward,
                                   max_steps=max_steps, title=title,
                                   colors=colors, node_size=node_size,
                                   figsize=figsize))

    return frames, total_reward, max_steps


# =============================================================================
# Main
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Visualize graph pursuit-evasion")

    p.add_argument("--ckpt_dir", type=str, default=None,
                   help="Checkpoint dir (reads config.json + ckpt_final.pt)")
    p.add_argument("--ckpt", type=str, default=None,
                   help="Specific checkpoint file (overrides ckpt_dir)")
    p.add_argument("--random_policy", action="store_true",
                   help="Use random actions instead of trained model")

    # If not using ckpt_dir, specify env params manually
    p.add_argument("--graph_type", type=str, default="grid")
    p.add_argument("--grid_size", type=int, default=5)
    p.add_argument("--n_nodes", type=int, default=50)
    p.add_argument("--edge_prob", type=float, default=0.1)
    p.add_argument("--n_landmarks", type=int, default=8)
    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=2)
    p.add_argument("--max_steps", type=int, default=100)
    p.add_argument("--evader_strategy", type=str, default="stationary")
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_encoder_layers", type=int, default=2)
    p.add_argument("--n_decoder_sa_layers", type=int, default=1)
    p.add_argument("--n_decoder_ca_layers", type=int, default=1)

    # Visualization
    p.add_argument("--n_episodes", type=int, default=1)
    p.add_argument("--output", type=str, default="pursuit_evasion.gif")
    p.add_argument("--fps", type=int, default=3, help="Frames per second")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--deterministic", action="store_true",
                   help="Use argmax actions (default: sample from policy). "
                        "Warning: deterministic mode can cause oscillation with flee evaders.")
    p.add_argument("--layout", type=str, default="kamada_kawai",
                   choices=["kamada_kawai", "spring", "spectral", "circular"])
    p.add_argument("--node_size", type=int, default=300,
                   help="Uniform node size; agents are recolored nodes of this size.")
    p.add_argument("--figsize", type=int, nargs=2, default=[12, 10],
                   help="Figure size in inches (width height).")
    p.add_argument("--dark_mode", action="store_true",
                   help="Use the dark color scheme instead of light.")
    p.add_argument("--remove_leaves", action="store_true",
                   help="Eliminate degree-1 leaf nodes (link each to a random "
                        "node, min_degree>=2) before rendering, so evaders "
                        "cannot hide in dead-end leaves. Same logic as the env's "
                        "remove_leaves switch. Default off (matches training).")

    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    # --- Load config from checkpoint dir if available ---
    cfg = vars(args).copy()
    if args.ckpt_dir:
        config_path = os.path.join(args.ckpt_dir, "config.json")
        if os.path.exists(config_path):
            with open(config_path) as f:
                saved_cfg = json.load(f)
            # Override env/model params from saved config.
            # FIX: "seed" is in this list. It used to be missing (and the
            # "graph_seed" key it looked for is never written by any trainer),
            # so the graph was built with the VISUALIZATION --seed instead of
            # the training seed — for random/ba/ws checkpoints every GIF showed
            # the model on a different graph than it was trained on.
            for key in ["graph_type", "grid_size", "n_nodes", "edge_prob",
                        "loop_size", "theta_paths", "n_petals", "n_cycles",
                        "n_landmarks", "n_pursuers", "n_evaders",
                        "ba_m", "ws_k", "ws_beta", "seed", "eval_graph_seed",
                        "landmark_strategy", "remove_leaves", "capture_distance",
                        "obs_radius", "obs_radius_sources", "max_obs_nodes",
                        "d_model", "n_heads",
                        "n_encoder_layers", "n_decoder_sa_layers", "n_decoder_ca_layers"]:
                if key in saved_cfg:
                    cfg[key] = saved_cfg[key]
            # max_steps and evader_strategy explicitly NOT overridden so the
            # user can shorten / re-target episodes at viz time.
            print(f"Loaded config from {config_path}")

    # --- Build graph via the shared build_graph (FIX: visualize.py used to
    # duplicate the graph dispatch with drifted defaults). cfg["seed"] is the
    # TRAINING seed when loading from a checkpoint dir; eval_graph_seed picks
    # the representative pool instance for multigraph checkpoints. The
    # visualization --seed only drives agent positions / action sampling.
    adj, graph_desc = build_graph(cfg, seed=cfg.get("eval_graph_seed"))

    # Eliminate degree-1 leaf nodes when the checkpoint trained leaf-free
    # (cfg["remove_leaves"], replayed with the graph seed — same convention as
    # train.py and the eval scripts) or when explicitly requested via the CLI.
    if args.remove_leaves or cfg.get("remove_leaves"):
        graph_seed = cfg.get("eval_graph_seed", cfg.get("seed"))
        adj = connect_leaves(adj, min_degree=2, seed=graph_seed)
        graph_desc += " [leaf-free]"

    print(f"Graph: {graph_desc}, {len(adj)} nodes")

    # --- NetworkX graph + layout (computed once) ---
    G = nx.Graph()
    for node, neighbors in adj.items():
        for nbr in neighbors:
            G.add_edge(node, nbr)

    # Auto-pick a sensible layout for cycles
    layout_choice = args.layout
    if cfg["graph_type"] == "cycle" and layout_choice == "kamada_kawai":
        layout_choice = "circular"

    print(f"Computing {layout_choice} layout...")
    if layout_choice == "kamada_kawai":
        pos = nx.kamada_kawai_layout(G)
    elif layout_choice == "spring":
        pos = nx.spring_layout(G, seed=42, iterations=100)
    elif layout_choice == "circular":
        pos = nx.circular_layout(G)
    else:
        pos = nx.spectral_layout(G)

    # --- Build env (n_envs=1 for visualization) ---
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    env = VecGraphPursuitEvasionEnv(
        adjacency=adj,
        n_landmarks=cfg["n_landmarks"],
        n_pursuers=cfg["n_pursuers"],
        n_evaders=cfg["n_evaders"],
        n_envs=1,
        max_steps=cfg["max_steps"],
        # Env-affecting training options replayed from config.json (defaults
        # match the env, so manual mode / old configs behave as before).
        capture_distance=int(cfg.get("capture_distance", 0) or 0),
        landmark_strategy=cfg.get("landmark_strategy", "spread"),
        normalize_distances=cfg.get("normalize_distances", True),
        obs_radius=int(cfg.get("obs_radius", 0) or 0),
        obs_radius_sources=cfg.get("obs_radius_sources", "all"),
        max_obs_nodes=cfg.get("max_obs_nodes"),
        allow_stay=True,
        evader_strategy=cfg.get("evader_strategy", "stationary"),
        device=device,
        seed=args.seed,
    )

    # --- Build & load model ---
    model = None
    if not args.random_policy:
        model = MATScore(
            d_anchor=env.d_anchor,
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads"],
            n_encoder_layers=cfg["n_encoder_layers"],
            n_decoder_self_attn_layers=cfg.get("n_decoder_sa_layers", 1),
            n_decoder_cross_attn_layers=cfg.get("n_decoder_ca_layers", 1),
            max_agents=cfg["n_pursuers"] + cfg["n_evaders"] + 16,
        ).to(device)

        ckpt_path = args.ckpt
        if ckpt_path is None and args.ckpt_dir:
            ckpt_path = os.path.join(args.ckpt_dir, "ckpt_final.pt")
        if ckpt_path and os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            print(f"Loaded checkpoint: {ckpt_path} (iter={ckpt.get('iteration', '?')})")
        else:
            print("[WARN] No checkpoint found, using randomly initialized model")

        model.eval()

    # --- Color scheme ---
    colors = COLOR_SCHEMES["dark" if args.dark_mode else "light"]

    # --- Run episodes ---
    all_frames = []
    for ep in range(args.n_episodes):
        policy_name = "Random Policy" if args.random_policy else "Trained Policy"
        mode_str = "deterministic" if args.deterministic else "stochastic"
        title = f"{policy_name} ({mode_str}) on {graph_desc} ({cfg.get('evader_strategy', 'stationary')} evaders)"
        if args.n_episodes > 1:
            title += f"  [Episode {ep+1}/{args.n_episodes}]"

        frames, reward, length = run_episode(
            model, env, G, pos,
            max_steps=cfg["max_steps"],
            deterministic=args.deterministic,
            title=title,
            colors=colors,
            node_size=args.node_size,
            figsize=tuple(args.figsize),
        )
        all_frames.extend(frames)
        print(f"Episode {ep+1}: length={length}, reward={reward:.2f}")

        # Small gap between episodes
        if ep < args.n_episodes - 1:
            for _ in range(3):
                all_frames.append(all_frames[-1])

    # --- Save GIF ---
    duration_ms = int(1000 / args.fps)
    all_frames[0].save(
        args.output,
        save_all=True,
        append_images=all_frames[1:],
        duration=duration_ms,
        loop=0,
    )
    file_size = os.path.getsize(args.output) / 1024
    print(f"\nSaved: {args.output} ({len(all_frames)} frames, {file_size:.0f} KB)")


if __name__ == "__main__":
    main()

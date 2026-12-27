"""Final-test evaluation of the exit game for the revision (Table S17).

The submitted Table S17 evaluated one training seed on development and
validation graphs. This script evaluates the three OSM-trained checkpoints
(seeds 0, 1 and 3) and the heuristics on every city of a final-test tier, with
16 episodes per city and matched starts: the environment generator is reseeded
with ``eval_seed + gi`` (``gi`` = the city's index in the tier manifest) before
each policy, so every policy faces the same initial states.

Besides the episode statistics of ``compare_exit.evaluate_exit_strategy``, the
rollout records the behaviour the response discusses: the share of pursuer
steps spent on or next to an exit, and the steps at which evaders are captured
or escape.

    CUDA_VISIBLE_DEVICES=0 python extensions/exit_game/eval_exit_finaltest.py \\
        --scale small --cities 0:32 \\
        --out results/revision_20261207/exit/exit_small_0-32.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for p in (str(_ROOT), str(_HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from mat_score import model_from_config  # noqa: E402
from compare_strategies import (  # noqa: E402
    all_pairs_bfs, find_checkpoint, make_greedy_strategy, make_hungarian_strategy,
    make_model_strategy,
)
from compare_exit import build_env, exit_aware, make_exit_guard_strategy  # noqa: E402
from render_exit import load_osm_city  # noqa: E402

FT = _ROOT / "experiments" / "real_networks" / "dataset_finaltest"
CKPTS = [f"extensions/exit_game/checkpoints/exit_osm_x2_p3e3_s{s}" for s in (0, 1, 3)]
# Config keys that define the environment; they must agree across checkpoints.
ENV_KEYS = ("n_landmarks", "n_pursuers", "n_evaders", "n_exits", "exit_selection",
            "escape_penalty", "min_exit_spawn_dist", "exit_margin", "max_steps",
            "capture_reward", "step_penalty", "all_captured_bonus", "capture_distance",
            "evader_avoid_pendant", "landmark_strategy", "normalize_distances",
            "agent_dist_features", "obs_radius")


def rollout(env, strategy_fn, max_steps: int, d_exit: torch.Tensor) -> dict:
    """One pass through all envs with per-episode outcome and behaviour stats."""
    B, n_p, n_e, dev = env.n_envs, env.n_pursuers, env.n_evaders, env.device
    reward = torch.zeros(B, device=dev)
    length = torch.full((B,), max_steps, dtype=torch.long, device=dev)
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    cap_t = torch.full((B, n_e), -1, dtype=torch.long, device=dev)
    esc_t = torch.full((B, n_e), -1, dtype=torch.long, device=dev)
    fin_cap = torch.zeros(B, dtype=torch.long, device=dev)
    fin_esc = torch.zeros(B, dtype=torch.long, device=dev)
    near = {k: torch.zeros(B, device=dev) for k in (0, 1, 2)}
    psteps = torch.zeros(B, device=dev)

    obs = env.reset()
    for t in range(max_steps):
        obs, rewards, dones, infos = env.step(strategy_fn(obs))
        active = ~done
        reward += rewards * active.float()
        pp = infos.get("terminal_pursuer_pos")
        pp = env.pursuer_pos if pp is None else torch.where(dones[:, None], pp, env.pursuer_pos)
        cc, ss = env.captured.clone(), env.escaped.clone()
        if infos.get("terminal_captured") is not None:
            cc[dones] = infos["terminal_captured"][dones]
        if infos.get("terminal_escaped") is not None:
            ss[dones] = infos["terminal_escaped"][dones]
        de = d_exit[pp]                                            # (B, n_p)
        for k in near:
            near[k] += (de <= k).sum(dim=-1).float() * active.float()
        psteps += n_p * active.float()
        cap_t[cc & (cap_t < 0) & active[:, None]] = t + 1
        esc_t[ss & (esc_t < 0) & active[:, None]] = t + 1
        newly = dones & active
        length[newly] = t + 1
        fin_cap[newly] = cc[newly].sum(dim=-1)
        fin_esc[newly] = ss[newly].sum(dim=-1)
        done |= dones
        if bool(done.all()):
            break
    still = ~done
    fin_cap[still] = env.captured[still].sum(dim=-1)
    fin_esc[still] = env.escaped[still].sum(dim=-1)

    def np_(x):
        return x.cpu().numpy().tolist()

    return {
        "reward": np_(reward), "length": np_(length),
        "captures": np_(fin_cap), "escapes": np_(fin_esc),
        "unresolved": np_(n_e - fin_cap - fin_esc),
        "all_captured": np_(fin_cap == n_e), "any_escape": np_(fin_esc > 0),
        "near_exit_share": {str(k): np_(v / psteps.clamp(min=1)) for k, v in near.items()},
        "capture_steps": np_(cap_t), "escape_steps": np_(esc_t),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", default="small", choices=("small", "medium", "large"))
    ap.add_argument("--cities", default="0:64", help="slice a:b of the tier manifest")
    ap.add_argument("--n_episodes", type=int, default=16)
    ap.add_argument("--eval_seed", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = torch.device(args.device)

    cfgs = [json.load(open(_ROOT / d / "config.json")) for d in CKPTS]
    for k in ENV_KEYS:
        vals = {json.dumps(c.get(k)) for c in cfgs}
        if len(vals) > 1:
            raise SystemExit(f"checkpoints disagree on {k}: {vals}")
    cfg = cfgs[0]
    max_steps = int(cfg["max_steps"])
    max_agents = int(cfg["n_pursuers"]) + int(cfg["n_evaders"]) + 16

    tier = FT / args.scale
    rows = list(csv.DictReader(open(tier / "manifest.csv")))
    a, b = (int(x) for x in args.cities.split(":"))
    names = [(gi, rows[gi]["name"]) for gi in range(a, min(b, len(rows)))]

    out = {"meta": {"scale": args.scale, "cities": args.cities, "n_episodes": args.n_episodes,
                    "eval_seed": args.eval_seed, "seed_rule": "eval_seed + gi",
                    "checkpoints": CKPTS, "evader": "exit_flee", "max_steps": max_steps,
                    "near_exit": "share of pursuer steps within k hops of an exit"},
           "per_city": {}}
    partial = args.out + ".partial.jsonl"
    done_names = set()
    if os.path.exists(partial):
        for line in open(partial):
            r = json.loads(line)
            out["per_city"][r["city"]] = r
            done_names.add(r["city"])

    models = []
    for d in CKPTS:
        c = json.load(open(_ROOT / d / "config.json"))
        models.append((d, c))
    loaded: list = []
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for gi, name in names:
        if name in done_names:
            continue
        t0 = time.time()
        adj, _ = load_osm_city(name, str(tier / "graphs"))
        dist_mat, next_step_mat = all_pairs_bfs(adj)
        seed = args.eval_seed + gi
        env = build_env(cfg, adj, "exit_flee", args.n_episodes, device, seed)
        if not loaded:
            for d, c in models:
                m = model_from_config(c, d_anchor=env.d_anchor, max_agents=max_agents).to(device)
                st = torch.load(find_checkpoint(str(_ROOT / d), None), map_location=device,
                                weights_only=False)
                m.load_state_dict(st["model_state_dict"])
                m.eval()
                loaded.append((Path(d).name.rsplit("_", 1)[-1], m))
        exits = env.exit_nodes.to(dist_mat.device)
        d_exit = dist_mat[:, exits].min(dim=1).values.to(device)
        strategies = {f"Trained_{tag}": make_model_strategy(env, m, deterministic=False)
                      for tag, m in loaded}
        strategies["Hungarian"] = exit_aware(env, make_hungarian_strategy(env, dist_mat,
                                                                          next_step_mat))
        strategies["Greedy"] = exit_aware(env, make_greedy_strategy(env, dist_mat, next_step_mat))
        strategies["ExitGuard"] = make_exit_guard_strategy(env, dist_mat, next_step_mat)
        rec = {"city": name, "gi": gi, "n_nodes": len(adj), "exits": env.exit_nodes.tolist(),
               "vertex_share_within": {str(k): float((d_exit <= k).float().mean()) for k in (0, 1, 2)},
               "policies": {}}
        for sname, fn in strategies.items():
            env._rng = torch.Generator(device=env.device).manual_seed(seed)
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            rec["policies"][sname] = rollout(env, fn, max_steps, d_exit)
        rec["sec"] = round(time.time() - t0, 1)
        with open(partial, "a") as f:
            f.write(json.dumps(rec) + "\n")
        out["per_city"][name] = rec
        tr = rec["policies"]["Trained_s0"]
        print(f"[{gi:2d} {name}] n={len(adj)} Trained_s0 r={np.mean(tr['reward']):+.1f} "
              f"Guard r={np.mean(rec['policies']['ExitGuard']['reward']):+.1f} "
              f"({rec['sec']}s)", flush=True)

    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f)
    os.replace(tmp, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

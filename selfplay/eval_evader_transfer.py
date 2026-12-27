"""Evaluate a learned (self-play) evader against the FIXED agent-distance pursuer
on held-out / large / huge OSM graphs, alongside the flee heuristic on the SAME
graphs. Reports the pursuer's all-capture (Cap), captured-fraction (Frac), and
mean length (Len) facing each evader; a stronger evader DROPS Cap/Frac and RAISES
Len. Works for any evader seed (aggregate across seeds outside this script).

    CUDA_VISIBLE_DEVICES=1 python -m selfplay.eval_evader_transfer \
        --pursuer_ckpt checkpoints/osm_asmat_agentdist_s0 \
        --evader_ckpt checkpoints/selfplay_evader_r1_s0 --dataset large --n_episodes 16
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st

import torch

from experiments.arch_compare_500 import common
from experiments.real_networks.osm_traintest import osm_pool
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool, report
from selfplay.env import SelfPlayEnv
from selfplay.train_evader_osm import load_fixed_pursuer, MAP_SLOT_CAP
from selfplay.eval_evader_osm import load_evader, pad_to_k, eval_city

_REAL = os.path.dirname(os.path.dirname(os.path.abspath(osm_pool.__file__)))  # experiments/real_networks


def set_dataset(name: str) -> str | None:
    """Point osm_pool at held-out / large / huge / finaltest; return cache prefix."""
    if name == "heldout":
        return None
    if name.startswith("ft_"):
        # fresh final-test split (dataset_finaltest/{small,medium,large}); reuses
        # the prebuilt L=50 test caches under ASMARL_FT_CACHE.
        scale = name[3:]
        d = os.path.join(_REAL, "dataset_finaltest", scale)
        osm_pool.DATASET_DIR = d
        osm_pool.MANIFEST = os.path.join(d, "manifest.csv")
        osm_pool.GRAPHS_DIR = os.path.join(d, "graphs")
        cache = os.environ.get("ASMARL_FT_CACHE", os.path.join(_REAL, "dataset_finaltest", ".cache"))
        return os.path.join(cache, f"{scale}_pool")
    d = os.path.join(_REAL, f"dataset_{name}")
    osm_pool.DATASET_DIR = d
    osm_pool.MANIFEST = os.path.join(d, "manifest.csv")
    osm_pool.GRAPHS_DIR = os.path.join(d, "graphs")
    cdir = os.path.join(_REAL, f"osm_{name}", "cache")
    os.makedirs(cdir, exist_ok=True)
    return os.path.join(cdir, f"osm_{name}_pool")


@torch.no_grad()
def eval_flee(base, pursuer, max_steps):
    """Pursuer (model) vs the env's flee evader on the CURRENT graph: one matched
    episode per parallel env; return (all_cap, frac, length) means."""
    B, dev = base.n_envs, base.device
    obs = base.reset()
    rec = torch.zeros(B, dtype=torch.bool, device=dev)
    allcap = torch.zeros(B, device=dev); frac = torch.zeros(B, device=dev)
    length = torch.full((B,), max_steps, dtype=torch.float, device=dev)
    for t in range(max_steps):
        acts, _, _, _ = pursuer.act(**obs)
        obs, _, dones, infos = base.step(acts)
        cc = infos.get("terminal_captured"); cc = base.captured if cc is None else cc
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
    p.add_argument("--dataset", required=True,
                   choices=["heldout", "large", "huge", "ft_small", "ft_medium", "ft_large"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--n_episodes", type=int, default=16)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    device = torch.device(args.device)

    pcfg = json.load(open(os.path.join(args.pursuer_ckpt, "config.json")))
    n_p, n_e = pcfg["n_pursuers"], pcfg["n_evaders"]
    cache = set_dataset(args.dataset)
    # Only the test pool is needed: the env is built on a K-padded test graph and
    # every test city is rebound into it. Building the train pool too was wasteful
    # (slow on huge: 87 graphs of all-pairs at n~7000) and broke when the eval
    # pool's action width < the pursuer's K (e.g. large train width 28 < K 37).
    te = build_osm_pool("test", n_landmarks=common.N_LANDMARKS, device="cpu",
                        cache_path=(cache + "_test_L50.pt") if cache else None)
    test_pool, kte = te if isinstance(te, tuple) else (te, None)
    # Action width = the eval pool's OWN max degree (kte), not the pursuer's training
    # global_max_actions: build_env asserts env.max_actions == K, so the init graph
    # must actually reach K. The pointer pursuer scores a variable neighbor set, so a
    # different K at eval time is fine; padded slots are masked either way.
    K = int(kte) if kte else max(int(e["native_max_actions"]) for e in test_pool)
    print(f"[eval:{args.dataset}] test pool: {report(test_pool)} | K={K}")
    test_entries = common.entries_to(pad_to_k(test_pool, K), device)
    init_idx = max(range(len(test_entries)), key=lambda i: int(test_entries[i]["native_max_actions"]))

    pursuer, _ = load_fixed_pursuer(args.pursuer_ckpt, device)
    evader, _ = load_evader(args.evader_ckpt, device)
    n_map = min(common.pool_n_map_slots(test_entries, n_p + n_e, pcfg["obs_radius"]), MAP_SLOT_CAP)

    def fresh_base():
        return common.build_env(
            [test_entries[init_idx]], K, n_pursuers=n_p, n_evaders=n_e,
            n_envs=args.n_episodes, max_steps=pcfg["max_steps"], device=device,
            obs_radius=pcfg["obs_radius"], evader_avoid_pendant=True,
            evader_strategy="flee", step_penalty=pcfg["step_penalty"],
            capture_reward=pcfg["capture_reward"], all_captured_bonus=pcfg["all_captured_bonus"],
            fixed_n_map_slots=n_map, agent_dist_features=True, seed=0)

    sp = SelfPlayEnv(fresh_base(), pursuer)     # learned-evader env
    flee_base = fresh_base()                    # flee env (pursuer is the learner here)

    L = {"learned": [[], [], []], "flee": [[], [], []]}
    for gi, entry in enumerate(test_entries):
        sp.rebind_graph(entry); flee_base.rebind_graph(entry)
        torch.manual_seed(1000 + gi)
        sp.base._rng = torch.Generator(device=device).manual_seed(1000 + gi)
        flee_base._rng = torch.Generator(device=device).manual_seed(1000 + gi)
        for nm, fn in (("learned", lambda: eval_city(sp, evader, pcfg["max_steps"])),
                       ("flee", lambda: eval_flee(flee_base, pursuer, pcfg["max_steps"]))):
            c, f, l = fn()
            L[nm][0].append(c); L[nm][1].append(f); L[nm][2].append(l)

    print(f"\n=== Pursuer (agent-dist) capture stats, {args.dataset} ({len(L['learned'][0])} graphs, {n_p}v{n_e}) ===")
    print(f"{'evader':>10} | {'Cap':>7} {'Frac':>7} {'Len':>7}")
    res = {}
    for nm in ("learned", "flee"):
        Cap, Frac, Len = st.mean(L[nm][0]) * 100, st.mean(L[nm][1]) * 100, st.mean(L[nm][2])
        res[nm] = {"Cap": Cap, "Frac": Frac, "Len": Len}
        print(f"{nm:>10} | {Cap:6.1f}% {Frac:6.1f}% {Len:7.1f}")
    out = args.out or os.path.join(args.evader_ckpt, f"eval_evader_{args.dataset}.json")
    json.dump({"dataset": args.dataset, "n_graphs": len(L['learned'][0]), **res},
              open(out, "w"), indent=2)
    print(f"[eval] -> {out}")


if __name__ == "__main__":
    main()

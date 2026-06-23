"""Single-seed ANCHOR-only ASMAT on OSM-huge (Trained-only, no BFS) -- the matched
baseline for the huge band of tab:osm-large-transfer (mirrors the n~1700 band's
"anchor features only" row). Reuses trained_on_comp from eval_huge_seeds (which
also redirects osm_pool at HUGE_DIR on import).

    CUDA_VISIBLE_DEVICES=4 python -m \\
        experiments.real_networks.osm_large.eval_huge_anchor \\
        --ckpt_dir checkpoints/osm_asmat_s0 --n_episodes 16
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

_PKG = os.path.dirname(os.path.abspath(__file__))
_REAL = os.path.dirname(_PKG)
_ROOT = os.path.dirname(os.path.dirname(_REAL))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from experiments.real_networks.osm_large.eval_huge_seeds import (  # noqa: E402
    trained_on_comp, COMPS, comp_key, CACHE_DIR)                   # also redirects osm_pool
from experiments.arch_compare_500 import common  # noqa: E402
from experiments.arch_compare_500.eval_arch import (  # noqa: E402
    build_eval_env, load_model_and_config)
from experiments.real_networks.osm_traintest import osm_pool  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt_dir", default="checkpoints/osm_asmat_s0")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n_episodes", type=int, default=16)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    device = torch.device(args.device)

    cfg0 = json.load(open(os.path.join(args.ckpt_dir, "config.json")))
    L = int(cfg0["n_landmarks"])
    common.N_LANDMARKS = L
    fixed = int(cfg0.get("fixed_n_map_slots", 0))
    if fixed:
        _o = common.pool_n_map_slots
        common.pool_n_map_slots = (lambda e, na, r, _o=_o: min(_o(e, na, r), fixed))

    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, f"osm_huge_pool_test_L{L}.pt")
    pool, ktest = osm_pool.build_osm_pool("test", n_landmarks=L, device="cpu",
                                          cache_path=cache)
    K = ktest
    full = common.entries_to(pool, device)
    te = full
    loader = build_eval_env(full, K, cfg0, n_pursuers=3, n_evaders=5,
                            n_envs=args.n_episodes, test_entries=te, device=device)
    model, cfg = load_model_and_config(args.ckpt_dir, loader, device)
    print(f"[anchor] loaded agent_dist={cfg.get('agent_dist_features')} L={L} "
          f"on huge {len(te)} graphs (K={K})", flush=True)

    out = {"ckpt": args.ckpt_dir, "agent_dist": cfg.get("agent_dist_features", False),
           "n_test_graphs": len(te), "comps": {}}
    for n_p, n_e in COMPS:
        m = trained_on_comp(model, cfg, full, K, te, device, n_p, n_e,
                            args.n_episodes)
        out["comps"][comp_key(n_p, n_e)] = {
            "cap": m["full_clear_mean"] * 100, "frac": m["capture_rate_mean"] * 100,
            "len": m["mean_length"]}
        print(f"  {n_p}v{n_e}: Cap={m['full_clear_mean']*100:.1f} "
              f"Frac={m['capture_rate_mean']*100:.1f} Len={m['mean_length']:.1f}",
              flush=True)

    dst = args.out or os.path.join(args.ckpt_dir, "eval_huge_anchor.json")
    json.dump(out, open(dst, "w"), indent=2)
    print(f"[anchor] wrote {dst}", flush=True)


if __name__ == "__main__":
    main()

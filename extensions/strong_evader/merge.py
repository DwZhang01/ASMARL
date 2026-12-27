"""Merge shard outputs of ``evaluate`` into one result file.

    python -m extensions.strong_evader.merge OUT.json SHARD1.json SHARD2.json ...

Shards must share split, evader, move rules, horizon, marks, team sizes,
episodes per graph and the start protocol (``start_rng``, ``rng_base``,
``policy_seed``), so a merged file never mixes episodes from different starts
(e.g. CUDA-generator starts from before 837dbef with CPU-generator ones). Rows
are deduplicated by ``(policy, gi)``; per-graph extras such as the slot counts
travel with their rows.
"""

from __future__ import annotations

import json
import sys

from extensions.strong_evader.evaluate import summarize


def main():
    out, shards = sys.argv[1], sys.argv[2:]
    metas, rows = [], {}
    for path in shards:
        with open(path) as f:
            d = json.load(f)
        metas.append(d["meta"])
        for name, pg in d["per_graph"].items():
            for r in pg:
                rows[(name, r["gi"])] = r
    keys = ("split", "evader", "rules", "horizon", "marks", "n_pursuers", "n_evaders",
            "n_episodes", "start_rng", "rng_base", "policy_seed")
    for m in metas[1:]:
        for k in keys:
            if m.get(k) != metas[0].get(k):
                raise SystemExit(f"shards differ in {k}: {m.get(k)} vs {metas[0].get(k)}")
    meta = dict(metas[0])
    meta["graphs"] = sorted({g for m in metas for g in m["graphs"]})
    names = sorted({k[0] for k in rows})
    meta["policies"] = sorted({json.dumps(p, sort_keys=True) for m in metas for p in m["policies"]})
    meta["policies"] = [json.loads(p) for p in meta["policies"]]
    res = {"meta": meta, "summary": {}, "per_graph": {}}
    for n in names:
        pg = sorted((r for (k, _), r in rows.items() if k == n), key=lambda r: r["gi"])
        res["per_graph"][n] = pg
        res["summary"][n] = summarize(pg, meta["marks"], meta["n_evaders"])
        res["summary"][n]["n_graphs"] = len(pg)
    with open(out, "w") as f:
        json.dump(res, f)
    for n in names:
        cells = "  ".join(f"@{m}: {v['FC']:5.1f}/{v['Frac']:5.1f}/{v['Len']:6.0f}"
                          for m, v in res["summary"][n].items() if m.isdigit())
        print(f"{n:16s} n={res['summary'][n]['n_graphs']:3d} {cells}")


if __name__ == "__main__":
    main()

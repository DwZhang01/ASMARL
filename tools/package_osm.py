#!/usr/bin/env python3
"""Verify the AS-MARL paper maps and optionally build asmarl-osm-v3.tar.gz."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import tempfile
from pathlib import Path

if __package__:
    from . import package_paper_artifacts as archive
else:
    import package_paper_artifacts as archive


ROOT = Path(__file__).resolve().parents[1]
DATA = Path("experiments/real_networks")
MEGA = {"nagoya": 106998, "sao_paulo_centro": 110780}
# Paper pool, repository folder, graph count, distinct locations.
POOLS = (
    ("train/small", "dataset", 254, 61),
    ("val/small", "dataset", 54, 15),
    ("val/medium", "dataset_large", 22, 22),
    ("val/large", "dataset_huge", 22, 22),
    ("test/small", "dataset_finaltest/small", 64, 64),
    ("test/medium", "dataset_finaltest/medium", 64, 64),
    ("test/large", "dataset_finaltest/large", 64, 64),
    ("mega/100k", "dataset_mega/100k", 2, 2),
)


def csv_bytes(rows: list[dict]) -> bytes:
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def validate_graph(raw: bytes, row: dict) -> None:
    graph = json.loads(raw)
    n, m = int(row["n"]), int(row["m"])
    adj, coords = graph["adjacency"], graph["coords"]
    if (graph["name"] != row["name"] or len(adj) != n or len(coords) != n
            or graph["stats"]["n"] != n or graph["stats"]["m"] != m
            or sum(map(len, adj.values())) != 2 * m):
        raise ValueError("inconsistent graph metadata")
    neighbors = [adj[str(i)] for i in range(n)]
    for i, vs in enumerate(neighbors):
        if i in vs or vs != sorted(set(vs)) or any(
            not 0 <= v < n or i not in neighbors[v] for v in vs
        ):
            raise ValueError(f"invalid adjacency at vertex {i}")
        if len(coords[i]) != 2 or not all(map(math.isfinite, coords[i])):
            raise ValueError(f"invalid coordinate at vertex {i}")
    seen, stack = {0}, [0]
    while stack:
        for v in neighbors[stack.pop()]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    if len(seen) != n:
        raise ValueError("disconnected graph")


def collect(repo: Path, staging: Path | None) -> bytes:
    index = []
    locations = {}
    for pool, folder, count, n_locs in POOLS:
        split, scale = pool.split("/")
        # The historical loader calls every held-out split "test".
        source_split = "train" if split == "train" else "test"
        with (repo / DATA / folder / "manifest.csv").open(
            encoding="utf-8-sig", newline=""
        ) as stream:
            rows = [r for r in csv.DictReader(stream) if r["split"] == source_split
                    and (split != "mega" or r["name"] in MEGA)]
        names = {r["name"] for r in rows}
        locations[pool] = {name.split("__")[0] for name in names}
        if len(rows) != count or len(names) != count or len(locations[pool]) != n_locs:
            raise ValueError(f"{pool} requires {count} graphs from {n_locs} locations")
        if split == "mega" and {r["name"]: int(r["n"]) for r in rows} != MEGA:
            raise ValueError("unexpected metropolitan networks")
        if staging:
            dst = staging / "osm" / pool
            (dst / "graphs").mkdir(parents=True)
            (dst / "manifest.csv").write_bytes(csv_bytes(rows))
        for row in rows:
            name = row["name"]
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
                raise ValueError(f"invalid graph name {name!r}")
            graph = Path("graphs") / f"{name}.json"
            source = DATA / folder / graph
            target = Path("osm") / pool / graph
            raw = (repo / source).read_bytes()
            try:
                validate_graph(raw, row)
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{source}: {exc}") from exc
            if staging:
                (staging / target).write_bytes(raw)
            index.append({
                "paper_split": split, "scale": scale, "name": name,
                "n": row["n"], "m": row["m"], "diameter": row["diameter"],
                "region": row["region"], "fetch_date": row["fetch_date"],
                "source_split": source_split, "cohort": row.get("cohort", ""),
                "repo_path": source.as_posix(), "archive_path": target.as_posix(),
                "sha256": hashlib.sha256(raw).hexdigest(),
            })
        print(f"{pool}: {count} graphs from {n_locs} locations")
    if locations["train/small"] & locations["val/small"]:
        raise ValueError("Small training and validation share a district")
    small, medium, large = (locations[f"test/{s}"] for s in ("small", "medium", "large"))
    if medium != large or small - medium != {"valencia"} or medium - small != {"goldcoast"}:
        raise ValueError("unexpected final-test city lists")
    return csv_bytes(index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, help="also build the archive here")
    parser.add_argument("--write-index", action="store_true",
                        help="regenerate the repository index instead of checking it")
    args = parser.parse_args()
    repo, out = args.repo_root, args.output_dir
    index_path = repo / DATA / "OSM_INDEX.csv"
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        index = collect(repo, stage if out else None)
        if args.write_index:
            index_path.write_bytes(index)
        elif index != index_path.read_bytes():
            raise ValueError(f"source data differ from {index_path}")
        if out:
            out.mkdir(parents=True, exist_ok=True)
            osm = stage / "osm"
            (osm / "OSM_INDEX.csv").write_bytes(index)
            archive._copy(repo / "docs/OSM_DATA_LICENSE.md", osm / "OSM_DATA_LICENSE.md")
            archive._copy(repo / DATA / "dataset/README.md", osm / "README.md")
            archive._write_internal_manifest(osm, osm / "MANIFEST.sha256")
            path = out / "asmarl-osm-v3.tar.gz"
            archive._write_deterministic_tar_gz(stage, path)
            (out / "OSM_INDEX.csv").write_bytes(index)
            print(f"{archive._sha256(path)}  {path.name}")


if __name__ == "__main__":
    main()

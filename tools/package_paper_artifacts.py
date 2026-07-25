#!/usr/bin/env python3
"""Build deterministic ASMARL paper-data and checkpoint release archives."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import shutil
import tarfile
import tempfile
from pathlib import Path


SCALES = ("small", "medium", "large")
SEEDS = (0, 1, 3, 42, 99)
CHECKPOINT_FAMILIES = (
    (
        "osm_aiayn_rel_noid_s",
        "encdec_aiayn",
        "relative",
        {"anchor_free": True, "agent_dist_features": True},
    ),
    (
        "osm_jointall_ar_sepcrit_noid_s",
        "joint_all",
        "relative",
        {
            "anchor_free": True,
            "agent_dist_features": True,
            "separate_critic": True,
        },
    ),
    (
        "osm_gnn_af_sepcrit_mb2048_s",
        "gnn_pointer",
        "relative",
        {
            "anchor_free": True,
            "agent_dist_features": True,
            "separate_critic": True,
        },
    ),
    (
        "osm_gnn_sepcrit_mb2048_s",
        "gnn_pointer",
        "absolute_anchor",
        {
            "anchor_free": False,
            "agent_dist_features": False,
            "separate_critic": True,
        },
    ),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _copy(src: Path, dst: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _write_internal_manifest(root: Path, destination: Path) -> None:
    rows = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        if path == destination:
            continue
        rows.append(f"{_sha256(path)}  {path.relative_to(root).as_posix()}")
    _write_text(destination, "\n".join(rows) + "\n")


def _normalized_tarinfo(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mtime = 0
    info.mode = 0o755 if info.isdir() else 0o644
    return info


def _write_deterministic_tar_gz(source: Path, destination: Path) -> None:
    with destination.open("wb") as raw:
        with gzip.GzipFile(
            filename="", mode="wb", compresslevel=9, fileobj=raw, mtime=0
        ) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                paths = sorted(
                    source.rglob("*"),
                    key=lambda p: (len(p.relative_to(source).parts),
                                   p.relative_to(source).as_posix()),
                )
                for path in paths:
                    archive.add(
                        path,
                        arcname=path.relative_to(source).as_posix(),
                        recursive=False,
                        filter=_normalized_tarinfo,
                    )


def _stage_osm_data(repo: Path, staging: Path) -> None:
    source_root = repo / "experiments/real_networks/dataset_finaltest"
    output_root = staging / "experiments/real_networks/dataset_finaltest"
    for scale in SCALES:
        source = source_root / scale
        manifest = source / "manifest.csv"
        graphs = source / "graphs"
        if not manifest.is_file() or not graphs.is_dir():
            raise FileNotFoundError(f"incomplete {scale} corpus: {source}")

        with manifest.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        manifest_names = {row["name"] for row in rows}
        graph_names = {path.stem for path in graphs.glob("*.json")}
        missing = sorted(manifest_names - graph_names)
        if missing:
            raise ValueError(f"{scale} manifest graphs are missing: {missing}")
        if len(manifest_names) != 64:
            raise ValueError(
                f"expected 64 manifest-listed {scale} graphs, "
                f"found {len(manifest_names)}"
            )
        # Some working trees retain additional gallery/probe graphs.  The
        # paper artifact is defined by manifest.csv, so never include an
        # unlisted graph merely because it is present in the directory.
        graph_files = [graphs / f"{name}.json" for name in sorted(manifest_names)]

        _copy(manifest, output_root / scale / "manifest.csv")
        for graph in graph_files:
            _copy(graph, output_root / scale / "graphs" / graph.name)

    info = staging / "ARTIFACT_INFO/osm-finaltest"
    _copy(repo / "docs/OSM_DATA_LICENSE.md", info / "OSM_DATA_LICENSE.md")
    _copy(repo / "experiments/real_networks/dataset/README.md", info / "DATASET_README.md")
    _write_text(
        info / "README.md",
        "ASMARL Small/Medium/Large final-test OSM graph corpus.\n"
        "Extract this archive at the repository root. Tensor caches are excluded.\n",
    )
    _write_internal_manifest(staging, info / "MANIFEST.sha256")


def _stage_checkpoints(repo: Path, checkpoint_root: Path, staging: Path) -> None:
    contents = []
    for prefix, expected_variant, feature_frame, expected_config in CHECKPOINT_FAMILIES:
        for seed in SEEDS:
            dirname = f"{prefix}{seed}"
            source = checkpoint_root / dirname
            config_path = source / "config.json"
            weights_path = source / "ckpt_final.pt"
            if not config_path.is_file() or not weights_path.is_file():
                raise FileNotFoundError(f"incomplete checkpoint: {source}")
            with config_path.open(encoding="utf-8") as stream:
                config = json.load(stream)
            if config.get("variant") != expected_variant:
                raise ValueError(
                    f"{dirname}: expected variant {expected_variant!r}, "
                    f"found {config.get('variant')!r}"
                )
            if int(config.get("seed", -1)) != seed:
                raise ValueError(
                    f"{dirname}: config seed {config.get('seed')!r} != {seed}"
                )
            for key, expected in expected_config.items():
                if config.get(key) is not expected:
                    raise ValueError(
                        f"{dirname}: expected {key}={expected!r}, "
                        f"found {config.get(key)!r}"
                    )
            destination = staging / "checkpoints" / dirname
            _copy(config_path, destination / "config.json")
            _copy(weights_path, destination / "ckpt_final.pt")
            contents.append(
                {
                    "directory": dirname,
                    "variant": expected_variant,
                    "feature_frame": feature_frame,
                    "seed": seed,
                    "n_params": config.get("n_params"),
                    "weights_bytes": weights_path.stat().st_size,
                    "weights_sha256": _sha256(weights_path),
                }
            )

    info = staging / "ARTIFACT_INFO/checkpoints"
    _copy(repo / "docs/CHECKPOINT_MODEL_CARD.md", info / "MODEL_CARD.md")
    _copy(repo / "LICENSE", info / "LICENSE")
    _write_text(
        info / "CONTENTS.json",
        json.dumps(contents, indent=2, sort_keys=True) + "\n",
    )
    _write_internal_manifest(staging, info / "MANIFEST.sha256")


def _prepare_output(paths: list[Path], force: bool) -> None:
    existing = [path for path in paths if path.exists()]
    if existing and not force:
        names = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"output already exists (use --force): {names}")
    for path in existing:
        path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--version",
        default="v2",
        choices=("v2",),
        help="artifact schema version (use the v1 Git tag to rebuild v1)",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    repo = args.repo_root.expanduser().resolve()
    checkpoint_root = args.checkpoint_root.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    checkpoint_archive = output / f"asmarl-paper-checkpoints-{args.version}.tar.gz"
    data_archive = output / f"asmarl-osm-finaltest-{args.version}.tar.gz"
    checksums = output / "SHA256SUMS"
    release_notes = output / "RELEASE_NOTES.md"
    _prepare_output(
        [checkpoint_archive, data_archive, checksums, release_notes], args.force
    )

    with tempfile.TemporaryDirectory(prefix="asmarl-artifacts-") as tmp:
        temporary = Path(tmp)
        data_staging = temporary / "data"
        checkpoint_staging = temporary / "checkpoints"
        _stage_osm_data(repo, data_staging)
        _stage_checkpoints(repo, checkpoint_root, checkpoint_staging)
        _write_deterministic_tar_gz(data_staging, data_archive)
        _write_deterministic_tar_gz(checkpoint_staging, checkpoint_archive)

    checksum_rows = [
        f"{_sha256(path)}  {path.name}"
        for path in sorted((checkpoint_archive, data_archive), key=lambda p: p.name)
    ]
    _write_text(checksums, "\n".join(checksum_rows) + "\n")
    notes_source = (
        repo / "docs" / f"PAPER_ARTIFACTS_{args.version.upper()}_RELEASE_NOTES.md"
    )
    _copy(notes_source, release_notes)

    for path in (checkpoint_archive, data_archive, checksums, release_notes):
        print(f"{path.name}: {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()

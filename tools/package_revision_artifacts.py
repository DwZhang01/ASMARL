#!/usr/bin/env python3
"""Build the release archives of the revised manuscript (paper-artifacts-v3).

The archives hold what is needed to recompute the recorded experiments of the revised
manuscript without retraining: the raw evaluation records, the scripts that
aggregate them, and every checkpoint that one of these records refers to.

    python tools/package_revision_artifacts.py --src /path/to/experiment/tree \\
        --out /path/to/release/paper-artifacts-v3

``--src`` is the working tree in which the experiments ran. It holds
``results/``, ``checkpoints/`` and the result folders of the extensions, and it
is only read. The archives unpack at the repository root:

* ``asmarl-v3-results.tar.gz``: raw evaluation records (JSON), trajectory
  data of the figures (NPZ), aggregation and job scripts, generated LaTeX
  rows, and the console logs of the training-throughput runs.
* ``asmarl-v3-checkpoints-main.tar.gz``: three primary instances, two training opponents and five seeds.
* ``asmarl-v3-checkpoints-variants.tar.gz``: other AS-MARL and task variants.
* ``asmarl-v3-checkpoints-baselines.tar.gz``: learned baselines in their
  final configurations, including the feature and budget controls.
* ``asmarl-v3-checkpoints-evaders.tar.gz``: learned best-response evaders.
* ``asmarl-v3-checkpoints-tuning.tar.gz``: runs of the hyperparameter search.
* ``asmarl-v3-checkpoints-earlier.tar.gz``: checkpoints of the original
  submission that the labeled tables of the revision still use.

Each checkpoint directory keeps ``ckpt_final.pt``, ``config.json`` and, where
present, ``train_log.jsonl`` and its evaluation summaries; rolling and
intermediate snapshots are left out. Archives are deterministic (sorted
members, zero mtimes and owners), so rebuilding them from the same tree gives
identical bytes. ``SHA256SUMS`` covers the archives. Every archive carries
``ARTIFACT_INFO/v3-<name>/MANIFEST.sha256`` for its members, and the results
archive carries ``ARTIFACT_INFO/v3-results/CHECKPOINT_INDEX.csv``, which
lists every checkpoint with its archive, seed, and weight digest.
"""

from __future__ import annotations

import argparse
import ast
import csv
import gzip
import hashlib
import io
import json
import re
import shutil
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path

# Result folders of the revision, relative to the experiment tree.
RESULT_DIRS = (
    "results/revision_20261219",
    "results/scheme_b_20261223",
    "results/rev2_interface_20261223",
    "results/as_tables_20261223",
    "results/flee_20261224/eval",
    "results/flee_20261224/scale",
    "results/flee_20261224/paper",
    "results/as_flee_final_eval_20261225",
    "results/tpami_fill_20261228/mega",
    "results/strong_evader",
    "results/final_followup_20261203",
    "results/followup_20261204",
    "results/followup_20261206",
    "results/revision_20261207",
    "results/revision_20261208",
    "results/revision_20261210",
    "results/revision_20261211",
    "results/revision_20261215",
    "results/revision_20261217",
    "results/learned_baselines",
    "results/learned_evader",
    "results/belief_sensing",
    # Records of the original submission that labeled tables still use.
    "experiments/real_networks/osm_traintest/results_fresh",
    "extensions/lifelong_pe/results",
)
RESULT_FILES = (
    "extensions/puct_baseline/results/soft_anchor_grid_summary.json",
    # Console output of the training-throughput runs. AS-GNN and AS-MAT (joint)
    # print their per-iteration rates only there, and the summary reads them.
    "results/revision_20261217/throughput/encdec.log",
    "results/revision_20261217/throughput/gnn.log",
    "results/revision_20261217/throughput/joint.log",
    # Per-city Voronoi capture counts for Table S16 (R=6 and R=384 Frac500).
    "results/tpami_fill_20261228/stats/s16_voronoi.csv",
)
# Result folders selected by pattern inside a folder that also holds other runs.
RESULT_DIR_GLOBS = (
    # Per-city records of the Soft-Landmark grid (Table S10), from which
    # soft_anchor_grid_summary.json is computed.
    ("extensions/puct_baseline/results", "soft_anchor_s[0-9]*"),
)
DATA_SUFFIXES = (".json", ".jsonl", ".npz", ".csv", ".tex")
KEPT_TEXT = ("summary.txt", "report.txt")
# Job-control scripts (queues and launch scripts) are kept: they hold the exact
# commands behind the records. Their machine-specific paths are rewritten.
SKIPPED_SCRIPTS = ("book.py", "fast_eval_dispatch.py")
EXCLUDED = {"gpu_uuids.csv", "revision_plan.tex", "appendix_draft.tex", "tables.tex"}
UUID = re.compile(r"(?:GPU-)?[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
HEADLINE = re.compile(
    r"checkpoints/(?:osm_gnn_af_sepcrit_mb2048|strong/(?:gnn_diam_spread|"
    r"(?:encdec_raw|joint_raw_post)_(?:flee|spread)))_s(?:0|1|3|42|99)"
)
# Absolute cache paths in launch scripts, rewritten to the repository cache.
SHELL_PATHS = ((re.compile(r"/data/[^/\s\"']+/huge_apsp"), "cache/huge_apsp"),)
SKIPPED_PARTS = ("logs", "__pycache__", "shards", "shard_logs", "diag_20261117")

TEXT_DATA_SUFFIXES = (".json", ".jsonl", ".csv", ".tex", ".txt", ".log")
SCRATCH_PATH = re.compile(r"/tmp/claude-[0-9]+/[^/\"\s]+/[^/\"\s]+/")
MACHINE_PATH = re.compile(r"/home/[a-z]|/data/[a-z]|/tmp/claude-")

CHECKPOINT_FILES = ("ckpt_final.pt", "config.json", "train_log.jsonl")
CHECKPOINT_EXTRA = re.compile(r"^(final_eval|eval_[A-Za-z0-9_]+)\.json$")
CKPT_REF = re.compile(r"((?:extensions/[A-Za-z0-9_]+/)?checkpoints/[A-Za-z0-9_.\-/]+)")


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file.

    Args:
        path: File to hash.

    Returns:
        The hexadecimal digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalized(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mtime = 0
    info.mode = 0o755 if info.isdir() else 0o644
    return info


def write_tar_gz(source: Path, destination: Path) -> None:
    """Write ``source`` as a deterministic gzip-compressed tar archive.

    Args:
        source: Staging directory whose contents become the archive members.
        destination: Path of the archive to write.
    """
    paths = sorted(source.rglob("*"), key=lambda p: (len(p.relative_to(source).parts),
                                                     p.relative_to(source).as_posix()))
    with destination.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", compresslevel=6, fileobj=raw,
                           mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as tar:
                for path in paths:
                    tar.add(path, arcname=path.relative_to(source).as_posix(),
                            recursive=False, filter=_normalized)


def write_manifest(root: Path, info: str) -> None:
    """Write ``root/<info>/MANIFEST.sha256`` with the digest of every file below ``root``.

    The manifest lists paths relative to the repository root, so that
    ``sha256sum --check <info>/MANIFEST.sha256`` verifies the extracted files.

    Args:
        root: Staging root of one archive.
        info: Folder of the archive's metadata, unique per archive so that
            extracting several archives at the same root keeps every manifest.
    """
    rows = [f"{sha256(p)}  {p.relative_to(root).as_posix()}"
            for p in sorted(root.rglob("*")) if p.is_file()]
    out = root / info / "MANIFEST.sha256"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")


def relocate_script(text: str, src_root: str, depth: int) -> str:
    """Replace absolute paths of the experiment tree by a root found from ``__file__``.

    Args:
        text: Source of a Python script.
        src_root: Absolute path of the experiment tree as written in the script.
        depth: Directory depth of the script below the repository root.

    Returns:
        The source in which every occurrence of ``src_root`` refers to
        ``_REPO_ROOT``, computed from the location of the script.

    Raises:
        ValueError: If an absolute path of the tree remains or the result does
            not parse.
    """
    if src_root not in text:
        return text
    up = "/".join([".."] * depth)
    text = text.replace(f'f"{src_root}', 'f"{_REPO_ROOT}')
    text = text.replace(f'"{src_root}"', "_REPO_ROOT")
    text = text.replace(f'"{src_root}/', '_REPO_ROOT + "/')
    if src_root in text:
        raise ValueError("an absolute path remains after relocation")
    tree = ast.parse(text)
    lineno = 0
    for node in tree.body:
        is_doc = isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None),
                                                          ast.Constant)
        if is_doc or (isinstance(node, ast.ImportFrom) and node.module == "__future__"):
            lineno = node.end_lineno
            continue
        break
    lines = text.split("\n")
    header = ["import os as _os_rel",
              f'_REPO_ROOT = _os_rel.path.abspath(_os_rel.path.join('
              f'_os_rel.path.dirname(_os_rel.path.abspath(__file__)), "{up}"))']
    lines[lineno:lineno] = header
    text = "\n".join(lines)
    ast.parse(text)
    return text


def normalize_paths(data: bytes, src_root: str, rel: Path) -> bytes:
    """Make the paths recorded in a text record relative to the repository root.

    Some records store the absolute checkpoint directory or a scratch output path
    of the machine that produced them. Device identifiers are removed.

    Args:
        data: Content of a JSON, JSONL, CSV, or LaTeX record, a text summary,
            or a console log.
        src_root: Absolute path of the experiment tree.
        rel: Path of the record, for error messages.

    Returns:
        The content with repository-relative paths.

    Raises:
        ValueError: If a machine-specific path remains.
    """
    text = data.decode("utf-8").replace("\r\n", "\n")
    text = text.replace(src_root + "/", "").replace(src_root, ".")
    text = SCRATCH_PATH.sub("<scratch>/", text)
    if rel.suffix == ".json" and '"gpu_uuid"' in text:
        text = re.sub(r'"gpu_uuid"\s*:\s*"[^"]*"\s*,\s*', '', text)
        json.loads(text)
    if rel.suffix == ".sh":
        text = re.sub(r"/home/[^/]+/miniconda3/bin/python", "python", text)
        text = re.sub(r"(?m)^cd ~/[\w/-]+$", 'cd "$(dirname "$0")/../.."', text)
        text = re.sub(r"export CUDA_VISIBLE_DEVICES=GPU-[0-9a-f-]+",
                      'export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"', text)
        text = UUID.sub('${CUDA_VISIBLE_DEVICES:-0}', text)
    text = UUID.sub("<device>", text)
    if MACHINE_PATH.search(text):
        raise ValueError(f"machine-specific path left in {rel}")
    return text.encode("utf-8")


def stage_results(src: Path, stage: Path) -> list[str]:
    """Copy the raw records and aggregation scripts into ``stage``.

    Args:
        src: Experiment tree.
        stage: Staging root of the results archive.

    Returns:
        Relative paths of the staged files.
    """
    staged = []
    src_root = str(src.resolve())

    def keep(p: Path) -> bool:
        rel = p.relative_to(src)
        if p.name in EXCLUDED or any(part in SKIPPED_PARTS for part in rel.parts) or ".partial" in p.name:
            return False
        if p.suffix == ".py":
            return p.name not in SKIPPED_SCRIPTS
        if p.suffix == ".sh":
            return True
        if p.suffix == ".txt":
            return p.name in KEPT_TEXT
        if p.name.endswith(".json.done"):
            return True  # completion markers that some aggregators check
        return p.suffix in DATA_SUFFIXES

    files = []
    for d in RESULT_DIRS:
        root = src / d
        if not root.is_dir():
            raise FileNotFoundError(root)
        files += [p for p in root.rglob("*") if p.is_file() and keep(p)]
    for parent, pattern in RESULT_DIR_GLOBS:
        roots = sorted(d for d in (src / parent).glob(pattern) if d.is_dir())
        if not roots:
            raise FileNotFoundError(src / parent / pattern)
        for root in roots:
            files += [p for p in root.rglob("*") if p.is_file() and keep(p)]
    files += [src / f for f in RESULT_FILES]
    for p in sorted(set(files)):
        rel = p.relative_to(src)
        out = stage / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix == ".py":
            text = relocate_script(p.read_text(encoding="utf-8"), src_root, len(rel.parts) - 1)
            text = text.replace("extensions.expert_iter.evaders", "extensions.strong_evader.evaders")
            text = text.replace("IEEEtran/TPAMI_45_comparisons_20261216.tsv",
                                "results/rev2_interface_20261223/comparisons.tsv")
            text = re.sub(r"(?m)^ +assert [rb]\['gpu_uuid'\].*\n", "", text)
            text = re.sub(r" and os.environ\['CUDA_VISIBLE_DEVICES'\].startswith\(\('GPU-.*", "", text)
            text = re.sub(r"(?m)^ +assert os\.environ\['CUDA_VISIBLE_DEVICES'\]=='GPU-.*\n", "", text)
            if p.name in ("composition.py", "latency.py") and "/ft_cache/" in text:
                text = re.sub(r"(?m)^    pool=torch.load\(.*ft_cache.*",
                              '    from extensions.strong_evader.evaluate import load_split\n'
                              '    pool = load_split("ft_" + size, "cpu")[0]', text)
                text = re.sub(r"(?m)^    d=torch.load\(.*ft_cache.*\n    return d.*",
                              '    from extensions.strong_evader.evaluate import load_split\n'
                              '    return load_split("ft_" + scale, "cpu")[:2]', text)
                text = re.sub(r"(?m)^    pool=torch.load\(.*synthetic_transfer.*",
                              '    from extensions.strong_evader.evaluate import load_split\n'
                              '    pool = load_split("synth_" + family, "cpu")[0]', text)
            text = re.sub(r'(\d): \("GPU-[0-9a-f-]+",', r'\1: ("\1",', text)
            ast.parse(text)
            if UUID.search(text) or "/home/" in text or "/data/" in text:
                raise ValueError(f"machine-specific path left in {rel}")
            out.write_text(text, encoding="utf-8")
        elif p.suffix in TEXT_DATA_SUFFIXES:
            out.write_bytes(normalize_paths(p.read_bytes(), src_root, rel))
        elif p.suffix == ".sh":
            text = p.read_text(encoding="utf-8")
            for old_path, new_path in SHELL_PATHS:
                text = old_path.sub(new_path, text)
            out.write_bytes(normalize_paths(text.encode("utf-8"), src_root, rel))
            out.chmod(0o755)
        else:
            shutil.copy2(p, out)
        staged.append(rel.as_posix())
    compare = Path("results/rev2_interface_20261223/comparisons.tsv")
    archival = src / "IEEEtran/TPAMI_45_comparisons_20261216.tsv"
    shutil.copyfile(archival if archival.exists() else src / compare, stage / compare)
    staged.append(compare.as_posix())
    return staged


def referenced_checkpoints(stage: Path, src: Path) -> tuple[dict[str, int], list[str]]:
    """Find the checkpoint directories that the staged records refer to.

    Args:
        stage: Staging root of the results archive.
        src: Experiment tree.

    Returns:
        A map from checkpoint directory to the number of records that name it,
        and the referenced checkpoint paths that do not exist in ``src``.
    """
    counts: dict[str, int] = defaultdict(int)
    missing = set()
    for p in stage.rglob("*.json"):
        found = set()
        for m in CKPT_REF.finditer(p.read_text(encoding="utf-8", errors="ignore")):
            ref = m.group(1).rstrip("/.")
            while ref and not (src / ref).is_dir():
                if (src / ref).is_file() or ref.endswith(".pt"):
                    ref = str(Path(ref).parent)
                    continue
                break
            if (src / ref).is_dir() and (src / ref / "ckpt_final.pt").is_file():
                found.add(ref)
            elif ref.count("/") >= 1:
                missing.add(ref)
        for ref in found:
            counts[ref] += 1
    return dict(counts), sorted(missing)


def checkpoint_group(ref: str) -> str:
    """Return the archive that holds a checkpoint directory.

    Args:
        ref: Checkpoint directory relative to the repository root.

    Returns:
        One of ``main``, ``variants``, ``baselines``, ``evaders``, ``tuning`` and ``earlier``.
    """
    if HEADLINE.fullmatch(ref):
        return "main"
    if ref.startswith("checkpoints/baselines/sweep"):
        return "tuning"
    if ref.startswith("checkpoints/baselines/"):
        return "baselines"
    if ref.startswith("checkpoints/evaders/"):
        return "evaders"
    if ref.startswith(("checkpoints/strong/", "extensions/exit_game/checkpoints/",
                       "checkpoints/osm_gnn_af_sepcrit_mb2048_s")):
        return "variants"
    return "earlier"


def stage_checkpoints(src: Path, refs: dict[str, int], stages: dict[str, Path],
                      copy_files: bool = True) -> list[dict]:
    """Copy the final weights, configs and logs of every referenced checkpoint.

    Args:
        src: Experiment tree.
        refs: Checkpoint directories with their reference counts.
        stages: Staging root of each checkpoint archive, by group.

    Returns:
        One index row per checkpoint directory.
    """
    rows = []
    for ref in sorted(refs):
        group = checkpoint_group(ref)
        d = src / ref
        names = [n for n in CHECKPOINT_FILES if (d / n).is_file()]
        names += sorted(n for n in (x.name for x in d.iterdir())
                        if CHECKPOINT_EXTRA.match(n) and (d / n).is_file())
        src_root = str(src.resolve())
        if copy_files:
            for n in names:
                out = stages[group] / ref / n
                out.parent.mkdir(parents=True, exist_ok=True)
                if Path(n).suffix in TEXT_DATA_SUFFIXES:
                    out.write_bytes(normalize_paths((d / n).read_bytes(), src_root, Path(ref) / n))
                else:
                    if MACHINE_PATH.search((d / n).read_bytes().decode("latin-1")):
                        raise ValueError(f"machine-specific path inside {ref}/{n}")
                    shutil.copy2(d / n, out)
        cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").is_file() else {}
        seed = cfg.get("seed", "")
        named_seed = re.search(r"_s(\d+)$", ref)
        if seed == "" and named_seed:
            seed = int(named_seed.group(1))
        rows.append({"directory": ref, "archive": group,
                     "variant": cfg.get("variant", ""), "arch": cfg.get("arch", ""),
                     "seed": seed, "total_timesteps": cfg.get("total_timesteps", ""),
                     "weights_bytes": (d / "ckpt_final.pt").stat().st_size,
                     "weights_sha256": sha256(d / "ckpt_final.pt"),
                     "files": " ".join(names), "records_referencing": refs[ref]})
    return rows


def main() -> None:
    """Stage, index, and archive the revision artifacts."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="experiment tree (read only)")
    ap.add_argument("--out", required=True, help="release directory to create")
    ap.add_argument("--keep_staging", action="store_true")
    ap.add_argument("--results_only", action="store_true",
                    help="rebuild only asmarl-v3-results.tar.gz and CHECKPOINT_INDEX.csv")
    args = ap.parse_args()
    src, out = Path(args.src).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="asmarl_v3_", dir=out))
    groups = ("main", "variants", "baselines", "evaders", "tuning", "earlier")
    stages = {g: tmp / f"checkpoints-{g}" for g in groups}
    res_stage = tmp / "results"

    staged = stage_results(src, res_stage)
    refs, missing = referenced_checkpoints(res_stage, src)
    if sum(HEADLINE.fullmatch(d) is not None for d in refs) != 30:
        raise ValueError("Expected all 30 primary checkpoints")
    rows = stage_checkpoints(src, refs, stages, copy_files=not args.results_only)

    if missing:
        raise SystemExit("records name checkpoint directories that do not exist:\n"
                         + "\n".join(missing))
    index = io.StringIO()
    writer = csv.DictWriter(index, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    res_info = res_stage / "ARTIFACT_INFO" / "v3-results"
    res_info.mkdir(parents=True, exist_ok=True)
    (res_info / "CHECKPOINT_INDEX.csv").write_text(index.getvalue(), encoding="utf-8")

    archives = ({"results": res_stage} if args.results_only
                else {"results": res_stage, **{f"checkpoints-{g}": stages[g] for g in groups}})
    sums = []
    for name, root in archives.items():
        info = root / f"ARTIFACT_INFO/v3-{name}"
        info.mkdir(parents=True, exist_ok=True)
        for notice in ("LICENSE", "LICENSE-MIT", "CITATION.cff"):
            shutil.copyfile(Path(__file__).resolve().parents[1] / notice, info / notice)
        write_manifest(root, f"ARTIFACT_INFO/v3-{name}")
        dest = out / f"asmarl-v3-{name}.tar.gz"
        write_tar_gz(root, dest)
        sums.append(f"{sha256(dest)}  {dest.name}")
        n = sum(1 for p in root.rglob("*") if p.is_file())
        print(f"{dest.name}: {n} files, {dest.stat().st_size / 2**20:.1f} MiB")
    if not args.results_only:
        (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    (out / "CHECKPOINT_INDEX.csv").write_text(index.getvalue(), encoding="utf-8")
    print(f"{len(staged)} result files, {len(rows)} checkpoints")
    if not args.keep_staging:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()

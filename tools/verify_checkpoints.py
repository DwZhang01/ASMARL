"""Load every released checkpoint on the CPU with ``weights_only=True``.

Checks that each ``ckpt_final.pt`` listed in the checkpoint index deserializes
without unpickling arbitrary Python objects, that its digest matches the index,
and that it holds at least one tensor.

Usage: python -I verify_checkpoints.py <extracted repository root>
"""
import csv
import hashlib
import sys
from pathlib import Path

import torch


def count_tensors(obj) -> int:
    """Count the tensors in a nested checkpoint object."""
    if isinstance(obj, torch.Tensor):
        return 1
    if isinstance(obj, dict):
        return sum(count_tensors(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(count_tensors(v) for v in obj)
    return 0


def main() -> None:
    """Load all checkpoints and print a summary."""
    root = Path(sys.argv[1])
    index = root / "ARTIFACT_INFO" / "v3-results" / "CHECKPOINT_INDEX.csv"
    rows = list(csv.DictReader(index.open()))
    failed, top_keys = [], {}
    for row in rows:
        path = root / row["directory"] / "ckpt_final.pt"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != row["weights_sha256"]:
            failed.append((row["directory"], "digest mismatch"))
            continue
        try:
            obj = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:  # noqa: BLE001 - report every failure
            failed.append((row["directory"], f"{type(exc).__name__}: {str(exc)[:160]}"))
            continue
        n = count_tensors(obj)
        if n == 0:
            failed.append((row["directory"], "no tensors"))
        keys = tuple(sorted(obj)) if isinstance(obj, dict) else (type(obj).__name__,)
        top_keys[keys[:6]] = top_keys.get(keys[:6], 0) + 1
    print(f"{len(rows)} checkpoints, {len(rows) - len(failed)} loaded with weights_only=True")
    for keys, n in sorted(top_keys.items(), key=lambda kv: -kv[1]):
        print(f"  {n:4d} x top-level keys {keys}")
    for d, why in failed:
        print("FAILED", d, why)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

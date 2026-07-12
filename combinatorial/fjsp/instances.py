"""Flexible Job-Shop Scheduling (FJSP) instances.

An FJSP instance: ``J`` jobs, each an ordered chain of ``O`` operations; every
operation may run on any machine in an *eligible subset* of the ``M`` machines,
with a **machine-dependent** processing time. The scheduler must decide both the
sequence and the machine assignment -- the "flexible" part the toy ``jssp.py``
demo omits.

We generate instances from a standard partial-flexibility distribution (the
family the Brandimarte ``mk*`` benchmarks are drawn from) and also expose a
reader/writer for the canonical Brandimarte text format so real benchmark files
can be loaded. Generated instances use a fixed ops-per-job ``O`` so the batch is
a rectangular tensor; the parser additionally returns an op-validity mask for
variable-length real instances.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class FJSPBatch:
    """A batch of ``B`` FJSP instances with padded shape (J, O, M).

    ``op_count`` gives the real number of operations per job (``None`` => every
    job has the full ``O`` ops). Real Brandimarte instances have variable
    ops-per-job, so they are padded to ``O = Omax`` with ``op_count`` recording
    the true lengths; the env treats a job as done at ``op_count``.
    """
    elig: np.ndarray   # (B, J, O, M) bool  -- machine eligible for this op
    proc: np.ndarray   # (B, J, O, M) int   -- processing time (0 where ineligible)
    J: int
    O: int
    M: int
    op_count: "np.ndarray | None" = None  # (B, J) int, or None => all O


def generate_fjsp(
    B: int,
    J: int = 6,
    O: int = 5,
    M: int = 5,
    flex_min: int = 2,
    flex_max: int = 4,
    t_min: int = 1,
    t_max: int = 9,
    generator: torch.Generator | None = None,
) -> FJSPBatch:
    """Sample ``B`` FJSP instances from a partial-flexibility distribution.

    Each operation is eligible on a random ``k`` machines with
    ``flex_min <= k <= flex_max`` (clamped to ``M``), each with an independent
    integer processing time in ``[t_min, t_max]``.
    """
    g = generator
    flex_max = min(flex_max, M)
    flex_min = min(flex_min, flex_max)

    k = torch.randint(flex_min, flex_max + 1, (B, J, O), generator=g).numpy()  # (B,J,O)
    scores = torch.rand(B, J, O, M, generator=g).numpy()
    rank = np.argsort(-scores, axis=-1)  # ranked machine ids per op
    rank_pos = np.argsort(rank, axis=-1)  # position of each machine in the ranking
    elig = rank_pos < k[..., None]  # keep the top-k machines per op
    proc = torch.randint(t_min, t_max + 1, (B, J, O, M), generator=g).numpy()
    proc = (proc * elig).astype(np.int64)
    return FJSPBatch(elig=elig, proc=proc, J=J, O=O, M=M)


def batch_hash(batch: FJSPBatch) -> str:
    """Stable sha256 fingerprint of a batch's instance arrays.

    Hashes ``elig``, ``proc``, ``op_count`` (materialized to all-``O`` when
    ``None``) plus the batch shape. Used to assert that the CP-SAT export and
    the held-out evaluation consumed the *same* generated instances (same seed
    AND same generation call order/shape), not merely the same seed.
    """
    h = hashlib.sha256()
    h.update(repr(batch.elig.shape).encode())
    h.update(np.ascontiguousarray(batch.elig, dtype=np.uint8).tobytes())
    h.update(np.ascontiguousarray(batch.proc, dtype=np.int64).tobytes())
    oc = batch.op_count
    if oc is None:
        oc = np.full((batch.elig.shape[0], batch.J), batch.O)
    h.update(np.ascontiguousarray(oc, dtype=np.int64).tobytes())
    return h.hexdigest()


# ----------------------------------------------------------------------------
# Brandimarte-format I/O (1-indexed machines in files, as in the mk* benchmarks)
# ----------------------------------------------------------------------------

def lower_bound(batch: FJSPBatch) -> np.ndarray:
    """A cheap, valid makespan lower bound per instance (B,).

    LB = max( critical-job work, total min-work / M ), using each operation's
    minimum processing time over its eligible machines. Loose but dependency-free
    -- the true optimum lies between this and the achieved makespan.
    """
    minp = np.where(batch.elig, batch.proc, 10**9).min(axis=3).astype(np.float64)  # (B,J,O)
    if batch.op_count is not None:
        o_idx = np.arange(batch.O)[None, None, :]
        valid = o_idx < batch.op_count[:, :, None]
        minp = np.where(valid, minp, 0.0)
    job_work = minp.sum(axis=2)            # (B,J)
    total = minp.sum(axis=(1, 2))          # (B,)
    return np.maximum(job_work.max(axis=1), total / batch.M)


def parse_brandimarte(path: str):
    """Parse a Brandimarte ``mk*`` FJSP file.

    Returns ``(J, M, jobs)`` where ``jobs[j]`` is a list of operations and each
    operation is a list of ``(machine_id, proc_time)`` eligible pairs
    (machine ids 0-indexed).
    """
    with open(path) as f:
        tokens = f.read().split()
    it = iter(tokens)
    J = int(next(it))
    M = int(next(it))
    _ = next(it)  # avg machines/op (unused)
    jobs = []
    for _j in range(J):
        n_ops = int(next(it))
        ops = []
        for _o in range(n_ops):
            n_elig = int(next(it))
            pairs = []
            for _e in range(n_elig):
                m = int(next(it)) - 1
                t = int(next(it))
                pairs.append((m, t))
            ops.append(pairs)
        jobs.append(ops)
    return J, M, jobs


def write_brandimarte(path: str, batch: FJSPBatch, idx: int = 0) -> None:
    """Write instance ``idx`` of a batch to the Brandimarte ``mk*`` text format."""
    J, O, M = batch.J, batch.O, batch.M
    oc = batch.op_count[idx] if batch.op_count is not None else np.full(J, O)
    lines = []
    total_pairs, total_ops = 0, 0
    body = []
    for j in range(J):
        row = [str(int(oc[j]))]
        for o in range(int(oc[j])):
            ms = np.nonzero(batch.elig[idx, j, o])[0]
            row.append(str(len(ms)))
            for m in ms:
                row.append(f"{m + 1} {int(batch.proc[idx, j, o, m])}")
            total_pairs += len(ms)
            total_ops += 1
        body.append(" ".join(row))
    avg = total_pairs / max(total_ops, 1)
    lines.append(f"{J} {M} {avg:.3g}")
    lines.extend(body)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def brandimarte_to_arrays(J: int, M: int, jobs) -> FJSPBatch:
    """Convert parsed Brandimarte jobs to padded (1, J, Omax, M) arrays."""
    O = max(len(ops) for ops in jobs)
    elig = np.zeros((1, J, O, M), dtype=bool)
    proc = np.zeros((1, J, O, M), dtype=np.int64)
    op_count = np.zeros((1, J), dtype=np.int64)
    for j, ops in enumerate(jobs):
        op_count[0, j] = len(ops)
        for o, pairs in enumerate(ops):
            for (m, t) in pairs:
                elig[0, j, o, m] = True
                proc[0, j, o, m] = t
    return FJSPBatch(elig=elig, proc=proc, J=J, O=O, M=M, op_count=op_count)

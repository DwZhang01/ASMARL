#!/usr/bin/env python3
"""Pack recorded AS-MARL pursuit-evasion NPZ trajectories into compact gzipped
binary bundles for the static browser-based Replay Explorer.

Graphs and trajectories are stored separately so metropolitan episodes that
share the same street network (e.g., Nagoya's 106,998-vertex road graph) only
download the geometry once.

Binary formats (little-endian):

  Graph (.graph.bin.gz) — header 24 bytes:
    0..4   magic       b"ASMG"
    4..8   version     uint32 = 1
    8..12  n_vertices  uint32
    12..16 n_edges     uint32
    16..20 aspect_w    float32 (normalized width in (0, 1])
    20..24 aspect_h    float32 (normalized height in (0, 1])
  Body:
    xy_q           uint16[n_vertices * 2]  quantized (x, y) in [0, 65535],
                                           preserving aspect ratio, Y top-down
    u_delta        uint32[n_edges]         delta-encoded sorted edge source
    v_rel          int32[n_edges]          v[i] - v[i-1] if u[i]==u[i-1] else v[i]

  Trajectory (.traj.bin.gz) — header 24 bytes:
    0..4   magic       b"ASMT"
    4..8   version     uint32 = 1
    8..12  n_frames    uint32
    12..16 n_pursuers  uint32
    16..20 n_evaders   uint32
    20..24 total_steps uint32
  Body:
    frame_steps    uint16[n_frames]            exact simulation step per frame
    capture_frame  int16[n_evaders]            first frame index captured (-1 if never)
    capture_step   int16[n_evaders]            exact simulation step captured (-1 if never)
    P_deltas       int32[n_pursuers * n_frames] agent-major delta-encoded vertices
    E_deltas       int32[n_evaders * n_frames]  agent-major delta-encoded vertices
                                               (zeroed after capture_frame[j])

Usage:
    python3 tools/pack_web_replays.py \
        --strips /path/to/results/revision_20261215/strips \
        --out website/data
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

# Canonical recorded episodes matching experiments/real_networks/render_replay_gifs.py
EPISODES = [
    {
        "id": "nagoya_1000v1000",
        "source": "nagoya_1000v1000.npz",
        "graph_key": "nagoya",
        "label": "Nagoya · 1000v1000",
        "short_label": "Nagoya 1000v1000",
        "city": "Nagoya",
        "scale_tier": "Metropolitan (107k)",
        "trained_against": "Flee (3v5, Small OSM)",
        "test_opponent": "Flee",
        "model": "AS-MAT (enc-dec)",
        "seed": "seed 0",
        "preferred_stride": 1,
        "summary": "Local clusters sweep nearby evaders first, then global distance features pull squads across 106,998 vertices toward distant survivors—clearing all 1,000 targets in 288 steps with the exact 3v5-trained weights.",
    },
    {
        "id": "florence_3v5",
        "source": "florence_vor/s99_r12345_e13.npz",
        "graph_key": "florence",
        "label": "Florence · 3v5",
        "short_label": "Florence 3v5",
        "city": "Florence",
        "scale_tier": "Large (6.1k)",
        "trained_against": "Voronoi (3v5, Small OSM)",
        "test_opponent": "Voronoi",
        "model": "AS-MAT (enc-dec)",
        "seed": "seed 99",
        "preferred_stride": 1,
        "summary": "Against the cycle-preserving Voronoi evader, three pursuers eliminate isolated targets first and then coordinate to seal escape cycles across Florence's unseen 6,109-vertex road graph.",
    },
    {
        "id": "christchurch_50v50",
        "source": "christchurch_50v50.npz",
        "graph_key": "christchurch",
        "label": "Christchurch · 50v50",
        "short_label": "Christchurch 50v50",
        "city": "Christchurch",
        "scale_tier": "Large (5.2k)",
        "trained_against": "Flee (3v5, Small OSM)",
        "test_opponent": "Flee",
        "model": "AS-MAT (enc-dec)",
        "seed": "seed 0",
        "preferred_stride": 1,
        "summary": "Fifty pursuers deployed zero-shot from 3v5 training disperse seamlessly across Christchurch's 5,178-vertex grid and capture all 50 fleeing evaders in just 118 steps.",
    },
    {
        "id": "nagoya_100v100",
        "source": "nagoya_100v100.npz",
        "graph_key": "nagoya",
        "label": "Nagoya · 100v100",
        "short_label": "Nagoya 100v100",
        "city": "Nagoya",
        "scale_tier": "Metropolitan (107k)",
        "trained_against": "Flee (3v5, Small OSM)",
        "test_opponent": "Flee",
        "model": "AS-MAT (enc-dec)",
        "seed": "seed 0",
        "preferred_stride": 1,
        "summary": "A sparser 100v100 hunt across the full 106,998-vertex Nagoya road network (reusing the cached city graph). Coordinated pincer sweeps close down long arterial escapes in 579 steps.",
    },
    {
        "id": "nagoya_300v3000",
        "source": "nagoya_300v3000.npz",
        "graph_key": "nagoya",
        "label": "Nagoya · 300v3000",
        "short_label": "Nagoya 300v3000",
        "city": "Nagoya",
        "scale_tier": "Metropolitan (107k)",
        "trained_against": "Flee (3v5, Small OSM)",
        "test_opponent": "Flee",
        "model": "AS-MAT (enc-dec)",
        "seed": "seed 0",
        "preferred_stride": 1,
        "max_traj_gz_bytes": 800 * 1024,
        "fallback_stride": 2,
        "summary": "Outnumbered 1-to-10 against 3,000 simultaneous evaders on Nagoya's 106,998-vertex network, 300 pursuers clear waves of evaders continuously and reach 3,000/3,000 captures in 1,015 steps.",
    },
]


def normalize_xy(xy: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Normalize coordinates preserving aspect ratio, Y top-down, into [0, 65535]."""
    mins = xy.min(axis=0)
    maxs = xy.max(axis=0)
    span = maxs - mins
    max_span = float(span.max())
    if max_span <= 0:
        max_span = 1.0
    aspect_w = float(span[0] / max_span)
    aspect_h = float(span[1] / max_span)
    x_norm = (xy[:, 0] - mins[0]) / max_span
    # Flip Y so north is at the top of screen space (0 = north, aspect_h = south)
    y_norm = (maxs[1] - xy[:, 1]) / max_span
    # Scale into uint16 while preserving exact aspect ratio when mapped back by (w, h)
    scale_x = 65535.0 / aspect_w if aspect_w > 0 else 0.0
    scale_y = 65535.0 / aspect_h if aspect_h > 0 else 0.0
    qx = np.rint(np.clip(x_norm * scale_x, 0, 65535)).astype(np.uint16)
    qy = np.rint(np.clip(y_norm * scale_y, 0, 65535)).astype(np.uint16)
    xy_q = np.stack([qx, qy], axis=1)
    return xy_q, aspect_w, aspect_h


def pack_graph(xy: np.ndarray, edges: np.ndarray, out_path: Path) -> tuple[int, int, str]:
    """Write ASMG gzipped binary graph file and return (n_vertices, n_edges, sha256)."""
    xy_q, aspect_w, aspect_h = normalize_xy(xy)
    n_vertices = int(xy.shape[0])

    # Canonicalize undirected edges: u <= v, drop self-loops/dupes, sort lexicographically
    u = np.minimum(edges[:, 0], edges[:, 1]).astype(np.uint32)
    v = np.maximum(edges[:, 0], edges[:, 1]).astype(np.uint32)
    valid = u != v
    u, v = u[valid], v[valid]
    order = np.lexsort((v, u))
    u, v = u[order], v[order]
    # Remove duplicate edges if any
    if len(u) > 1:
        uniq = np.ones(len(u), dtype=bool)
        uniq[1:] = (u[1:] != u[:-1]) | (v[1:] != v[:-1])
        u, v = u[uniq], v[uniq]
    n_edges = int(len(u))

    u_delta = np.empty(n_edges, dtype=np.uint32)
    v_rel = np.empty(n_edges, dtype=np.int32)
    if n_edges > 0:
        u_delta[0] = u[0]
        u_delta[1:] = u[1:] - u[:-1]
        v_rel[0] = int(v[0])
        same_u = u[1:] == u[:-1]
        v_rel[1:] = np.where(same_u, v[1:].astype(np.int64) - v[:-1].astype(np.int64), v[1:].astype(np.int64)).astype(np.int32)

    header = struct.pack("<4sIIIff", b"ASMG", 1, n_vertices, n_edges, aspect_w, aspect_h)
    payload = header + xy_q.astype("<u2").tobytes() + u_delta.astype("<u4").tobytes() + v_rel.astype("<i4").tobytes()
    compressed = gzip.compress(payload, compresslevel=9, mtime=0)
    out_path.write_bytes(compressed)

    # Round-trip verification
    raw = gzip.decompress(compressed)
    magic, ver, nv, ne, aw, ah = struct.unpack("<4sIIIff", raw[:24])
    assert magic == b"ASMG" and ver == 1 and nv == n_vertices and ne == n_edges
    off = 24
    xy_r = np.frombuffer(raw, dtype="<u2", count=nv * 2, offset=off).reshape(nv, 2)
    off += nv * 4
    ud_r = np.frombuffer(raw, dtype="<u4", count=ne, offset=off)
    off += ne * 4
    vr_r = np.frombuffer(raw, dtype="<i4", count=ne, offset=off)
    assert np.array_equal(xy_r, xy_q)
    u_r = np.cumsum(ud_r, dtype=np.uint64).astype(np.uint32)
    v_r = np.empty(ne, dtype=np.uint32)
    if ne > 0:
        prev_v = 0
        for i in range(ne):
            if i > 0 and ud_r[i] == 0:
                prev_v = prev_v + int(vr_r[i])
            else:
                prev_v = int(vr_r[i])
            v_r[i] = prev_v
    assert np.array_equal(u_r, u) and np.array_equal(v_r, v)

    digest = hashlib.sha256(xy.tobytes() + edges.tobytes()).hexdigest()[:16]
    return n_vertices, n_edges, digest


def encode_trajectory_bytes(
    P: np.ndarray, E: np.ndarray, C: np.ndarray, length: int, stride: int
) -> tuple[bytes, np.ndarray, np.ndarray, np.ndarray]:
    """Encode an episode slice into raw ASMT bytes."""
    steps = list(range(0, length, stride))
    if not steps or steps[-1] != length:
        steps.append(length)
    frame_steps = np.asarray(steps, dtype=np.uint16)
    n_frames = len(frame_steps)
    n_p = int(P.shape[1])
    n_e = int(E.shape[1])

    # Exact simulation step of first capture (from full C)
    capture_step = np.full(n_e, -1, dtype=np.int16)
    for j in range(n_e):
        idx = np.flatnonzero(C[: length + 1, j])
        if len(idx) > 0:
            capture_step[j] = int(idx[0])

    # First frame index where C[frame_steps[f], j] is True
    C_f = C[frame_steps]
    capture_frame = np.full(n_e, -1, dtype=np.int16)
    for j in range(n_e):
        idx = np.flatnonzero(C_f[:, j])
        if len(idx) > 0:
            capture_frame[j] = int(idx[0])

    P_f = P[frame_steps].astype(np.int32)  # (n_frames, n_p)
    E_f = E[frame_steps].astype(np.int32).copy()  # (n_frames, n_e)

    # Zero out post-capture motion for evaders so deltas stay 0 (higher gzip ratio)
    for j in range(n_e):
        cf = int(capture_frame[j])
        if 0 <= cf < n_frames - 1:
            E_f[cf + 1 :, j] = E_f[cf, j]

    # Agent-major delta encoding: (n_agents, n_frames)
    P_am = P_f.T.copy()
    P_d = np.empty_like(P_am)
    P_d[:, 0] = P_am[:, 0]
    P_d[:, 1:] = P_am[:, 1:] - P_am[:, :-1]

    E_am = E_f.T.copy()
    E_d = np.empty_like(E_am)
    E_d[:, 0] = E_am[:, 0]
    E_d[:, 1:] = E_am[:, 1:] - E_am[:, :-1]

    header = struct.pack("<4sIIIII", b"ASMT", 1, n_frames, n_p, n_e, length)
    payload = (
        header
        + frame_steps.astype("<u2").tobytes()
        + capture_frame.astype("<i2").tobytes()
        + capture_step.astype("<i2").tobytes()
        + P_d.astype("<i4").tobytes()
        + E_d.astype("<i4").tobytes()
    )
    return payload, frame_steps, capture_frame, capture_step


def verify_trajectory(raw: bytes, P: np.ndarray, E: np.ndarray, length: int) -> None:
    magic, ver, nf, np_, ne_, total_s = struct.unpack("<4sIIIII", raw[:24])
    assert magic == b"ASMT" and ver == 1 and total_s == length
    off = 24
    fsteps = np.frombuffer(raw, dtype="<u2", count=nf, offset=off)
    off += nf * 2
    cap_f = np.frombuffer(raw, dtype="<i2", count=ne_, offset=off)
    off += ne_ * 2
    off += ne_ * 2  # capture_step
    P_d = np.frombuffer(raw, dtype="<i4", count=np_ * nf, offset=off).reshape(np_, nf)
    off += np_ * nf * 4
    E_d = np.frombuffer(raw, dtype="<i4", count=ne_ * nf, offset=off).reshape(ne_, nf)

    P_rec = np.cumsum(P_d, axis=1).T
    assert np.array_equal(P_rec, P[fsteps]), "Pursuer trajectory round-trip mismatch!"
    E_rec = np.cumsum(E_d, axis=1).T
    # Check active frames up through capture_frame match original exactly
    for j in range(ne_):
        cf = int(cap_f[j])
        end = (cf + 1) if cf >= 0 else nf
        assert np.array_equal(E_rec[:end, j], E[fsteps[:end], j]), f"Evader {j} mismatch!"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strips", type=Path, required=True, help="Path to results/revision_20261215/strips")
    parser.add_argument("--out", type=Path, default=Path("website/data"), help="Output directory for bundles")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    written_graphs: dict[str, dict] = {}
    manifest_episodes: list[dict] = []

    for spec in EPISODES:
        src = args.strips / spec["source"]
        if not src.exists():
            raise FileNotFoundError(f"Missing episode NPZ: {src}")
        with np.load(src, allow_pickle=False) as d:
            xy = d["xy"]
            edges = d["edges"]
            P, E, C = d["P"], d["E"], d["C"]
            length = int(d["length"])
            meta = json.loads(str(d["meta"]))

        gkey = spec["graph_key"]
        gfile = f"{gkey}.graph.bin.gz"
        gpath = args.out / gfile
        if gkey not in written_graphs:
            nv, ne, digest = pack_graph(xy, edges, gpath)
            written_graphs[gkey] = {
                "file": gfile,
                "n_vertices": nv,
                "n_edges": ne,
                "bytes": gpath.stat().st_size,
                "digest": digest,
            }
            print(f"[graph] {gfile}: {nv:,} vertices, {ne:,} edges -> {gpath.stat().st_size / 1024:.1f} KB")
        else:
            digest = hashlib.sha256(xy.tobytes() + edges.tobytes()).hexdigest()[:16]
            assert digest == written_graphs[gkey]["digest"], f"Graph hash mismatch for {spec['id']}"

        stride = int(spec["preferred_stride"])
        raw, fsteps, cap_f, cap_s = encode_trajectory_bytes(P, E, C, length, stride)
        gz = gzip.compress(raw, compresslevel=9, mtime=0)
        max_gz = spec.get("max_traj_gz_bytes")
        if max_gz is not None and len(gz) > max_gz:
            stride = int(spec.get("fallback_stride", 2))
            raw, fsteps, cap_f, cap_s = encode_trajectory_bytes(P, E, C, length, stride)
            gz = gzip.compress(raw, compresslevel=9, mtime=0)

        verify_trajectory(gzip.decompress(gz), P, E, length)
        tfile = f"{spec['id']}.traj.bin.gz"
        tpath = args.out / tfile
        tpath.write_bytes(gz)

        n_p, n_e = int(P.shape[1]), int(E.shape[1])
        captured_total = int((cap_s >= 0).sum())
        assert captured_total == n_e, f"Expected all captured in {spec['id']}, got {captured_total}/{n_e}"

        # Build compact capture curve summary (<= 160 points) for fast UI preview
        cum_cap = np.zeros(length + 1, dtype=np.int32)
        for s in cap_s:
            if s >= 0:
                cum_cap[int(s) :] += 1
        curve_steps = np.unique(np.rint(np.linspace(0, length, min(length + 1, 140))).astype(int))
        curve = [[int(t), int(cum_cap[t])] for t in curve_steps]

        print(
            f"[traj]  {tfile}: {len(fsteps)} frames (stride={stride}, steps={length}), "
            f"{n_p}v{n_e}, captured={captured_total}/{n_e} -> {len(gz) / 1024:.1f} KB"
        )

        manifest_episodes.append(
            {
                "id": spec["id"],
                "label": spec["label"],
                "short_label": spec["short_label"],
                "city": spec["city"],
                "scale_tier": spec["scale_tier"],
                "graph_key": gkey,
                "graph_file": gfile,
                "traj_file": tfile,
                "n_vertices": written_graphs[gkey]["n_vertices"],
                "n_edges": written_graphs[gkey]["n_edges"],
                "n_pursuers": n_p,
                "n_evaders": n_e,
                "total_steps": length,
                "n_frames": len(fsteps),
                "stride": stride,
                "captured_total": captured_total,
                "model": spec["model"],
                "trained_against": spec["trained_against"],
                "test_opponent": spec["test_opponent"],
                "seed": spec["seed"],
                "episode_index": int(meta.get("episode", 0)),
                "traj_bytes": len(gz),
                "graph_bytes": written_graphs[gkey]["bytes"],
                "summary": spec["summary"],
                "capture_curve": curve,
            }
        )

    manifest = {
        "version": 1,
        "attribution": "Map data © OpenStreetMap contributors (ODbL 1.0)",
        "graphs": written_graphs,
        "episodes": manifest_episodes,
    }
    mpath = args.out / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    total_kb = sum(p.stat().st_size for p in args.out.iterdir() if p.is_file()) / 1024
    print(f"[done]  wrote {mpath}; total {args.out}: {total_kb:.1f} KB ({total_kb / 1024:.2f} MB)")


if __name__ == "__main__":
    main()

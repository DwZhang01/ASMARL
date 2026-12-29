"""Animate cached AS-MAT (enc-dec) trajectories from render_strips_v3.

Extract the paper results archive at the repository root, then run

    python -m experiments.real_networks.render_replay_gifs

The NPZs include the street graph, coordinates, every agent position, and
the capture mask. Drawing a replay needs neither a checkpoint nor a GPU.
Use --stride 1 to display every recorded step at 20 fps. Even when sampling
frames, the lines follow the original graph hops between snapshots.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Paths relative to the strips directory and step interval between GIF frames.
REPLAYS = {
    "nagoya_100v100": ("nagoya_100v100.npz", 1),
    "nagoya_1000v1000": ("nagoya_1000v1000.npz", 1),
    "nagoya_300v3000": ("nagoya_300v3000.npz", 1),
    "christchurch_50v50": ("christchurch_50v50.npz", 1),
    "florence_3v5": ("florence_vor/s99_r12345_e13.npz", 1),
}

WIDTH, MAP_TOP, HEIGHT = 704, 85, 868
INK, MUTED = "#11243B", "#485C71"
BLUE, RED, CROSS = "#085FC9", "#DA2B20", "#708093"
PAST_BLUE, PAST_RED = "#75ABDE", "#F3A59C"


@lru_cache(None)
def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name
    return ImageFont.truetype(str(path), size)


def dot(draw, x, y, radius, color):
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)


def cross(draw, x, y, r, width=1):
    draw.line((x - r, y - r, x + r, y + r), fill=CROSS, width=width)
    draw.line((x - r, y + r, x + r, y - r), fill=CROSS, width=width)


def background(xy, edges, city, opponent, n_p, n_e):
    """Draw the OpenStreetMap roads once, retaining the projected aspect ratio."""
    pad = 16
    side = WIDTH - 2 * pad
    center = (xy.min(axis=0) + xy.max(axis=0)) / 2
    pixels = (xy - center) * (side / np.ptp(xy, axis=0).max()) * (1, -1)
    pixels += [WIDTH / 2, WIDTH / 2]
    # Supersample streets because many sections are less than a pixel wide.
    roads = Image.new("L", (3 * WIDTH, 3 * WIDTH), 255)
    road_pen = ImageDraw.Draw(roads)
    road_width = 2 if len(xy) > 20_000 else 3
    for segment in np.rint(3 * pixels[edges]).astype(int).reshape(-1, 4).tolist():
        road_pen.line(segment, fill=207, width=road_width)
    roads = roads.resize((WIDTH, WIDTH), Image.Resampling.LANCZOS)

    bg = Image.new("RGB", (WIDTH, HEIGHT), "white")
    bg.paste(roads, (0, MAP_TOP))
    draw = ImageDraw.Draw(bg)
    draw.text((16, 32), city, font=font(29, True), anchor="lm", fill=INK)
    draw.text((17, 62), f"{len(xy):,} vertices", font=font(18), anchor="lm", fill=MUTED)
    right = WIDTH - 16
    for count, name, color in [(n_e, "evaders", RED), (n_p, "pursuers", BLUE)]:
        label = f"{count:,} {name}"
        draw.text((right, 32), label, font=font(20, True), anchor="rm", fill=INK)
        right -= round(draw.textlength(label, font=font(20, True))) + 15
        dot(draw, right, 32, 6, color)
        right -= 27
    draw.text((WIDTH - 16, 62), f"AS-MAT (enc-dec) vs. {opponent}",
              font=font(18), anchor="rm", fill=MUTED)
    draw.text((WIDTH // 2, HEIGHT - 17),
              "© OpenStreetMap contributors  ·  openstreetmap.org/copyright",
              font=font(14), fill=MUTED, anchor="mm")
    return bg, np.rint(pixels + [0, MAP_TOP]).astype(int)


def snapshot(bg, xy, P, E, C, t, stride):
    """Use the blue/red markers and crosses of the manuscript strips."""
    frame = bg.copy()
    draw = ImageDraw.Draw(frame)
    n_p, n_e = P.shape[1], E.shape[1]
    r = 6 if n_p < 10 else 4 if n_p <= 100 else 2
    tail = max(stride, 22 if n_p < 10 else 10 if n_p <= 100 else 5)
    active = ~C[t]
    for positions, color in [(P, PAST_BLUE), (E, PAST_RED)]:
        paths = positions[max(t - tail, 0):t + 1]
        if positions is E:
            paths = paths[:, active]
        for path in xy[paths.T].reshape(paths.shape[1], 2 * len(paths)).tolist():
            draw.line(path, fill=color, width=2 if n_p < 10 else 1)
    for x, y in xy[E[t, C[t]]].tolist():
        cross(draw, x, y, r, 2 if n_e < 100 else 1)
    for x, y in xy[P[t]].tolist():
        dot(draw, x, y, r, BLUE)
    for x, y in xy[E[t, active]].tolist():
        dot(draw, x, y, r, RED)

    captured = int(C[t].sum())
    y = MAP_TOP + WIDTH + 17
    draw.text((16, y), f"Step {t:,} / {len(P) - 1:,}", font=font(20, True),
              anchor="lm", fill=INK)
    label = f"{captured:,} / {n_e:,} captured"
    draw.text((WIDTH - 16, y), label, font=font(20, True), anchor="rm", fill=INK)
    cross(draw, WIDTH - 32 - round(draw.textlength(label, font=font(20, True))), y, 5, 3)
    draw.rectangle((16, y + 21, WIDTH - 16, y + 26), fill="#E3E8EC")
    if captured:
        draw.rectangle((16, y + 21, 16 + round((WIDTH - 32) * captured / n_e), y + 26),
                       fill=BLUE)
    return frame


def render(source, output, stride, fps=40):
    with np.load(source, allow_pickle=False) as d:
        P, E, C = d["P"], d["E"], d["C"]
        meta, length = json.loads(str(d["meta"])), int(d["length"])
        city = meta["city"] if "city" in meta else Path(meta["graph"]).stem
        opponent = {"flee": "Flee", "core_spread": "Voronoi"}[meta["evader"]]
        bg, xy = background(d["xy"], d["edges"], city.title(), opponent, P.shape[1], E.shape[1])

    steps = list(range(0, length, stride)) + [length]
    # A shared palette keeps unchanged roads stable, so GIF delta compression
    # need only encode moving agents and changing counters in later frames.
    palette = bg.quantize(colors=40)
    colors = (INK, MUTED, CROSS, BLUE, RED, PAST_BLUE, PAST_RED, "#FFFFFF", "#E3E8EC")
    extra = bytes.fromhex("".join(c[1:] for c in colors))
    palette.putpalette(bytes(palette.getpalette()) + extra)

    def frames():
        for t in steps:
            im = snapshot(bg, xy, P, E, C, t, stride)
            yield im.quantize(palette=palette, dither=Image.Dither.NONE)

    # GIF89a stores delays in 10ms centiseconds (browsers clamp <20ms).
    # For 40 fps (25ms mean = 2x of 20 fps), alternate 20ms and 30ms frames.
    if fps == 40:
        durations = [20 if i % 2 == 0 else 30 for i in range(len(steps))]
    else:
        delay = max(20, round(1000 / fps / 10) * 10)
        durations = [delay] * len(steps)
    durations[0], durations[-1] = 700, 1300
    images = frames()
    next(images).save(output, save_all=True, append_images=images, duration=durations,
                      loop=0, optimize=True, disposal=1)
    print(f"{output} ({len(steps)} frames, stride {stride}, {fps} fps, {length} steps, "
          f"{int(C[-1].sum())}/{E.shape[1]} captured, {meta['ckpt']})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strips", type=Path, default=Path("results/revision_20261215/strips"))
    parser.add_argument("--out", type=Path, default=Path("assets/gallery/replays"))
    parser.add_argument("--stride", type=int, help="Override the interval for all replays")
    parser.add_argument("--fps", type=int, default=40, help="Playback frame rate (default: 40)")
    parser.add_argument("--clips", choices=REPLAYS, nargs="+", default=list(REPLAYS))
    args = parser.parse_args()
    if args.stride is not None and args.stride <= 0:
        parser.error("--stride must be a positive integer")
    if args.fps <= 0:
        parser.error("--fps must be a positive integer")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.clips:
        source, stride = REPLAYS[name]
        render(args.strips / source, args.out / f"{name}.gif", args.stride or stride, args.fps)


if __name__ == "__main__":
    main()

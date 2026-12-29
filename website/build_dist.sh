#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/_site}"

rm -rf "$OUT"
mkdir -p "$OUT/assets"

# Copy static website files (excluding local helper scripts)
cp -r "$ROOT/website/." "$OUT/"
rm -f "$OUT/serve_local.py" "$OUT/build_dist.sh"

# Overlay repository assets (GIF gallery, extensions, fig_architecture.png)
cp -r --update=none "$ROOT/assets/." "$OUT/assets/"

# Tell GitHub Pages not to invoke Jekyll processing
touch "$OUT/.nojekyll"

echo "Built static AS-MARL site at $OUT ($(du -sh "$OUT" | cut -f1))"

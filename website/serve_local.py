#!/usr/bin/env python3
"""Lightweight local preview server for the AS-MARL project page.

Serves `website/` at `/` and falls back to `<repo_root>/assets/` for `/assets/*`
requests so the repository's existing GIFs and figures are never duplicated in Git.

Usage:
    python3 website/serve_local.py --port 8080
"""

from __future__ import annotations

import argparse
import mimetypes
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

WEBSITE_DIR = Path(__file__).resolve().parent
REPO_ASSETS_DIR = WEBSITE_DIR.parent / "assets"

mimetypes.add_type("application/octet-stream", ".gz")
mimetypes.add_type("image/gif", ".gif")
mimetypes.add_type("image/svg+xml", ".svg")


class ProjectPageHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEBSITE_DIR), **kwargs)

    def translate_path(self, path: str) -> str:
        clean = unquote(urlsplit(path).path)
        candidate = Path(super().translate_path(path))
        if not candidate.exists() and clean.startswith("/assets/"):
            rel = clean[len("/assets/") :]
            fallback = (REPO_ASSETS_DIR / rel).resolve()
            try:
                fallback.relative_to(REPO_ASSETS_DIR.resolve())
                if fallback.exists():
                    return str(fallback)
            except ValueError:
                pass
        return str(candidate)

    def end_headers(self) -> None:
        # Ensure browsers do not silently gunzip .bin.gz via Content-Encoding
        # and always pick up local edits during previewing.
        if self.path.endswith(".html") or self.path.endswith(".js") or self.path.endswith(".css"):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), ProjectPageHandler)
    print(f"AS-MARL project page preview running at http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

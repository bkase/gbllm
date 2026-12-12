#!/usr/bin/env python3
"""Serve the local player and a small, read-only catalog of Game Boy cartridges."""
import argparse
import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = ROOT / "target/player"
WEB = {"/": ("index.html", "text/html; charset=utf-8"),
       "/style.css": ("style.css", "text/css"),
       **{f"/{name}.js": (f"{name}.js", "text/javascript")
          for name in ("player", "worker", "oracle")}}
ASSETS = {url: (HERE / "web" / name, mime) for url, (name, mime) in WEB.items()}
for ext, mime in (("js", "text/javascript"), ("wasm", "application/wasm")):
    name = f"oracle_player{'' if ext == 'js' else '_bg'}.{ext}"
    ASSETS[f"/pkg/{name}"] = OUTPUT / "pkg" / name, mime


def presets(art):
    runs = ROOT / "target/refast"
    previous = art / "recall_associative_experiments/rom"
    return {
        "Recall Fast · Orbit": art / "student_scifi_fast_refined/Pocket-Oracle-Orbit.gb",
        "Recall Fast · Refined": art / "student_scifi_fast_refined/rom.gb",
        "Recall Fast · Original": previous / "Recall-Fast.gb",
        "Recall Fast · Openings": runs / "openings/rom.gb",
        "Recall Exact": previous / "Recall-Exact.gb",
        "Recall Fast · Boost": runs / "boost/rom.gb",
        "Recall Fast · Scales": runs / "scales/rom.gb",
        "Recall Fast · Joint": runs / "joint/rom.gb",
    }


def fingerprint(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class Catalog:
    def __init__(self, fixed, directories):
        self.fixed = fixed
        self.directories = directories
        self.cache = {}

    def entries(self):
        candidates = list(self.fixed.items())
        for directory in self.directories:
            candidates.extend((file.stem, file) for file in sorted(directory.glob("*.gb")))
        current = {}
        for title, path in candidates:
            try:
                if path.is_symlink() or not path.is_file():
                    continue
                stamp = fingerprint(path)
                size = stamp[1]
                if not 32768 <= size <= 8388608 or size % 16384:
                    continue
                cached = self.cache.get(path)
                if cached and cached[0] == stamp:
                    digest = cached[1]
                else:
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    if stamp != fingerprint(path):
                        continue
                current[path] = stamp, digest
                key = hashlib.sha256(bytes(path)).hexdigest()[:16]
                yield {"id": key, "name": title, "size": size, "sha": digest}, path
            except OSError:
                continue  # A build may be replaced between listing and opening.
        self.cache = current


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        port = self.server.server_port
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            self.send_error(403)
            return
        url = urlsplit(self.path).path
        if url in ASSETS:
            file, mime = ASSETS[url]
            try:
                data = file.read_bytes()
            except OSError:
                self.send_error(404)
                return
            return self.send(data, mime)
        entries = list(self.server.catalog.entries())
        if url == "/catalog":
            return self.send(json.dumps([r for r, _ in entries]).encode(), "application/json")
        for record, file in entries:
            if url == f"/rom/{record['id']}/{record['sha']}":
                try:
                    data = file.read_bytes()
                except OSError:
                    break
                if hashlib.sha256(data).hexdigest() != record["sha"]:
                    break
                return self.send(data, "application/octet-stream")
        self.send_error(404)

    def send(self, data, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; object-src 'none'")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass  # A new cartridge or reset cancelled the previous worker.

    def log_request(self, code="-", size="-"):
        if self.path != "/catalog":
            super().log_request(code, size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path,
                        default=Path.home() / "gbllm-spark/training/artifacts")
    parser.add_argument("--watch", type=Path, action="append", default=[])
    parser.add_argument("--port", type=int, default=8741)
    parser.add_argument("--no-build", action="store_true")
    args = parser.parse_args()
    if not args.no_build:
        subprocess.run([HERE / "build.sh"], check=True)
    incoming = OUTPUT / "roms"
    incoming.mkdir(parents=True, exist_ok=True)
    paths = [incoming, ROOT / "artifacts/builds", *(p.resolve() for p in args.watch)]
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as http:
        http.catalog = Catalog(presets(args.artifacts), list(dict.fromkeys(paths)))
        print(f"Pocket Oracle at http://127.0.0.1:{http.server_port}", flush=True)
        http.serve_forever()

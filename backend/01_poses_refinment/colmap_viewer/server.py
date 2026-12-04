"""HTTP server for the COLMAP Phase 1 quality inspection viewer."""
from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import sys
import threading
from typing import Any
from urllib.parse import unquote, urlparse

_VIEWER_DIR = Path(__file__).resolve().parent
_STAGE1_DIR = _VIEWER_DIR.parent
_BACKEND_DIR = _VIEWER_DIR.parents[1]
for _p in (str(_STAGE1_DIR), str(_BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from colmap_diagnostics import parse_images_txt
from colmap_viewer.data_loader import discover_scans, load_scan_data

_THREE_DIR = (_BACKEND_DIR.parent / "web_app" / "node_modules" / "three").resolve()

_MIME_OVERRIDES = {
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


class ViewerState:
    """Thread-safe workspace index and mtime-invalidated scan cache."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = Path(workspace).resolve()
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[int, dict[str, Any]]] = {}

    def scan_map(self) -> dict[str, Path]:
        scans = discover_scans(self.workspace)
        return {scan.name: scan for scan in scans}

    def list_scans_summary(self) -> list[dict[str, Any]]:
        out = []
        for name, scan_dir in self.scan_map().items():
            manifest_path = scan_dir / "colmap_stage_manifest.json"
            if manifest_path.is_file():
                try:
                    m = json.loads(manifest_path.read_text(encoding="utf-8"))
                    reg = len(m.get("registered_image_names", []))
                    tot = len(m.get("image_names", []))
                    unreg = len(m.get("unregistered_image_names", []))
                except Exception:
                    reg, tot, unreg = 0, 0, 0
            else:
                reg = len(parse_images_txt(scan_dir / "sparse" / "0" / "images.txt"))
                tot = len(list((scan_dir / "images").iterdir()))
                unreg = max(0, tot - reg)
            out.append({
                "name": name,
                "total_frames": tot,
                "registered_count": reg,
                "unregistered_count": unreg,
            })
        return out

    def get_scan(self, scan_name: str) -> dict[str, Any] | None:
        scans = self.scan_map()
        scan_dir = scans.get(scan_name)
        if scan_dir is None:
            return None
        images_txt = scan_dir / "sparse" / "0" / "images.txt"
        mtime_ns = images_txt.stat().st_mtime_ns if images_txt.is_file() else 0
        with self._lock:
            cached = self._cache.get(scan_name)
            if cached is not None and cached[0] == mtime_ns:
                return cached[1]
        loaded = load_scan_data(scan_dir)
        with self._lock:
            self._cache[scan_name] = (mtime_ns, loaded)
        return loaded


def _guess_mime(path: Path) -> str:
    ext = path.suffix.casefold()
    if ext in _MIME_OVERRIDES:
        return _MIME_OVERRIDES[ext]
    mime, _ = mimetypes.guess_type(str(path))
    return mime or "application/octet-stream"


def make_handler(state: ViewerState):
    """Build HTTP request handler bound to a ViewerState instance."""

    class ColmapViewerHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
            return

        def _send_bytes(
            self,
            payload: bytes,
            content_type: str,
            status: HTTPStatus = HTTPStatus.OK,
            cache_control: str = "no-cache",
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", cache_control)
            self.end_headers()
            self.wfile.write(payload)

        def _send_json(self, obj: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(obj).encode("utf-8")
            self._send_bytes(body, "application/json; charset=utf-8", status=status)

        def _send_file(self, path: Path, cache_control: str = "no-cache") -> None:
            if not path.is_file():
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                return
            data = path.read_bytes()
            self._send_bytes(data, _guess_mime(path), cache_control=cache_control)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = unquote(parsed.path)

            if path == "/" or path == "/index.html":
                self._send_file(_VIEWER_DIR / "index.html")
                return

            if path.startswith("/static/"):
                rel = path.removeprefix("/static/")
                candidate = (_VIEWER_DIR / rel).resolve()
                if not candidate.is_relative_to(_VIEWER_DIR):
                    self._send_json({"error": "Forbidden"}, status=HTTPStatus.FORBIDDEN)
                    return
                self._send_file(candidate)
                return

            if path.startswith("/three/"):
                rel = path.removeprefix("/three/")
                candidate = (_THREE_DIR / rel).resolve()
                if not candidate.is_relative_to(_THREE_DIR):
                    self._send_json({"error": "Forbidden"}, status=HTTPStatus.FORBIDDEN)
                    return
                self._send_file(candidate, cache_control="public, max-age=86400")
                return

            if path == "/api/scans":
                self._send_json({"scans": state.list_scans_summary()})
                return

            if path.startswith("/api/scan/"):
                parts = path.removeprefix("/api/scan/").split("/")
                if not parts or not parts[0]:
                    self._send_json({"error": "Missing scan name"}, status=HTTPStatus.BAD_REQUEST)
                    return
                scan_name = parts[0]
                loaded = state.get_scan(scan_name)
                if loaded is None:
                    self._send_json({"error": f"Unknown scan: {scan_name}"}, status=HTTPStatus.NOT_FOUND)
                    return
                if len(parts) == 1:
                    self._send_json(loaded["metadata"])
                    return
                if len(parts) == 2 and parts[1] == "points.bin":
                    self._send_bytes(loaded["points_bin"], "application/octet-stream")
                    return
                if len(parts) == 2 and parts[1] == "obs.bin":
                    self._send_bytes(loaded["obs_bin"], "application/octet-stream")
                    return
                self._send_json({"error": "Unknown endpoint"}, status=HTTPStatus.NOT_FOUND)
                return

            if path.startswith("/api/image/"):
                parts = path.removeprefix("/api/image/").split("/", 1)
                if len(parts) != 2 or not parts[0] or not parts[1]:
                    self._send_json({"error": "Bad image request"}, status=HTTPStatus.BAD_REQUEST)
                    return
                scan_name, filename = parts
                loaded = state.get_scan(scan_name)
                if loaded is None:
                    self._send_json({"error": f"Unknown scan: {scan_name}"}, status=HTTPStatus.NOT_FOUND)
                    return
                images_dir = loaded["images_dir"]
                candidate = (images_dir / filename).resolve()
                if not candidate.is_relative_to(images_dir) or candidate.parent != images_dir:
                    self._send_json({"error": "Forbidden"}, status=HTTPStatus.FORBIDDEN)
                    return
                self._send_file(candidate, cache_control="public, max-age=3600")
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    return ColmapViewerHandler


def create_server(workspace: Path, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer instance."""
    ThreadingHTTPServer.allow_reuse_address = True
    state = ViewerState(workspace)
    return ThreadingHTTPServer((host, port), make_handler(state))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="COLMAP Phase 1 Quality Inspection Viewer Server")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=_BACKEND_DIR / "current_scene",
        help="Path to scan directory or multi-scan workspace",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)

    server = create_server(args.workspace, host=args.host, port=args.port)
    scans = discover_scans(args.workspace)
    print(f"[colmap_viewer] Serving {len(scans)} scan(s) from {args.workspace.resolve()}")
    print(f"[colmap_viewer] Open http://{args.host}:{args.port}/?scan={scans[0].name if scans else ''}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

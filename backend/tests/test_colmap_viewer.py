"""Tests for the COLMAP Phase 1 Quality Inspection Viewer."""
from __future__ import annotations

import json
import struct
import sys
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pytest

_BACKEND_DIR = Path(__file__).resolve().parents[1]
_STAGE1_DIR = _BACKEND_DIR / "01_poses_refinment"
for _p in (str(_STAGE1_DIR), str(_BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from colmap_viewer.data_loader import (
    compute_neighbor_indices,
    discover_scans,
    load_scan_data,
)
from colmap_viewer.server import create_server


def test_compute_neighbor_indices_registered_only():
    flags = [True, True, True, True]
    assert compute_neighbor_indices(flags, 0) == ([], [1])
    assert compute_neighbor_indices(flags, 1) == ([0], [2])
    assert compute_neighbor_indices(flags, 3) == ([2], [])


def test_compute_neighbor_indices_through_unregistered():
    # idx:   0     1      2      3     4      5     6
    flags = [True, False, False, True, False, True, False]

    # Selecting idx 3 (reg): backward includes 2 (unreg), 1 (unreg), 0 (reg); forward includes 4 (unreg), 5 (reg)
    assert compute_neighbor_indices(flags, 3) == ([2, 1, 0], [4, 5])

    # Selecting idx 1 (unreg): backward includes 0 (reg); forward includes 2 (unreg), 3 (reg)
    assert compute_neighbor_indices(flags, 1) == ([0], [2, 3])

    # Selecting idx 5 (reg): backward includes 4 (unreg), 3 (reg); forward stops at boundary [6] (unreg)
    assert compute_neighbor_indices(flags, 5) == ([4, 3], [6])


def test_discover_and_load_scan1():
    workspace = _BACKEND_DIR / "current_scene"
    scans = discover_scans(workspace)
    scan_names = [p.name for p in scans]
    assert "scan_1" in scan_names

    scan1_dir = workspace / "scan_1"
    loaded = load_scan_data(scan1_dir)
    meta = loaded["metadata"]

    assert meta["scan"] == "scan_1"
    assert meta["total_frames"] == 222
    assert 150 <= meta["registered_count"] <= meta["total_frames"]
    assert meta["registered_count"] + meta["unregistered_count"] == meta["total_frames"]
    assert meta["points3d_count"] > 1000

    frames = meta["frames"]
    by_name = {f["name"]: f for f in frames}
    unreg_frame = next((f for f in frames if not f["registered"]), None)
    if unreg_frame is not None:
        assert unreg_frame["pose_source"] in {"arcore_local_fit", "interpolated"}
        pose_unreg = np.asarray(unreg_frame["pose_c2w"]).reshape(4, 4)
        assert np.isfinite(pose_unreg).all()

    # Verify points_bin layout and coordinate alignment: observed 3D points must lie in +Z of OpenCV c2w
    pts_buf = loaded["points_bin"]
    m_count = struct.unpack_from("<I", pts_buf, 0)[0]
    assert m_count == meta["points3d_count"]
    xyz = np.frombuffer(pts_buf, dtype="<f4", count=m_count * 3, offset=4).reshape(m_count, 3)

    obs_buf = loaded["obs_bin"]
    n_frames = struct.unpack_from("<I", obs_buf, 0)[0]
    assert n_frames == 222
    offsets = np.frombuffer(obs_buf, dtype="<u4", count=n_frames + 1, offset=4)
    total_obs = int(offsets[-1])
    pidx_offset = 4 + (n_frames + 1) * 4
    obs_pidx = np.frombuffer(obs_buf, dtype="<u4", count=total_obs, offset=pidx_offset)

    # Check first and middle registered frames in OpenCV c2w frame (+Z forward)
    reg_names = [f["name"] for f in frames if f["registered"]]
    for sample_name in (reg_names[0], reg_names[len(reg_names) // 2]):
        f_idx = by_name[sample_name]["index"]
        f_pidx = obs_pidx[offsets[f_idx] : offsets[f_idx + 1]]
        assert len(f_pidx) >= 25
        pts_world = xyz[f_pidx]
        c2w = np.asarray(by_name[sample_name]["pose_c2w"]).reshape(4, 4)
        R_c2w = c2w[:3, :3]
        t_c2w = c2w[:3, 3]
        pts_cam = (pts_world - t_c2w) @ R_c2w  # R_w2c @ (p_w - t_c2w) since R_w2c = R_c2w.T
        frac_in_front = float(np.mean(pts_cam[:, 2] > 0.05))
        assert frac_in_front > 0.99, f"{sample_name} had only {frac_in_front:.3f} points in front (+Z)"


def test_http_server_endpoints():
    workspace = _BACKEND_DIR / "current_scene"
    server = create_server(workspace, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/") as r:
            assert r.status == 200
            html = r.read().decode("utf-8")
            assert "COLMAP Phase 1 Inspector" in html

        with urllib.request.urlopen(f"{base}/three/build/three.module.js") as r:
            assert r.status == 200
            assert "javascript" in r.headers.get("Content-Type", "")

        with urllib.request.urlopen(f"{base}/api/scans") as r:
            assert r.status == 200
            scans_payload = json.loads(r.read().decode("utf-8"))
            assert any(s["name"] == "scan_1" for s in scans_payload["scans"])

        with urllib.request.urlopen(f"{base}/api/scan/scan_1") as r:
            assert r.status == 200
            meta = json.loads(r.read().decode("utf-8"))
            assert meta["total_frames"] == 222
            assert 150 <= meta["registered_count"] <= meta["total_frames"]

        with urllib.request.urlopen(f"{base}/api/scan/scan_1/points.bin") as r:
            assert r.status == 200
            pts_bytes = r.read()
            m = struct.unpack_from("<I", pts_bytes, 0)[0]
            assert m == meta["points3d_count"]
            assert len(pts_bytes) == 4 + m * (12 + 4 + 3)

        with urllib.request.urlopen(f"{base}/api/scan/scan_1/obs.bin") as r:
            assert r.status == 200
            obs_bytes = r.read()
            n_frames = struct.unpack_from("<I", obs_bytes, 0)[0]
            assert n_frames == 222

        with urllib.request.urlopen(f"{base}/api/image/scan_1/frame_00000.jpg") as r:
            assert r.status == 200
            assert r.headers.get("Content-Type") == "image/jpeg"
            assert len(r.read()) > 1000
    finally:
        server.shutdown()
        server.server_close()

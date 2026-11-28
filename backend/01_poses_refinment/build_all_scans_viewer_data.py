#!/usr/bin/env python3
"""Build viewer data JSON files for all scans in current_scene."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
import numpy as np
import open3d as o3d


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    return np.array([
        [1 - 2 * qvec[2]**2 - 2 * qvec[3]**2,
         2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
         2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2]],
        [2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
         1 - 2 * qvec[1]**2 - 2 * qvec[3]**2,
         2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1]],
        [2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
         2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
         1 - 2 * qvec[1]**2 - 2 * qvec[2]**2]])


def make_frustum(c2w: np.ndarray, scale: float = 0.15,
                 fx: float = 1377.0, fy: float = 1377.0,
                 cx: float = 540.0, cy: float = 960.0,
                 w: int = 1080, h: int = 1920) -> list[list[float]]:
    pixels = np.array([[0., 0.], [w - 1., 0.], [w - 1., h - 1.], [0., h - 1.]])
    rays = np.c_[(pixels[:, 0] - cx) / fx, (pixels[:, 1] - cy) / fy, np.ones(4)] * scale
    center = c2w[:3, 3]
    corners = rays @ c2w[:3, :3].T + center
    segments = []
    for i in range(4):
        segments.extend([center.tolist(), corners[i].tolist(), corners[i].tolist(), corners[(i + 1) % 4].tolist()])
    return segments


def build_scan_viewer_data(scan_dir: Path, output_file: Path) -> None:
    sparse = scan_dir / "sparse" / "0"
    if not (sparse / "cameras.txt").exists() or not (sparse / "images.txt").exists():
        print(f"Skipping {scan_dir.name}: missing cameras.txt or images.txt")
        return

    # 1. Cameras
    cams = {}
    with open(sparse / "cameras.txt") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            cams[int(p[0])] = {"model": p[1], "width": int(p[2]), "height": int(p[3]), "params": [float(x) for x in p[4:]]}

    cam0 = list(cams.values())[0]
    if cam0["model"] == "SIMPLE_PINHOLE":
        fx = fy = cam0["params"][0]
        cx, cy = cam0["params"][1], cam0["params"][2]
    else:
        fx, fy = cam0["params"][0], cam0["params"][1]
        cx, cy = cam0["params"][2], cam0["params"][3]
    width, height = cam0["width"], cam0["height"]

    # 2. Images
    natural_sort = lambda s: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

    img_lines = []
    with open(sparse / "images.txt") as f:
        lines = [l for l in f if not l.startswith("#") and l.strip()]
        img_lines = lines[0::2]

    parsed_images = []
    for l in img_lines:
        p = l.split()
        if len(p) < 10:
            continue
        qvec = np.array([float(x) for x in p[1:5]])
        tvec = np.array([float(x) for x in p[5:8]])
        name = p[9]
        rot = qvec2rotmat(qvec).T
        c2w = np.eye(4)
        c2w[:3, :3] = rot
        c2w[:3, 3] = -rot @ tvec
        parsed_images.append((name, c2w))

    parsed_images.sort(key=lambda x: natural_sort(x[0]))

    registered = []
    cam_positions = []
    for idx, (name, c2w) in enumerate(parsed_images):
        pos = c2w[:3, 3].tolist()
        cam_positions.append(pos)
        registered.append({
            "index": idx,
            "name": name,
            "position": pos,
            "c2w": c2w.tolist(),
            "frustum_lines": make_frustum(c2w, scale=0.15, fx=fx, fy=fy, cx=cx, cy=cy, w=width, h=height)
        })

    camera_path_segments = [cam_positions]

    # 3. Points downsampled to 4cm grid for smooth 60fps web rendering
    pts, colors = [], []
    points_file = sparse / "points3D.txt"
    if points_file.exists():
        with open(points_file) as f:
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                p = line.split()
                if len(p) < 7:
                    continue
                pts.append([float(p[1]), float(p[2]), float(p[3])])
                colors.append([int(p[4]), int(p[5]), int(p[6])])

    if pts:
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        pcd.colors = o3d.utility.Vector3dVector(np.array(colors) / 255.0)
        # voxel downsample
        down = pcd.voxel_down_sample(0.04)
        down_pts = np.asarray(down.points).round(4).tolist()
        down_colors = (np.asarray(down.colors) * 255).astype(int).tolist()
    else:
        down_pts = []
        down_colors = []

    # 4. Scene gravity from camera up vectors
    all_c2w = [x[1] for x in parsed_images]
    if all_c2w:
        up_vectors = np.array([-c2w[:3, 1] for c2w in all_c2w])  # OpenCV camera up is -Y
        mean_up = np.mean(up_vectors, axis=0)
        gravity = (-mean_up / (np.linalg.norm(mean_up) + 1e-7)).tolist()
    else:
        gravity = [0.0, 1.0, 0.0]

    all_images_on_disk = len(list((scan_dir / "images").glob("*.jpg"))) if (scan_dir / "images").exists() else len(registered)

    floor_d = float(np.percentile(np.array(down_pts)[:, 1], 95)) if down_pts else -1.0

    payload = {
        "scene": scan_dir.name,
        "total_images": all_images_on_disk,
        "registered_count": len(registered),
        "unregistered_count": max(0, all_images_on_disk - len(registered)),
        "baseline_points": down_pts,
        "baseline_colors": down_colors,
        "registered_cameras": registered,
        "camera_path_segments": camera_path_segments,
        "unregistered_frames": [],
        "scene_structure": {
            "gravity": gravity,
            "axes": np.eye(3).tolist(),
            "floor_d": floor_d,
            "manhattan_axes_reliable": True
        }
    }

    output_file.write_text(json.dumps(payload))
    print(f"Generated {output_file.name}: {len(registered)} cams, {len(down_pts):,} points ({output_file.stat().st_size / 1024 / 1024:.2f} MB)")


def main():
    root = Path(__file__).resolve().parents[2]
    current_scene = root / "backend" / "current_scene"
    viewer_dir = root / "agents_files" / "artifacts" / "scan_1_dense_pose_recovery" / "interactive_viewer_roma"

    viewer_dir.mkdir(parents=True, exist_ok=True)

    # For scan_1: preserve existing viewer_data.json if present
    scan_1_json = viewer_dir / "viewer_data.json"
    if scan_1_json.exists():
        shutil.copy2(scan_1_json, viewer_dir / "viewer_data_scan_1.json")
        print("Copied rich RoMa recovery viewer_data.json -> viewer_data_scan_1.json")

    for scan_dir in sorted(current_scene.glob("scan_*")):
        out_file = viewer_dir / f"viewer_data_{scan_dir.name}.json"
        if scan_dir.name == "scan_1" and out_file.exists():
            continue
        build_scan_viewer_data(scan_dir, out_file)

    # Default fallback
    if (viewer_dir / "viewer_data_scan_1.json").exists() and not scan_1_json.exists():
        shutil.copy2(viewer_dir / "viewer_data_scan_1.json", scan_1_json)


if __name__ == "__main__":
    main()

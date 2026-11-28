#!/usr/bin/env python3
"""Unified Exporter & 1.5cm Point Cloud Regularizer for Full Scene (222 Cameras).

1. Merges baseline registered COLMAP poses (175) and RoMa-recovered poses (47).
2. Exports standard COLMAP sparse reconstruction (`sparse/0/` with images.txt/bin, cameras.txt/bin, points3D.txt/bin, frames.txt/bin, rigs.txt/bin).
3. Exports schema-validated `transforms.json` containing all 222 frames.
4. Aggregates all 222 metric depth maps and normal maps into `depth/depth_maps` and `depth/normal_maps`.
5. Runs surfel cloud initialization with 1.5 cm voxel grid downsampling (`voxel_size = 0.015 m`) and grazing-angle culling (85 deg).
6. Runs Manhattan planar regularization via `regularize_planes.py` to snap walls, level floors/ceilings, and infill planar lattices.
7. Exports final regularized cloud to `points3D_depth.ply` and `pointcloud.ply`.
"""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import jsonschema
import numpy as np
from PIL import Image
import torch

_backend_dir = Path(__file__).resolve().parents[1]
if str(_backend_dir) not in sys.path:
    sys.path.insert(0, str(_backend_dir))
from Utilities.pipeline_paths import bootstrap

bootstrap()

from colmap_diagnostics import parse_cameras_txt, parse_images_txt, parse_points3D_txt
from depth_priors import compute_surface_normals
from initialization import SurfelCloudInitializer
from package_loader import CameraIntrinsics, Keyframe
from regularize_planes import regularize, default_args
from scene.colmap_loader import qvec2rotmat, rotmat2qvec, read_extrinsics_text, read_intrinsics_text
from scene_extent import write_scene_extent_outputs
from Utilities.scene_io import load_scene

TRANSFORMS_SCHEMA = _backend_dir.parent / "mobile_app" / "shared" / "schemas" / "transforms.schema.json"
RESULT_SCHEMA = _backend_dir.parent / "mobile_app" / "shared" / "schemas" / "ingestion_results.schema.json"
_FLIP_YZ = np.diag([1.0, -1.0, -1.0, 1.0])
VOXEL_LATTICE_M = 0.015  # 1.5 cm uniform voxel downsampling


def export_and_regularize(
    scene_dir: Path,
    baseline_sparse_dir: Path,
    candidate_poses_path: Path,
    progressive_depth_cache_dir: Path,
    baseline_depth_dir: Optional[Path] = None,
    output_artifact_dir: Optional[Path] = None,
):
    scene_dir = Path(scene_dir).resolve()
    baseline_sparse_dir = Path(baseline_sparse_dir).resolve()
    candidate_poses_path = Path(candidate_poses_path).resolve()
    progressive_depth_cache_dir = Path(progressive_depth_cache_dir).resolve()
    images_dir = scene_dir / "images"
    depth_dir = scene_dir / "depth"
    depth_maps_dir = depth_dir / "depth_maps"
    normal_maps_dir = depth_dir / "normal_maps"
    sparse_dir = scene_dir / "sparse" / "0"

    depth_dir.mkdir(parents=True, exist_ok=True)
    depth_maps_dir.mkdir(parents=True, exist_ok=True)
    normal_maps_dir.mkdir(parents=True, exist_ok=True)
    sparse_dir.mkdir(parents=True, exist_ok=True)

    print("=================================================================")
    print("=== Step 1: Loading Poses & Unifying 222 Camera Trajectory ===")
    print("=================================================================")

    # 1. Load baseline COLMAP extrinsics & intrinsics
    baseline_extrinsics = read_extrinsics_text(baseline_sparse_dir / "images.txt")
    baseline_intrinsics = read_intrinsics_text(baseline_sparse_dir / "cameras.txt")
    baseline_by_name = {Path(img.name).name: img for img in baseline_extrinsics.values()}
    print(f"Loaded {len(baseline_by_name)} baseline COLMAP registered cameras.")

    # Camera model
    cam = next(iter(baseline_intrinsics.values()))
    if cam.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        fx = fy = cam.params[0]
        cx, cy = cam.params[1:3]
    else:
        fx, fy, cx, cy = cam.params[:4]
    width, height = cam.width, cam.height
    K_cam = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    camera_intrinsics_obj = CameraIntrinsics(
        camera_model="OPENCV",
        fl_x=float(fx), fl_y=float(fy),
        cx=float(cx), cy=float(cy),
        w=width, h=height,
        camera_angle_x=float(2.0 * np.arctan(width / (2.0 * fx))),
        k1=0.0, k2=0.0, p1=0.0, p2=0.0,
    )

    # 2. Load RoMa candidate poses
    candidate_data = json.loads(candidate_poses_path.read_text(encoding="utf-8"))
    recovered_poses = {}
    for name, item in candidate_data.items():
        if item.get("status") == "ACCEPTED" and "optimized_c2w" in item:
            recovered_poses[name] = np.array(item["optimized_c2w"], dtype=np.float64)
    print(f"Loaded {len(recovered_poses)} RoMa-recovered camera poses.")

    # 3. Load scene manifest / ingestion transforms
    transforms_file = scene_dir / "transforms.json"
    source_transforms = json.loads(transforms_file.read_text(encoding="utf-8"))
    source_frames = {Path(f["file_path"]).name: f for f in source_transforms["frames"]}
    all_names = list(source_frames.keys())
    print(f"Total images in scene: {len(all_names)} (Baseline: {len(baseline_by_name)}, Recovered: {len(recovered_poses)}).")

    # Combine poses
    all_c2w: dict[str, np.ndarray] = {}
    all_w2c: dict[str, np.ndarray] = {}
    all_qvec: dict[str, np.ndarray] = {}
    all_tvec: dict[str, np.ndarray] = {}

    for name in all_names:
        if name in baseline_by_name:
            img = baseline_by_name[name]
            qvec = np.asarray(img.qvec, dtype=np.float64)
            tvec = np.asarray(img.tvec, dtype=np.float64)
            R_w2c = qvec2rotmat(qvec)
            R_c2w = R_w2c.T
            t_c2w = -R_w2c.T @ tvec
            c2w = np.eye(4, dtype=np.float64)
            c2w[:3, :3] = R_c2w
            c2w[:3, 3] = t_c2w
            w2c = np.eye(4, dtype=np.float64)
            w2c[:3, :3] = R_w2c
            w2c[:3, 3] = tvec
        elif name in recovered_poses:
            c2w = recovered_poses[name].copy()
            R_c2w = c2w[:3, :3]
            t_c2w = c2w[:3, 3]
            R_w2c = R_c2w.T
            tvec = -R_w2c @ t_c2w
            qvec = rotmat2qvec(R_w2c)
            w2c = np.eye(4, dtype=np.float64)
            w2c[:3, :3] = R_w2c
            w2c[:3, 3] = tvec
        else:
            raise KeyError(f"Image {name} neither in baseline nor in recovered poses!")

        all_c2w[name] = c2w
        all_w2c[name] = w2c
        all_qvec[name] = qvec
        all_tvec[name] = tvec

    print(f"Unified trajectory compiled: {len(all_c2w)} cameras successfully resolved.")

    # 4. Write COLMAP sparse model files
    print("\nWriting COLMAP sparse model (images.txt, cameras.txt, points3D.txt, frames.txt, rigs.txt)...")
    shutil.copy2(baseline_sparse_dir / "cameras.txt", sparse_dir / "cameras.txt")
    shutil.copy2(baseline_sparse_dir / "points3D.txt", sparse_dir / "points3D.txt")

    img_lines = [
        "# Image list with two lines of data per image:",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)",
        f"# Number of images: {len(all_names)}, mean observations per image: 0",
    ]
    frames_lines = [
        "# Frame list with one line of data per frame:",
        "#   FRAME_ID, RIG_ID, RIG_FROM_WORLD[QW, QX, QY, QZ, TX, TY, TZ], NUM_DATA_IDS, DATA_IDS[] as (SENSOR_TYPE, SENSOR_ID, DATA_ID)",
        f"# Number of frames: {len(all_names)}",
    ]

    # Preserve original 2D-3D point tracks from baseline images.txt
    baseline_raw_text = (baseline_sparse_dir / "images.txt").read_text(encoding="utf-8").splitlines()
    baseline_observations: dict[str, str] = {}
    i = 0
    while i < len(baseline_raw_text):
        line = baseline_raw_text[i].strip()
        i += 1
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=9)
        if len(parts) == 10:
            img_name = Path(parts[9]).name
            obs = baseline_raw_text[i].strip() if i < len(baseline_raw_text) else ""
            i += 1
            baseline_observations[img_name] = obs

    for img_id, name in enumerate(all_names, start=1):
        qw, qx, qy, qz = all_qvec[name]
        tx, ty, tz = all_tvec[name]
        img_lines.append(f"{img_id} {qw:.12g} {qx:.12g} {qy:.12g} {qz:.12g} {tx:.12g} {ty:.12g} {tz:.12g} 1 {name}")
        obs_line = baseline_observations.get(name, "")
        img_lines.append(obs_line)

        frames_lines.append(
            f"{img_id} 1 {qw:.12g} {qx:.12g} {qy:.12g} {qz:.12g} {tx:.12g} {ty:.12g} {tz:.12g} 1 CAMERA 1 {img_id}"
        )

    (sparse_dir / "images.txt").write_text("\n".join(img_lines) + "\n", encoding="utf-8")
    (sparse_dir / "frames.txt").write_text("\n".join(frames_lines) + "\n", encoding="utf-8")
    (sparse_dir / "rigs.txt").write_text(
        "# Rig calib list with one line of data per calib:\n"
        "#   RIG_ID, NUM_SENSORS, REF_SENSOR_TYPE, REF_SENSOR_ID, SENSORS[] as (SENSOR_TYPE, SENSOR_ID, HAS_POSE, [QW, QX, QY, QZ, TX, TY, TZ])\n"
        "# Number of rigs: 1\n"
        "1 1 CAMERA 1\n",
        encoding="utf-8",
    )

    for bin_p in sparse_dir.glob("*.bin"):
        bin_p.unlink()

    cmd = [
        "colmap", "model_converter",
        "--input_path", str(sparse_dir),
        "--output_path", str(sparse_dir),
        "--output_type", "BIN",
    ]
    subprocess.run(cmd, check=True)
    print(f"COLMAP model_converter compiled binary files in {sparse_dir}.")

    # Mirror to artifact directory if requested
    if output_artifact_dir:
        art_sparse = output_artifact_dir / "sparse_full" / "0"
        art_sparse.mkdir(parents=True, exist_ok=True)
        for f in sparse_dir.iterdir():
            shutil.copy2(f, art_sparse / f.name)
        print(f"Mirrored full COLMAP model to {art_sparse}.")

    # 5. Export 222-frame transforms.json
    print("\nExporting 222-frame transforms.json...")
    flip_mat = np.diag([1.0, -1.0, -1.0])
    output_frames = []
    for name in all_names:
        c2w = all_c2w[name]
        c2w_nerf = np.eye(4)
        c2w_nerf[:3, :3] = c2w[:3, :3] @ flip_mat
        c2w_nerf[:3, 3] = c2w[:3, 3]
        src_f = source_frames[name]
        frame_dict = {
            "file_path": src_f["file_path"],
            "timestamp_ns": src_f.get("timestamp_ns", 0),
            "fl_x": float(fx),
            "fl_y": float(fy),
            "cx": float(cx),
            "cy": float(cy),
            "transform_matrix": c2w_nerf.tolist(),
        }
        if "compass_heading_deg" in src_f:
            frame_dict["compass_heading_deg"] = src_f["compass_heading_deg"]
        output_frames.append(frame_dict)

    transforms_out = {
        "schema_version": "1.0.0",
        "camera_model": "OPENCV",
        "fl_x": float(fx),
        "fl_y": float(fy),
        "cx": float(cx),
        "cy": float(cy),
        "w": width,
        "h": height,
        "camera_angle_x": 2.0 * float(np.arctan(width / (2.0 * fx))),
        "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
        "frames": output_frames,
    }
    jsonschema.validate(instance=transforms_out, schema=json.loads(TRANSFORMS_SCHEMA.read_text(encoding="utf-8")))
    transforms_file.write_text(json.dumps(transforms_out, indent=2), encoding="utf-8")
    print(f"Saved {len(output_frames)}-frame transforms.json at {transforms_file}.")

    # 6. Update ingestion_results.json
    ingestion_file = scene_dir / "ingestion_results.json"
    if ingestion_file.is_file():
        ing_data = json.loads(ingestion_file.read_text(encoding="utf-8"))
        ing_data["poses_format"] = "colmap"
        ing_data["colmap_model_path"] = "sparse/0"
        ing_data["retained_images_count"] = len(all_names)
        ingestion_file.write_text(json.dumps(ing_data, indent=2), encoding="utf-8")
        print(f"Updated ingestion_results.json at {ingestion_file}.")

    # 7. Aggregate Depth & Normal Maps
    print("\n=================================================================")
    print("=== Step 2: Aggregating 222 Depth & Surface Normal Maps ===")
    print("=================================================================")

    w2c_array = np.zeros((len(all_names), 4, 4), dtype=np.float32)
    K_array = np.zeros((len(all_names), 3, 3), dtype=np.float32)
    for idx, name in enumerate(all_names):
        w2c_array[idx] = all_w2c[name]
        K_array[idx] = K_cam
    np.savez(depth_dir / "poses_da3.npz", w2c=w2c_array, K=K_array, names=np.array(all_names))
    print(f"Saved poses_da3.npz with {len(all_names)} frames.")

    depth_maps: list[np.ndarray] = []
    normal_maps: list[np.ndarray] = []

    for name in all_names:
        stem = Path(name).stem
        target_d_path = depth_maps_dir / f"{stem}.npy"
        target_n_path = normal_maps_dir / f"{stem}.npy"

        # Check existing in scene
        d_map = None
        if target_d_path.is_file():
            d_map = np.load(target_d_path).astype(np.float32)
        elif baseline_depth_dir and (baseline_depth_dir / "depth_maps" / f"{stem}.npy").is_file():
            d_map = np.load(baseline_depth_dir / "depth_maps" / f"{stem}.npy").astype(np.float32)
            np.save(target_d_path, d_map.astype(np.float16))
        elif (progressive_depth_cache_dir / f"{name}.npz").is_file():
            d_map = np.load(progressive_depth_cache_dir / f"{name}.npz")["depth"].astype(np.float32)
            np.save(target_d_path, d_map.astype(np.float16))
        else:
            raise FileNotFoundError(f"Depth map for {name} not found anywhere!")

        depth_maps.append(d_map)

        # Normals
        n_map = None
        if target_n_path.is_file():
            n_map = np.load(target_n_path).astype(np.float32)
        elif baseline_depth_dir and (baseline_depth_dir / "normal_maps" / f"{stem}.npy").is_file():
            n_map = np.load(baseline_depth_dir / "normal_maps" / f"{stem}.npy").astype(np.float32)
            np.save(target_n_path, n_map.astype(np.float16))
        else:
            # Compute surface normals from depth map
            n_map = compute_surface_normals(d_map, camera_intrinsics_obj)
            np.save(target_n_path, n_map.astype(np.float16))

        normal_maps.append(n_map)

    print(f"Aggregated {len(depth_maps)} depth maps and {len(normal_maps)} normal maps.")

    # 8. Unproject and Regularize Surfel Cloud at 1.5 cm Voxel Lattice
    print("\n=================================================================")
    print(f"=== Step 3: Initializing Surfel Cloud ({VOXEL_LATTICE_M*100:.1f}cm Voxel Lattice) ===")
    print("=================================================================")

    # Setup Keyframe objects with OpenGL camera-to-world transforms
    c2w_gl = np.stack([np.linalg.inv(p) @ _FLIP_YZ for p in w2c_array])
    scene_obj = load_scene(scene_dir, images_root=scene_dir)
    kf_by_name = {Path(k.file_path).name: k for k in scene_obj.keyframes()}
    keyframes = [
        dataclasses.replace(kf_by_name[name], transform_matrix=c2w_gl[idx])
        for idx, name in enumerate(all_names)
    ]

    initializer = SurfelCloudInitializer(
        target_surfels=550_000,
        voxel_downsample_m=VOXEL_LATTICE_M,  # 1.5 cm lattice!
        max_grazing_angle_deg=85.0,
        enable_normal_consensus=True,
        enable_saturation_mask=True,
        enable_hybrid_sampling=True,
        hybrid_energy_threshold=0.08,
        hybrid_coarse_stride=3,
        min_consensus=0,
    )

    points = parse_points3D_txt(sparse_dir / "points3D.txt")
    sparse_xyz = np.array([p["xyz"] for p in points.values()]) if points else None

    t0 = time.perf_counter()
    cloud = initializer.initialize_from_keyframes(
        keyframes=keyframes,
        depth_maps=depth_maps,
        intrinsics=scene_obj.intrinsics,
        sparse_points_3d=sparse_xyz,
        conf_maps=None,
        normal_maps=normal_maps,
        min_conf=0.01,
    )
    t_init = time.perf_counter() - t0
    print(f"Surfel cloud initialized: {len(cloud):,} surfels in {t_init:.2f}s.")

    # Save pre-regularized cloud
    depth_ply_path = depth_dir / "points3D_depth.ply"
    cloud.to_ply(depth_ply_path)
    print(f"Exported raw unprojected surfel cloud to {depth_ply_path}.")

    # 9. Apply Manhattan Planar Regularization & Equidistant Lattice Infill
    print("\n=================================================================")
    print("=== Step 4: Running Manhattan Planar Regularization ===")
    print("=================================================================")

    t0 = time.perf_counter()
    reg_args = default_args(
        dist_thr=0.05,
        wall_tol=10.0,
        floor_tol=8.0,
        min_bbox_area=4.0,
        normal_tol=28.0,
        min_inliers=400,
        merge_angle=15.0,
        max_gap=0.25,
        max_furniture_gap=0.70,
        fill=0.05,  # 5 cm lattice infill
        fill_min_dist=0.03,
        fill_cell=0.08,
        fill_close=1,
        fill_max_hole=1.5,
        no_storeys=True,
    )

    reg_report = regularize(depth_ply_path, depth_ply_path, reg_args, write_diagnostics=False)
    t_reg = time.perf_counter() - t0
    print(f"Planar regularization complete in {t_reg:.2f}s:")
    print(f"  - Detected plane groups: {len(reg_report['groups'])}")
    print(f"  - Planar surfaces filled: {len(reg_report.get('fill', []))}")
    print(f"  - Final regularized surfels: {reg_report.get('points_out', len(cloud)):,}")

    # Copy to scene root pointcloud.ply and artifact folder
    shutil.copy2(depth_ply_path, scene_dir / "pointcloud.ply")
    print(f"Copied regularized cloud to {scene_dir / 'pointcloud.ply'}.")

    if output_artifact_dir:
        shutil.copy2(depth_ply_path, output_artifact_dir / "points3D_depth.ply")
        print(f"Copied regularized cloud to {output_artifact_dir / 'points3D_depth.ply'}.")

    # 10. Write Scene Extent & Metric Metadata
    extent = write_scene_extent_outputs(scene_dir)
    if extent:
        dims = extent["aligned"]["point_cloud"]["size"]
        print(f"\nScene extent computed: {dims[0]:.2f}m x {dims[1]:.2f}m x {dims[2]:.2f}m ({extent.get('floors', 1)} floor(s)).")

    print("\n=================================================================")
    print("=== SUCCESS: Full 222-Camera Scene Export & Regularization Done! ===")
    print("=================================================================")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-dir", default=str(_backend_dir / "current_scene" / "scan_1"))
    parser.add_argument("--baseline-sparse", default=str(_backend_dir.parent / "agents_files/artifacts/colmap_coverage_recovery/candidate_scan_1/sparse/0"))
    parser.add_argument("--candidate-poses", default=str(_backend_dir.parent / "agents_files/artifacts/scan_1_dense_pose_recovery/recovery_results_roma/candidate_poses.json"))
    parser.add_argument("--progressive-depth-cache", default=str(_backend_dir.parent / "agents_files/artifacts/scan_1_dense_pose_recovery/depth_cache_progressive"))
    parser.add_argument("--baseline-depth-dir", default=str(_backend_dir.parent / "agents_files/artifacts/colmap_coverage_recovery/candidate_scan_1/depth"))
    parser.add_argument("--output-artifact-dir", default=str(_backend_dir.parent / "agents_files/artifacts/scan_1_dense_pose_recovery"))

    args = parser.parse_args()
    export_and_regularize(
        scene_dir=Path(args.scene_dir),
        baseline_sparse_dir=Path(args.baseline_sparse),
        candidate_poses_path=Path(args.candidate_poses),
        progressive_depth_cache_dir=Path(args.progressive_depth_cache),
        baseline_depth_dir=Path(args.baseline_depth_dir) if args.baseline_depth_dir else None,
        output_artifact_dir=Path(args.output_artifact_dir) if args.output_artifact_dir else None,
    )

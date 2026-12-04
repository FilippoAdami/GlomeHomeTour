"""Comprehensive regression & feature tests for Phase 02 proposals P1-P10."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

import clean_depth_maps
import da3_pose_free_recovery
import depth_priors
import gsplat_train
import initialization
import local_depth_alignment
import phase2_frame_recovery
import phase2_recovery_geometry
import regularize_planes
import step_depth


def _pinhole_K(width: int = 120, height: int = 90, fx: float = 120.0) -> np.ndarray:
    return np.array(
        [[fx, 0.0, width / 2.0], [0.0, fx, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _intrinsics_ns(width: int, height: int, fx: float) -> SimpleNamespace:
    return SimpleNamespace(
        w=width,
        h=height,
        width=width,
        height=height,
        fx=fx,
        fy=fx,
        cx=width / 2.0,
        cy=height / 2.0,
        fl_x=fx,
        fl_y=fx,
    )


def _planar_depth_cv(
    w2c: np.ndarray,
    K: np.ndarray,
    width: int = 120,
    height: int = 90,
    plane_z: float = 4.0,
    plane_slope_x: float = 0.0,
) -> np.ndarray:
    """Render exact ray-plane depth z_cam for plane Z_world = plane_z + plane_slope_x * X_world."""
    c2w = np.linalg.inv(w2c)
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    rays_cam = np.stack(
        [(xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], np.ones_like(xs)],
        axis=-1,
    )
    rays_world = rays_cam @ c2w[:3, :3].T
    center = c2w[:3, 3]
    denom = rays_world[..., 2] - plane_slope_x * rays_world[..., 0]
    t = (plane_z + plane_slope_x * center[0] - center[2]) / np.where(np.abs(denom) > 1e-6, denom, 1e-6)
    depth = np.where((t > 0.3) & (t < 20.0), t, 0.0)
    return depth.astype(np.float32)


def _room_corner_depth_cv(
    w2c: np.ndarray,
    K: np.ndarray,
    width: int = 120,
    height: int = 90,
) -> np.ndarray:
    """Render exact analytical ray depth for a 3-plane room corner (full 6-DoF constraint)."""
    c2w = np.linalg.inv(w2c)
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    rays_cam = np.stack(
        [(xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], np.ones_like(xs)],
        axis=-1,
    )
    rays_world = rays_cam @ c2w[:3, :3].T
    center = c2w[:3, 3]
    inf = np.full_like(xs, np.inf)
    t_z = np.divide(3.2 - center[2], rays_world[..., 2], out=inf.copy(), where=rays_world[..., 2] > 1e-6)
    t_x = np.divide(0.55 - center[0], rays_world[..., 0], out=inf.copy(), where=rays_world[..., 0] > 1e-6)
    t_y = np.divide(0.45 - center[1], rays_world[..., 1], out=inf.copy(), where=rays_world[..., 1] > 1e-6)
    t = np.minimum(np.minimum(t_z, t_x), t_y)
    depth = np.where((t > 0.3) & (t < 20.0) & np.isfinite(t), t, 0.0)
    return depth.astype(np.float32)


def _wall_preview_points(z_val: float = 4.0) -> np.ndarray:
    xs = np.linspace(-2.0, 2.0, 41)
    ys = np.linspace(-1.5, 1.5, 31)
    xg, yg = np.meshgrid(xs, ys)
    wall_z = np.stack([xg.ravel(), yg.ravel(), np.full(xg.size, 3.2)], axis=-1)
    wall_x = np.stack([np.full(xg.size, 0.55), yg.ravel(), np.linspace(1.0, 3.5, xg.size)], axis=-1)
    wall_y = np.stack([xg.ravel(), np.full(xg.size, 0.45), np.linspace(1.0, 3.5, xg.size)], axis=-1)
    return np.concatenate([wall_z, wall_x, wall_y], axis=0).astype(np.float32)


def _valid_transforms_payload(frame_names: list[str], w: int, h: int, fl: float) -> str:
    return json.dumps({
        "schema_version": "1.0.0",
        "camera_model": "OPENCV",
        "fl_x": float(fl),
        "fl_y": float(fl),
        "cx": float(w) / 2.0,
        "cy": float(h) / 2.0,
        "w": int(w),
        "h": int(h),
        "camera_angle_x": 0.8,
        "k1": 0.0,
        "k2": 0.0,
        "p1": 0.0,
        "p2": 0.0,
        "frames": [
            {
                "file_path": f"images/{n}",
                "timestamp_ns": 1_000_000 + i,
                "fl_x": float(fl),
                "fl_y": float(fl),
                "cx": float(w) / 2.0,
                "cy": float(h) / 2.0,
                "transform_matrix": np.eye(4).tolist(),
            }
            for i, n in enumerate(frame_names)
        ],
    })


def _look_at_w2c(pos: np.ndarray, target: np.ndarray | None = None) -> np.ndarray:
    if target is None:
        target = np.array([pos[0], pos[1], 4.0], dtype=np.float64)
    z = target - pos
    z = z / np.linalg.norm(z)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=0)
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = R
    w2c[:3, 3] = -R @ pos
    return w2c


def _reference_entry(name: str, depth: np.ndarray, w2c: np.ndarray, K: np.ndarray) -> dict:
    return {
        "image_name": name,
        "depth": depth.astype(np.float32),
        "intrinsics": K.astype(np.float64),
        "w2c": w2c.astype(np.float64),
        "c2w": np.linalg.inv(w2c).astype(np.float64),
    }


def _minimal_scan_for_recovery_order(
    tmp_path: Path,
    pose_w2c: list[np.ndarray],
    alignment_payload: dict,
) -> Path:
    scan = tmp_path / "scan_0"
    (scan / "images").mkdir(parents=True)
    sparse = scan / "sparse" / "0"
    sparse.mkdir(parents=True)
    depth_dir = scan / "depth"
    depth_dir.mkdir(parents=True)
    (depth_dir / "depth_maps").mkdir(parents=True)

    names = [f"frame_{i:04d}.png" for i in range(len(pose_w2c))]
    (scan / "images_manifest.json").write_text(json.dumps({"image_names": names}))
    (sparse / "cameras.txt").write_text("1 PINHOLE 60 45 60 60 30 22.5\n")
    rows = []
    for i, name in enumerate(names):
        Image.new("RGB", (60, 45)).save(scan / "images" / name)
        rows.extend((f"{i + 1} 1 0 0 0 {i} 0 0 1 {name}", ""))
        np.save(depth_dir / "depth_maps" / f"frame_{i:04d}.npy", np.full((45, 60), 2.5, dtype=np.float16))
    (sparse / "images.txt").write_text("\n".join(rows) + "\n")
    (sparse / "points3D.txt").write_text("")
    K = _pinhole_K(60, 45, 60.0)
    k_mats = np.repeat(K[None], len(names), axis=0)
    np.savez(depth_dir / "poses_da3.npz", names=np.array(names), w2c=np.stack(pose_w2c), K=k_mats)
    (depth_dir / step_depth.ALIGNMENT_FILENAME).write_text(json.dumps(alignment_payload))
    return scan


# ---------------------------------------------------------------------------
# P1: Fail-closed alignment, closure bug, upward exemption, row-GEMM, masks, gsplat, sig
# ---------------------------------------------------------------------------

def test_p1_fail_closed_alignment_zero_sentinel():
    K = _pinhole_K()
    w2c = np.stack([np.eye(4), np.eye(4), np.eye(4)], axis=0)
    w2c[1, 0, 3] = -0.15
    w2c[2, 0, 3] = -0.30
    k_mats = np.repeat(K[None], 3, axis=0)
    gt0 = _planar_depth_cv(w2c[0], K)
    gt2 = _planar_depth_cv(w2c[2], K)
    yy, xx = np.meshgrid(np.arange(90, dtype=np.float32), np.arange(120, dtype=np.float32), indexing="ij")
    bad1 = (0.5 + 8.0 * (xx / 120.0) + 6.0 * (yy / 90.0)).astype(np.float32)

    windows = [(0, 1), (2, 3), (0, 3)]
    chunks = [
        [gt0],
        [gt2],
        [gt0.copy(), bad1, gt2.copy()],
    ]
    conf_chunks = [[np.ones_like(d) for d in chunk] for chunk in chunks]

    aligned, report = local_depth_alignment.align_window_predictions(
        windows, chunks, ["f0.png", "f1.png", "f2.png"], w2c, k_mats,
        sample_stride=4, min_pixels=100, min_partners=2,
        enable_global_window_graph=False,
    )
    assert "f1.png" in report["depth_rejected"]
    assert report["frames"]["f1.png"]["status"] == "depth_rejected"
    assert aligned[2][1] is None

    class _PassThroughAligner:
        def __call__(self, _w, chunk):
            return list(chunk)

    est = depth_priors.DepthPriorEstimator(device="cpu", process_res=120)
    fused, _, _ = est.fuse_depth_windows(
        windows,
        chunks,
        conf_chunks,
        3,
        align_fn=_PassThroughAligner(),
        window_align_fn=lambda w, c: local_depth_alignment.align_window_predictions(
            w, c, ["f0.png", "f1.png", "f2.png"], w2c, k_mats,
            sample_stride=4, min_pixels=100, min_partners=2,
            enable_global_window_graph=False,
        )[0],
    )
    assert np.all(fused[1] == 0.0)
    assert np.any(fused[0] > 0.0) and np.any(fused[2] > 0.0)


def test_p1_refine_pose_evaluates_all_references_not_only_last():
    K = _pinhole_K(120, 90, 120.0)
    w2c_refs = [
        _look_at_w2c(np.array([-0.3, -0.1, 0.0])),
        _look_at_w2c(np.array([0.0, 0.1, 0.0])),
        _look_at_w2c(np.array([25.0, 0.0, 0.0])),  # far disjoint ref IS LAST
    ]
    refs = [_reference_entry(f"ref_{i}.png", _room_corner_depth_cv(w, K), w, K)
            for i, w in enumerate(w2c_refs)]
    gt_w2c = _look_at_w2c(np.array([-0.15, 0.0, 0.0]))
    gt_c2w = np.linalg.inv(gt_w2c)
    gt_depth = _room_corner_depth_cv(gt_w2c, K)
    init_c2w = gt_c2w.copy()
    init_c2w[0, 3] += 0.02
    init_c2w[2, 3] += 0.035  # 4 cm total 3D shift so median depth residual drops sharply

    refined_c2w, info = phase2_recovery_geometry.refine_pose_against_references(
        gt_depth, K, init_c2w, refs, sample_stride=4, minimum_points_per_view=80,
    )
    assert info["status"] == "REFINED"
    assert "ref_0.png" in {view["image_name"] for view in info["views"]}
    assert info["final_median_abs_depth_error_m"] < info["initial_median_abs_depth_error_m"]
    assert np.linalg.norm(refined_c2w[:3, 3] - gt_c2w[:3, 3]) < 0.015


def test_p1_upward_exemption_strict_40deg_and_never_scale_outlier(tmp_path):
    def _pitched_w2c_gl(pitch_deg: float) -> np.ndarray:
        rad = np.radians(pitch_deg)
        c2w_gl = np.eye(4)
        c2w_gl[1, 1] = np.cos(rad)
        c2w_gl[1, 2] = -np.sin(rad)
        c2w_gl[2, 1] = np.sin(rad)
        c2w_gl[2, 2] = np.cos(rad)
        c2w_cv = c2w_gl @ step_depth._FLIP_YZ
        return np.linalg.inv(c2w_cv)

    w2cs = [_pitched_w2c_gl(0.0), _pitched_w2c_gl(12.0), _pitched_w2c_gl(50.0), _pitched_w2c_gl(55.0)]
    scan = _minimal_scan_for_recovery_order(
        tmp_path, w2cs,
        {
            "depth_rejected": [],
            "unreliable": ["frame_0001.png", "frame_0002.png", "frame_0003.png"],
            "unalignable": ["frame_0001.png", "frame_0002.png"],
            "scale_outliers": ["frame_0003.png"],
        },
    )
    order = step_depth._scan_frame_recovery_order(scan, enable_tsdf=False)
    by_name = {row["image_name"]: row for row in order["ordered_frames"]}
    assert by_name["frame_0001.png"]["status"] == "depth_rejected"
    assert "frame_0002.png" not in by_name
    assert by_name["frame_0003.png"]["status"] == "depth_rejected"
    assert order["depth_accepted_frame_count"] == 2
    assert order["depth_rejected_frame_count"] == 2


def test_p1_rocm_row_gemm_accuracy_and_large_pixel_grid():
    H, W = 256, 320  # 81,920 pixels > 65,536 HIP BMM batch limit
    K = _pinhole_K(W, H, 260.0)
    c2w0 = np.eye(4, dtype=np.float64)
    c2w1 = np.eye(4, dtype=np.float64)
    c2w1[0, 3] = 0.20
    intr = _intrinsics_ns(W, H, float(K[0, 0]))
    d0 = np.full((H, W), 2.5, dtype=np.float32)
    d1 = np.full((H, W), 2.5, dtype=np.float32)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    refined_dev, stats_dev = clean_depth_maps.gpu_multiview_depth_refine_and_carve(
        [d0, d1], np.stack([c2w0, c2w1]), intr, device=dev, min_consensus_views=0,
    )
    refined_cpu, _ = clean_depth_maps.gpu_multiview_depth_refine_and_carve(
        [d0, d1], np.stack([c2w0, c2w1]), intr, device="cpu", min_consensus_views=0,
    )
    assert stats_dev["freespace"] == 0
    assert np.max(np.abs(refined_dev[0] - refined_cpu[0])) < 1e-4
    assert np.max(np.abs(refined_dev[0] - 2.5)) < 1e-4


def test_p1_zero_mask_preserved_under_negative_shift():
    K = _pinhole_K(80, 60, 80.0)
    depth = np.full((60, 80), 1.5, dtype=np.float32)
    depth[:10, :10] = 0.0
    shifted = local_depth_alignment._apply_scale_and_radial_shift(depth, 0.9, -0.5, K, min_valid_depth=0.05)
    assert np.all(shifted[:10, :10] == 0.0)
    assert np.all(shifted[10:, :] >= 0.05)

    w2c_t = np.eye(4)
    w2c_refs = [_look_at_w2c(np.array([-0.15, 0.0, 0.0])), _look_at_w2c(np.array([0.15, 0.0, 0.0]))]
    refs = [_reference_entry(f"r{i}.png", _planar_depth_cv(w, K, 80, 60, plane_z=3.0), w, K)
            for i, w in enumerate(w2c_refs)]
    target = _planar_depth_cv(w2c_t, K, 80, 60, plane_z=3.0) + 0.15
    target[:8, :8] = 0.0
    corrected, info = phase2_recovery_geometry.align_recovery_depth_to_references(
        target, K, np.eye(4), refs, sample_stride=2, min_pixels=80,
    )
    assert info["status"] == "ALIGNED"
    assert np.all(corrected[:8, :8] == 0.0)


def test_p1_gsplat_retains_recovered_depth_rejected_and_wires_normals(tmp_path):
    scan = tmp_path / "scan_0"
    (scan / "images").mkdir(parents=True)
    sparse = scan / "sparse" / "0"
    sparse.mkdir(parents=True)
    (sparse / "cameras.txt").write_text("1 PINHOLE 10 8 8 8 5 4\n")
    (sparse / "images.txt").write_text("1 1 0 0 0 0 0 0 1 frame_0001.png\n\n")
    Image.new("RGB", (10, 8)).save(scan / "images" / "frame_0001.png")

    depth_dir = scan / "depth"
    (depth_dir / "normal_maps").mkdir(parents=True)
    (depth_dir / "depth_alignment.json").write_text(json.dumps({"depth_rejected": ["frame_0001.png"]}))
    np.save(depth_dir / "normal_maps" / "frame_0001.npy", np.zeros((8, 10, 3), dtype=np.float16))

    rec_dir = depth_dir / "frame_recovery" / "run1" / "recovered_frames"
    rec_dir.mkdir(parents=True)
    sidecar = rec_dir / "frame_0001.npz"
    np.savez(
        sidecar,
        image_name=np.asarray("frame_0001.png"),
        camera_to_world_cv=np.eye(4),
        intrinsics=np.array([[8.0, 0, 5.0], [0, 8.0, 4.0], [0, 0, 1.0]]),
        depth=np.empty((0,), dtype=np.float16),
        confidence=np.empty((0,), dtype=np.float16),
        confidence_available=np.asarray(False),
    )
    manifest = depth_dir / "frame_recovery" / "run1" / "manifest.json"
    manifest.write_text(json.dumps({
        "complete": True,
        "frames": [{
            "image_name": "frame_0001.png",
            "original_status": "depth_rejected",
            "recovery_status": "pose_valid_depth_rejected",
            "pose_valid": True,
            "depth_valid": False,
            "color_training_eligible": True,
            "recovered_data": str(sidecar.relative_to(depth_dir)),
        }],
    }))
    (depth_dir / "frame_recovery_active.json").write_text(json.dumps({
        "manifest": str(manifest.relative_to(depth_dir)),
    }))

    cams = gsplat_train.add_validated_recovery_cameras(scan, gsplat_train.load_cameras(scan))
    assert len(cams) == 1
    assert cams[0]["image_name"] == "frame_0001.png"
    assert cams[0]["normal_supervision_available"] is True
    assert cams[0]["normal_map_path"] == depth_dir / "normal_maps" / "frame_0001.npy"


def test_p1_recovery_signature_stable_with_transforms_colmap(tmp_path):
    scan = tmp_path / "scan_0"
    (scan / "images").mkdir(parents=True)
    sparse = scan / "sparse" / "0"
    sparse.mkdir(parents=True)
    depth_dir = scan / "depth"
    depth_dir.mkdir(parents=True)
    Image.new("RGB", (20, 15)).save(scan / "images" / "f0.png")
    (sparse / "cameras.txt").write_text("1 PINHOLE 20 15 20 20 10 7.5\n")
    (sparse / "images.txt").write_text("1 1 0 0 0 0 0 0 1 f0.png\n\n")
    (sparse / "points3D.txt").write_text("")
    np.savez(depth_dir / "poses_da3.npz", names=np.array(["f0.png"]), w2c=np.eye(4)[None], K=np.eye(3)[None])
    (depth_dir / "depth_alignment.json").write_text("{}")
    (scan / "transforms.json").write_text(json.dumps({"frames": [{"file_path": "images/f0.png", "transform_matrix": np.eye(4).tolist()}]}))

    order = {"ordered_frames": [{"image_name": "f1.png", "status": "colmap_unregistered"}]}
    cfg = phase2_frame_recovery.RecoveryConfig()
    model = SimpleNamespace(_commit_hash="rev1")
    sig_before = phase2_frame_recovery._recovery_signature(scan, order, scan / "images", cfg, model, None)
    (scan / "transforms.colmap.json").write_text((scan / "transforms.json").read_text())
    (scan / "transforms.json").write_text(json.dumps({"frames": [{"file_path": "images/f0.png", "transform_matrix": np.eye(4).tolist()}, {"file_path": "images/f1.png", "transform_matrix": np.eye(4).tolist()}]}))
    sig_after = phase2_frame_recovery._recovery_signature(scan, order, scan / "images", cfg, model, None)
    assert sig_before == sig_after


# ---------------------------------------------------------------------------
# P2: Normal caching (1x per frame), intrinsic scaling, cross-view partner cap
# ---------------------------------------------------------------------------

def test_p2_surfel_normals_computed_once_and_regularize_scales_intrinsics(monkeypatch):
    call_count = 0
    orig_fn = depth_priors.compute_surface_normals

    def _counting_normals(dmap, intr, device=None):
        nonlocal call_count
        call_count += 1
        return orig_fn(dmap, intr, device="cpu")

    monkeypatch.setattr(initialization, "compute_surface_normals", _counting_normals)

    intr = _intrinsics_ns(80, 60, 80.0)
    kfs = []
    depths = []
    for i in range(4):
        c2w_gl = np.eye(4, dtype=np.float64)
        c2w_gl[0, 3] = i * 0.1
        rgb = np.full((30, 40, 3), 180, dtype=np.uint8)
        kfs.append(SimpleNamespace(
            image_id=i, file_path=f"f{i}.png", transform_matrix=c2w_gl,
            rgb=rgb, load_image_rgb=lambda im=rgb: im,
        ))
        depths.append(np.full((30, 40), 2.5, dtype=np.float32))

    init = initialization.SurfelCloudInitializer(
        enable_tube_collapse=False,
        enable_freespace_filter=False,
        enable_normal_consensus=True,
        enable_hybrid_sampling=False,
        min_consensus=0,
        normal_device="cpu",
    )
    init.initialize_from_keyframes(kfs, depths, intr, normal_maps=None)
    assert call_count == len(kfs)

    pts = np.array([[0.1, 0.0, -2.5]], dtype=np.float32)
    norms_w = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    cam1_norms = [None, np.tile(np.array([[[0.0, 0.0, 1.0]]], dtype=np.float32), (30, 40, 1)), None, None]
    reg_norms = initialization.regularize_surface_normals_multiview(
        pts, norms_w, current_idx=0, keyframes=kfs, depth_maps=depths,
        intrinsics=intr, normals_cam_maps=cam1_norms, blend_weight=0.5,
    )
    assert reg_norms.shape == (1, 3)
    assert np.allclose(reg_norms[0], [0.0, 0.0, 1.0], atol=1e-5)


def test_p2_cross_view_scale_outliers_partner_cap_and_detection():
    K = _pinhole_K(80, 60, 80.0)
    w2cs = np.stack([_look_at_w2c(np.array([i * 0.15, 0.0, 0.0])) for i in range(6)], axis=0)
    k_mats = np.repeat(K[None], 6, axis=0)
    depths = [_planar_depth_cv(w, K, 80, 60, plane_z=3.0) for w in w2cs]
    depths[2] = depths[2] * 1.25
    names = [f"f{i}.png" for i in range(6)]
    ratios, outliers = depth_priors.cross_view_scale_outliers(
        depths, w2cs, k_mats, names, tol=0.08, subsample=1, min_pixels=100, max_partners_per_frame=3,
    )
    assert "f2.png" in outliers
    assert len(ratios) == 6


# ---------------------------------------------------------------------------
# P3 & P10: GlobalWindowAligner across zero-track middle window + continuous scale + blending
# ---------------------------------------------------------------------------

def test_p3_p10_global_window_graph_propagates_across_zero_track_window():
    K = _pinhole_K(96, 72, 96.0)
    n_frames = 12
    w2c = np.stack([_look_at_w2c(np.array([i * 0.12, 0.0, 0.0]), target=np.array([i * 0.12, 0.0, 4.0]))
                    for i in range(n_frames)], axis=0)
    k_mats = np.repeat(K[None], n_frames, axis=0)
    gt_depths = [_planar_depth_cv(w, K, 96, 72, plane_z=4.0, plane_slope_x=0.15) for w in w2c]

    windows = [(0, 6), (3, 9), (6, 12)]
    true_window_scales = [1.0, 0.5, 1.4]
    chunks = [
        [(gt_depths[s + k] / true_window_scales[w]).astype(np.float32) for k in range(e - s)]
        for w, (s, e) in enumerate(windows)
    ]

    ys, xs = np.meshgrid(np.arange(16, 56, 8), np.arange(20, 76, 8))
    uv = np.stack([xs.ravel(), ys.ravel()], axis=-1).astype(np.float64)
    colmap_tracks = {}
    for idx in (0, 1, 2, 9, 10, 11):
        zs = gt_depths[idx][uv[:, 1].astype(int), uv[:, 0].astype(int)].astype(np.float64)
        colmap_tracks[idx] = (uv, zs)

    aligned, report = local_depth_alignment.solve_global_window_graph(
        windows, chunks, w2c, k_mats,
        colmap_tracks=colmap_tracks, track_image_size=(96, 72),
    )
    assert report["enabled"] is True
    for w, expected_scale in enumerate(true_window_scales):
        assert abs(report["scales"][w] - expected_scale) / expected_scale < 0.06
        assert abs(report["shifts"][w]) < 0.08
    rel_err = np.median(np.abs(aligned[1][2] - gt_depths[5]) / gt_depths[5])
    assert rel_err < 0.03


def test_p3_p10_continuous_solver_handles_extreme_scale_and_blends_windows():
    K = _pinhole_K(100, 80, 100.0)
    w2c = np.stack([_look_at_w2c(np.array([i * 0.12, 0.0, 0.0])) for i in range(4)], axis=0)
    k_mats = np.repeat(K[None], 4, axis=0)
    gt = [_planar_depth_cv(w, K, 100, 80, plane_z=4.0, plane_slope_x=0.1) for w in w2c]

    pred1_w2 = (gt[1] / 1.85).astype(np.float32)
    pred1_w3 = (gt[1] / 0.72).astype(np.float32)
    windows = [(0, 1), (2, 4), (0, 3), (1, 4)]
    chunks = [
        [gt[0]],
        [gt[2], gt[3]],
        [gt[0].copy(), pred1_w2, gt[2].copy()],
        [pred1_w3, gt[2].copy(), gt[3].copy()],
    ]
    aligned, report = local_depth_alignment.align_window_predictions(
        windows, chunks, ["f0.png", "f1.png", "f2.png", "f3.png"],
        w2c, k_mats, sample_stride=4, min_pixels=100, min_partners=2,
        enable_global_window_graph=False,
    )
    assert "f1.png" not in report["depth_rejected"]
    kept_for_f1 = int(aligned[2][1] is not None) + int(aligned[3][0] is not None)
    assert kept_for_f1 == 2
    assert abs(report["frames"]["f1.png"]["shift"]) < 0.05


# ---------------------------------------------------------------------------
# P4: Posed 5-view DA3 recovery for DEPTH_REJECTED
# ---------------------------------------------------------------------------

def test_p4_posed_recovery_window_scales_from_anchor_depths(tmp_path):
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    for name in ("a0.png", "a1.png", "t.png"):
        Image.new("RGB", (40, 30), color=(100, 120, 140)).save(img_dir / name)

    class _MockPosedDA3:
        def __init__(self):
            self.called_with_extrinsics = False

        def inference(self, _paths, extrinsics=None, intrinsics=None, align_to_input_ext_scale=False, **_kwargs):
            self.called_with_extrinsics = extrinsics is not None and align_to_input_ext_scale
            return SimpleNamespace(
                depth=np.full((3, 30, 40), 2.0, dtype=np.float32),
                conf=np.full((3, 30, 40), 0.9, dtype=np.float32),
                intrinsics=np.repeat(_pinhole_K(40, 30, 40.0)[None], 3, axis=0),
            )

    model = _MockPosedDA3()
    anchor_depths = {
        "a0.png": np.full((30, 40), 4.0, dtype=np.float32),
        "a1.png": np.full((30, 40), 4.0, dtype=np.float32),
    }
    pred = da3_pose_free_recovery.run_posed_recovery_window(
        img_dir, "t.png", np.eye(4), ["a0.png", "a1.png"],
        {"a0.png": np.eye(4), "a1.png": np.eye(4)},
        anchor_depths, _pinhole_K(40, 30, 40.0), model,
    )
    assert model.called_with_extrinsics is True
    assert np.isclose(np.median(pred["depth"]), 4.0, rtol=1e-3)
    assert np.isclose(pred["batch_scale"], 2.0, rtol=1e-3)


def test_p4_run_scan_frame_recovery_uses_posed_da3_for_depth_rejected(tmp_path, monkeypatch):
    scan = tmp_path / "scan_0"
    (scan / "images").mkdir(parents=True)
    sparse = scan / "sparse" / "0"
    sparse.mkdir(parents=True)
    depth_dir = scan / "depth"
    (depth_dir / "depth_maps").mkdir(parents=True)
    K = _pinhole_K(80, 60, 80.0)
    names = [f"f{i}.png" for i in range(7)]
    w2cs = [_look_at_w2c(np.array([(i - 3) * 0.10, (i % 2) * 0.12, 0.0])) for i in range(7)]
    (scan / "images_manifest.json").write_text(json.dumps({"image_names": names}))
    (sparse / "cameras.txt").write_text("1 PINHOLE 80 60 80 80 40 30\n")
    rows = []
    for i, name in enumerate(names):
        Image.new("RGB", (80, 60)).save(scan / "images" / name)
        rows.extend((f"{i + 1} 1 0 0 0 {i} 0 0 1 {name}", ""))
        dmap = _room_corner_depth_cv(w2cs[i], K, 80, 60) if i != 3 else np.zeros((60, 80), dtype=np.float32)
        np.save(depth_dir / "depth_maps" / f"{Path(name).stem}.npy", dmap.astype(np.float16))
    (sparse / "images.txt").write_text("\n".join(rows) + "\n")
    (sparse / "points3D.txt").write_text("")
    np.savez(depth_dir / "poses_da3.npz", names=np.array(names), w2c=np.stack(w2cs), K=np.repeat(K[None], 7, axis=0))
    np.savez(depth_dir / "recovery_view_cloud.npz", points_world=_wall_preview_points())
    (depth_dir / "depth_alignment.json").write_text(json.dumps({"depth_rejected": ["f3.png"]}))
    (scan / "transforms.json").write_text(_valid_transforms_payload(names, 80, 60, 80.0))

    posed_calls = []

    def _mock_posed_window(image_dir, target_name, target_c2w_cv, anchor_names, anchor_c2w_cv, anchor_depth_maps, source_intrinsics, model, **kwargs):
        posed_calls.append(target_name)
        return {
            "depth": _room_corner_depth_cv(w2cs[3], K, 80, 60),
            "confidence": np.full((60, 80), 0.9, dtype=np.float32),
            "intrinsics": K.copy(),
            "batch_scale": 1.0,
        }

    monkeypatch.setattr(phase2_frame_recovery, "run_posed_recovery_window", _mock_posed_window)
    monkeypatch.setattr(phase2_frame_recovery, "run_pose_free_windows", lambda *a, **k: pytest.fail("Should recover via posed-DA3 without falling back to pose-free"))

    order = {
        "scan": "scan_0",
        "ordered_frames": [{"image_name": "f3.png", "status": "depth_rejected", "rank": 1}],
    }
    report = phase2_frame_recovery.run_scan_frame_recovery(
        scan, order, SimpleNamespace(_commit_hash="rev"),
        config=phase2_frame_recovery.RecoveryConfig(
            max_attempts=2,
            validation=phase2_recovery_geometry.DepthValidationPolicy(
                min_validation_views=2, sample_stride=2, min_inliers_per_view=20, min_total_inliers=40,
            ),
        ),
        publish_active=False,
    )
    assert posed_calls == ["f3.png"]
    by_name = {r["image_name"]: r for r in report["frames"]}
    row = by_name["f3.png"]
    assert row["recovery_status"] == "recovered"
    assert row["dense_cloud_eligible"] is True


# ---------------------------------------------------------------------------
# P5: LightGlue depth-lifted PnP + pose_only sidecar
# ---------------------------------------------------------------------------

def test_p5_lightglue_depth_pnp_and_pose_only_sidecar(tmp_path, monkeypatch):
    scan = tmp_path / "scan_0"
    db_dir = scan / "frame_matches"
    db_dir.mkdir(parents=True)
    db_path = db_dir / "colmap_matches.db"

    K = _pinhole_K(120, 90, 120.0)
    w2c_anchor = _look_at_w2c(np.array([-0.25, 0.0, 0.0]))
    w2c_target_gt = _look_at_w2c(np.array([0.20, 0.05, 0.0]))
    d_anchor = _planar_depth_cv(w2c_anchor, K, 120, 90, plane_z=3.5, plane_slope_x=0.15)

    ys, xs = np.meshgrid(np.arange(15, 76, 10), np.arange(20, 101, 12))
    u_a, v_a = xs.ravel().astype(np.float64), ys.ravel().astype(np.float64)
    z_a = d_anchor[v_a.astype(int), u_a.astype(int)].astype(np.float64)
    c2w_a = np.linalg.inv(w2c_anchor)
    pts_cam_a = np.stack([(u_a - K[0, 2]) / K[0, 0] * z_a, (v_a - K[1, 2]) / K[1, 1] * z_a, z_a], axis=-1)
    pts_w = pts_cam_a @ c2w_a[:3, :3].T + c2w_a[:3, 3]
    pts_cam_t = pts_w @ w2c_target_gt[:3, :3].T + w2c_target_gt[:3, 3]
    u_t = K[0, 0] * (pts_cam_t[:, 0] / pts_cam_t[:, 2]) + K[0, 2]
    v_t = K[1, 1] * (pts_cam_t[:, 1] / pts_cam_t[:, 2]) + K[1, 2]
    keep = (u_t >= 2) & (u_t < 118) & (v_t >= 2) & (v_t < 88) & (pts_cam_t[:, 2] > 0.5)
    u_a, v_a, u_t, v_t = u_a[keep], v_a[keep], u_t[keep], v_t[keep]

    kp_a = np.zeros((len(u_a), 6), dtype=np.float32)
    kp_a[:, 0], kp_a[:, 1] = u_a, v_a
    kp_t = np.zeros((len(u_t), 6), dtype=np.float32)
    kp_t[:, 0], kp_t[:, 1] = u_t, v_t
    matches = np.stack([np.arange(len(u_a), dtype=np.uint32), np.arange(len(u_t), dtype=np.uint32)], axis=-1)
    pair_id, swap = phase2_recovery_geometry._encode_colmap_pair_id(1, 2)
    if swap:
        matches = matches[:, ::-1].copy()

    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT)")
    conn.execute("CREATE TABLE keypoints (image_id INTEGER, rows INTEGER, cols INTEGER, data BLOB)")
    conn.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
    conn.execute("INSERT INTO images VALUES (1, 'anchor.png'), (2, 'target.png')")
    conn.execute("INSERT INTO keypoints VALUES (?, ?, ?, ?)", (1, len(kp_a), 6, kp_a.tobytes()))
    conn.execute("INSERT INTO keypoints VALUES (?, ?, ?, ?)", (2, len(kp_t), 6, kp_t.tobytes()))
    conn.execute("INSERT INTO two_view_geometries VALUES (?, ?, ?, ?)", (pair_id, len(matches), 2, matches.tobytes()))
    conn.commit()
    conn.close()

    refs = {"anchor.png": _reference_entry("anchor.png", d_anchor, w2c_anchor, K)}
    pnp_res = phase2_recovery_geometry.estimate_pose_from_lightglue_depth_pnp(
        scan, "target.png", K, refs, original_only_names={"anchor.png"},
    )
    assert pnp_res is not None
    pnp_c2w = pnp_res["pose"]
    gt_c2w = np.linalg.inv(w2c_target_gt)
    assert np.linalg.norm(pnp_c2w[:3, 3] - gt_c2w[:3, 3]) < 0.03
    rot_err = phase2_recovery_geometry._rotation_delta_degrees(pnp_c2w[:3, :3], gt_c2w[:3, :3])
    assert rot_err < 2.0

    scan_po = tmp_path / "scan_pose_only"
    (scan_po / "images").mkdir(parents=True)
    (scan_po / "sparse" / "0").mkdir(parents=True)
    (scan_po / "depth" / "depth_maps").mkdir(parents=True)
    K_po = _pinhole_K(80, 60, 80.0)
    names_po = ["a0.png", "a1.png", "a2.png", "a3.png", "a4.png", "a5.png", "missing.png"]
    w2cs_po = [_look_at_w2c(np.array([(i - 3) * 0.10, (i % 2) * 0.10, 0.0])) for i in range(7)]
    (scan_po / "images_manifest.json").write_text(json.dumps({"image_names": names_po}))
    (scan_po / "sparse/0/cameras.txt").write_text("1 PINHOLE 80 60 80 80 40 30\n")
    rows_po = []
    for i, name in enumerate(names_po[:6]):
        Image.new("RGB", (80, 60)).save(scan_po / "images" / name)
        rows_po.extend((f"{i + 1} 1 0 0 0 {i} 0 0 1 {name}", ""))
        np.save(scan_po / "depth/depth_maps" / f"{Path(name).stem}.npy", _planar_depth_cv(w2cs_po[i], K_po, 80, 60).astype(np.float16))
    Image.new("RGB", (80, 60)).save(scan_po / "images" / "missing.png")
    (scan_po / "sparse/0/images.txt").write_text("\n".join(rows_po) + "\n")
    (scan_po / "sparse/0/points3D.txt").write_text("")
    np.savez(scan_po / "depth/poses_da3.npz", names=np.array(names_po[:6]), w2c=np.stack(w2cs_po[:6]), K=np.repeat(K_po[None], 6, axis=0))
    np.savez(scan_po / "depth/recovery_view_cloud.npz", points_world=_wall_preview_points(4.0))
    (scan_po / "depth/depth_alignment.json").write_text("{}")
    (scan_po / "transforms.json").write_text(_valid_transforms_payload(names_po, 80, 60, 80.0))
    gt_miss_c2w = np.linalg.inv(w2cs_po[6])
    monkeypatch.setattr(
        phase2_frame_recovery,
        "estimate_pose_from_lightglue_depth_pnp",
        lambda *_a, **_k: {
            "source": "lightglue_depth_pnp",
            "pose": gt_miss_c2w,
            "inlier_count": 30,
            "inlier_ratio": 0.9,
            "median_reprojection_px": 0.5,
            "occupied_4x4_cells": 8,
            "matched_anchors": {"a0.png": 8, "a1.png": 8, "a2.png": 7, "a3.png": 7},
            "anchor_names": ["a0.png", "a1.png", "a2.png", "a3.png"],
        },
    )
    monkeypatch.setattr(
        phase2_frame_recovery,
        "run_posed_recovery_window",
        lambda *_a, **_k: {
            "depth": np.full((60, 80), 9.0, dtype=np.float32),
            "confidence": np.full((60, 80), 0.9, dtype=np.float32),
            "intrinsics": K_po.copy(),
            "batch_scale": 1.0,
        },
    )

    def _mock_posefree(*_args, **kwargs):
        src_names = list(kwargs.get("source_names") or ["missing.png", "a0.png", "a1.png", "a2.png", "a3.png"])
        anchors_used = [n for n in src_names if n != "missing.png"]
        return {
            "settings": {"process_res": 756},
            "summary": {"windows": 1, "inference_calls": 1, "model_inference_elapsed_s": 0.01},
            "windows": [{
                "window_id": "window_00",
                "image_names": ["missing.png", *anchors_used],
                "anchor_names": anchors_used,
                "query_names": ["missing.png"],
            }],
            "queries": [{
                "image": "missing.png",
                "status": "OK",
                "hypotheses": [{
                    "window_id": "window_00",
                    "anchor_names": anchors_used,
                    "camera_to_world_reference": gt_miss_c2w.tolist(),
                    "alignment_metrics": {
                        "da3_to_anchor_scale": 1.0,
                        "center_residual_p95_anchor_units": 0.005,
                        "orientation_residual_p95_deg": 0.5,
                    },
                }],
            }],
            "_in_memory_predictions": {
                "window_00::missing.png": {
                    "depth": np.full((60, 80), 9.0, dtype=np.float32),
                    "intrinsics": K_po.copy(),
                    "confidence": np.full((60, 80), 0.9, dtype=np.float32),
                },
            },
        }

    monkeypatch.setattr(phase2_frame_recovery, "run_pose_free_windows", _mock_posefree)
    report_po = phase2_frame_recovery.run_scan_frame_recovery(
        scan_po,
        {"scan": "scan_pose_only", "ordered_frames": [{"image_name": "missing.png", "status": "colmap_unregistered", "rank": 1}]},
        SimpleNamespace(_commit_hash="rev"),
        config=phase2_frame_recovery.RecoveryConfig(max_attempts=2),
        publish_active=False,
    )
    by_name_po = {r["image_name"]: r for r in report_po["frames"]}
    row_po = by_name_po["missing.png"]
    assert row_po["recovery_status"] == "pose_valid_depth_rejected"
    assert row_po["pose_valid"] is True and row_po["color_training_eligible"] is True and row_po["depth_valid"] is False
    assert (scan_po / "depth" / row_po["recovered_data"]).is_file()


# ---------------------------------------------------------------------------
# P6: Exact epipolar transfer, multi-storey ceiling guard, clean_recovered_depth_maps
# ---------------------------------------------------------------------------

def test_p6_exact_epipolar_transfer_and_scale_agnostic_ceiling():
    K = _pinhole_K(80, 60, 80.0)
    intr = _intrinsics_ns(80, 60, 80.0)
    c2w0 = np.eye(4, dtype=np.float64)
    c2w1 = np.eye(4, dtype=np.float64)
    c2w1[0, 3] = 0.35
    c2w1[2, 3] = 0.25
    d0 = np.full((60, 80), 3.0, dtype=np.float32)
    d1 = np.full((60, 80), 3.25, dtype=np.float32)

    c2w0[1, 3] = 4.5
    c2w1[1, 3] = 4.5
    down_norm = np.zeros((60, 80, 3), dtype=np.float32)
    down_norm[..., 1] = -1.0

    refined, stats = clean_depth_maps.gpu_multiview_depth_refine_and_carve(
        [d0, d1], np.stack([c2w0, c2w1]), intr, normal_maps=[down_norm, down_norm],
        device="cpu", min_consensus_views=0,
    )
    assert stats["freespace"] == 0
    assert np.median(np.abs(refined[0] - 3.0)) < 0.02

    reg_orig = d0.copy()
    rec_dirty = d1.copy()
    rec_dirty[20, 20] = 0.3
    cleaned_rec, _ = clean_depth_maps.clean_recovered_depth_maps(
        [rec_dirty], [None], c2w1[None], [down_norm], [reg_orig], c2w0[None], intr, device="cpu",
    )
    assert cleaned_rec[0][20, 20] == 0.0
    assert np.array_equal(reg_orig, d0)


# ---------------------------------------------------------------------------
# P7: Recovered StableNormal generation
# ---------------------------------------------------------------------------

def test_p7_recovered_stablenormal_generation(tmp_path):
    scan = tmp_path / "scan_0"
    (scan / "images").mkdir(parents=True)
    (scan / "00_ingestion").mkdir(parents=True)
    sparse = scan / "sparse" / "0"
    sparse.mkdir(parents=True)
    depth_dir = scan / "depth"
    (depth_dir / "normal_maps").mkdir(parents=True)
    (sparse / "cameras.txt").write_text("1 PINHOLE 16 12 16 16 8 6\n")
    (sparse / "images.txt").write_text("1 1 0 0 0 0 0 0 1 reg.png\n\n")
    tf_payload = _valid_transforms_payload(["reg.png"], 16, 12, 16.0)
    (scan / "transforms.json").write_text(tf_payload)
    (scan / "00_ingestion" / "transforms.json").write_text(tf_payload)
    Image.new("RGB", (16, 12)).save(scan / "images" / "reg.png")
    Image.new("RGB", (16, 12)).save(scan / "images" / "rec.png")
    Image.new("RGB", (16, 12)).save(scan / "images" / "poseonly.png")
    Image.new("RGB", (16, 12)).save(scan / "images" / "rejected.png")

    K = _pinhole_K(16, 12, 16.0)
    np.savez(depth_dir / "poses_da3.npz", names=np.array(["reg.png"]), w2c=np.eye(4)[None], K=K[None])
    np.save(depth_dir / "normal_maps" / "reg.npy", np.ones((12, 16, 3), dtype=np.float16))
    sig = "cached_sig"
    step_depth._update_phase2_manifest(
        depth_dir, sig, image_names=["reg.png"],
        normal_model_revision="test-rev", normal_complete=True,
    )

    manifest = depth_dir / "frame_recovery" / "r1" / "manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({
        "complete": True,
        "frames": [
            {"image_name": "rec.png", "pose_valid": True, "color_training_eligible": True},
            {"image_name": "poseonly.png", "pose_valid": True, "color_training_eligible": True},
            {"image_name": "rejected.png", "pose_valid": False, "color_training_eligible": False},
        ],
    }))
    (depth_dir / "frame_recovery_active.json").write_text(json.dumps({"manifest": "frame_recovery/r1/manifest.json"}))

    seen = []

    class _MockNormalEst:
        def estimate_normal(self, rgb):
            seen.append(rgb.shape[:2])
            out = np.zeros((*rgb.shape[:2], 3), dtype=np.float32)
            out[..., 2] = -1.0
            return out

    assert step_depth._missing_recovered_normal_rows(scan)
    ctx = step_depth.StepContext("test", scan)
    step_depth.run_scan_normal_estimation(
        scan, ctx, normal_estimator=_MockNormalEst(),
        normal_model="stablenormal", cache_signature=sig, normal_model_revision="test-rev",
    )
    assert (depth_dir / "normal_maps" / "rec.npy").is_file()
    assert (depth_dir / "normal_maps" / "poseonly.npy").is_file()
    assert not (depth_dir / "normal_maps" / "rejected.npy").exists()
    assert step_depth._missing_recovered_normal_rows(scan) == []
    # Recovered frames must only be processed for missing normal maps (rec + poseonly == 2), not rejected.
    first_count = len(seen)
    assert first_count >= 2
    step_depth.run_scan_normal_estimation(
        scan, ctx, normal_estimator=_MockNormalEst(),
        normal_model="stablenormal", cache_signature=sig, normal_model_revision="test-rev",
    )
    assert len(seen) - first_count <= 1  # recovered frames never recomputed once saved


# ---------------------------------------------------------------------------
# P8: Anchor provenance (>=3 original), diversity, original validation views
# ---------------------------------------------------------------------------

def test_p8_anchor_provenance_diversity_and_original_validation():
    names = [f"a{i}.png" for i in range(6)]
    c2ws = {
        n: np.linalg.inv(_look_at_w2c(np.array([i * 0.2, (i % 2) * 0.25, ((i + 1) % 3) * 0.15])))
        for i, n in enumerate(names)
    }
    overlaps = {n: {"overlap_ratio": 0.5, "support_pixels": 500} for n in names}

    empty_sets = phase2_recovery_geometry.select_recovery_anchor_sets(
        names, c2ws, overlaps, anchor_count=4, max_sets=2,
        original_accepted={"a0.png", "a1.png"}, min_original_anchors=3,
    )
    assert empty_sets == []

    diverse_sets = phase2_recovery_geometry.select_recovery_anchor_sets(
        names, c2ws, overlaps, anchor_count=4, max_sets=2,
        original_accepted=set(names), min_original_anchors=3, max_shared_between_sets=2,
    )
    assert len(diverse_sets) == 2
    assert len(set(diverse_sets[0]) & set(diverse_sets[1])) <= 2

    K = _pinhole_K(80, 60, 80.0)
    w2cs = [_look_at_w2c(np.array([(i - 1) * 0.15, 0.0, 0.0])) for i in range(3)]
    refs = [_reference_entry(f"r{i}.png", _planar_depth_cv(w, K, 80, 60, plane_z=3.0), w, K) for i, w in enumerate(w2cs)]
    target_d = _planar_depth_cv(w2cs[1], K, 80, 60, plane_z=3.0)
    res_fail = phase2_recovery_geometry.validate_depth_against_references(
        target_d, K, np.linalg.inv(w2cs[1]), refs,
        excluded_reference_names=set(),
        original_reference_names={"r0.png"},
        min_original_validation_views=2,
    )
    assert res_fail["status"] != "VALID"
    assert "original" in res_fail["reason"]


# ---------------------------------------------------------------------------
# P9: Float16 sliding-window cache storage
# ---------------------------------------------------------------------------

def test_p9_float16_sliding_window_cache(tmp_path):
    class _StubDA3:
        def inference(self, images, extrinsics=None, intrinsics=None, process_res=None, align_to_input_ext_scale=False, **_kwargs):
            n = len(images)
            return SimpleNamespace(
                depth=np.full((n, 28, 42), 2.5, dtype=np.float32),
                conf=np.full((n, 28, 42), 0.8, dtype=np.float32),
            )

    est = depth_priors.DepthPriorEstimator(device="cpu", process_res=42)
    est._da3_model = _StubDA3()
    imgs = [np.zeros((28, 42, 3), dtype=np.uint8) for _ in range(6)]
    w2c = np.repeat(np.eye(4)[None], 6, axis=0)
    K = np.repeat(_pinhole_K(42, 28, 42.0)[None], 6, axis=0)
    cache_dir = tmp_path / "da3_cache"
    windows, depths, confs = est.estimate_depth_sliding_window(
        imgs, extrinsics=w2c, intrinsics=K, chunk_size=6, overlap=3,
        cache_dir=cache_dir, cache_identity="test-f16", defer_fusion=True,
    )
    assert windows == [(0, 6)]
    assert depths[0][0].dtype == np.float16
    assert confs[0][0].dtype == np.float16
    npz_files = list(cache_dir.glob("*.npz"))
    assert len(npz_files) == 1
    with np.load(npz_files[0]) as cached:
        assert cached["depth_0"].dtype == np.float16
        assert cached["conf_0"].dtype == np.float16


# ---------------------------------------------------------------------------
# F1-F5: High-res normal covariance fix, track-anchored alignment & gating
# ---------------------------------------------------------------------------

def test_f1_surface_normals_unit_norm_at_close_range_high_res():
    intr = _intrinsics_ns(1080, 1920, 1381.4)
    # Close tilted 45-deg wall at ~0.85m where raw unnormalized cov cross-products underflow 1e-8
    ys, xs = np.mgrid[0:1920, 0:1080].astype(np.float32)
    wall = (0.85 + 0.0005 * (xs - 540)).astype(np.float32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    normals = depth_priors.compute_surface_normals(wall, intr, device=device)
    norms = np.linalg.norm(normals, axis=-1)
    interior = norms[8:-8, 8:-8]
    assert np.mean(interior > 0.99) > 0.999

    _, cleared = clean_depth_maps.clean_grazing_angles(wall, normals, intr, max_grazing_angle_deg=85.0)
    assert cleared / wall.size < 0.001

    # Also verify degenerate zero normals do not erase pixels when grazing filter runs
    zero_normals = np.zeros_like(normals)
    _, cleared_zero = clean_depth_maps.clean_grazing_angles(wall, zero_normals, intr, max_grazing_angle_deg=85.0)
    assert cleared_zero == 0


def test_f2_local_alignment_anchored_to_colmap_tracks():
    K = _pinhole_K(100, 80, 100.0)
    w2c = np.stack([_look_at_w2c(np.array([i * 0.12, 0.0, 0.0])) for i in range(4)], axis=0)
    k_mats = np.repeat(K[None], 4, axis=0)
    gt = [_planar_depth_cv(w, K, 100, 80, plane_z=4.0, plane_slope_x=0.1) for w in w2c]

    # Partners 0, 2, 3 are all corrupted by a 1.35x global error in references, while frame 1 is exact (1.0x)
    # and agrees with COLMAP tracks to < 1 cm: local alignment must NOT hijack frame 1 to 1.35x!
    windows = [(0, 1), (2, 4), (0, 3), (1, 4)]
    chunks = [
        [(gt[0] * 1.35).astype(np.float32)],
        [(gt[2] * 1.35).astype(np.float32), (gt[3] * 1.35).astype(np.float32)],
        [(gt[0] * 1.35).astype(np.float32), gt[1].copy(), (gt[2] * 1.35).astype(np.float32)],
        [gt[1].copy(), (gt[2] * 1.35).astype(np.float32), (gt[3] * 1.35).astype(np.float32)],
    ]
    ys, xs = np.meshgrid(np.arange(16, 64, 8), np.arange(20, 80, 8))
    uv = np.stack([xs.ravel(), ys.ravel()], axis=-1).astype(np.float64)
    zs = gt[1][uv[:, 1].astype(int), uv[:, 0].astype(int)].astype(np.float64)
    colmap_tracks = {1: (uv, zs)}

    aligned, report = local_depth_alignment.align_window_predictions(
        windows, chunks, ["f0.png", "f1.png", "f2.png", "f3.png"],
        w2c, k_mats, sample_stride=4, min_pixels=80, min_partners=2,
        colmap_tracks=colmap_tracks, track_image_size=(100, 80),
        enable_global_window_graph=False,
    )
    assert "f1.png" in report["depth_rejected"]
    assert aligned[2][1] is None and aligned[3][0] is None


def test_f3_global_window_graph_normalized_tracks_narrow_span():
    K = _pinhole_K(96, 72, 96.0)
    n_frames = 9
    w2c = np.stack([_look_at_w2c(np.array([i * 0.12, 0.0, 0.0])) for i in range(n_frames)], axis=0)
    k_mats = np.repeat(K[None], n_frames, axis=0)
    # Narrow flat wall at Z=2.0m (span ~ 0.02m) with 1000+ dense tracks and slight depth noise
    rng = np.random.RandomState(42)
    gt = [np.full((72, 96), 2.0, dtype=np.float32) for _ in range(n_frames)]
    windows = [(0, 6), (3, 9)]
    chunks = [[d.copy() for d in gt[s:e]] for s, e in windows]

    uv = np.column_stack([rng.uniform(10, 86, 400), rng.uniform(10, 62, 400)])
    z_noisy = 2.0 + rng.normal(0.0, 0.005, size=400)
    colmap_tracks = {i: (uv, z_noisy) for i in range(n_frames)}

    _aligned, report = local_depth_alignment.solve_global_window_graph(
        windows, chunks, w2c, k_mats,
        colmap_tracks=colmap_tracks, track_image_size=(96, 72),
    )
    assert report["enabled"] is True
    for s, t in zip(report["scales"], report["shifts"]):
        assert 0.95 <= s <= 1.05
        assert abs(t) < 0.02


def test_f4_chunk_track_aligner_rejects_high_residual_with_many_tracks():
    names = ["good0.jpg", "good1.jpg", "good2.jpg", "corrupted_degenerate.jpg", "corrupted_close_surface.jpg"]
    images, points = {}, {}
    rng = np.random.RandomState(7)
    pid = 0
    for nm in names:
        uv, ids = [], []
        for _ in range(40):
            u, v = rng.uniform(5, 155), rng.uniform(5, 115)
            if nm == "corrupted_close_surface.jpg":
                z = 0.65 + 0.15 * rng.rand()  # med_z < 0.85 while pred > 1.5, but 40 tracks (must reject!)
            else:
                z = 1.0 + 3.0 * rng.rand()
            points[pid] = {"xyz": np.array([0.0, 0.0, z]), "error": 0.3, "track_len": 4}
            uv.append([u, v])
            ids.append(pid)
            pid += 1
        images[nm] = {
            "R_w2c": np.eye(3), "t_w2c": np.zeros(3),
            "obs_xy": np.array(uv), "p3d_ids": np.array(ids, dtype=np.int64),
        }

    def _dmap_for(nm):
        d = np.zeros((120, 160), dtype=np.float32)
        for (u, v), p in zip(images[nm]["obs_xy"], images[nm]["p3d_ids"]):
            d[int(round(v)), int(round(u))] = points[p]["xyz"][2]
        d[d == 0] = 2.0
        return d

    aligner = depth_priors.ChunkTrackAligner(names, images, points, max_residual_m=0.08)
    # Seed valid history first
    good_d = [_dmap_for(n) for n in ("good0.jpg", "good1.jpg", "good2.jpg")]
    assert all(x is not None for x in aligner([0, 1, 2], good_d))

    # 1) Degenerate fallback (is_degenerate=True) with 40 conflicting tracks -> must NOT keep def_s * bad_d!
    bad_d1 = np.full((120, 160), 12.0, dtype=np.float32)
    assert aligner([3], [bad_d1])[0] is None
    assert "corrupted_degenerate.jpg" in aligner.unreliable_frames()

    # 2) Close surface with 40 tracks (previously hit sample_is_collapsed!) -> must NOT keep!
    bad_d2 = np.full((120, 160), 2.5, dtype=np.float32)
    out2 = aligner([0, 1, 2, 4], [*good_d, bad_d2])
    assert out2[0] is not None and out2[3] is None
    assert "corrupted_close_surface.jpg" in aligner.unreliable_frames()


def test_f5_post_fusion_track_consistency_gate():
    names = ["ok.jpg", "corrupt_cluster.jpg"]
    d_ok = np.full((60, 80), 2.5, dtype=np.float32)
    d_bad = np.full((60, 80), 1.6, dtype=np.float32)  # 36% error vs 2.5m tracks

    class _StubAligner:
        def _sample(self, idx, dmap):
            vals = dmap[10:30, 10:30].ravel()[:30].astype(np.float64)
            return vals, np.full_like(vals, 2.5)

    errs, outliers = step_depth._colmap_track_consistency_outliers(
        [d_ok, d_bad], names, _StubAligner(),
    )
    assert outliers == ["corrupt_cluster.jpg"]
    assert errs["ok.jpg"] == 0.0
    assert abs(errs["corrupt_cluster.jpg"] - 0.9) < 1e-4


# ---------------------------------------------------------------------------
# S1-S5: Shrunken clique prevention, detection & ceiling override
# ---------------------------------------------------------------------------

def test_s1_local_alignment_blocks_unanchored_scale_collapse():
    K = _pinhole_K(100, 80, 100.0)
    w2c = np.stack([_look_at_w2c(np.array([i * 0.08, 0.0, 0.0])) for i in range(10)], axis=0)
    c2w = np.linalg.inv(w2c)
    k_mats = np.repeat(K[None], 10, axis=0)
    names = [f"f{i}.png" for i in range(10)]

    # 1) Partner diversity reserves slots for non-local/anchored frames even when local frames are closer
    refs_all = [np.ones((80, 100), dtype=np.float32)] * 10
    partners = local_depth_alignment._candidate_partners(
        4, c2w, refs_all, 4, anchored_indices={0, 9}, nonlocal_gap=3,
    )
    assert any(abs(p - 4) > 3 for p in partners)

    # 2) Unanchored frame surrounded by 3.7x-closer fake references cannot collapse via 0.27x scale
    gt = [_planar_depth_cv(w, K, 100, 80, plane_z=2.5) for w in w2c]
    shrunk = [_planar_depth_cv(w, K, 100, 80, plane_z=0.68) for w in w2c]
    # f2 has true depth ~2.5m while overlap partners are at ~0.68m (ratio ~0.27, outside [0.50, 2.00])
    windows = [(0, 1), (1, 4), (4, 5)]
    chunks = [
        [shrunk[0]],
        [shrunk[1], gt[2].copy(), shrunk[3]],
        [shrunk[4]],
    ]
    aligned, report = local_depth_alignment.align_window_predictions(
        windows, chunks, names[:5], w2c[:5], k_mats[:5],
        sample_stride=4, min_pixels=80, min_partners=2,
        enable_global_window_graph=False,
    )
    assert "f2.png" in report["depth_rejected"]
    assert aligned[1][1] is None


def test_s2_chunk_track_aligner_rejects_sparse_unique_point_scale_collapse():
    names = [f"good{i}.jpg" for i in range(3)] + [f"burst{i}.jpg" for i in range(3)]
    images, points = {}, {}
    rng = np.random.RandomState(42)

    # Healthy frames at distinct camera positions with 25 unique tracks at true z=2.0..3.5m
    pid = 0
    for i in range(3):
        uv, ids = [], []
        for _ in range(25):
            u, v = rng.uniform(10, 150), rng.uniform(10, 110)
            z = 1.5 + 2.0 * rng.rand()
            points[pid] = {"xyz": np.array([i * 0.5, 0.0, z]), "error": 0.3, "track_len": 4}
            uv.append([u, v])
            ids.append(pid)
            pid += 1
        images[f"good{i}.jpg"] = {
            "R_w2c": np.eye(3), "t_w2c": np.array([-i * 0.5, 0.0, 0.0]),
            "obs_xy": np.array(uv), "p3d_ids": np.array(ids, dtype=np.int64),
        }

    # Burst frames: 5 unique points repeated across 3 frames (15 obs total) at bogus close depth z=0.7m,
    # PLUS 3 zero-baseline points observed at exact identical camera position (must be filtered!)
    shared_pids = []
    for k in range(5):
        points[pid] = {"xyz": np.array([1.0, 0.0, 0.70 + 0.02 * k]), "error": 0.2, "track_len": 3}
        shared_pids.append(pid)
        pid += 1
    micro_pids = []
    for k in range(3):
        points[pid] = {"xyz": np.array([1.0, 0.0, 0.05]), "error": 0.2, "track_len": 3}
        micro_pids.append(pid)
        pid += 1
    for i in range(3):
        uv = [[30 + 20 * k, 40 + 5 * k] for k in range(5)] + [[10 + 10 * k, 10] for k in range(3)]
        images[f"burst{i}.jpg"] = {
            "R_w2c": np.eye(3), "t_w2c": np.array([-1.0, 0.0, 0.0]),  # identical cam center -> diam=0 for micro_pids
            "obs_xy": np.array(uv, dtype=np.float64),
            "p3d_ids": np.array(shared_pids + micro_pids, dtype=np.int64),
        }

    def _dmap_for_good(idx_i):
        nm = f"good{idx_i}.jpg"
        d = np.full((120, 160), 2.5, dtype=np.float32)
        for (u, v), p in zip(images[nm]["obs_xy"], images[nm]["p3d_ids"]):
            d[int(round(v)), int(round(u))] = points[p]["xyz"][2]
        return d

    aligner = depth_priors.ChunkTrackAligner(names, images, points, max_residual_m=0.08)
    good_d = [_dmap_for_good(i) for i in range(3)]
    assert all(x is not None for x in aligner([0, 1, 2], good_d))
    hist_len_before = len(aligner._history_scales)

    # Burst predicts realistic 2.0m depth; only 5 unique sparse points at 0.7m (ratio=0.35, mad=0)
    burst_d = [np.full((120, 160), 2.0, dtype=np.float32) for _ in range(3)]
    out_burst = aligner([3, 4, 5], burst_d)
    assert aligner.degenerate_windows == 1
    assert len(aligner._history_scales) == hist_len_before
    # Kept at scene history scale (~1.0 -> 2.0m), NOT crushed to 0.7m!
    assert all(x is not None and float(np.median(x)) > 1.7 for x in out_burst)


def test_s3_nonlocal_freespace_clique_detector_flags_shrunken_clique():
    K = _pinhole_K(100, 80, 100.0)
    w2c = np.stack([_look_at_w2c(np.array([i * 0.12, 0.0, 0.0])) for i in range(12)], axis=0)
    k_mats = np.repeat(K[None], 12, axis=0)
    names = [f"f{i}.png" for i in range(12)]
    gt = [_planar_depth_cv(w, K, 100, 80, plane_z=2.5) for w in w2c]
    depths = [g.copy() for g in gt]
    for k in (5, 6, 7):
        depths[k] = np.full((80, 100), 0.55, dtype=np.float32)

    class _StubAligner:
        def _sample(self, idx, dmap):
            if idx in (0, 1, 2, 9, 10, 11):
                vals = dmap[10:40, 10:40].ravel()[:30].astype(np.float64)
                return vals, np.full_like(vals, 2.5)
            return None

    stats, outliers = step_depth._nonlocal_freespace_clique_outliers(
        depths, w2c, k_mats, names, aligner=_StubAligner(), nonlocal_gap=2, stride=4, min_observed=50,
    )
    assert outliers == ["f5.png", "f6.png", "f7.png"]
    for name in outliers:
        assert stats[name]["flagged"] is True
        assert stats[name]["agreement_frac"] < 0.05


def test_s4_clean_depth_maps_overrides_ceiling_guard_on_severe_contradiction():
    intrinsics = clean_depth_maps.CameraIntrinsics(
        w=80, h=60, fl_x=80.0, fl_y=80.0, cx=40.0, cy=30.0,
        camera_model="OPENCV", camera_angle_x=0.9, k1=0.0, k2=0.0, p1=0.0, p2=0.0,
    )
    # 10 OpenGL c2w matrices looking slightly upward along -Z (+Y up)
    c2w_list = []
    for i in range(10):
        # Camera at (i*0.03, 0, 0), rotated 35 deg around +X so -Z looks up towards +Y ceiling
        ang = np.deg2rad(35.0)
        R = np.array([
            [1.0, 0.0, 0.0],
            [0.0, np.cos(ang), -np.sin(ang)],
            [0.0, np.sin(ang), np.cos(ang)],
        ], dtype=np.float32)
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = R
        T[0, 3] = i * 0.03
        c2w_list.append(T)
    c2w_gl = np.stack(c2w_list, axis=0)

    # Frame 0 depth sits at close d=1.2m -> world Y >= 0.7 > cam_y(0) + min_ceiling_offset,
    # while distant frames 7,8,9 see true surface behind it at d=3.2m.
    d_bad = np.full((60, 80), 1.2, dtype=np.float32)
    d_far = np.full((60, 80), 3.2, dtype=np.float32)
    # Center patch of normals points downward in world (-Y), triggering is_ceiling protection
    n_cam_down = np.zeros((60, 80, 3), dtype=np.float32)
    # World (0, -1, 0) expressed in cam coords: R^T @ [0, -1, 0]
    n_local = c2w_gl[0, :3, :3].T @ np.array([0.0, -1.0, 0.0], dtype=np.float32)
    n_cam_down[:, :] = n_local

    # Case A: frames 1..6 also shrunk (local clique), frames 7..9 see true d=3.2m behind
    depths_a = [d_bad.copy() for _ in range(7)] + [d_far.copy() for _ in range(3)]
    normals = [n_cam_down.copy() for _ in range(10)]
    cleaned_a, _ = clean_depth_maps.gpu_multiview_depth_refine_and_carve(
        depth_maps=depths_a, c2w_mats=c2w_gl, intrinsics=intrinsics,
        normal_maps=normals, max_neighbors=8, freespace_margin_m=0.08,
        enable_depth_alignment=False, min_consensus_views=0, device="cpu", target_indices=[0],
    )
    # Severe contradiction against non-local frames 7..9 must carve even under is_ceiling!
    assert float(np.mean(cleaned_a[0][5:-5, 22:-5] > 0.2)) == 0.0

    # Case B: all observers agree on true ceiling depth d=3.2m -> is_ceiling / normal surface preserved
    depths_b = [d_far.copy() for _ in range(10)]
    cleaned_b, _ = clean_depth_maps.gpu_multiview_depth_refine_and_carve(
        depth_maps=depths_b, c2w_mats=c2w_gl, intrinsics=intrinsics,
        normal_maps=normals, max_neighbors=8, freespace_margin_m=0.08,
        enable_depth_alignment=False, min_consensus_views=0, device="cpu", target_indices=[0],
    )
    assert float(np.mean(cleaned_b[0] > 0.2)) > 0.85


def test_s5_cross_view_scale_outliers_catches_shrunken_clique_via_nonlocal_wide_ratio():
    K = _pinhole_K(100, 80, 100.0)
    w2c = np.stack([_look_at_w2c(np.array([i * 0.12, 0.0, 0.0])) for i in range(12)], axis=0)
    names = [f"f{i}.png" for i in range(12)]
    gt = [_planar_depth_cv(w, K, 100, 80, plane_z=2.5) for w in w2c]
    depths = [g.copy() for g in gt]
    for k in (5, 6, 7):
        depths[k] = np.full((80, 100), 0.70, dtype=np.float32)  # obs / pz ~= 3.57 > 1.40

    ratios, outliers = depth_priors.cross_view_scale_outliers(
        depths, w2c, K, names, tol=0.08, max_partners_per_frame=8, min_pixels=80, min_partners=2, subsample=1, device="cpu",
    )
    for k in (5, 6, 7):
        assert f"f{k}.png" in outliers
        assert ratios[f"f{k}.png"] > 2.0
    for k in (0, 1, 2, 3, 9, 10, 11):
        assert f"f{k}.png" not in outliers


def test_s6_locked_colmap_posed_validation_blocks_freespace_contradiction_and_accepts_corner_overlap(tmp_path):
    K = _pinhole_K(100, 80, 100.0)
    w2c0 = _look_at_w2c(np.array([0.0, 0.0, 0.0]))
    c2w0 = np.linalg.inv(w2c0)
    # Two reference views: ref_agree at z=2.5 (close offset) and ref_wall at z=2.5
    w2c_r1 = _look_at_w2c(np.array([0.08, 0.0, 0.0]))
    w2c_r2 = _look_at_w2c(np.array([-0.08, 0.0, 0.0]))
    gt0 = _planar_depth_cv(w2c0, K, 100, 80, plane_z=2.5)
    gt_r1 = _planar_depth_cv(w2c_r1, K, 100, 80, plane_z=2.5)
    gt_r2 = _planar_depth_cv(w2c_r2, K, 100, 80, plane_z=2.5)

    # 1) Free-space contradiction guard rejects a shrunken 0.55m depth map even if one view matches 0.55m!
    shrunken0 = np.full((80, 100), 0.55, dtype=np.float32)
    shrunken_r1 = np.full((80, 100), 0.55, dtype=np.float32)
    policy_guard = phase2_recovery_geometry.DepthValidationPolicy(
        min_occupied_cells_per_view=2,
        min_inlier_ratio_per_view=0.20,
        max_severe_freespace_ratio=0.25,
        min_freespace_check_samples=50,
        sample_stride=4,
    )
    refs_mixed = [
        {"image_name": "r1.png", "depth": shrunken_r1, "intrinsics": K, "w2c": w2c_r1},
        {"image_name": "r2.png", "depth": gt_r2, "intrinsics": K, "w2c": w2c_r2},
    ]
    res_bad = phase2_recovery_geometry.validate_depth_against_references(
        shrunken0, K, c2w0, refs_mixed, excluded_reference_names=set(), policy=policy_guard,
    )
    assert res_bad["status"] == "INCONSISTENT"
    assert "free space" in res_bad["reason"]

    # 2) Corner overlap with only 2 occupied 4x4 cells passes locked-pose validation while default (4 cells) rejected it
    slanted0 = _planar_depth_cv(w2c0, K, 100, 80, plane_z=2.5, plane_slope_x=0.2)
    r1_slanted = _planar_depth_cv(w2c_r1, K, 100, 80, plane_z=2.5, plane_slope_x=0.2)
    r2_slanted = _planar_depth_cv(w2c_r2, K, 100, 80, plane_z=2.5, plane_slope_x=0.2)
    # Give r1/r2 a narrow horizontal corner strip (only ~2 4x4 cells) + tilted box
    r1_strip = np.zeros_like(r1_slanted)
    r2_strip = np.zeros_like(r2_slanted)
    r1_strip[30:55, 78:98] = r1_slanted[30:55, 78:98]
    r2_strip[30:55, 78:98] = r2_slanted[30:55, 78:98]
    # Offset center depth slightly in depth map so 3D support isn't purely coplanar
    slanted0[42:55, 80:98] += 0.25
    r1_strip[42:55, 80:98] += 0.25
    r2_strip[42:55, 80:98] += 0.25
    refs_strip = [
        {"image_name": "r1.png", "depth": r1_strip, "intrinsics": K, "w2c": w2c_r1},
        {"image_name": "r2.png", "depth": r2_strip, "intrinsics": K, "w2c": w2c_r2},
    ]
    res_strict = phase2_recovery_geometry.validate_depth_against_references(
        slanted0, K, c2w0, refs_strip, excluded_reference_names=set(),
        policy=phase2_recovery_geometry.DepthValidationPolicy(sample_stride=2),
    )
    assert res_strict["status"] != "VALIDATED"
    res_locked = phase2_recovery_geometry.validate_depth_against_references(
        slanted0, K, c2w0, refs_strip, excluded_reference_names=set(),
        policy=phase2_recovery_geometry.DepthValidationPolicy(
            min_occupied_cells_per_view=2,
            min_inlier_ratio_per_view=0.20,
            max_severe_freespace_ratio=0.25,
            min_freespace_check_samples=50,
            sample_stride=2,
        ),
    )
    assert res_locked["status"] == "VALIDATED"


def test_fix1_fix2_default_freespace_guard_and_spatial_depth_tilt_detection():
    # Fix #1: default DepthValidationPolicy enables max_severe_freespace_ratio=0.25
    assert phase2_recovery_geometry.DepthValidationPolicy().max_severe_freespace_ratio == 0.25

    # Fix #2: _colmap_track_consistency_outliers catches a depth map with 0 median error
    # but strong spatial tilt across the image, while ignoring sharp step-edge outliers.
    h, w = 80, 100
    ys, xs = np.mgrid[10:70:8, 10:90:8]
    uv = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)
    z_gt = np.full(len(uv), 2.5, dtype=np.float64)

    class _TiltAligner:
        image_size = (w, h)
        _tracks = {0: (uv, z_gt), 1: (uv, z_gt), 2: (uv, z_gt)}

        def _sample(self, idx, dmap):
            uu = np.clip(np.round(uv[:, 0]).astype(int), 0, w - 1)
            vv = np.clip(np.round(uv[:, 1]).astype(int), 0, h - 1)
            return dmap[vv, uu].astype(np.float64), z_gt

    # Frame 0: clean 2.5m
    d_clean = np.full((h, w), 2.5, dtype=np.float32)
    # Frame 1: linear tilted ramp (-18% on left to +18% on right)
    uu_grid = (np.arange(w)[None, :] / float(w)) - 0.5
    d_tilted = np.broadcast_to(2.5 * (1.0 + 0.36 * uu_grid), (h, w)).astype(np.float32)
    # Frame 2: sharp background step on only 12% of pixels (not a global tilt)
    d_edge = np.full((h, w), 2.5, dtype=np.float32)
    d_edge[:, :18] = 4.0

    errs, outliers = step_depth._colmap_track_consistency_outliers(
        [d_clean, d_tilted, d_edge],
        ["clean.jpg", "tilted.jpg", "edge.jpg"],
        _TiltAligner(),
    )
    assert "tilted.jpg" in outliers
    assert "clean.jpg" not in outliers
    assert "edge.jpg" not in outliers
    assert step_depth._has_spatial_depth_tilt(1, d_tilted, _TiltAligner()) is True
    assert step_depth._has_spatial_depth_tilt(2, d_edge, _TiltAligner()) is False


def _write_surfel_ply(path: Path, xyz: np.ndarray, normals: np.ndarray) -> None:
    from plyfile import PlyData, PlyElement

    dtype = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ]
    arr = np.zeros(len(xyz), dtype=dtype)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    arr["nx"], arr["ny"], arr["nz"] = normals[:, 0], normals[:, 1], normals[:, 2]
    arr["red"], arr["green"], arr["blue"] = 128, 128, 128
    PlyData([PlyElement.describe(arr, "vertex")], text=False).write(str(path))


def test_regularize_guided_detect_up_tilted_room_and_wall_dominated(tmp_path):
    rng = np.random.default_rng(7)
    ang = np.radians(11.5)
    c, s = np.cos(ang), np.sin(ang)
    R_tilt = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)

    def _rect(n, center, u_axis, v_axis, su, sv, normal):
        p = (
            np.asarray(center)[None, :]
            + np.outer(rng.uniform(-su * 0.5, su * 0.5, n), u_axis)
            + np.outer(rng.uniform(-sv * 0.5, sv * 0.5, n), v_axis)
        )
        return p @ R_tilt.T, np.tile(np.asarray(normal) @ R_tilt.T, (n, 1))

    # Room tilted 11.5 deg around X: floor + left wall + right wall
    floor = _rect(8000, [0.0, 2.0, 0.0], [1, 0, 0], [0, 0, 1], 4.0, 2.4, [0, 1, 0])
    w_left = _rect(8000, [0.0, 3.2, -1.2], [1, 0, 0], [0, 1, 0], 4.0, 2.4, [0, 0, 1])
    w_right = _rect(8000, [0.0, 3.2, 1.2], [1, 0, 0], [0, 1, 0], 4.0, 2.4, [0, 0, -1])

    xyz = np.vstack([floor[0], w_left[0], w_right[0]]) + rng.normal(0.0, 0.002, (24000, 3))
    nrm = np.vstack([floor[1], w_left[1], w_right[1]])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)

    up_det = regularize_planes.detect_up(nrm)
    expected_up = R_tilt @ np.array([0.0, 1.0, 0.0])
    assert np.degrees(np.arccos(np.clip(abs(float(np.dot(up_det, expected_up))), 0.0, 1.0))) < 1.0

    src = tmp_path / "tilted_room.ply"
    dst = tmp_path / "tilted_room_out.ply"
    _write_surfel_ply(src, xyz, nrm)
    args = regularize_planes.default_args(
        up=None, dist_thr=0.05, wall_tol=10.0, floor_tol=8.0, min_bbox_area=5.0,
        normal_tol=28.0, min_inliers=500, merge_angle=15.0, max_gap=0.25, no_storeys=True,
    )
    rep = regularize_planes.regularize(src, dst, args, write_diagnostics=False)
    applied = [g for g in rep["groups"] if g.get("applied")]
    verts = [g for g in applied if g["kind"] == "vertical"]
    horiz = [g for g in applied if g["kind"] == "horizontal"]
    assert len(verts) == 2 and len(horiz) == 1
    assert all(g["rotation_deg"] < 2.0 for g in applied)

    # Both walls must be parallel (< 0.5 deg) and orthogonal to the floor (90 +- 0.5 deg)
    n_w0 = np.array(verts[0]["normal"])
    n_w1 = np.array(verts[1]["normal"])
    n_fl = np.array(horiz[0]["normal"])
    assert np.degrees(np.arccos(np.clip(abs(float(np.dot(n_w0, n_w1))), 0.0, 1.0))) < 0.5
    assert abs(np.degrees(np.arccos(np.clip(abs(float(np.dot(n_w0, n_fl))), 0.0, 1.0))) - 90.0) < 0.5

    # Wall-dominated cloud tilted 4 deg off +Y must NOT flip 90 deg onto X axis
    ang4 = np.radians(4.0)
    R4 = np.array([[np.cos(ang4), -np.sin(ang4), 0.0], [np.sin(ang4), np.cos(ang4), 0.0], [0.0, 0.0, 1.0]])
    n_walls_dom = np.vstack([
        np.tile(R4 @ np.array([1.0, 0.0, 0.0]), (25000, 1)),
        np.tile(R4 @ np.array([0.0, 1.0, 0.0]), (5000, 1)),
    ])
    up_dom = regularize_planes.detect_up(n_walls_dom)
    assert abs(float(up_dom[1])) > 0.95


def test_regularize_steep_clutter_not_sloped_and_floor_relative_furniture(tmp_path):
    rng = np.random.default_rng(11)
    # 1) 79 deg pitch (11 deg off vertical): must be classified 'other', never 'sloped'
    pitch79 = np.radians(79.0)
    n_steep = np.array([0.0, np.cos(pitch79), np.sin(pitch79)])
    up = np.array([0.0, 1.0, 0.0])
    planes = [{"normal": n_steep}]
    regularize_planes.classify(planes, up, wall_tol_deg=10.0, floor_tol_deg=8.0, max_sloped_deg=60.0)
    assert planes[0]["kind"] == "other"

    # End-to-end check that a large 79 deg clutter surface is rejected and NOT applied/filled
    n_pts = 4000
    t1 = np.array([1.0, 0.0, 0.0])
    t2 = np.cross(n_steep, t1)
    pts_steep = (
        np.array([0.0, 3.2, 0.0])[None, :]
        + np.outer(rng.uniform(-1.5, 1.5, n_pts), t1)
        + np.outer(rng.uniform(-1.2, 1.2, n_pts), t2)
    ) + rng.normal(0.0, 0.002, (n_pts, 3))
    nrms_steep = np.tile(n_steep, (n_pts, 1))
    src = tmp_path / "steep_clutter.ply"
    dst = tmp_path / "steep_clutter_out.ply"
    _write_surfel_ply(src, pts_steep, nrms_steep)
    args = regularize_planes.default_args(up=1, min_bbox_area=2.0, fill=0.05, no_storeys=True)
    rep = regularize_planes.regularize(src, dst, args, write_diagnostics=False)
    assert all(not g.get("applied") for g in rep["groups"])
    assert any(g["kind"] == "other" for g in rep["groups"])

    # 2) Floor-relative height check: floor at Y=2.0, ceiling at Y=4.5
    # A 30 deg sloped plane at Y=4.2 (roof, +2.2m above floor) stays 'sloped' & keep=True,
    # while a 30 deg sloped plane at Y=2.4 (bed/furniture, +0.4m above floor) becomes 'furniture' & keep=False.
    xyz_room = np.vstack([
        np.column_stack([rng.uniform(-2, 2, 1000), np.full(1000, 2.0), rng.uniform(-2, 2, 1000)]),
        np.column_stack([rng.uniform(-2, 2, 1000), np.full(1000, 4.5), rng.uniform(-2, 2, 1000)]),
    ])
    pitch30 = np.radians(30.0)
    n30 = np.array([0.0, np.cos(pitch30), np.sin(pitch30)])
    fitted = [
        {"kind": "sloped", "keep": True, "normal": n30, "centroid": np.array([0.0, 4.2, 0.0])},
        {"kind": "sloped", "keep": True, "normal": n30, "centroid": np.array([0.0, 2.4, 0.0])},
    ]
    regularize_planes.filter_furniture_planes(fitted, xyz_room, up=up)
    assert fitted[0]["kind"] == "sloped" and fitted[0]["keep"] is True
    assert fitted[1]["kind"] == "furniture" and fitted[1]["keep"] is False

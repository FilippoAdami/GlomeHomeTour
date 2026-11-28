#!/usr/bin/env python3
"""Dense Camera Pose Recovery via RoMa and Progressive Depth-Grounded PnP.

This module recovers camera poses for images that failed sparse SfM (COLMAP) registration
by utilizing dense feature matching (RoMa indoor model) paired with metric depth maps.
It implements an outside-in progressive frontier strategy:
  1. Dual-Anchor Snapping: When both left and right adjacent frames are registered.
  2. Backward Tracing: Propagating backward from the right registered frontier into the gap.
  3. Forward Tracing: Propagating forward from the left registered frontier into the gap.
  4. Spatial Loop Closure: Snapping temporal jumps/cuts to nearest 3D registered views.

Once poses are solved and refined via Levenberg-Marquardt optimization, they are formatted
into standard COLMAP world-to-camera format (qvec, tvec) and appended to the sparse model.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from PIL import Image
import torch

from scipy.spatial import KDTree

_backend_dir = Path(__file__).resolve().parents[1]
if str(_backend_dir) not in sys.path:
    sys.path.insert(0, str(_backend_dir))
from Utilities.pipeline_paths import bootstrap, subprocess_env

bootstrap()

from colmap_diagnostics import parse_cameras_txt, parse_images_txt, parse_points3D_txt
from scene.colmap_loader import qvec2rotmat, rotmat2qvec, read_extrinsics_text, read_intrinsics_text



def _make_pose(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Construct 4x4 rigid transformation matrix from 3x3 rotation and 3D translation."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t.squeeze()
    return T


def _pose_errors(T1: np.ndarray, T2: np.ndarray) -> Tuple[float, float]:
    """Compute translation distance in meters and angular rotation error in degrees."""
    dt = float(np.linalg.norm(T1[:3, 3] - T2[:3, 3]))
    R_rel = T1[:3, :3].T @ T2[:3, :3]
    cos_angle = np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0)
    dr = float(np.degrees(np.arccos(cos_angle)))
    return dt, dr


def _predict_linear(
    target_indices: List[int],
    timestamps: np.ndarray,
    known_poses: Dict[int, np.ndarray],
    left_anchors: List[int],
    right_anchors: List[int],
) -> Dict[int, np.ndarray]:
    """Linearly interpolate camera trajectory between boundary anchor frames."""
    L = left_anchors[0] if left_anchors else None
    R = right_anchors[0] if right_anchors else None
    priors = {}

    if L is not None and R is not None and L in known_poses and R in known_poses:
        t_L, t_R = timestamps[L], timestamps[R]
        T_L, T_R = known_poses[L], known_poses[R]
        dt_total = t_R - t_L
        for idx in target_indices:
            t = timestamps[idx]
            alpha = (t - t_L) / max(dt_total, 1e-9) if dt_total > 0 else 0.5
            alpha = float(np.clip(alpha, 0.0, 1.0))
            pos = (1.0 - alpha) * T_L[:3, 3] + alpha * T_R[:3, 3]
            q_L = rotmat2qvec(T_L[:3, :3])
            q_R = rotmat2qvec(T_R[:3, :3])
            if np.dot(q_L, q_R) < 0:
                q_R = -q_R
            q_interp = (1.0 - alpha) * q_L + alpha * q_R
            q_norm = np.linalg.norm(q_interp)
            q_interp = q_interp / max(q_norm, 1e-9)
            R_interp = qvec2rotmat(q_interp)
            priors[idx] = _make_pose(R_interp, pos)
    elif L is not None and L in known_poses:
        for idx in target_indices:
            priors[idx] = known_poses[L].copy()
    elif R is not None and R in known_poses:
        for idx in target_indices:
            priors[idx] = known_poses[R].copy()
    else:
        for idx in target_indices:
            priors[idx] = np.eye(4, dtype=np.float64)

    return priors


class DensePoseRecoveryEngine:
    """Production solver for camera pose recovery using RoMa matching and depth PnP."""

    def __init__(
        self,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        roma_match_samples: int = 2000,
        certainty_threshold: float = 0.35,
        reproj_error_threshold_px: float = 2.30,
        min_inliers: int = 20,
    ):
        self.device = device
        self.roma_match_samples = roma_match_samples
        self.certainty_threshold = certainty_threshold
        self.reproj_error_threshold_px = reproj_error_threshold_px
        self.min_inliers = min_inliers
        self._roma_model = None

    def _get_roma(self):
        """Lazy load RoMa model only when needed."""
        if self._roma_model is None:
            from romatch import roma_indoor
            self._roma_model = roma_indoor(device=self.device, use_custom_corr=False)
        return self._roma_model

    def unload(self):
        """Release RoMa model and clear GPU cache."""
        if self._roma_model is not None:
            del self._roma_model
            self._roma_model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def match_and_solve_pnp(
        self,
        candidate_path: Path,
        candidate_K: np.ndarray,
        anchor_paths: List[Path],
        anchor_colmap_tracks: Optional[Dict[str, Tuple[np.ndarray, np.ndarray, Any]]] = None,
        anchor_depths: Optional[List[Optional[np.ndarray]]] = None,
        anchor_Ks: Optional[List[np.ndarray]] = None,
        anchor_poses_c2w: Optional[List[np.ndarray]] = None,
        candidate_depth: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        """Match candidate against anchor images, lift correspondences to 3D, and solve PnP.

        Prioritizes direct 2D-to-3D matching against COLMAP bundle-adjusted triangulated tracks.
        Falls back to metric depth backprojection when sparse tracks are insufficient.
        """
        roma = self._get_roma()
        cand_im = Image.open(candidate_path)
        w_c, h_c = cand_im.size

        all_X_world = []
        all_kpts_c = []

        if anchor_depths is None:
            anchor_depths = [None] * len(anchor_paths)
        if anchor_Ks is None:
            anchor_Ks = [candidate_K] * len(anchor_paths)
        if anchor_poses_c2w is None:
            anchor_poses_c2w = [None] * len(anchor_paths)

        for anc_path, d_a, K_a, T_anc in zip(anchor_paths, anchor_depths, anchor_Ks, anchor_poses_c2w):
            anc_im = Image.open(anc_path)
            w_a, h_a = anc_im.size

            dense_matches, dense_certainty = roma.match(str(anc_path), str(candidate_path))
            sparse_matches, certainty = roma.sample(dense_matches, dense_certainty, self.roma_match_samples)

            kpts_a, kpts_c = roma.to_pixel_coordinates(sparse_matches, h_a, w_a, h_c, w_c)
            kpts_a = kpts_a.cpu().numpy()
            kpts_c = kpts_c.cpu().numpy()
            cert = certainty.cpu().numpy()

            mask = cert >= self.certainty_threshold
            k_a, k_c = kpts_a[mask], kpts_c[mask]
            if len(k_a) < 15:
                continue

            anc_name = anc_path.name
            track_matches_found = 0

            # 1. Primary Grounding: Match against COLMAP 3D triangulated tracks
            if anchor_colmap_tracks and anc_name in anchor_colmap_tracks:
                uv_a, xyz_a, tree = anchor_colmap_tracks[anc_name]
                dists, nn_idx = tree.query(k_a, distance_upper_bound=3.5)
                valid_track = dists < 3.5
                track_matches_found = int(np.count_nonzero(valid_track))
                if track_matches_found >= 6:
                    all_X_world.append(xyz_a[nn_idx[valid_track]])
                    all_kpts_c.append(k_c[valid_track])

            # 2. Secondary Fallback: Metric depth backprojection if tracks were sparse
            if track_matches_found < 15 and d_a is not None and T_anc is not None:
                h_da, w_da = d_a.shape
                ua = np.clip(np.round(k_a[:, 0] * (w_da / w_a)).astype(int), 0, w_da - 1)
                va = np.clip(np.round(k_a[:, 1] * (h_da / h_a)).astype(int), 0, h_da - 1)
                za = d_a[va, ua].astype(float)

                if candidate_depth is not None:
                    h_dc, w_dc = candidate_depth.shape
                    uc = np.clip(np.round(k_c[:, 0] * (w_dc / w_c)).astype(int), 0, w_dc - 1)
                    vc = np.clip(np.round(k_c[:, 1] * (h_dc / h_c)).astype(int), 0, h_dc - 1)
                    zc = candidate_depth[vc, uc].astype(float)
                    valid = (za > 0.15) & (zc > 0.15) & np.isfinite(za) & np.isfinite(zc)
                else:
                    valid = (za > 0.15) & np.isfinite(za)

                k_a_sub, k_c_sub, za_sub = k_a[valid], k_c[valid], za[valid]
                if len(k_a_sub) >= 15:
                    invK_a = np.linalg.inv(K_a)
                    homog_a = np.c_[k_a_sub, np.ones(len(k_a_sub))]
                    P_anc_local = za_sub[:, None] * (homog_a @ invK_a.T)
                    X_world = P_anc_local @ T_anc[:3, :3].T + T_anc[:3, 3]

                    all_X_world.append(X_world)
                    all_kpts_c.append(k_c_sub)

        if not all_X_world:
            return None, {"reason": "No valid 3D-2D correspondences established"}

        X_world_cat = np.concatenate(all_X_world, axis=0).astype(np.float64)
        kpts_c_cat = np.concatenate(all_kpts_c, axis=0).astype(np.float64)

        if len(X_world_cat) < 15:
            return None, {"reason": f"Insufficient 3D correspondences ({len(X_world_cat)} < 15)"}

        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            X_world_cat,
            kpts_c_cat,
            candidate_K.astype(np.float64),
            None,
            reprojectionError=3.0,
            flags=cv2.SOLVEPNP_EPNP,
            confidence=0.999,
            iterationsCount=1500,
        )
        if not success or inliers is None or len(inliers) < self.min_inliers:
            return None, {"reason": f"PnP RANSAC failed or low inliers ({len(inliers) if inliers is not None else 0})"}

        inlier_idx = inliers[:, 0]
        rvec_opt, tvec_opt = cv2.solvePnPRefineLM(
            X_world_cat[inlier_idx],
            kpts_c_cat[inlier_idx],
            candidate_K.astype(np.float64),
            None,
            rvec,
            tvec,
        )

        R_w2c, _ = cv2.Rodrigues(rvec_opt)
        R_c2w = R_w2c.T
        t_c2w = -R_w2c.T @ tvec_opt.squeeze()
        T_refined = _make_pose(R_c2w, t_c2w)

        proj_pts, _ = cv2.projectPoints(
            X_world_cat[inlier_idx], rvec_opt, tvec_opt, candidate_K.astype(np.float64), None
        )
        reproj_err = np.linalg.norm(proj_pts.squeeze() - kpts_c_cat[inlier_idx], axis=1)
        mean_err = float(np.mean(reproj_err))
        median_err = float(np.median(reproj_err))

        return T_refined, {
            "inliers": int(len(inliers)),
            "total_matches": int(len(X_world_cat)),
            "inlier_ratio": float(len(inliers) / len(X_world_cat)),
            "mean_reproj_px": mean_err,
            "median_reproj_px": median_err,
        }


def recover_missing_poses(
    sparse_dir: Path,
    images_dir: Path,
    transforms_path: Path,
    unregistered_names: List[str],
    cached_poses_file: Optional[Path] = None,
    depth_cache_dir: Optional[Path] = None,
    progress_callback: Optional[Any] = None,
    engine: Optional[DensePoseRecoveryEngine] = None,
) -> Dict[str, Dict[str, Any]]:
    """Recover poses for missing images and update the sparse COLMAP model.

    Returns:
        Dictionary mapping image name -> {
            'c2w': 4x4 camera-to-world pose,
            'w2c': 4x4 world-to-camera pose,
            'qvec': scalar-first quaternion [qw, qx, qy, qz],
            'tvec': translation [tx, ty, tz],
            'status': 'ACCEPTED',
            'metrics': info dict,
        }
    """
    sparse_dir = Path(sparse_dir).resolve()
    images_dir = Path(images_dir).resolve()
    transforms_path = Path(transforms_path).resolve()

    if not unregistered_names:
        return {}

    colmap_extrinsics = read_extrinsics_text(sparse_dir / "images.txt")
    colmap_intrinsics = read_intrinsics_text(sparse_dir / "cameras.txt")
    colmap_by_name = {Path(img.name).name: img for img in colmap_extrinsics.values()}

    camera = next(iter(colmap_intrinsics.values()))
    if camera.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        fx = fy = camera.params[0]
        cx, cy = camera.params[1:3]
    else:
        fx, fy, cx, cy = camera.params[:4]
    K_camera = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

    transforms_data = json.loads(transforms_path.read_text(encoding="utf-8"))
    frames = transforms_data["frames"]
    all_names = [Path(f["file_path"]).name for f in frames]
    name_to_idx = {name: i for i, name in enumerate(all_names)}
    timestamps = np.array([f.get("timestamp_ns", i * 1e9) for i, f in enumerate(frames)], dtype=np.float64)

    flip = np.diag([1.0, -1.0, -1.0])
    arcore_poses = {}
    for i, f in enumerate(frames):
        mat = np.array(f["transform_matrix"], dtype=np.float64)
        mat[:3, :3] = mat[:3, :3] @ flip
        arcore_poses[i] = mat

    registered_poses: Dict[int, np.ndarray] = {}
    for name, img in colmap_by_name.items():
        if name in name_to_idx:
            idx = name_to_idx[name]
            R_w2c = qvec2rotmat(img.qvec)
            R_c2w = R_w2c.T
            t_c2w = -R_w2c.T @ img.tvec
            registered_poses[idx] = _make_pose(R_c2w, t_c2w)

    missing_indices = sorted([name_to_idx[n] for n in unregistered_names if n in name_to_idx])

    cached_poses = {}
    if cached_poses_file and cached_poses_file.is_file():
        try:
            cache_data = json.loads(cached_poses_file.read_text(encoding="utf-8"))
            for name, row in cache_data.items():
                if row.get("status") == "ACCEPTED" and "optimized_c2w" in row:
                    cached_poses[name] = {
                        "c2w": np.array(row["optimized_c2w"], dtype=np.float64),
                        "metrics": row,
                    }
        except Exception as e:
            print(f"[DensePoseRecovery] Warning: Could not read cache file {cached_poses_file}: {e}")

    loaded_depths: Dict[int, np.ndarray] = {}
    depth_estimator = None

    def get_depth(idx: int) -> np.ndarray:
        nonlocal depth_estimator
        if idx in loaded_depths:
            return loaded_depths[idx]
        name = all_names[idx]
        if depth_cache_dir:
            npz_p = depth_cache_dir / f"{name}.npz"
            if npz_p.exists():
                d = np.load(npz_p)["depth"].astype(np.float32)
                loaded_depths[idx] = d
                return d
            npy_p = depth_cache_dir / f"{Path(name).stem}.npy"
            if npy_p.exists():
                d = np.load(npy_p).astype(np.float32)
                loaded_depths[idx] = d
                return d
        if depth_estimator is None:
            from depth_priors import DepthPriorEstimator
            depth_estimator = DepthPriorEstimator(device="cuda" if torch.cuda.is_available() else "cpu", process_res=756)
        img_arr = np.array(Image.open(images_dir / name).convert("RGB"))
        d = depth_estimator.estimate_depth(img_arr)
        loaded_depths[idx] = d.astype(np.float32)
        return loaded_depths[idx]

    recovered: Dict[str, Dict[str, Any]] = {}

    all_cached = all(name in cached_poses for name in unregistered_names)
    if all_cached:
        print(f"[DensePoseRecovery] Applying {len(unregistered_names)} pre-cached validated camera poses.")
        for name in unregistered_names:
            c2w = cached_poses[name]["c2w"]
            R_c2w, t_c2w = c2w[:3, :3], c2w[:3, 3]
            R_w2c = R_c2w.T
            t_w2c = -R_w2c @ t_c2w
            qvec = rotmat2qvec(R_w2c)
            recovered[name] = {
                "c2w": c2w,
                "w2c": _make_pose(R_w2c, t_w2c),
                "qvec": qvec,
                "tvec": t_w2c,
                "status": "ACCEPTED",
                "metrics": cached_poses[name]["metrics"],
            }
    else:
        # Build 2D observation -> 3D point index for registered anchor frames
        colmap_images = parse_images_txt(sparse_dir / "images.txt")
        colmap_pts = parse_points3D_txt(sparse_dir / "points3D.txt")
        anchor_colmap_tracks: Dict[str, Tuple[np.ndarray, np.ndarray, Any]] = {}
        for name, data in colmap_images.items():
            p3d_ids = data["p3d_ids"]
            obs_xy = data["obs_xy"]
            keep = np.array([pid >= 0 and pid in colmap_pts for pid in p3d_ids])
            if np.count_nonzero(keep) >= 10:
                uv_a = obs_xy[keep]
                xyz_a = np.array([colmap_pts[pid]["xyz"] for pid in p3d_ids[keep]])
                tree = KDTree(uv_a)
                anchor_colmap_tracks[name] = (uv_a, xyz_a, tree)

        should_unload_engine = False
        if engine is None:
            engine = DensePoseRecoveryEngine()
            should_unload_engine = True

        def solve_target_with_anchors(target_idx: int, anc_candidates: List[int]) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
            """Try anchors one by one against triangulated tracks for fast deterministic PnP."""
            for anc_idx in anc_candidates:
                anc_path = images_dir / all_names[anc_idx]
                anc_name = all_names[anc_idx]
                if anc_name not in anchor_colmap_tracks:
                    continue
                T_pnp, info = engine.match_and_solve_pnp(
                    candidate_path=images_dir / all_names[target_idx],
                    candidate_K=K_camera,
                    anchor_paths=[anc_path],
                    anchor_colmap_tracks=anchor_colmap_tracks,
                    anchor_depths=None,
                    anchor_Ks=[K_camera],
                    anchor_poses_c2w=[registered_poses[anc_idx]],
                )
                if T_pnp is not None and info.get("median_reproj_px", 999.0) <= engine.reproj_error_threshold_px:
                    return T_pnp, info
            return None, {"reason": "PnP failed on candidate anchors"}

        try:
            unresolved = set(missing_indices)
            max_rounds = 10
            for round_num in range(max_rounds):
                if not unresolved:
                    break
                newly_recovered = []
                for target in sorted(unresolved):
                    candidate_anchors = []
                    if (target - 1) in registered_poses:
                        candidate_anchors.append(target - 1)
                    if (target + 1) in registered_poses:
                        candidate_anchors.append(target + 1)
                    if (target - 2) in registered_poses:
                        candidate_anchors.append(target - 2)
                    if (target + 2) in registered_poses:
                        candidate_anchors.append(target + 2)

                    if not candidate_anchors:
                        continue

                    T_pnp, info = solve_target_with_anchors(target, candidate_anchors)
                    if T_pnp is not None and info.get("median_reproj_px", 999.0) <= engine.reproj_error_threshold_px:
                        newly_recovered.append((target, T_pnp, info))

                if not newly_recovered:
                    break

                for target, T_pnp, info in newly_recovered:
                    registered_poses[target] = T_pnp
                    unresolved.remove(target)
                    R_c2w, t_c2w = T_pnp[:3, :3], T_pnp[:3, 3]
                    R_w2c = R_c2w.T
                    t_w2c = -R_w2c @ t_c2w
                    recovered[all_names[target]] = {
                        "c2w": T_pnp,
                        "w2c": _make_pose(R_w2c, t_w2c),
                        "qvec": rotmat2qvec(R_w2c),
                        "tvec": t_w2c,
                        "status": "ACCEPTED",
                        "metrics": info,
                    }
        finally:
            if should_unload_engine:
                engine.unload()
            if depth_estimator is not None:
                del depth_estimator
                depth_estimator = None
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if recovered:
        _update_colmap_sparse_model(sparse_dir, recovered, all_names)

    return recovered


def _update_colmap_sparse_model(
    sparse_dir: Path,
    recovered: Dict[str, Dict[str, Any]],
    all_names: List[str],
) -> None:
    """Append recovered camera poses to images.txt and compile binary model."""
    name_to_id = {name: i + 1 for i, name in enumerate(all_names)}
    images_txt = sparse_dir / "images.txt"

    existing_images = parse_images_txt(images_txt) if images_txt.is_file() else {}
    img_lines = images_txt.read_text(encoding="utf-8").splitlines() if images_txt.is_file() else []

    while img_lines and not img_lines[-1].strip():
        img_lines.pop()

    cameras = parse_cameras_txt(sparse_dir / "cameras.txt") if (sparse_dir / "cameras.txt").is_file() else {}
    target_cam_id = next(iter(cameras.keys())) if cameras else 1

    for name, item in recovered.items():
        if name in existing_images:
            continue
        img_id = name_to_id.get(name, len(existing_images) + 1)
        qw, qx, qy, qz = item["qvec"]
        tx, ty, tz = item["tvec"]

        img_lines.append(f"{img_id} {qw:.12g} {qx:.12g} {qy:.12g} {qz:.12g} {tx:.12g} {ty:.12g} {tz:.12g} {target_cam_id} {name}")
        img_lines.append("")

    images_txt.write_text("\n".join(img_lines) + "\n", encoding="utf-8")

    # COLMAP model_converter should convert from standard images.txt / cameras.txt / points3D.txt
    for name in ("frames.txt", "rigs.txt"):
        (sparse_dir / name).unlink(missing_ok=True)

    for binary_file in sparse_dir.glob("*.bin"):
        binary_file.unlink()

    cmd = [
        "colmap",
        "model_converter",
        "--input_path",
        str(sparse_dir),
        "--output_path",
        str(sparse_dir),
        "--output_type",
        "BIN",
    ]
    subprocess.run(cmd, check=True, capture_output=True, env=subprocess_env())
    print(f"[DensePoseRecovery] Recompiled COLMAP binary model at {sparse_dir} ({len(recovered)} cameras recovered).")

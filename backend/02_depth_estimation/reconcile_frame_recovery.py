#!/usr/bin/env python3
"""Reconcile PnP and pose-free DA3 hypotheses without averaging poses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _unique_correspondences(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(rows, key=lambda row: (-float(row.get("score", 0.0)), row["point_id"]))
    selected = []
    used_queries: set[int] = set()
    used_points: set[int] = set()
    for row in ordered:
        query_id, point_id = int(row["query_index"]), int(row["point_id"])
        if query_id in used_queries or point_id in used_points:
            continue
        selected.append(row)
        used_queries.add(query_id)
        used_points.add(point_id)
    return selected


def project_geometry_support(
    camera_to_world: list[list[float]],
    correspondences: list[dict[str, Any]],
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    image_size_wh: tuple[int, int],
    *,
    threshold_px: float,
) -> dict[str, Any]:
    unique = _unique_correspondences(correspondences)
    if not unique:
        return {
            "link_count": 0,
            "inlier_count": 0,
            "inlier_ratio": 0.0,
            "anchor_support": 0,
            "occupied_4x4_image_cells": 0,
            "median_inlier_reprojection_error_px": None,
            "p95_inlier_reprojection_error_px": None,
        }
    pose = np.asarray(camera_to_world, dtype=np.float64)
    rotation_w2c = pose[:3, :3].T
    translation = -rotation_w2c @ pose[:3, 3]
    rvec, _ = cv2.Rodrigues(rotation_w2c)
    xyz = np.asarray([row["xyz"] for row in unique], dtype=np.float64)
    image_xy = np.asarray([row["query_xy"] for row in unique], dtype=np.float64)
    projected, _ = cv2.projectPoints(
        xyz, rvec, translation, camera_matrix, distortion if len(distortion) else None)
    errors = np.linalg.norm(projected.reshape(-1, 2) - image_xy, axis=1)
    inliers = errors <= threshold_px
    inlier_rows = [row for row, keep in zip(unique, inliers) if keep]
    if inliers.any():
        width, height = image_size_wh
        cx = np.clip((image_xy[inliers, 0] / width * 4).astype(int), 0, 3)
        cy = np.clip((image_xy[inliers, 1] / height * 4).astype(int), 0, 3)
        occupied = len(set(zip(cx.tolist(), cy.tolist())))
        median = float(np.median(errors[inliers]))
        p95 = float(np.percentile(errors[inliers], 95))
    else:
        occupied, median, p95 = 0, None, None
    return {
        "link_count": len(unique),
        "inlier_count": int(inliers.sum()),
        "inlier_ratio": float(inliers.mean()),
        "anchor_support": len({row["anchor_name"] for row in inlier_rows}),
        "occupied_4x4_image_cells": occupied,
        "median_inlier_reprojection_error_px": median,
        "p95_inlier_reprojection_error_px": p95,
    }


def reconcile(
    pnp_path: Path,
    pnp_manifest_path: Path,
    da3_path: Path,
    *,
    pnp_min_train_inliers: int = 25,
    pnp_min_validation_inliers: int = 5,
    pnp_min_validation_ratio: float = 0.10,
    pnp_min_validation_anchors: int = 2,
    pnp_max_validation_p95_px: float = 3.0,
    da3_min_geometry_inliers: int = 15,
    da3_min_geometry_ratio: float = 0.20,
    da3_min_geometry_anchors: int = 3,
    da3_min_geometry_cells: int = 5,
    geometry_reprojection_px: float = 4.0,
    agreement_position: float = 0.05,
    agreement_orientation_deg: float = 3.0,
) -> dict[str, Any]:
    pnp_data = json.loads(pnp_path.read_text(encoding="utf-8"))
    pnp_manifest = json.loads(pnp_manifest_path.read_text(encoding="utf-8"))
    da3_data = json.loads(da3_path.read_text(encoding="utf-8"))
    pnp_by_name = {row["image"]: row for row in pnp_data["candidates"]}
    da3_by_name = {row["image"]: row for row in da3_data["queries"]}
    K = np.asarray(pnp_manifest["camera_matrix"], dtype=np.float64)
    distortion = np.asarray(pnp_manifest["distortion"], dtype=np.float64)
    image_size_wh = (
        int(pnp_manifest["camera_model"]["width"]),
        int(pnp_manifest["camera_model"]["height"]),
    )
    results = []
    all_names = sorted(set(pnp_by_name) | set(da3_by_name))
    for name in all_names:
        pnp = pnp_by_name.get(name)
        da3 = da3_by_name.get(name)
        links = pnp.get("lightglue_2d3d_verification", []) if pnp else []
        geometry_correspondences = _unique_correspondences(links)
        pnp_metrics = None
        if pnp and pnp.get("camera_to_world_anchor") is not None:
            pnp_metrics = {
                "train_inliers": int(pnp.get("num_ransac_inliers", 0)),
                "train_ratio": float(pnp.get("inlier_ratio", 0.0)),
                "train_occupied_cells": int(pnp.get("occupied_4x4_image_cells", 0)),
                "validation_inliers": int(pnp.get("validation_inlier_count", 0)),
                "validation_links": int(pnp.get("validation_link_count", 0)),
                "validation_ratio": float(pnp.get("validation_inlier_ratio", 0.0)),
                "validation_anchors": int(pnp.get("validation_anchor_support", 0)),
                "validation_p95_px": pnp.get("validation_p95_reprojection_error_px"),
                "independent_validation": bool(pnp.get("validation_is_disjoint_from_fit_inliers", False)),
            }
            pnp_metrics["passes_independent_gate"] = bool(
                pnp_metrics["train_inliers"] >= pnp_min_train_inliers
                and pnp_metrics["train_ratio"] >= 0.20
                and pnp_metrics["train_occupied_cells"] >= 5
                and pnp_metrics["validation_inliers"] >= pnp_min_validation_inliers
                and pnp_metrics["validation_ratio"] >= pnp_min_validation_ratio
                and pnp_metrics["validation_anchors"] >= pnp_min_validation_anchors
                and pnp_metrics["validation_p95_px"] is not None
                and pnp_metrics["validation_p95_px"] <= pnp_max_validation_p95_px
                and pnp_metrics["independent_validation"]
            )

        da3_hypotheses = da3.get("hypotheses", []) if da3 else []
        da3_evidence = []
        for hypothesis in da3_hypotheses:
            support = project_geometry_support(
                hypothesis["camera_to_world_anchor"],
                geometry_correspondences,
                K,
                distortion,
                image_size_wh,
                threshold_px=geometry_reprojection_px,
            )
            support["window_id"] = hypothesis["window_id"]
            support["passes_independent_gate"] = bool(
                support["inlier_count"] >= da3_min_geometry_inliers
                and support["inlier_ratio"] >= da3_min_geometry_ratio
                and support["anchor_support"] >= da3_min_geometry_anchors
                and support["occupied_4x4_image_cells"] >= da3_min_geometry_cells
            )
            da3_evidence.append({"hypothesis": hypothesis, "geometry": support})

        da3_ambiguous = bool(da3 and da3.get("status") == "AMBIGUOUS")
        da3_supported = [item for item in da3_evidence if item["geometry"]["passes_independent_gate"]]
        pnp_supported = bool(pnp_metrics and pnp_metrics["passes_independent_gate"])
        status, reason, pose, method = "UNRESOLVED", "no candidate passed independent geometry checks", None, None

        if da3_ambiguous:
            status, reason = "AMBIGUOUS", "overlapping pose-free DA3 windows disagree"
        elif pnp_supported and da3_supported:
            da3_pose = np.asarray(da3_supported[0]["hypothesis"]["camera_to_world_reference"], dtype=np.float64)
            pnp_pose = np.asarray(pnp["camera_to_world_reference"], dtype=np.float64)
            center_delta = float(np.linalg.norm(pnp_pose[:3, 3] - da3_pose[:3, 3]))
            cosine = np.clip((np.trace(pnp_pose[:3, :3] @ da3_pose[:3, :3].T) - 1.0) / 2.0, -1.0, 1.0)
            rotation_delta = float(np.degrees(np.arccos(cosine)))
            if center_delta <= agreement_position and rotation_delta <= agreement_orientation_deg:
                status, reason, pose, method = "ACCEPTED", "PnP and independently supported DA3 agree", pnp["camera_to_world_reference"], "lightglue_pnp+da3"
            else:
                status, reason = "AMBIGUOUS", "independently supported PnP and DA3 poses disagree"
        elif pnp_supported:
            status, reason, pose, method = "ACCEPTED", "PnP passes disjoint-anchor reprojection validation", pnp["camera_to_world_reference"], "lightglue_pnp"
        elif da3_supported:
            pose_hypothesis = da3_supported[0]["hypothesis"]
            if pnp and pnp.get("camera_to_world_reference") is not None:
                # Anchor-map COLMAP units are arbitrary; compare in the frozen,
                # metric reference frame because agreement_position is meters.
                pnp_reference = np.asarray(pnp["camera_to_world_reference"], dtype=np.float64)
                da3_reference = np.asarray(pose_hypothesis["camera_to_world_reference"], dtype=np.float64)
                center_delta_reference = float(np.linalg.norm(pnp_reference[:3, 3] - da3_reference[:3, 3]))
                cosine = np.clip((np.trace(pnp_reference[:3, :3] @ da3_reference[:3, :3].T) - 1.0) / 2.0, -1.0, 1.0)
                rotation_delta = float(np.degrees(np.arccos(cosine)))
                if center_delta_reference > agreement_position or rotation_delta > agreement_orientation_deg:
                    status, reason = "AMBIGUOUS", "geometrically supported DA3 conflicts with a PnP pose candidate"
                else:
                    status, reason, pose, method = "ACCEPTED", "DA3 passes independent LightGlue 2D-3D reprojection", pose_hypothesis["camera_to_world_reference"], "da3_pose_free"
            else:
                status, reason, pose, method = "ACCEPTED", "DA3 passes independent LightGlue 2D-3D reprojection", pose_hypothesis["camera_to_world_reference"], "da3_pose_free"
        elif pnp and pnp.get("status") == "POSE_CANDIDATE":
            status, reason = "REJECTED", "PnP pose failed independent validation gates"

        results.append({
            "image": name,
            "status": status,
            "reason": reason,
            "method": method,
            "camera_to_world_reference": pose,
            "pnp_evidence": pnp_metrics,
            "da3_window_status": da3.get("status") if da3 else None,
            "da3_hypothesis_geometry": da3_evidence,
        })

    counts = {status: sum(row["status"] == status for row in results)
              for status in ("ACCEPTED", "AMBIGUOUS", "REJECTED", "UNRESOLVED")}
    return {
        "schema_version": 1,
        "stage": "isolated_pnp_da3_reconciliation",
        "diagnostic_only": True,
        "pose_averaging": False,
        "settings": {
            "pnp_min_train_inliers": pnp_min_train_inliers,
            "pnp_min_validation_inliers": pnp_min_validation_inliers,
            "pnp_min_validation_ratio": pnp_min_validation_ratio,
            "pnp_min_validation_anchors": pnp_min_validation_anchors,
            "pnp_max_validation_p95_px": pnp_max_validation_p95_px,
            "da3_min_geometry_inliers": da3_min_geometry_inliers,
            "da3_min_geometry_ratio": da3_min_geometry_ratio,
            "da3_min_geometry_anchors": da3_min_geometry_anchors,
            "da3_min_geometry_cells": da3_min_geometry_cells,
            "geometry_reprojection_px": geometry_reprojection_px,
            "agreement_position": agreement_position,
            "agreement_orientation_deg": agreement_orientation_deg,
        },
        "summary": {"queries": len(results), "status_counts": counts},
        "candidates": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pnp-candidates", type=Path, required=True)
    parser.add_argument("--pnp-manifest", type=Path, required=True)
    parser.add_argument("--da3-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--geometry-reprojection-px", type=float, default=4.0)
    args = parser.parse_args()
    result = reconcile(
        args.pnp_candidates,
        args.pnp_manifest,
        args.da3_manifest,
        geometry_reprojection_px=args.geometry_reprojection_px,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

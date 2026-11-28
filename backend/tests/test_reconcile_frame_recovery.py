import json

import numpy as np

from reconcile_frame_recovery import reconcile


def _inputs(tmp_path, da3_shift=0.0):
    matrix = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
    points = []
    pose = np.eye(4)
    for index, (u, v) in enumerate((
        (80, 60), (200, 60), (360, 60), (520, 60),
        (80, 180), (200, 180), (360, 180), (520, 180),
        (80, 300), (200, 300), (360, 300), (520, 300),
        (80, 420), (200, 420), (360, 420), (520, 420),
    )):
        z = 5.0
        xyz = [(u - matrix[0, 2]) * z / matrix[0, 0], (v - matrix[1, 2]) * z / matrix[1, 1], z]
        points.append({
            "query_index": index,
            "query_xy": [u, v],
            "point_id": index,
            "xyz": xyz,
            "anchor_name": f"anchor_{index % 4}",
            "score": 0.9,
            "split": "validation",
        })
    da3_pose = pose.copy()
    da3_pose[0, 3] = da3_shift
    pnp_candidate = {
        "image": "query.jpg",
        "status": "POSE_CANDIDATE",
        "camera_to_world_anchor": pose.tolist(),
        "camera_to_world_reference": pose.tolist(),
        "num_ransac_inliers": 30,
        "inlier_ratio": 0.4,
        "occupied_4x4_image_cells": 12,
        "validation_inlier_count": 8,
        "validation_link_count": 10,
        "validation_inlier_ratio": 0.8,
        "validation_anchor_support": 4,
        "validation_p95_reprojection_error_px": 2.0,
        "validation_is_disjoint_from_fit_inliers": True,
        "lightglue_2d3d_verification": points,
    }
    da3_manifest = {
        "queries": [{
            "image": "query.jpg",
            "status": "SINGLE_HYPOTHESIS",
            "hypotheses": [{
                "window_id": "window_0",
                "camera_to_world_anchor": da3_pose.tolist(),
                "camera_to_world_reference": da3_pose.tolist(),
            }],
        }],
    }
    pnp_path = tmp_path / "pnp.json"
    pnp_manifest_path = tmp_path / "pnp_manifest.json"
    da3_path = tmp_path / "da3.json"
    pnp_path.write_text(json.dumps({"candidates": [pnp_candidate]}))
    pnp_manifest_path.write_text(json.dumps({
        "camera_matrix": matrix.tolist(),
        "distortion": [],
        "camera_model": {"width": 640, "height": 480},
    }))
    da3_path.write_text(json.dumps(da3_manifest))
    return pnp_path, pnp_manifest_path, da3_path


def test_reconciler_accepts_agreeing_independently_supported_poses(tmp_path):
    paths = _inputs(tmp_path)

    result = reconcile(*paths)

    candidate = result["candidates"][0]
    assert candidate["status"] == "ACCEPTED"
    assert candidate["method"] == "lightglue_pnp+da3"
    assert result["summary"]["status_counts"]["ACCEPTED"] == 1


def test_reconciler_keeps_independently_supported_pose_conflict_ambiguous(tmp_path):
    paths = _inputs(tmp_path, da3_shift=0.5)

    result = reconcile(
        *paths,
        da3_min_geometry_inliers=1,
        da3_min_geometry_ratio=0.0,
        da3_min_geometry_anchors=1,
        da3_min_geometry_cells=1,
        geometry_reprojection_px=1000.0,
    )

    candidate = result["candidates"][0]
    assert candidate["status"] == "AMBIGUOUS"
    assert candidate["camera_to_world_reference"] is None
    assert "disagree" in candidate["reason"]


def test_da3_conflict_uses_metric_reference_frame_not_arbitrary_anchor_units(tmp_path):
    pnp_path, pnp_manifest_path, da3_path = _inputs(tmp_path)
    pnp_data = json.loads(pnp_path.read_text())
    pnp = pnp_data["candidates"][0]
    pnp["validation_is_disjoint_from_fit_inliers"] = False  # Keep this as an unsupported PnP hypothesis.
    pnp["camera_to_world_anchor"][0][3] = 0.01  # Arbitrary COLMAP units, close to DA3 in this frame.
    pnp_path.write_text(json.dumps(pnp_data))

    da3_data = json.loads(da3_path.read_text())
    da3_data["queries"][0]["hypotheses"][0]["camera_to_world_reference"][0][3] = 0.20
    da3_path.write_text(json.dumps(da3_data))

    result = reconcile(
        pnp_path,
        pnp_manifest_path,
        da3_path,
        da3_min_geometry_inliers=1,
        da3_min_geometry_ratio=0.0,
        da3_min_geometry_anchors=1,
        da3_min_geometry_cells=1,
        geometry_reprojection_px=1000.0,
    )

    candidate = result["candidates"][0]
    assert candidate["status"] == "AMBIGUOUS"
    assert candidate["camera_to_world_reference"] is None
    assert "conflicts" in candidate["reason"]

import cv2
import numpy as np
import pytest
from scipy.spatial import cKDTree

from lightglue_frame_recovery import (
    TrackObservationIndex,
    _ordered_neighbors,
    camera_matrix_and_distortion,
    matched_2d3d_candidates,
    select_unique_correspondences,
    solve_pnp_candidate,
    validate_pose_on_correspondences,
)


def test_camera_models_convert_to_opencv_distortion_layout():
    matrix, distortion = camera_matrix_and_distortion({
        "model": "SIMPLE_RADIAL",
        "params": [500.0, 320.0, 240.0, -0.04],
    })

    assert np.array_equal(matrix, [[500, 0, 320], [0, 500, 240], [0, 0, 1]])
    assert np.array_equal(distortion, [-0.04, 0, 0, 0])
    with pytest.raises(ValueError, match="Unsupported COLMAP camera model"):
        camera_matrix_and_distortion({"model": "OPENCV_FISHEYE", "params": [500] * 8})


def test_match_to_track_skips_unassociated_matches_without_shifting_scores():
    index = TrackObservationIndex(
        points_xy=np.array([[10.0, 20.0]]),
        point_ids=np.array([17]),
        tree=cKDTree([[10.0, 20.0]]),
    )
    candidates = matched_2d3d_candidates(
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        np.array([[100.0, 100.0], [10.2, 20.1]]),
        np.array([[0, 0], [1, 1]]),
        np.array([0.2, 0.9]),
        index,
        {17: {"xyz": np.array([1.0, 2.0, 3.0]), "track_len": 5}},
        "frame_00010.jpg",
        2.5,
    )

    assert len(candidates) == 1
    assert candidates[0]["query_index"] == 1
    assert candidates[0]["score"] == 0.9


def test_unique_selection_enforces_one_query_and_one_3d_track():
    rows = [
        {"query_index": 0, "point_id": 3, "score": 0.7, "association_distance_px": 0.5},
        {"query_index": 0, "point_id": 4, "score": 0.9, "association_distance_px": 1.0},
        {"query_index": 1, "point_id": 4, "score": 0.8, "association_distance_px": 0.2},
    ]

    selected = select_unique_correspondences(rows)

    assert [(row["query_index"], row["point_id"]) for row in selected] == [(0, 4)]


def test_neighbor_selection_brackets_query_capture_index():
    anchors = [f"frame_{value:05d}.jpg" for value in (0, 8, 9, 11, 12, 30)]

    assert _ordered_neighbors("frame_00010.jpg", anchors, 4) == [
        "frame_00009.jpg", "frame_00008.jpg", "frame_00011.jpg", "frame_00012.jpg"
    ]


def test_pnp_candidate_recovers_known_pose_and_reports_geometry():
    rng = np.random.default_rng(8)
    xyz = rng.uniform([-2.0, -1.2, 3.0], [2.0, 1.2, 8.0], size=(80, 3))
    rvec = np.array([0.07, -0.12, 0.04], dtype=np.float64)
    tvec = np.array([0.2, -0.1, 0.3], dtype=np.float64)
    matrix = np.array([[700.0, 0, 320], [0, 700.0, 240], [0, 0, 1]])
    pixels, _ = cv2.projectPoints(xyz, rvec, tvec, matrix, None)
    keypoints = pixels.reshape(-1, 2)
    correspondences = [
        {
            "xyz": point,
            "query_index": index,
            "point_id": index,
            "anchor_name": f"frame_{index % 5:05d}.jpg",
            "track_len": 4,
            "score": 0.9,
            "association_distance_px": 0.4,
        }
        for index, point in enumerate(xyz)
    ]

    candidate = solve_pnp_candidate(
        correspondences,
        keypoints,
        (640, 480),
        matrix,
        np.empty(0),
    )
    expected_rotation, _ = cv2.Rodrigues(rvec)
    expected_center = -expected_rotation.T @ tvec
    actual = np.asarray(candidate["camera_to_world_anchor"])

    assert candidate["status"] == "POSE_CANDIDATE"
    assert candidate["num_ransac_inliers"] >= 75
    assert candidate["occupied_4x4_image_cells"] >= 4
    assert candidate["positive_depth_fraction"] == 1.0
    assert np.linalg.norm(actual[:3, 3] - expected_center) < 1e-4
    assert np.allclose(actual[:3, :3], expected_rotation.T, atol=1e-4)


def test_pose_validation_uses_disjoint_tracks_and_query_features():
    rng = np.random.default_rng(18)
    xyz_fit = rng.uniform([-1.5, -1.0, 3.0], [1.5, 1.0, 7.0], size=(40, 3))
    xyz_validation = rng.uniform([-1.5, -1.0, 3.0], [1.5, 1.0, 7.0], size=(12, 3))
    rvec = np.array([0.03, -0.08, 0.02], dtype=np.float64)
    tvec = np.array([0.1, -0.2, 0.4], dtype=np.float64)
    matrix = np.array([[650.0, 0, 320], [0, 650.0, 240], [0, 0, 1]])
    pixels_fit, _ = cv2.projectPoints(xyz_fit, rvec, tvec, matrix, None)
    pixels_validation, _ = cv2.projectPoints(xyz_validation, rvec, tvec, matrix, None)
    keypoints = np.vstack([pixels_fit.reshape(-1, 2), pixels_validation.reshape(-1, 2)])
    train = [
        {
            "xyz": point, "query_index": i, "point_id": i,
            "anchor_name": f"train_{i % 4}", "track_len": 4,
        }
        for i, point in enumerate(xyz_fit)
    ]
    pose = solve_pnp_candidate(train, keypoints, (640, 480), matrix, np.empty(0))
    validation = [
        {
            "xyz": point, "query_index": 40 + i, "point_id": 100 + i,
            "anchor_name": f"validation_{i % 4}", "track_len": 4,
        }
        for i, point in enumerate(xyz_validation)
    ]

    metrics = validate_pose_on_correspondences(
        pose, validation, keypoints, (640, 480), matrix, np.empty(0))

    assert metrics["validation_is_disjoint_from_fit_inliers"] is True
    assert metrics["validation_link_count"] == 12
    assert metrics["validation_inlier_count"] == 12
    assert metrics["validation_anchor_support"] == 4

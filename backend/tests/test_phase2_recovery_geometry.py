import numpy as np
import pytest

from phase2_recovery_geometry import (
    DepthValidationPolicy,
    align_recovery_depth_to_references,
    refine_pose_against_references,
    select_recovery_anchors,
    score_cloud_overlap_for_anchors,
    select_recovery_anchor_sets,
    validate_depth_against_references,
)


def _pose(center):
    pose = np.eye(4)
    pose[:3, 3] = center
    return pose


def _reference_depth(target_depth, K, reference_c2w, target_c2w=None):
    height, width = target_depth.shape
    v, u = np.mgrid[:height, :width]
    z = target_depth.ravel()
    camera = np.column_stack((
        (u.ravel() - K[0, 2]) * z / K[0, 0],
        (v.ravel() - K[1, 2]) * z / K[1, 1],
        z,
    ))
    target_c2w = np.eye(4) if target_c2w is None else target_c2w
    world = camera @ target_c2w[:3, :3].T + target_c2w[:3, 3]
    w2c = np.linalg.inv(reference_c2w)
    projected = world @ w2c[:3, :3].T + w2c[:3, 3]
    projected_z = projected[:, 2]
    projected_u = K[0, 0] * projected[:, 0] / projected_z + K[0, 2]
    projected_v = K[1, 1] * projected[:, 1] / projected_z + K[1, 2]
    valid = ((projected_z > 0) & (projected_u >= 0) & (projected_u < width - 0.5)
             & (projected_v >= 0) & (projected_v < height - 0.5))
    x = np.rint(projected_u[valid]).astype(int)
    y = np.rint(projected_v[valid]).astype(int)
    z = projected_z[valid]
    result = np.full((height, width), np.inf, dtype=np.float64)
    np.minimum.at(result, (y, x), z)
    result[~np.isfinite(result)] = 0.0
    return result


def _nonplanar_scene():
    height, width = 96, 128
    K = np.asarray([[100.0, 0, 63.5], [0, 100.0, 47.5], [0, 0, 1]])
    v, u = np.mgrid[:height, :width]
    depth = 4.0 + 0.004 * u + 0.003 * v
    depth[(u > 43) & (u < 91) & (v > 24) & (v < 72)] = 2.5
    depth[(u > 12) & (u < 33) & (v > 55) & (v < 83)] = 3.0
    refs = []
    for index, center in enumerate(([0.12, 0.0, 0.0], [0.0, 0.12, 0.0])):
        c2w = _pose(center)
        refs.append({
            "image_name": f"anchor_{index}.jpg",
            "depth": _reference_depth(depth, K, c2w),
            "intrinsics": K,
            "w2c": np.linalg.inv(c2w),
        })
    return depth, K, _pose([0, 0, 0]), refs


def test_anchor_selection_brackets_target_and_rejects_weak_recovered_anchors():
    names = [f"frame_{index}.jpg" for index in range(1, 10)]
    accepted = {names[0], names[3], names[5], names[8]}
    poses = {name: _pose([index * 0.1, 0, 0]) for index, name in enumerate(names)}
    recovered = {
        names[2]: {"anchor_eligible": True, "independent_original_anchor_count": 4},
        names[1]: {"anchor_eligible": True, "independent_original_anchor_count": 2},
    }

    selected = select_recovery_anchors(
        names[4], names, accepted, poses, recovered=recovered, max_anchors=4,
    )

    selected_names = [row["image_name"] for row in selected]
    assert names[4] not in selected_names
    assert names[3] in selected_names and names[5] in selected_names
    assert names[1] not in selected_names
    assert selected_names[:2] == [names[3], names[5]]
    assert all(row["reliability"] == "original_depth_accepted" for row in selected[:2])


def test_preview_scoring_requires_depth_consistent_registered_view(tmp_path):
    height, width = 32, 40
    K = np.asarray([[30.0, 0, 19.5], [0, 30.0, 15.5], [0, 0, 1]])
    c2w = np.eye(4)
    depth = np.full((height, width), 3.0, dtype=np.float32)
    v, u = np.mgrid[:height, :width]
    points = np.column_stack((
        (u.ravel() - K[0, 2]) * depth.ravel() / K[0, 0],
        (v.ravel() - K[1, 2]) * depth.ravel() / K[1, 1],
        depth.ravel(),
    ))
    good_path, bad_path = tmp_path / "good.npy", tmp_path / "bad.npy"
    np.save(good_path, depth)
    np.save(bad_path, np.full_like(depth, 10.0))

    scores = score_cloud_overlap_for_anchors(
        points, c2w, K, (width, height), [
            {"name": "good.jpg", "c2w": c2w, "K": K, "depth_path": good_path,
             "image_size": (width, height)},
            {"name": "bad.jpg", "c2w": c2w, "K": K, "depth_path": bad_path,
             "image_size": (width, height)},
        ],
    )

    assert scores["good.jpg"]["overlap_ratio"] == pytest.approx(1.0)
    assert scores["good.jpg"]["support_pixels"] >= 8
    assert "bad.jpg" not in scores


def test_recovery_anchor_alternatives_are_four_and_require_spatial_spread():
    names = [f"anchor_{index}.jpg" for index in range(6)]
    centers = [
        [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [0.0, 0.0, 1.0],
    ]
    poses = {name: _pose(center) for name, center in zip(names, centers)}
    scores = {name: {"support_pixels": 100 - index, "overlap_ratio": 0.8 - index * 0.01}
              for index, name in enumerate(names)}

    alternatives = select_recovery_anchor_sets(names, poses, scores, max_sets=2)
    collinear = {name: _pose([index * 0.1, 0.0, 0.0]) for index, name in enumerate(names[:4])}
    rejected = select_recovery_anchor_sets(
        names[:4], collinear,
        {name: scores[name] for name in names[:4]}, max_sets=1,
    )

    assert len(alternatives) == 2
    assert all(len(anchor_set) == 4 for anchor_set in alternatives)
    assert alternatives[0] != alternatives[1]
    assert rejected == [names[:4]]


def test_depth_validation_uses_multiple_heldout_maps_without_feature_matches():
    depth, K, c2w, references = _nonplanar_scene()
    policy = DepthValidationPolicy(
        sample_stride=4,
        min_inliers_per_view=100,
        min_inlier_ratio_per_view=0.6,
        min_occupied_cells_per_view=8,
        min_total_inliers=200,
    )

    result = validate_depth_against_references(
        depth, K, c2w, references,
        excluded_reference_names={"fit_anchor_1.jpg", "fit_anchor_2.jpg"},
        policy=policy,
    )

    assert result["status"] == "VALIDATED"
    assert result["independent_view_count"] == 2
    assert result["p95_abs_error"] <= policy.max_abs_depth_error


def test_depth_validation_rejects_wrong_pose_and_reports_insufficient_reference_support():
    depth, K, c2w, references = _nonplanar_scene()
    policy = DepthValidationPolicy(
        sample_stride=4,
        min_inliers_per_view=100,
        min_inlier_ratio_per_view=0.6,
        min_occupied_cells_per_view=8,
        min_total_inliers=200,
    )

    wrong = c2w.copy()
    wrong[0, 3] += 1.5
    inconsistent = validate_depth_against_references(
        depth, K, wrong, references, excluded_reference_names=set(), policy=policy,
    )
    unsupported = validate_depth_against_references(
        depth, K, c2w, references[:1],
        excluded_reference_names={"anchor_0.jpg"}, policy=policy,
    )

    assert inconsistent["status"] != "VALIDATED"
    assert unsupported["status"] == "INSUFFICIENT_EVIDENCE"


def test_depth_validation_rejects_planar_only_support():
    height, width = 96, 128
    K = np.asarray([[100.0, 0, 63.5], [0, 100.0, 47.5], [0, 0, 1]])
    depth = np.full((height, width), 4.0)
    refs = []
    for index, center in enumerate(([0.12, 0.0, 0.0], [0.0, 0.12, 0.0])):
        c2w = _pose(center)
        refs.append({"image_name": f"anchor_{index}.jpg",
                     "depth": _reference_depth(depth, K, c2w),
                     "intrinsics": K, "w2c": np.linalg.inv(c2w)})

    result = validate_depth_against_references(
        depth, K, _pose([0, 0, 0]), refs,
        excluded_reference_names=set(),
        policy=DepthValidationPolicy(sample_stride=4, min_inliers_per_view=100,
                                     min_inlier_ratio_per_view=0.6,
                                     min_occupied_cells_per_view=8,
                                     min_total_inliers=200),
    )

    assert result["status"] == "INSUFFICIENT_EVIDENCE"
    assert "planar" in result["reason"]


def test_recovery_depth_alignment_reuses_bounded_scale_and_radial_shift_search():
    depth, K, c2w, references = _nonplanar_scene()
    for index, center in enumerate(([-0.12, 0.0, 0.0], [0.0, -0.12, 0.0])):
        pose = _pose(center)
        references.append({
            "image_name": f"anchor_extra_{index}.jpg",
            "depth": _reference_depth(depth, K, pose),
            "intrinsics": K,
            "w2c": np.linalg.inv(pose),
        })

    corrected, report = align_recovery_depth_to_references(
        depth + 0.2, K, c2w, references,
        sample_stride=4, min_pixels=100, min_partners=2,
    )

    assert report["status"] == "ALIGNED"
    assert 0.5 <= report["selected_scale"] <= 1.5
    assert report["radial_shift_m"] < 0
    assert np.median(np.abs(corrected - depth)) < 0.05


def test_recovery_depth_alignment_defers_without_enough_overlap_views():
    depth, K, c2w, references = _nonplanar_scene()

    corrected, report = align_recovery_depth_to_references(
        depth, K, c2w, references[:1], min_partners=2,
    )

    assert report["status"] == "INSUFFICIENT_EVIDENCE"
    np.testing.assert_allclose(corrected, depth, atol=1e-6)


def test_bounded_pose_refinement_improves_multiview_depth_consistency():
    depth, K, truth, references = _nonplanar_scene()
    height, width = depth.shape
    v, u = np.mgrid[:height, :width]
    depth = (3.5 + 0.006 * u + 0.004 * v
             + 0.12 * np.sin(u / 8.0) * np.cos(v / 7.0)
             + 0.08 * np.sin(v / 5.0 + u / 9.0))
    references = []
    for index, (center, axis, angle) in enumerate((
        ([0.1, 0.0, 0.0], [0, 1, 0], 0.08),
        ([-0.1, 0.0, 0.0], [0, 1, 0], -0.08),
        ([0.0, 0.1, 0.0], [1, 0, 0], 0.06),
        ([0.0, -0.1, 0.0], [1, 0, 0], -0.06),
    )):
        axis = np.asarray(axis, dtype=float)
        axis /= np.linalg.norm(axis)
        x, y, z = axis
        skew = np.asarray([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=float)
        rotation = np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)
        ref_pose = _pose(center)
        ref_pose[:3, :3] = rotation
        references.append({
            "image_name": f"rotated_anchor_{index}.jpg",
            "depth": _reference_depth(depth, K, ref_pose, truth),
            "intrinsics": K,
            "w2c": np.linalg.inv(ref_pose),
        })
    initial = truth.copy()
    initial[:3, 3] += [0.0, 0.0, 0.03]

    refined, report = refine_pose_against_references(
        depth, K, initial, references,
        max_translation_m=0.05, max_rotation_deg=3,
        sample_stride=4, minimum_points_per_view=40,
    )

    assert report["status"] == "REFINED", {key: report.get(key) for key in (
        "reason", "initial_median_abs_depth_error_m", "final_median_abs_depth_error_m",
        "translation_correction_m", "rotation_correction_deg", "condition_ratio",
        "optimizer_success",
    )}
    assert np.linalg.norm(refined[:3, 3] - truth[:3, 3]) < np.linalg.norm(initial[:3, 3] - truth[:3, 3])
    assert report["translation_correction_m"] <= 0.05
    assert report["rotation_correction_deg"] <= 3


def test_anchor_selection_requires_valid_target_and_bounded_anchor_count():
    with pytest.raises(ValueError, match="missing from sequence"):
        select_recovery_anchors("missing.jpg", ["a.jpg"], {"a.jpg"}, {})
    with pytest.raises(ValueError, match="positive"):
        select_recovery_anchors("a.jpg", ["a.jpg"], set(), {}, max_anchors=0)

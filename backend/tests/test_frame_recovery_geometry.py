import numpy as np
import pytest

from frame_recovery_geometry import fit_similarity


def _rotation(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)


def test_similarity_recovers_known_transform_and_rejects_bad_anchors():
    rng = np.random.default_rng(4)
    source_centers = rng.normal(size=(32, 3))
    source_rotations = np.stack([
        _rotation(rng.normal(size=3), rng.uniform(-1.5, 1.5)) for _ in range(32)
    ])
    expected_rotation = _rotation([0.3, -0.2, 0.9], 0.47)
    expected_scale = 2.7
    expected_translation = np.array([1.2, -3.4, 0.8])
    target_centers = expected_scale * (source_centers @ expected_rotation.T) + expected_translation
    target_centers += rng.normal(scale=0.001, size=target_centers.shape)
    target_rotations = expected_rotation @ source_rotations

    target_centers[-5:] += rng.normal(loc=2.0, scale=0.3, size=(5, 3))
    for index in range(5):
        target_rotations[-(index + 1)] = _rotation([1, index + 1, 0.2], 1.2)

    fit = fit_similarity(
        source_centers,
        target_centers,
        source_rotations,
        target_rotations,
        min_anchors=12,
    )

    assert fit.inliers.sum() >= 25
    assert np.all(~fit.inliers[-5:])
    assert abs(fit.scale - expected_scale) < 0.002
    assert np.linalg.norm(fit.translation - expected_translation) < 0.003
    assert np.linalg.norm(fit.rotation - expected_rotation) < 0.002
    assert np.median(fit.center_residuals[fit.inliers]) < 0.003


def test_similarity_pose_transform_preserves_camera_projection():
    rng = np.random.default_rng(9)
    source_centers = rng.normal(size=(20, 3))
    source_rotations = np.stack([
        _rotation(rng.normal(size=3), rng.uniform(-1.0, 1.0)) for _ in range(20)
    ])
    global_rotation = _rotation([-0.1, 0.8, 0.4], -0.65)
    target_centers = 1.4 * (source_centers @ global_rotation.T) + [0.2, -0.4, 2.1]
    target_rotations = global_rotation @ source_rotations
    fit = fit_similarity(source_centers, target_centers, source_rotations, target_rotations)

    c2w = np.eye(4)
    c2w[:3, :3] = source_rotations[0]
    c2w[:3, 3] = source_centers[0]
    w2c = np.linalg.inv(c2w)
    aligned_c2w = fit.transform_c2w(c2w)
    aligned_w2c = fit.transform_w2c(w2c)

    assert np.allclose(aligned_w2c @ aligned_c2w, np.eye(4), atol=1e-10)
    assert np.allclose(aligned_c2w[:3, 3], target_centers[0], atol=1e-10)
    assert np.allclose(aligned_c2w[:3, :3], target_rotations[0], atol=1e-10)


def test_similarity_rejects_nearly_collinear_anchor_trajectory():
    source_centers = np.stack([np.linspace(0, 1, 8), np.zeros(8), np.zeros(8)], axis=1)
    rotations = np.repeat(np.eye(3)[None], len(source_centers), axis=0)
    target_centers = 2.0 * source_centers + [1.0, -0.5, 0.2]

    with pytest.raises(ValueError, match="nearly collinear"):
        fit_similarity(source_centers, target_centers, rotations, rotations, min_anchors=4)


def test_similarity_handles_four_anchors_with_one_outlier():
    source_centers = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.5],
    ])
    rotations = np.repeat(np.eye(3)[None], 4, axis=0)
    target_centers = 1.5 * source_centers + [0.5, -0.2, 1.0]
    noisy_rotations = rotations.copy()
    noisy_rotations[3] = _rotation([0, 1, 0], np.radians(8.0))
    fit = fit_similarity(source_centers, target_centers, noisy_rotations, rotations, min_anchors=4)
    assert int(fit.inliers[:3].sum()) == 3
    assert not fit.inliers[3]
    assert abs(fit.scale - 1.5) < 1e-4


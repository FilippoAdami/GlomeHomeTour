import numpy as np
import pytest

from local_depth_alignment import align_window_predictions, _scale_trials


def test_scale_trials_schedule():
    trials = _scale_trials()
    assert trials[0] == 1.0
    assert 1.1 in trials and 0.9 in trials
    assert 1.5 in trials and 0.5 in trials


def test_align_window_predictions_accepts_coarse_fit():
    # Setup 3 frames observing a frontal plane at z=2m
    names = ["f0.jpg", "f1.jpg", "f2.jpg"]
    n_frames = len(names)
    w2c = np.repeat(np.eye(4)[None], n_frames, axis=0)
    for i in range(n_frames):
        w2c[i, 0, 3] = -i * 0.1  # small camera baseline
    K = np.array([
        [100.0, 0.0, 50.0],
        [0.0, 100.0, 50.0],
        [0.0, 0.0, 1.0],
    ])
    shape = (100, 100)
    truth_depth = np.full(shape, 2.0, dtype=np.float32)

    # Frame 1 has a scale error of 1.1x in window 0
    pred_depth = truth_depth / 1.1
    windows = [(0, 3)]
    chunks = [[truth_depth.copy(), pred_depth.copy(), truth_depth.copy()]]

    aligned, report = align_window_predictions(
        windows, chunks, names, w2c, K,
        sample_stride=10, min_pixels=50, min_partners=1,
    )

    assert report["frames"]["f1.jpg"]["status"] == "accepted"
    assert not report["frames"]["f1.jpg"]["soft_aligned"]
    # The corrected depth should be back close to 2.0
    corrected = aligned[0][1]
    assert corrected is not None
    assert np.median(np.abs(corrected - 2.0)) < 0.05


def test_align_window_predictions_soft_acceptance():
    names = ["f0.jpg", "f1.jpg", "f2.jpg"]
    n_frames = len(names)
    w2c = np.repeat(np.eye(4)[None], n_frames, axis=0)
    for i in range(n_frames):
        w2c[i, 0, 3] = -i * 0.1
    K = np.array([
        [100.0, 0.0, 50.0],
        [0.0, 100.0, 50.0],
        [0.0, 0.0, 1.0],
    ])
    shape = (100, 100)
    truth_depth = np.full(shape, 2.0, dtype=np.float32)

    # In frame 1, add non-uniform distortion so residual is ~6% (between 3% and 15%)
    v, u = np.mgrid[:100, :100]
    mild_slanted_depth = (truth_depth + 0.25 * (u / 100.0)).astype(np.float32)
    windows = [(0, 3)]
    chunks = [[truth_depth.copy(), mild_slanted_depth, truth_depth.copy()]]

    aligned, report = align_window_predictions(
        windows, chunks, names, w2c, K,
        sample_stride=10, min_pixels=50, min_partners=1,
        max_relative_residual=0.01,  # strict threshold fails
        max_soft_relative_residual=0.05,  # soft threshold passes
    )

    assert report["frames"]["f1.jpg"]["status"] == "soft_accepted"
    assert report["frames"]["f1.jpg"]["soft_aligned"] is True
    assert "f1.jpg" not in report["depth_rejected"]
    assert aligned[0][1] is not None

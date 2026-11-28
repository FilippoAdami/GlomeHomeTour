import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import da3_pose_free_recovery as pose_free

from da3_pose_free_recovery import (
    _hypothesis_summary,
    build_pose_free_windows,
    extrinsics_to_c2w,
    run_pose_free_windows,
)


def test_pose_free_windows_cover_queries_and_add_registered_anchor_context():
    names = [f"frame_{index:05d}.jpg" for index in range(24)]
    targets = {names[index] for index in range(5, 11)}
    anchors = set(names) - targets

    windows = build_pose_free_windows(
        names,
        targets,
        anchors,
        window_size=6,
        stride=3,
        minimum_anchors=4,
    )

    covered = {name for window in windows for name in window["query_names"]}
    assert covered == targets
    assert all(len(window["anchor_names"]) >= 4 for window in windows)
    assert all(not (set(window["anchor_names"]) & targets) for window in windows)
    assert any(window["anchor_context_added"] > 0 for window in windows)


def test_da3_world_to_camera_outputs_are_inverted_to_camera_to_world():
    w2c = np.array([[[1, 0, 0, -2], [0, 1, 0, 1], [0, 0, 1, -3]]], dtype=np.float64)

    c2w = extrinsics_to_c2w(w2c)

    assert np.allclose(c2w[0], np.linalg.inv(np.vstack([w2c[0], [0, 0, 0, 1]])))
    assert np.allclose(c2w[0, :3, 3], [2, -1, 3])


def test_multiple_pose_free_windows_are_marked_ambiguous_when_they_conflict():
    first = np.eye(4)
    second = np.eye(4)
    second[0, 3] = 0.2
    summary = _hypothesis_summary([
        {"window_id": "a", "status": "ALIGNED_HYPOTHESIS", "camera_to_world_reference": first.tolist()},
        {"window_id": "b", "status": "ALIGNED_HYPOTHESIS", "camera_to_world_reference": second.tolist()},
    ], position_tolerance=0.05, orientation_tolerance=3.0)

    assert summary["status"] == "AMBIGUOUS"
    assert summary["maximum_pairwise_center_difference_m"] == 0.2


def test_pose_free_inference_reuses_injected_model_and_restores_source_resolution(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    names = [f"frame_{index:05d}.jpg" for index in range(5)]
    for name in names:
        (image_dir / name).write_bytes(b"mock image bytes")

    centers = np.asarray([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0], [2.0, 1.0, 0.0],
    ])
    rotations = np.repeat(np.eye(3)[None], len(names), axis=0)
    c2w = np.repeat(np.eye(4)[None], len(names), axis=0)
    c2w[:, :3, :3] = rotations
    c2w[:, :3, 3] = centers
    w2c = np.linalg.inv(c2w)
    K = np.repeat(np.asarray([[6.0, 0.0, 3.0], [0.0, 6.0, 2.0], [0.0, 0.0, 1.0]])[None],
                  len(names), axis=0)

    class MockDA3:
        _commit_hash = "mock-da3-revision"
        device = "cpu"

        def __init__(self):
            self.calls = []

        def inference(self, images, **kwargs):
            self.calls.append((images, kwargs))
            return SimpleNamespace(
                extrinsics=w2c,
                intrinsics=K,
                depth=np.ones((len(images), 4, 6), dtype=np.float32),
                conf=np.full((len(images), 4, 6), 0.75, dtype=np.float32),
            )

    model = MockDA3()
    records = {
        name: {"t_c2w": centers[index], "R_c2w": rotations[index]}
        for index, name in enumerate(names[:-1])
    }
    similarity = {
        "scale": 2.0,
        "rotation": np.eye(3).tolist(),
        "translation": [10.0, 0.0, 0.0],
    }
    output_dir = tmp_path / "recovery"
    result = run_pose_free_windows(
        None, image_dir, [names[-1]], None, None, output_dir,
        model=model,
        anchor_records=records,
        reference_similarity=similarity,
        source_intrinsics=K[0],
        image_sizes={name: (12, 8) for name in names},
        window_size=6,
        stride=3,
    )

    assert len(model.calls) == len(result["windows"])
    assert all("extrinsics" not in kwargs and "intrinsics" in kwargs
               for _, kwargs in model.calls)
    assert all(np.allclose(kwargs["intrinsics"], np.repeat(K[:len(images)], 1, axis=0))
               for images, kwargs in model.calls)
    assert result["model_reused_from_phase2"] is True
    hypothesis = result["queries"][0]["hypotheses"][0]
    assert np.allclose(np.asarray(hypothesis["camera_to_world_reference"])[:3, 3], [14, 2, 0])
    depth_file = output_dir / result["depth_files"][0]["path"]
    with np.load(depth_file) as prediction:
        assert prediction["depth_da3"].shape == (1, 8, 12)
        assert np.allclose(prediction["depth_reference_units"], 2.0)
        assert prediction["confidence_available"].item()
        assert np.allclose(prediction["intrinsics"][0], [
            [12.0, 0.0, 6.0], [0.0, 12.0, 4.0], [0.0, 0.0, 1.0],
        ])


def test_pose_free_inference_records_missing_confidence_without_fabricating_confidence(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    names = [f"frame_{index:05d}.jpg" for index in range(5)]
    for name in names:
        (image_dir / name).write_bytes(b"mock image bytes")
    centers = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0]], dtype=float)
    c2w = np.repeat(np.eye(4)[None], 5, axis=0)
    c2w[:, :3, 3] = centers
    K = np.repeat(np.eye(3)[None], 5, axis=0)
    K[:, 0, 0] = K[:, 1, 1] = 5.0

    class MockDA3:
        def inference(self, images, **kwargs):
            return SimpleNamespace(
                extrinsics=np.linalg.inv(c2w), intrinsics=K,
                depth=np.ones((len(images), 4, 6), dtype=np.float32), conf=None,
            )

    records = {name: {"t_c2w": centers[i], "R_c2w": np.eye(3)}
               for i, name in enumerate(names[:-1])}
    output_dir = tmp_path / "recovery"
    result = run_pose_free_windows(
        None, image_dir, [names[-1]], None, None, output_dir,
        model=MockDA3(), anchor_records=records,
        reference_similarity={"scale": 1, "rotation": np.eye(3).tolist(), "translation": [0, 0, 0]},
        image_sizes={name: (6, 4) for name in names},
        window_size=6,
    )
    with np.load(output_dir / result["depth_files"][0]["path"]) as prediction:
        assert prediction["confidence"].size == 0
        assert not prediction["confidence_available"].item()


def test_scan_cpu_alignment_overlaps_serialized_da3_inference_for_another_scan(tmp_path, monkeypatch):
    scan_names = ("scan_0", "scan_1")
    names = [f"frame_{index:05d}.jpg" for index in range(5)]
    centers = np.asarray([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.2], [0.5, 0.5, 0.0],
    ])
    intrinsics = np.asarray([[6.0, 0.0, 3.0], [0.0, 6.0, 2.0], [0.0, 0.0, 1.0]])
    scan_by_thread = {}
    state_lock = threading.Lock()
    scan_1_inference = threading.Event()
    scan_0_cpu_alignment = threading.Event()

    class MockDA3:
        _commit_hash = "mock-da3-shared-model"
        device = "cpu"

        def __init__(self):
            self.active = 0
            self.max_active = 0
            self.calls = 0

        def inference(self, image_paths, **_kwargs):
            scan_name = next(name for name in scan_names if f"/{name}/" in image_paths[0])
            with state_lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
                self.calls += 1
                scan_by_thread[threading.get_ident()] = scan_name
            time.sleep(0.02)
            with state_lock:
                self.active -= 1
            if scan_name == "scan_1":
                scan_1_inference.set()
            return SimpleNamespace(
                extrinsics=np.repeat(np.eye(4)[None], len(image_paths), axis=0),
                intrinsics=np.repeat(intrinsics[None], len(image_paths), axis=0),
                depth=np.ones((len(image_paths), 4, 6), dtype=np.float32),
                conf=np.full((len(image_paths), 4, 6), 0.9, dtype=np.float32),
            )

    def mock_fit_similarity(*_args, **_kwargs):
        scan_name = scan_by_thread[threading.get_ident()]
        if scan_name == "scan_0":
            scan_0_cpu_alignment.set()
            assert scan_1_inference.wait(5), "other scan DA3 inference did not overlap CPU alignment"
        return SimpleNamespace(
            scale=1.0,
            inliers=np.ones(4, dtype=bool),
            center_residuals=np.zeros(4),
            orientation_residuals_deg=np.zeros(4),
            transform_c2w=lambda pose: np.asarray(pose).copy(),
        )

    monkeypatch.setattr(pose_free, "fit_similarity", mock_fit_similarity)
    model = MockDA3()
    lock = threading.Lock()
    tasks = []
    for scan_name in scan_names:
        image_dir = tmp_path / scan_name / "images"
        image_dir.mkdir(parents=True)
        for name in names:
            (image_dir / name).write_bytes(b"metadata-only fixture image")
        anchors = {
            name: {"t_c2w": centers[index], "R_c2w": np.eye(3)}
            for index, name in enumerate(names[:-1])
        }
        tasks.append((scan_name, image_dir, anchors))

    def recover(task):
        scan_name, image_dir, anchors = task
        return pose_free.run_pose_free_windows(
            None, image_dir, [names[-1]], None, None,
            tmp_path / scan_name / "recovery",
            model=model,
            anchor_records=anchors,
            reference_similarity={
                "scale": 1.0, "rotation": np.eye(3).tolist(), "translation": [0, 0, 0],
            },
            source_intrinsics=intrinsics,
            image_sizes={name: (12, 8) for name in names},
            window_size=6,
            center_queries=True,
            inference_lock=lock,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(recover, tasks[0])
        assert scan_0_cpu_alignment.wait(5), "first scan did not enter CPU alignment"
        second = pool.submit(recover, tasks[1])
        first_result, second_result = first.result(timeout=10), second.result(timeout=10)

    assert model.calls == 2
    assert model.max_active == 1
    assert scan_1_inference.is_set()
    assert first_result["summary"]["inference_calls"] == 1
    assert second_result["summary"]["inference_calls"] == 1

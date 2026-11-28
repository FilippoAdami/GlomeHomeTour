import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

import step_depth
from step_depth import (
    _clean_debug_outputs,
    _discover_scene_workspaces,
    _scene_outputs,
)


def test_discovers_scans_in_numeric_order_and_accepts_single_scan(tmp_path):
    for name in ("scan_10", "scan_2"):
        scan = tmp_path / name
        scan.mkdir()
        (scan / "ingestion_results.json").write_text("{}")

    assert [p.name for p in _discover_scene_workspaces(tmp_path)] == ["scan_2", "scan_10"]
    assert [p.name for p in _discover_scene_workspaces(tmp_path / "scan_2")] == ["scan_2"]


def test_accepts_legacy_single_scene_without_ingestion_result(tmp_path):
    (tmp_path / "00_ingestion").mkdir()
    (tmp_path / "00_ingestion" / "transforms.json").write_text("{}")

    assert _discover_scene_workspaces(tmp_path) == [tmp_path]


def test_outputs_are_scoped_to_each_scan_and_debug_cleanup_preserves_runtime_files(tmp_path):
    scan = tmp_path / "scan_0"
    depth = scan / "depth"
    (depth / "depth_maps").mkdir(parents=True)
    (depth / "normal_maps").mkdir()
    for name in ("poses_da3.npz", "depth_alignment.json", "points3D_depth.ply",
                 "depth_inference_summary.md", "points3D_depth_planes_colored.ply"):
        (depth / name).touch()
    for name in ("depth_images", "normal_images", "preview"):
        (depth / name).mkdir()

    outputs = _scene_outputs(scan, "all")
    assert all(path.is_relative_to(scan) for path in outputs)

    _clean_debug_outputs(depth)

    assert (depth / "poses_da3.npz").exists()
    assert (depth / "depth_alignment.json").exists()
    assert (depth / "points3D_depth.ply").exists()
    assert (depth / "depth_maps").is_dir()
    assert (depth / "normal_maps").is_dir()
    assert not (depth / "depth_inference_summary.md").exists()
    assert not (depth / "points3D_depth_planes_colored.ply").exists()
    assert not any((depth / name).exists() for name in ("depth_images", "normal_images", "preview"))


def test_depth_stage_updates_pipeline_stats_without_log_or_stats_artifacts(tmp_path, monkeypatch):
    scan = tmp_path / "scan_0"
    scan.mkdir()
    (tmp_path / "certificate.json").write_text("{}")
    monkeypatch.setattr(step_depth, "_discover_scene_workspaces", lambda _: [scan])
    monkeypatch.setattr(step_depth, "_scene_outputs", lambda *_: [])
    monkeypatch.setattr(step_depth, "_load_registered_pose_inputs", lambda _: (
        None, ["frame.png"], np.eye(4)[None], np.eye(3)[None], {}, []))
    monkeypatch.setattr(step_depth, "_phase2_run_signature", lambda *args, **kwargs: "current")
    monkeypatch.setattr(step_depth, "_phase2_cache_state", lambda *_: {
        "raw": True, "clean": True, "normals": True, "cloud": True,
    })
    monkeypatch.setattr(step_depth, "run_surfels_substep", lambda **_: None)
    monkeypatch.setattr(step_depth, "_write_scene_metric_metadata", lambda *_: None)
    monkeypatch.setattr(step_depth, "_scene_manifest", lambda _: SimpleNamespace(names=["frame.png"]))

    assert step_depth.main(["--workspace", str(tmp_path), "--substep", "surfels", "--force"]) == 0

    assert (tmp_path / "pipeline_stats.json").is_file()
    assert (scan / "pipeline_stats.json").is_file()
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "certificate.json", "pipeline_stats.json", "scan_0",
    ]


def test_recovered_cloud_publication_restores_baseline_after_late_failure(tmp_path, monkeypatch):
    scan = tmp_path / "scan_0"
    depth = scan / "depth"
    recovery = depth / "frame_recovery" / "run"
    recovery.mkdir(parents=True)
    cloud = depth / "points3D_depth.ply"
    cloud.write_bytes(b"baseline cloud")
    report_path = recovery / "manifest.json"
    report_path.write_text(json.dumps({
        "frames": [{"dense_cloud_eligible": True}],
    }))
    metadata = {
        depth / "scene_extent.json": b"old extent",
        depth / "scene_size.txt": b"old size",
        depth / step_depth.PHASE2_MANIFEST_FILENAME: b"old manifest",
    }
    for path, contents in metadata.items():
        path.write_bytes(contents)

    def assemble(*_args, cloud_output_path, **_kwargs):
        cloud_output_path.write_bytes(b"recovered cloud")

    def write_metadata(_scene):
        (depth / "scene_extent.json").write_bytes(b"new extent")
        (depth / "scene_size.txt").write_bytes(b"new size")
        return {"updated": True}

    def update_manifest(_depth, *_args, **_kwargs):
        (depth / step_depth.PHASE2_MANIFEST_FILENAME).write_bytes(b"new manifest")
        raise RuntimeError("simulated metadata failure")

    monkeypatch.setattr(step_depth, "run_tsdf_substep", assemble)
    monkeypatch.setattr(step_depth, "_write_scene_metric_metadata", write_metadata)
    monkeypatch.setattr(step_depth, "_update_phase2_manifest", update_manifest)

    with pytest.raises(RuntimeError, match="simulated metadata failure"):
        step_depth._rebuild_recovered_scan_cpu(
            scan,
            SimpleNamespace(enable_tsdf=True, debug_output=False),
            {"signature": "test", "pose_names": ["frame_0.jpg"], "model_revision": "test"},
            report_path,
        )

    assert cloud.read_bytes() == b"baseline cloud"
    for path, contents in metadata.items():
        assert path.read_bytes() == contents
    assert not (depth / ".points3D_depth.recovery.backup.ply").exists()
    assert not (depth / ".points3D_depth.recovery.tmp.ply").exists()
    report = json.loads(report_path.read_text())
    assert report["cloud_assembly"]["complete"] is False
    assert "simulated metadata failure" in report["cloud_assembly"]["error"]


def test_recovery_order_attaches_aggregate_scan_metrics(tmp_path):
    scan = tmp_path / "scan_0"
    (scan / "depth").mkdir(parents=True)
    (tmp_path / step_depth.FRAME_RECOVERY_ORDER_FILENAME).write_text(json.dumps({
        "scans": [{"scan": "scan_0", "ordered_frames": [
            {"image_name": "frame_1.jpg", "rank": 1},
        ]}],
    }))
    report = {
        "attempt_count": 1,
        "elapsed_s": 0.5,
        "recovery_status_counts": {
            "recovered": 1, "pose_valid_depth_rejected": 0, "permanently_rejected": 0,
        },
        "metrics": {
            "candidate_count": 1,
            "da3_inference_calls": 1,
            "frame_eligibility": {
                "pose_valid": 1, "depth_valid": 1,
                "color_training_eligible": 1, "dense_cloud_eligible": 1,
            },
            "runtime": {
                "wall_elapsed_s": 0.5,
                "attempt_wall_s": {"mean": 0.5, "median": 0.5, "p95": 0.5},
                "stage_total_s": {"da3_model_inference": 0.2},
            },
        },
        "frames": [{
            "image_name": "frame_1.jpg", "recovery_status": "recovered", "attempt_count": 1,
        }],
    }

    step_depth._attach_recovery_results_to_order(tmp_path, {scan: report})

    saved = json.loads((tmp_path / step_depth.FRAME_RECOVERY_ORDER_FILENAME).read_text())
    assert saved["recovery_summary"]["counts"]["recovered"] == 1
    assert saved["recovery_summary"]["full_depth_recovery_rate"] == 1.0
    assert saved["scans"][0]["ordered_frames"][0]["recovery_status"] == "recovered"
    assert (tmp_path / "frame_recovery_summary.md").is_file()
    for folder in (tmp_path, scan):
        assert not (folder / "depth_log.txt").exists()
        assert not (folder / "depth_stats.json").exists()


def test_multi_scan_depth_loads_models_once_across_scans(tmp_path, monkeypatch):
    scan_0 = tmp_path / "scan_0"
    scan_1 = tmp_path / "scan_1"
    scan_0.mkdir()
    scan_1.mkdir()
    (tmp_path / "certificate.json").write_text("{}")

    estimator_inits = []
    normal_inits = []
    execution_order = []
    scan_1_inferred = threading.Event()

    class MockDepthEstimator:
        def __init__(self, **kwargs):
            estimator_inits.append(kwargs)

    class MockNormalEstimator:
        def __init__(self, **kwargs):
            normal_inits.append(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    def mock_run_depth(workspace, ctx, estimator, **kwargs):
        execution_order.append(("depth", workspace.name))
        if workspace == scan_1:
            scan_1_inferred.set()
        return [], ["f1.png"], None, None, {}

    def mock_run_normals(workspace, ctx, normal_estimator, **kwargs):
        execution_order.append(("normals", workspace.name))
        return [], {}

    def mock_run_cleaning(workspace, ctx, **kwargs):
        if workspace == scan_0:
            assert scan_1_inferred.wait(timeout=10), "scan 0 CPU assembly did not overlap scan 1 inference"
        execution_order.append(("clean", workspace.name))
        return []

    def mock_run_surfels(workspace, ctx, **kwargs):
        execution_order.append(("surfels", workspace.name))
        depth = workspace / "depth"
        depth.mkdir(exist_ok=True)
        (depth / "points3D_depth.ply").write_text("ply\n")

    monkeypatch.setattr(step_depth, "_discover_scene_workspaces", lambda _: [scan_0, scan_1])
    monkeypatch.setattr(step_depth, "_scene_outputs", lambda *_: [])
    monkeypatch.setattr(step_depth, "_load_registered_pose_inputs", lambda _: (
        None, ["f1.png"], np.eye(4)[None], np.eye(3)[None], {}, []))
    monkeypatch.setattr(step_depth, "_phase2_run_signature", lambda *args, **kwargs: "current")
    monkeypatch.setattr(step_depth, "DepthPriorEstimator", MockDepthEstimator)
    import stable_normal
    monkeypatch.setattr(stable_normal, "StableNormalEstimator", MockNormalEstimator)
    monkeypatch.setattr(step_depth, "run_scan_depth_estimation", mock_run_depth)
    monkeypatch.setattr(step_depth, "run_scan_normal_estimation", mock_run_normals)
    monkeypatch.setattr(step_depth, "run_scan_depth_cleaning", mock_run_cleaning)
    monkeypatch.setattr(step_depth, "run_surfels_substep", mock_run_surfels)
    monkeypatch.setattr(step_depth, "_scan_frame_recovery_order", lambda scene, **_: (
        execution_order.append(("recovery_order", scene.name)) or {
            "scan": scene.name, "ordered_frames": [],
        }
    ))
    monkeypatch.setattr(step_depth, "_write_scene_metric_metadata", lambda *_: None)
    monkeypatch.setattr(step_depth, "_scene_manifest", lambda _: SimpleNamespace(names=["f1.png"]))

    rc = step_depth.main(["--workspace", str(tmp_path), "--force"])
    assert rc == 0

    # Models must be initialized exactly once across the whole acquisition
    assert len(estimator_inits) == 1
    assert len(normal_inits) == 1

    # Each order is built only after its cloud; both are ready before normals.
    positions = {event: index for index, event in enumerate(execution_order)}
    assert [event for event in execution_order if event[0] == "depth"] == [
        ("depth", "scan_0"), ("depth", "scan_1"),
    ]
    assert positions[("depth", "scan_1")] < positions[("clean", "scan_0")]
    for scan in ("scan_0", "scan_1"):
        assert positions[("clean", scan)] < positions[("surfels", scan)]
        assert positions[("surfels", scan)] < positions[("recovery_order", scan)]
    assert max(index for event, index in positions.items() if event[0] == "recovery_order") < min(
        index for event, index in positions.items() if event[0] == "normals"
    )

    assert (tmp_path / "pipeline_stats.json").is_file()
    assert (scan_0 / "pipeline_stats.json").is_file()
    assert (scan_1 / "pipeline_stats.json").is_file()


def test_recovery_order_sidecar_uses_mocked_phase2_metadata_only(tmp_path, monkeypatch):
    scene = tmp_path / "scan_0"
    (scene / "images").mkdir(parents=True)
    (scene / "sparse" / "0").mkdir(parents=True)
    (scene / "sparse" / "0" / "images.txt").write_text("mock COLMAP model")
    (scene / "depth").mkdir()
    (scene / "depth" / step_depth.ALIGNMENT_FILENAME).write_text(json.dumps({
        "depth_rejected": ["frame_2.jpg"],
        "unreliable": [],
    }))
    names = [f"frame_{index}.jpg" for index in range(1, 9)]
    registered = set(names) - {"frame_4.jpg"}
    monkeypatch.setattr(
        step_depth, "_image_files",
        lambda _: [scene / "images" / name for name in names],
    )
    monkeypatch.setattr(step_depth, "parse_images_txt", lambda _: {
        name: None for name in registered
    })

    scan_record = step_depth._scan_frame_recovery_order(scene)
    output = step_depth._write_frame_recovery_order(
        tmp_path, [scene], scan_records={scene: scan_record},
    )
    saved = json.loads(output.read_text())

    ordered = saved["scans"][0]["ordered_frames"]
    assert [row["image_name"] for row in ordered] == ["frame_4.jpg", "frame_2.jpg"]
    assert [row["status"] for row in ordered] == [
        "colmap_unregistered",
        "depth_rejected",
    ]
    assert saved["scans"][0]["candidate_frame_count"] == 2
    assert not (tmp_path / "frame_recovery_order.tmp").exists()

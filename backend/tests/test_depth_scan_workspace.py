import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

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


def test_recovery_preview_cache_uses_registered_maps_and_invalidates_when_they_change(tmp_path):
    scan = tmp_path / "scan_0"
    depth = scan / "depth"
    maps = depth / "depth_maps"
    images = scan / "images"
    maps.mkdir(parents=True)
    images.mkdir()
    names = ["rejected.jpg", "registered.jpg"]
    for name in names:
        Image.new("RGB", (2, 2)).save(images / name)
    K = np.repeat(np.eye(3)[None], 2, axis=0)
    K[:, 0, 0] = K[:, 1, 1] = 2.0
    K[:, 0, 2] = K[:, 1, 2] = 0.5
    w2c = np.repeat(np.eye(4)[None], 2, axis=0)
    w2c[1, 0, 3] = -1.0
    np.savez(depth / "poses_da3.npz", names=np.asarray(names), w2c=w2c, K=K)
    np.save(maps / "rejected.npy", np.full((2, 2), 100.0, dtype=np.float32))
    np.save(maps / "registered.npy", np.full((2, 2), 2.0, dtype=np.float32))
    (depth / step_depth.ALIGNMENT_FILENAME).write_text(json.dumps({
        "depth_rejected": ["rejected.jpg"],
    }))

    preview = step_depth._build_recovery_view_cloud(scan, {"signature": "phase2-a"})
    with np.load(preview) as data:
        points = data["points_world"].copy()
    first_mtime = preview.stat().st_mtime_ns
    assert np.allclose(points[:, 2], 2.0)
    assert np.all(points[:, 0] > 0.0)

    assert step_depth._build_recovery_view_cloud(scan, {"signature": "phase2-a"}) == preview
    assert preview.stat().st_mtime_ns == first_mtime
    np.save(maps / "registered.npy", np.full((2, 2), 3.0, dtype=np.float32))
    step_depth._build_recovery_view_cloud(scan, {"signature": "phase2-a"})
    with np.load(preview) as data:
        changed_points = data["points_world"].copy()
    assert np.allclose(changed_points[:, 2], 3.0)


@pytest.mark.parametrize(("assembly_complete", "expected_final_count"), [
    (True, 9), (False, 7),
])
def test_phase2_frame_counts_report_registered_recovered_and_final_ply_frames(
        tmp_path, monkeypatch, assembly_complete, expected_final_count):
    scan = tmp_path / "scan_0"
    recovery = scan / "depth" / "frame_recovery" / "current"
    recovery.mkdir(parents=True)
    (scan / "depth" / "frame_recovery_active.json").write_text(json.dumps({
        "manifest": "frame_recovery/current/manifest.json",
    }))
    (recovery / "manifest.json").write_text(json.dumps({
        "recovery_status_counts": {"recovered": 3},
        "cloud_assembly": {
            "complete": assembly_complete,
            "recovered_frame_count": 2,
        },
    }))
    monkeypatch.setattr(step_depth, "_scan_frame_recovery_order", lambda *_args, **_kwargs: {
        "depth_accepted_frame_count": 7,
    })

    counts = step_depth._phase2_frame_counts(scan, 12)

    assert counts == {
        "registered_input_frames": 12,
        "recovered_frames": 3,
        "final_ply_accepted_frames": expected_final_count,
    }


def test_recovery_candidate_count_accepts_the_order_file_field():
    assert step_depth._recovery_candidate_count({"candidate_frame_count": 19}) == 19
    assert step_depth._recovery_candidate_count({"candidate_count": 2}) == 2


def test_publish_depth_rejected_frames_cleans_raw_maps(tmp_path):
    scan = tmp_path / "scan_0"
    images = scan / "images"
    raw_maps = scan / "depth" / "_raw_depth_maps"
    images.mkdir(parents=True)
    raw_maps.mkdir(parents=True)
    (images / "rejected.jpg").write_bytes(b"image")
    (raw_maps / "rejected.npy").write_bytes(b"raw depth")

    step_depth._publish_depth_rejected_frames(scan, ["rejected.jpg"])

    assert (scan / "depth_rejected_frames" / "rejected.jpg").read_bytes() == b"image"
    assert not raw_maps.exists()


def test_direct_scan_timing_report_uses_scan_path_without_nesting(tmp_path):
    scan = tmp_path / "scan_1"
    scan.mkdir()
    recorder = step_depth._Phase2TimingRecorder(scan, "all", [scan])
    recorder.start_scan(scan)
    recorder.record_elapsed(scan, "scan_preparation", 0.01)
    recorder.finish_scan(scan, "complete", frames=1)

    recorder.write(status="complete")

    assert (scan / "depth" / step_depth.PHASE2_SCAN_TIMING_JSON).is_file()
    assert not (scan / "scan_1" / "depth" / step_depth.PHASE2_SCAN_TIMING_JSON).exists()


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
        "certificate.json", step_depth.PHASE2_TIMING_JSON,
        step_depth.PHASE2_TIMING_MARKDOWN, "pipeline_stats.json", "scan_0",
    ]
    timing = json.loads((tmp_path / step_depth.PHASE2_TIMING_JSON).read_text())
    assert timing["per_scan"]["scan_0"]["stage_status"]["final_cloud_assembly"] == "complete"
    assert timing["per_scan"]["scan_0"]["wall_elapsed_s"] >= 0
    assert timing["scene_elapsed_s"] >= 0
    assert (scan / "depth" / step_depth.PHASE2_SCAN_TIMING_JSON).is_file()


def test_recovered_cloud_publication_restores_baseline_after_late_failure(tmp_path, monkeypatch):
    scan = tmp_path / "scan_0"
    depth = scan / "depth"
    recovery = depth / "frame_recovery" / "run"
    recovery.mkdir(parents=True)
    cloud = depth / "points3D_depth.ply"
    cloud.write_bytes(b"baseline cloud")
    report_path = recovery / "manifest.json"
    report_path.write_text(json.dumps({
        "frames": [{
            "recovery_status": "recovered",
            "dense_cloud_eligible": True,
        }],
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
            "scan": scene.name, "registered_frame_count": 1,
            "depth_accepted_frame_count": 1, "candidate_count": 0,
            "ordered_frames": [],
        }
    ))
    monkeypatch.setattr(step_depth, "_write_scene_metric_metadata", lambda *_: None)
    monkeypatch.setattr(step_depth, "_scene_manifest", lambda _: SimpleNamespace(names=["f1.png"]))

    rc = step_depth.main(["--workspace", str(tmp_path), "--force"])
    assert rc == 0

    # Models must be initialized exactly once across the whole acquisition
    assert len(estimator_inits) == 1
    assert len(normal_inits) == 1

    # Recovery ordering is prepared after cleaning and before final cloud assembly.
    positions = {}
    for index, event in enumerate(execution_order):
        positions.setdefault(event, index)
    assert [event for event in execution_order if event[0] == "depth"] == [
        ("depth", "scan_0"), ("depth", "scan_1"),
    ]
    assert positions[("depth", "scan_1")] < positions[("clean", "scan_0")]
    for scan in ("scan_0", "scan_1"):
        assert positions[("clean", scan)] < positions[("recovery_order", scan)]
        assert positions[("recovery_order", scan)] < positions[("surfels", scan)]
    assert max(index for event, index in positions.items() if event[0] == "recovery_order") < min(
        index for event, index in positions.items() if event[0] == "normals"
    )

    assert (tmp_path / "pipeline_stats.json").is_file()
    assert (scan_0 / "pipeline_stats.json").is_file()
    assert (scan_1 / "pipeline_stats.json").is_file()
    timing = json.loads((tmp_path / step_depth.PHASE2_TIMING_JSON).read_text())
    assert timing["status"] == "complete"
    assert timing["scene_elapsed_s"] > 0
    assert set(timing["per_scan"]) == {"scan_0", "scan_1"}
    for scan in (scan_0, scan_1):
        record = timing["per_scan"][scan.name]
        assert record["status"] == "complete"
        assert record["wall_elapsed_s"] > 0
        assert record["stage_elapsed_s"]["registered_depth"] > 0
        assert record["stage_elapsed_s"]["depth_cleaning_preview"] > 0
        assert record["stage_elapsed_s"]["normal_estimation"] > 0
        assert record["frame_counts"] == {
            "registered_input_frames": 1,
            "recovered_frames": 0,
            "final_ply_accepted_frames": 1,
        }
        assert (scan / "depth" / step_depth.PHASE2_SCAN_TIMING_JSON).is_file()
    assert (tmp_path / step_depth.PHASE2_TIMING_MARKDOWN).is_file()


@pytest.mark.parametrize(("accepted", "stale_recovered_cloud"), [
    (False, False), (True, False), (False, True),
])
def test_recovery_precedes_final_cloud_and_zero_acceptance_preserves_standard_outputs(
        tmp_path, monkeypatch, accepted, stale_recovered_cloud):
    scan = tmp_path / "scan_0"
    depth = scan / "depth"
    recovery_dir = depth / "frame_recovery" / "mock"
    recovery_dir.mkdir(parents=True)
    scan.mkdir(exist_ok=True)
    cloud = depth / "points3D_depth.ply"
    cloud.write_bytes(b"standard registered-only cloud")
    standard_artifacts = {
        cloud: cloud.read_bytes(),
        depth / "scene_extent.json": b"standard extent",
        depth / "scene_size.txt": b"standard size",
        depth / step_depth.PHASE2_MANIFEST_FILENAME: b"standard phase2 manifest",
    }
    for path, contents in standard_artifacts.items():
        if path != cloud:
            path.write_bytes(contents)
    report = {
        "schema_version": 3,
        "stage": "phase2_frame_recovery",
        "input_signature": "mock",
        "complete": True,
        "attempt_count": 1,
        "recovery_status_counts": {"recovered": int(accepted)},
        "frames": [{
            "image_name": "missing.jpg",
            "recovery_status": "recovered" if accepted else "permanently_rejected",
            "dense_cloud_eligible": accepted,
        }],
        "cloud_assembly": {"complete": not accepted},
    }
    report_path = recovery_dir / "manifest.json"
    report_path.write_text(json.dumps(report))
    active_manifest = "frame_recovery/mock/manifest.json"
    active_signature = "mock"
    if stale_recovered_cloud:
        old_dir = depth / "frame_recovery" / "old"
        old_dir.mkdir()
        (old_dir / "manifest.json").write_text(json.dumps({
            "complete": True,
            "frames": [{
                "recovery_status": "recovered",
                "dense_cloud_eligible": True,
            }],
            "cloud_assembly": {
                "complete": True, "rebuilt": True, "recovered_frame_count": 1,
            },
        }))
        active_manifest, active_signature = "frame_recovery/old/manifest.json", "old"
    (depth / "frame_recovery_active.json").write_text(json.dumps({
        "manifest": active_manifest, "input_signature": active_signature,
    }))
    events = []

    class Context:
        def note(self, _message):
            pass

    class MockDepthEstimator:
        def __init__(self, **_kwargs):
            self.da3_model = object()

    monkeypatch.setattr(step_depth, "DepthPriorEstimator", MockDepthEstimator)
    monkeypatch.setattr(step_depth, "_phase2_cache_state", lambda *_args, **_kwargs: {
        "raw": True, "clean": True, "normals": True, "cloud": True,
    })
    monkeypatch.setattr(step_depth, "run_scan_depth_estimation", lambda **_kwargs: (
        [], ["registered.jpg"], np.eye(4)[None], np.eye(3)[None], {}))

    def prepare(scene, *_args):
        events.append(("clean_and_preview", scene.name))
        return {"scan": scene.name, "candidate_count": 1, "ordered_frames": [{
            "image_name": "missing.jpg", "status": "colmap_unregistered", "rank": 1,
        }]}

    def build_preview(scene, *_args):
        events.append(("preview", scene.name))
        return scene / "depth" / "recovery_view_cloud.npz"

    def recovery_cache(_scene, *_args, **_kwargs):
        events.append(("recovery_cache_check", "scan_0"))
        return False

    def recover(scene, *_args, **_kwargs):
        events.append(("recovery", scene.name))
        return report

    def rebuild(scene, _args, _info, path, *_timing):
        events.append(("final_cloud", scene.name))
        cloud.write_bytes(b"cloud with recovered frame before collapse")
        step_depth._record_recovery_cloud_assembly(
            path, rebuilt=True, recovered_frames=1, initial_points=10, final_points=11)
        return {"rebuilt": True}

    def assemble_registered(scene, *_args):
        events.append(("final_cloud", scene.name))
        cloud.write_bytes(b"registered-only standard cloud rebuilt")
        return {"rebuilt": True}

    import phase2_frame_recovery
    publish_active = phase2_frame_recovery._publish_active_manifest

    def publish_after_cloud(*args):
        events.append(("publish_active", "scan_0"))
        return publish_active(*args)

    monkeypatch.setattr(step_depth, "_prepare_registered_scan_cpu", prepare)
    monkeypatch.setattr(step_depth, "_build_recovery_view_cloud", build_preview)
    monkeypatch.setattr(step_depth, "_recovery_cache_current", recovery_cache)
    monkeypatch.setattr("phase2_frame_recovery.run_scan_frame_recovery", recover)
    monkeypatch.setattr(step_depth, "_rebuild_recovered_scan_cpu", rebuild)
    monkeypatch.setattr(step_depth, "_assemble_registered_scan_cpu", assemble_registered)
    monkeypatch.setattr(phase2_frame_recovery, "_publish_active_manifest", publish_after_cloud)
    monkeypatch.setattr(step_depth, "_scan_frame_recovery_order", lambda *_args, **_kwargs: {
        "scan": "scan_0", "candidate_count": 1, "ordered_frames": [],
    })
    monkeypatch.setattr(step_depth, "_write_scene_metric_metadata", lambda *_args: None)
    args = SimpleNamespace(
        force=False, enable_tsdf=False, chunk_size=6, overlap=3, process_res=756,
        enable_guided_filter=False, enable_sparse_anchor=False,
        enable_global_depth_graph=False, debug_output=False, min_consensus=1,
        max_grazing_angle=85.0, no_normal_consensus=False,
        no_saturation_mask=False, enable_freespace_filter=True,
        no_freespace_filter=False, max_freespace_violations=2,
        enable_tube_collapse=True, tube_radius=0.02, tube_length=0.15,
        enable_multiscale_pyramid=False, enable_hybrid_sampling=True,
        hybrid_energy_threshold=0.08, hybrid_coarse_stride=3,
        no_plane_diagnostics=False, enable_plane_regularization=True,
        plane_fill_spacing=0.05, fill_min_dist=0.03, enable_storeys=False,
        normal_model="depth_gradient", normal_res=768, workspace=str(tmp_path),
    )
    info = {
        "workspace": scan, "pose_names": ["registered.jpg"], "signature": "current",
        "model_revision": "mock-model", "normal_model_revision": "not-used",
        "w2c": np.eye(4)[None], "intrinsics": np.eye(3)[None],
    }

    _, _, failures = step_depth._run_registered_scan_pipeline(
        [scan], args, {scan: info}, {}, Context(), "all")

    assert failures == []
    assert events.index(("clean_and_preview", "scan_0")) < events.index(("preview", "scan_0"))
    assert events.index(("preview", "scan_0")) < events.index(("recovery", "scan_0"))
    assert events.index(("recovery", "scan_0")) < events.index(("publish_active", "scan_0"))
    if accepted or stale_recovered_cloud:
        assert events.index(("recovery", "scan_0")) < events.index(("final_cloud", "scan_0"))
        assert events.index(("final_cloud", "scan_0")) < events.index(("publish_active", "scan_0"))
    if accepted:
        assert cloud.read_bytes() == b"cloud with recovered frame before collapse"
    elif stale_recovered_cloud:
        assert cloud.read_bytes() == b"registered-only standard cloud rebuilt"
    else:
        assert not any(event[0] == "final_cloud" for event in events)
        assert all(path.read_bytes() == contents for path, contents in standard_artifacts.items())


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

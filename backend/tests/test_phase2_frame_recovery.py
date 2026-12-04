import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from phase2_frame_recovery import (
    RecoveryConfig,
    _local_arcore_hypothesis,
    _recovery_signature,
    _validate_hypotheses,
    run_scan_frame_recovery,
)
from phase2_recovery_geometry import DepthValidationPolicy


def _pose(center):
    result = np.eye(4)
    result[:3, 3] = center
    return result


def _render_depth(source_depth, K, reference_c2w):
    height, width = source_depth.shape
    v, u = np.mgrid[:height, :width]
    z = source_depth.ravel()
    points = np.column_stack(((u.ravel() - K[0, 2]) * z / K[0, 0],
                              (v.ravel() - K[1, 2]) * z / K[1, 1], z))
    points = points @ reference_c2w[:3, :3].T + reference_c2w[:3, 3]
    w2c = np.linalg.inv(reference_c2w)
    camera = points @ w2c[:3, :3].T + w2c[:3, 3]
    projected_u = K[0, 0] * camera[:, 0] / camera[:, 2] + K[0, 2]
    projected_v = K[1, 1] * camera[:, 1] / camera[:, 2] + K[1, 2]
    valid = ((camera[:, 2] > 0) & (projected_u >= 0) & (projected_u < width)
             & (projected_v >= 0) & (projected_v < height))
    x, y = np.rint(projected_u[valid]).astype(int), np.rint(projected_v[valid]).astype(int)
    z = camera[valid, 2]
    output = np.full((height, width), np.inf)
    np.minimum.at(output, (y, x), z)
    output[~np.isfinite(output)] = 0
    return output


def test_local_arcore_calibration_respects_phase1_metric_scale():
    names = [f"frame_{index}.jpg" for index in range(5)]
    centers = np.asarray([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0], [0.5, 0.5, 0.5],
    ])
    metric_report = {
        "available": True,
        "scale_applied_to_colmap_geometry": True,
        "meters_per_colmap_unit": 0.25,
        "relative_mad": 0.01,
    }

    def poses(scale):
        result = {}
        for name, center in zip(names, centers):
            pose = np.eye(4)
            pose[:3, 3] = center * scale
            result[name] = pose
        return result

    accepted = _local_arcore_hypothesis(
        names[4], names[:4], poses(1.0), poses(1.0), RecoveryConfig(), metric_report,
    )
    inconsistent = _local_arcore_hypothesis(
        names[4], names[:4], poses(2.0), poses(1.0), RecoveryConfig(), metric_report,
    )

    assert accepted is not None and accepted["status"] == "accepted"
    assert accepted["metric_scale_check"]["relative_error"] < 1e-6
    assert inconsistent is not None
    assert inconsistent["status"] == "rejected_metric_scale"
    assert inconsistent["metric_scale_check"]["relative_error"] == pytest.approx(0.5)


def test_recovery_cache_signature_tracks_phase1_metric_calibration(tmp_path):
    workspace, names, *_ = _write_scan(tmp_path)
    model = SimpleNamespace(_commit_hash="mock-model")
    frame_order = {"ordered_frames": [{
        "image_name": names[4], "status": "colmap_unregistered",
    }]}
    before = _recovery_signature(
        workspace, frame_order, workspace / "images", RecoveryConfig(), model,
    )
    (workspace / "metric_scale.json").write_text(json.dumps({
        "available": True,
        "scale_applied_to_colmap_geometry": True,
        "meters_per_colmap_unit": 0.25,
    }))
    after = _recovery_signature(
        workspace, frame_order, workspace / "images", RecoveryConfig(), model,
    )

    assert before != after


def test_recovery_cache_signature_ignores_cloud_completion_metadata(tmp_path):
    workspace, names, *_ = _write_scan(tmp_path)
    model = SimpleNamespace(_commit_hash="mock-model")
    frame_order = {"ordered_frames": [{
        "image_name": names[4], "status": "colmap_unregistered",
    }]}
    manifest_path = workspace / "depth" / "phase2_manifest.json"
    manifest_path.write_text(json.dumps({
        "run_signature": "stable-depth-inputs", "cloud_complete": False,
    }))
    before = _recovery_signature(
        workspace, frame_order, workspace / "images", RecoveryConfig(), model,
    )
    manifest_path.write_text(json.dumps({
        "run_signature": "stable-depth-inputs", "cloud_complete": True,
    }))
    after = _recovery_signature(
        workspace, frame_order, workspace / "images", RecoveryConfig(), model,
    )

    assert before == after


def _write_scan(tmp_path):
    workspace = tmp_path / "scan_0"
    image_dir = workspace / "images"
    depth_dir = workspace / "depth"
    maps_dir = depth_dir / "depth_maps"
    image_dir.mkdir(parents=True)
    maps_dir.mkdir(parents=True)
    names = [f"frame_{index:05d}.jpg" for index in range(9)]
    for name in names:
        (image_dir / name).write_bytes(b"mock image")

    height, width = 96, 128
    K = np.asarray([[100.0, 0, 63.5], [0, 100.0, 47.5], [0, 0, 1]])
    v, u = np.mgrid[:height, :width]
    target_depth = 4.0 + 0.004 * u + 0.003 * v
    target_depth[(u > 43) & (u < 91) & (v > 24) & (v < 72)] = 2.5
    target_depth[(u > 12) & (u < 33) & (v > 55) & (v < 83)] = 3.0
    target_c2w = _pose([0, 0, 0])
    centers = {
        0: [-0.40, -0.05, 0.02], 1: [-0.25, 0.02, 0.0],
        2: [-0.10, 0.08, 0.0], 3: [-0.04, 0.20, 0.03],
        5: [0.05, -0.18, 0.02], 6: [0.12, 0.10, 0.0],
        7: [0.30, -0.02, 0.06], 8: [0.02, 0.32, 0.10],
    }
    camera_poses = {names[4]: target_c2w}
    camera_poses.update({names[index]: _pose(center) for index, center in centers.items()})
    registered_names = [name for name in names if name != names[4]]
    w2c = np.stack([np.linalg.inv(camera_poses[name]) for name in registered_names])
    K_values = np.repeat(K[None], len(registered_names), axis=0)
    np.savez(depth_dir / "poses_da3.npz", names=np.asarray(registered_names), w2c=w2c, K=K_values)
    for name in registered_names:
        pose = camera_poses[name]
        np.save(maps_dir / f"{name[:-4]}.npy", _render_depth(target_depth, K, pose).astype(np.float16))
    v, u = np.mgrid[:height, :width]
    target_points = np.column_stack((
        (u.ravel() - K[0, 2]) * target_depth.ravel() / K[0, 0],
        (v.ravel() - K[1, 2]) * target_depth.ravel() / K[1, 1],
        target_depth.ravel(),
    ))
    np.savez_compressed(depth_dir / "recovery_view_cloud.npz",
                        points_world=target_points.astype(np.float32))

    (workspace / "transforms.json").write_text(json.dumps({
        "fl_x": K[0, 0], "fl_y": K[1, 1], "cx": K[0, 2], "cy": K[1, 2],
        "frames": [],
    }))
    (depth_dir / "depth_alignment.json").write_text(json.dumps({"depth_rejected": [], "unreliable": []}))
    return workspace, names, camera_poses, target_depth, K


def test_scan_recovery_reuses_pose_free_prediction_and_writes_only_validated_sidecar(tmp_path):
    workspace, names, camera_poses, target_depth, K = _write_scan(tmp_path)

    class MockDA3:
        _commit_hash = "mock-model"
        device = "cpu"

        def __init__(self):
            self.calls = 0
            self.input_paths = []

        def inference(self, paths, **kwargs):
            self.calls += 1
            self.input_paths.append(list(paths))
            poses = np.stack([np.linalg.inv(camera_poses[path.rsplit("/", 1)[-1]]) for path in paths])
            return SimpleNamespace(
                extrinsics=poses,
                intrinsics=np.repeat(K[None], len(paths), axis=0),
                depth=np.repeat(target_depth[None], len(paths), axis=0),
                conf=np.full((len(paths), *target_depth.shape), 0.9, dtype=np.float32),
            )

    model = MockDA3()
    report = run_scan_frame_recovery(
        workspace,
        {"scan": "scan_0", "ordered_frames": [{
            "image_name": names[4], "status": "colmap_unregistered", "rank": 1,
        }]},
        model,
        config=RecoveryConfig(
            validation=DepthValidationPolicy(
                sample_stride=4, min_inliers_per_view=100,
                min_inlier_ratio_per_view=0.6, min_occupied_cells_per_view=8,
                min_total_inliers=200,
            ),
        ),
        image_sizes={name: (target_depth.shape[1], target_depth.shape[0]) for name in names},
    )

    assert model.calls == 1
    assert len(model.input_paths[0]) == 5
    assert report["model_reused_from_phase2"] is True
    assert report["schema_version"] == 3
    assert report["initial_counts"]["colmap_unregistered_frames"] == 1
    assert report["recovery_status_counts"]["recovered"] == 1
    assert report["attempts"][0]["decision"] == "ACCEPTED"
    assert report["attempts"][0]["pose_valid"] and report["attempts"][0]["depth_valid"]
    assert report["attempts"][0]["lightglue_matches"]["verified_match_count"] == 0
    assert report["metrics"]["da3_inference_calls"] == 1
    assert len(report["attempts"][0]["selected_anchors"]) == 4
    assert report["attempts"][0]["window_size"] == 5
    assert {Path(path).name for path in model.input_paths[0]} == {
        names[4], *(row["image_name"] for row in report["attempts"][0]["selected_anchors"]),
    }
    assert report["metrics"]["frame_eligibility"]["dense_cloud_eligible"] == 9
    assert report["metrics"]["runtime"]["attempt_wall_s"]["p95"] > 0
    assert report["attempts"][0]["stage_timings_s"]["validation_and_refinement"] >= 0
    target_frame = next(row for row in report["frames"] if row["image_name"] == names[4])
    assert target_frame["total_da3_inference_calls"] == 1
    assert target_frame["valid_depth_pixel_count"] == target_depth.size
    assert (workspace / "depth" / report["summary_path"]).is_file()
    active = json.loads((workspace / "depth" / "frame_recovery_active.json").read_text())
    manifest = json.loads((workspace / "depth" / active["manifest"]).read_text())
    recovered_file = workspace / "depth" / manifest["frames"][4]["recovered_data"]
    with np.load(recovered_file) as recovered:
        assert np.allclose(recovered["camera_to_world_cv"], camera_poses[names[4]])
        assert np.allclose(recovered["depth"], target_depth, atol=0.03)
    assert (workspace / "depth" / "poses_da3.npz").is_file()
    assert (workspace / "depth" / "depth_maps" / "frame_00000.npy").is_file()


def test_recovery_retries_a_different_four_anchor_batch_after_depth_rejection(tmp_path):
    workspace, names, camera_poses, target_depth, K = _write_scan(tmp_path)

    class FirstBatchHasBadDepth:
        _commit_hash = "mock-model"
        device = "cpu"

        def __init__(self):
            self.calls = []

        def inference(self, paths, **kwargs):
            self.calls.append(list(paths))
            poses = np.stack([
                np.linalg.inv(camera_poses[path.rsplit("/", 1)[-1]]) for path in paths
            ])
            depths = np.repeat(target_depth[None], len(paths), axis=0)
            if len(self.calls) == 1:
                target_index = [path.rsplit("/", 1)[-1] for path in paths].index(names[4])
                depths[target_index, :, :64] *= 0.55
                depths[target_index, :, 64:] *= 1.45
            return SimpleNamespace(
                extrinsics=poses,
                intrinsics=np.repeat(K[None], len(paths), axis=0),
                depth=depths,
                conf=np.full((len(paths), *target_depth.shape), 0.9, dtype=np.float32),
            )

    model = FirstBatchHasBadDepth()
    report = run_scan_frame_recovery(
        workspace,
        {"scan": "scan_0", "ordered_frames": [{
            "image_name": names[4], "status": "colmap_unregistered", "rank": 1,
        }]},
        model,
        config=RecoveryConfig(
            validation=DepthValidationPolicy(
                sample_stride=4, min_inliers_per_view=100,
                min_inlier_ratio_per_view=0.6, min_occupied_cells_per_view=8,
                min_total_inliers=200,
            ),
        ),
        image_sizes={name: (target_depth.shape[1], target_depth.shape[0]) for name in names},
    )

    assert len(model.calls) == 2
    assert [len(paths) for paths in model.calls] == [5, 5]
    assert report["attempt_count"] == 2
    first, second = report["attempts"]
    first_anchors = {row["image_name"] for row in first["selected_anchors"]}
    second_anchors = {row["image_name"] for row in second["selected_anchors"]}
    assert len(first_anchors) == len(second_anchors) == 4
    assert first_anchors != second_anchors
    assert first["retry_scheduled"] is True
    for call, attempt in zip(model.calls, (first, second)):
        assert {Path(path).name for path in call} == {
            names[4], *(row["image_name"] for row in attempt["selected_anchors"]),
        }
    assert report["recovery_status_counts"]["recovered"] == 1


def test_recovery_rejects_candidate_when_both_four_anchor_batches_fail_depth(tmp_path):
    workspace, names, camera_poses, target_depth, K = _write_scan(tmp_path)

    class AlwaysBadTargetDepth:
        _commit_hash = "mock-model"
        device = "cpu"

        def __init__(self):
            self.calls = []

        def inference(self, paths, **kwargs):
            self.calls.append(list(paths))
            poses = np.stack([
                np.linalg.inv(camera_poses[path.rsplit("/", 1)[-1]]) for path in paths
            ])
            depths = np.repeat(target_depth[None], len(paths), axis=0)
            target_index = [path.rsplit("/", 1)[-1] for path in paths].index(names[4])
            depths[target_index, :, :64] *= 0.55
            depths[target_index, :, 64:] *= 1.45
            return SimpleNamespace(
                extrinsics=poses,
                intrinsics=np.repeat(K[None], len(paths), axis=0),
                depth=depths,
                conf=np.full((len(paths), *target_depth.shape), 0.9, dtype=np.float32),
            )

    model = AlwaysBadTargetDepth()
    report = run_scan_frame_recovery(
        workspace,
        {"scan": "scan_0", "ordered_frames": [{
            "image_name": names[4], "status": "colmap_unregistered", "rank": 1,
        }]},
        model,
        config=RecoveryConfig(
            validation=DepthValidationPolicy(
                sample_stride=4, min_inliers_per_view=100,
                min_inlier_ratio_per_view=0.6, min_occupied_cells_per_view=8,
                min_total_inliers=200,
            ),
        ),
        image_sizes={name: (target_depth.shape[1], target_depth.shape[0]) for name in names},
    )

    assert len(model.calls) == 2
    assert all(len(paths) == 5 for paths in model.calls)
    assert report["recovery_status_counts"]["permanently_rejected"] == 1
    assert report["metrics"]["frame_eligibility"]["dense_cloud_eligible"] == 8
    assert not (workspace / "depth" / report["frames"][4].get("recovered_data", "missing")).exists()
    assert not (workspace / "depth" / "frame_recovery" / report["input_signature"][:16]
                / "recovered_frames" / f"{Path(names[4]).stem}.npz").exists()


def test_scan_recovery_defers_without_enough_anchors_without_running_model(tmp_path):
    workspace, names, _, _, _ = _write_scan(tmp_path)
    with np.load(workspace / "depth" / "poses_da3.npz", allow_pickle=True) as data:
        registered = [str(name) for name in data["names"]]
        w2c, K = data["w2c"][:2], data["K"][:2]
    np.savez(workspace / "depth" / "poses_da3.npz", names=np.asarray(registered[:2]), w2c=w2c, K=K)
    keep = {names[0], names[1], names[4]}
    for image in (workspace / "images").iterdir():
        if image.name not in keep:
            image.unlink()

    class UnexpectedDA3:
        def inference(self, *_args, **_kwargs):
            raise AssertionError("inference should be skipped without four anchors")

    report = run_scan_frame_recovery(
        workspace,
        {"scan": "scan_0", "ordered_frames": [{
            "image_name": names[4], "status": "colmap_unregistered", "rank": 1,
        }]},
        UnexpectedDA3(),
        image_sizes={name: (128, 96) for name in names},
    )

    assert report["attempt_count"] == 1
    assert report["recovery_status_counts"]["permanently_rejected"] == 1
    assert report["finalized_without_retry_count"] == 0
    assert report["attempts"][0]["recovery_status"] == "permanently_rejected"
    assert "no geometrically valid four-anchor set" in report["attempts"][0]["reason"]
    assert report["attempts"][0]["da3_inference_calls"] == 0


def test_agreeing_pose_hypotheses_can_keep_color_pose_when_depth_fails(tmp_path):
    workspace, names, camera_poses, target_depth, K = _write_scan(tmp_path)
    accepted_references = {}
    registered_names = [name for name in names if name != names[4]]
    for name in registered_names:
        accepted_references[name] = {
            "name": name,
            "c2w": camera_poses[name],
            "w2c": np.linalg.inv(camera_poses[name]),
            "K": K,
            "depth_path": workspace / "depth" / "depth_maps" / f"{Path(name).stem}.npy",
        }
    anchor_names = names[:4]
    depth_file = tmp_path / "posefree.npz"
    corrupted = target_depth.copy()
    corrupted[:, :64] *= 0.55
    corrupted[:, 64:] *= 1.45
    np.savez_compressed(
        depth_file,
        names=np.asarray([names[4]]),
        depth_reference_units=corrupted[None].astype(np.float16),
        intrinsics=K[None],
        confidence=np.full((1, *target_depth.shape), 0.9, dtype=np.float16),
    )
    posefree = {"queries": [{
        "image": names[4], "status": "SINGLE_HYPOTHESIS",
        "hypotheses": [{
            "window_id": "window_00000",
            "camera_to_world_reference": camera_poses[names[4]].tolist(),
            "anchor_names": anchor_names,
            "alignment_metrics": {
                "da3_to_anchor_scale": 1.0,
                "center_residual_p95_anchor_units": 0.001,
                "orientation_residual_p95_deg": 0.1,
            },
            "depth_file": "queries.npz",
        }],
    }]}
    # Resolve the depth file as if it lived in the attempt directory.
    attempt_dir = tmp_path / "attempt"
    attempt_dir.mkdir()
    depth_file.rename(attempt_dir / "queries.npz")
    arcore = {
        "source": "arcore",
        "pose": camera_poses[names[4]],
        "anchor_names": anchor_names,
        "similarity": {"scale": 1.0, "inlier_count": 4},
    }

    chosen, evidence, pose, depth, _, _ = _validate_hypotheses(
        attempt_dir, posefree, names[4], "colmap_unregistered", None,
        accepted_references, K,
        RecoveryConfig(validation=DepthValidationPolicy(
            sample_stride=4, min_inliers_per_view=100,
            min_inlier_ratio_per_view=0.8, min_occupied_cells_per_view=8,
            min_total_inliers=200,
        )),
        extra_pose_hypotheses=[arcore],
    )

    assert chosen is not None and chosen["pose_only"]
    assert chosen["supporting_pose_sources"] == ["arcore"]
    assert pose is not None and depth is not None
    assert any(row["source"] == "arcore" for row in evidence)


def test_depth_rejected_frame_discards_incorrect_original_colmap_pose(tmp_path, monkeypatch):
    workspace, names, camera_poses, target_depth, K = _write_scan(tmp_path)
    attempt_dir = tmp_path / "attempt"
    attempt_dir.mkdir()
    np.savez_compressed(
        attempt_dir / "queries.npz",
        names=np.asarray([names[4]]),
        depth_reference_units=target_depth[None].astype(np.float16),
        intrinsics=K[None],
        confidence=np.full((1, *target_depth.shape), 0.9, dtype=np.float16),
    )
    posefree = {"queries": [{
        "image": names[4],
        "status": "SINGLE_HYPOTHESIS",
        "hypotheses": [{
            "window_id": "window_00000",
            "camera_to_world_reference": camera_poses[names[4]].tolist(),
            "anchor_names": names[:4],
            "alignment_metrics": {
                "da3_to_anchor_scale": 1.0,
                "center_residual_p95_anchor_units": 0.001,
                "orientation_residual_p95_deg": 0.1,
            },
            "depth_file": "queries.npz",
        }],
    }]}
    wrong_colmap_pose = camera_poses[names[4]].copy()
    wrong_colmap_pose[0, 3] += 1.5

    def validate(_depth, _K, pose, *_args, **_kwargs):
        if pose[0, 3] > 1.0:
            return {"status": "INCONSISTENT", "reason": "known incorrect synthetic pose"}
        return {"status": "VALIDATED", "median_abs_error": 0.01,
                "independent_view_count": 3, "support_condition_ratio": 0.1}

    monkeypatch.setattr("phase2_frame_recovery.validate_depth_against_references", validate)

    chosen, evidence, pose, depth, _, _ = _validate_hypotheses(
        attempt_dir, posefree, names[4], "depth_rejected", wrong_colmap_pose,
        {}, K,
        RecoveryConfig(validation=DepthValidationPolicy(
            sample_stride=4, min_inliers_per_view=100,
            min_inlier_ratio_per_view=0.6, min_occupied_cells_per_view=8,
            min_total_inliers=200,
        )),
    )

    assert chosen is not None and chosen["source"] == "da3_pose_free", [
        (row.get("source"), row.get("validation", {}).get("status"),
         row.get("validation", {}).get("reason")) for row in evidence
    ]
    assert pose is not None and np.allclose(pose, camera_poses[names[4]])
    assert depth is not None
    original_colmap = next(row for row in evidence if row["source"] == "original_colmap")
    assert original_colmap["validation"]["status"] != "VALIDATED"

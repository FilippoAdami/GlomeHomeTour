from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

import run_pipeline
from Utilities.pipeline_step import read_pipeline_stats, update_pipeline_stats


def _load_script(name: str, rel_path: str):
    path = BACKEND / rel_path
    stage_dir = str(path.parent)
    if stage_dir not in sys.path:
        sys.path.insert(0, stage_dir)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_steps_list_covers_all_stages_in_order_and_scripts_exist():
    expected = [
        "extract",
        "panoptic2d",
        "colmap",
        "depth",
        "train",
        "mesh",
        "segmentation",
        "mesh_elaboration",
        "alignment",
        "floor_plans",
        "best_views",
        "pictures_360",
        "interactive_viewer",
        "cinematic_flythrough",
        "possible_views",
    ]
    assert run_pipeline.STEP_NAMES == expected
    assert "floorplan" not in run_pipeline.STEP_NAMES
    for step_name, rel_path in run_pipeline.STEPS:
        assert (BACKEND / rel_path).is_file(), f"Missing script for {step_name}: {rel_path}"


def test_build_step_args_for_all_stages(tmp_path: Path):
    ws = tmp_path / "ws"
    args_no_force = argparse.Namespace(source="capture.zip", force=False)
    args_force = argparse.Namespace(source="capture.zip", force=True)

    assert run_pipeline._build_step_args("extract", args_no_force, ws) == [
        "capture.zip", "--workspace", str(ws),
    ]
    assert run_pipeline._build_step_args("extract", args_force, ws) == [
        "capture.zip", "--workspace", str(ws), "--force",
    ]
    for step in (
        "panoptic2d", "colmap", "depth", "train", "mesh",
        "segmentation", "mesh_elaboration", "alignment",
    ):
        assert run_pipeline._build_step_args(step, args_no_force, ws) == [
            "--workspace", str(ws),
        ]
        assert run_pipeline._build_step_args(step, args_force, ws) == [
            "--workspace", str(ws), "--force",
        ]

    align_dir = str(ws / "multi_room_alignment")
    for step in ("floor_plans", "best_views", "pictures_360", "possible_views"):
        assert run_pipeline._build_step_args(step, args_force, ws) == [
            "--alignment-dir", align_dir,
        ]
    assert run_pipeline._build_step_args("interactive_viewer", args_force, ws) == [
        "--scene-dir", str(ws),
    ]
    assert run_pipeline._build_step_args("cinematic_flythrough", args_force, ws) == [
        "--scene-dir", str(ws), "--mode", "both", "--overwrite",
    ]


def test_run_pipeline_incremental_logs_stats_resume_and_failure(tmp_path: Path, monkeypatch):
    ws = tmp_path / "scene_ws"
    calls: list[tuple[str, list[str]]] = []
    fail_on: set[str] = set()

    def make_fake_loader():
        def fake_load(module_path: str):
            step_name = next(name for name, path in run_pipeline.STEPS if path == module_path)

            def fake_main(argv: list[str]):
                calls.append((step_name, list(argv)))
                print(f"stdout from {step_name}")
                logging.getLogger("test_run_pipeline").warning("log from %s", step_name)
                if step_name in fail_on:
                    print(f"boom in {step_name}", file=sys.stderr)
                    return 2

                # Check incremental files already exist while step is running
                assert (ws / "pipeline_log.txt").is_file()
                assert (ws / "pipeline_logs" / f"{step_name}.log").is_file()

                if step_name in run_pipeline.STAGE08_MANIFESTS:
                    manifest_path = ws / run_pipeline.STAGE08_MANIFESTS[step_name]
                    manifest_path.parent.mkdir(parents=True, exist_ok=True)
                    manifest_path.write_text(
                        json.dumps({"macro_step_status": "complete", "camera_count": 7}),
                        encoding="utf-8",
                    )
                return 0

            return SimpleNamespace(main=fake_main)

        return fake_load

    monkeypatch.setattr(run_pipeline, "_load", make_fake_loader())

    # Run Stage 07 -> first two Stage 08 steps
    rc = run_pipeline.main([
        "--workspace", str(ws),
        "--from-step", "alignment",
        "--to-step", "best_views",
    ])
    assert rc == 0
    assert [name for name, _ in calls] == ["alignment", "floor_plans", "best_views"]

    master_log = (ws / "pipeline_log.txt").read_text(encoding="utf-8")
    assert "PIPELINE RUN START" in master_log
    assert "START STEP: alignment" in master_log
    assert "stdout from floor_plans" in master_log
    assert "PIPELINE RUN COMPLETE" in master_log

    for step_name in ("alignment", "floor_plans", "best_views"):
        step_log = (ws / "pipeline_logs" / f"{step_name}.log").read_text(encoding="utf-8")
        assert f"START STEP: {step_name}" in step_log
        assert f"stdout from {step_name}" in step_log
        assert f"FINISH STEP: {step_name} | rc=0" in step_log

    stats = read_pipeline_stats(ws)
    assert set(stats.keys()) == {"alignment", "floor_plans", "best_views"}
    assert stats["floor_plans"]["macro_step_status"] == "complete"
    assert stats["floor_plans"]["camera_count"] == 7

    summary = (ws / "pipeline_summary.txt").read_text(encoding="utf-8")
    assert "floor_plans" in summary
    assert "Total recorded time:" in summary

    # Re-run without --force: Stage 08 steps should be skipped automatically
    calls.clear()
    rc = run_pipeline.main([
        "--workspace", str(ws),
        "--from-step", "floor_plans",
        "--to-step", "pictures_360",
    ])
    assert rc == 0
    assert [name for name, _ in calls] == ["pictures_360"]

    # Re-run with --force: completed Stage 08 steps must re-run
    calls.clear()
    rc = run_pipeline.main([
        "--workspace", str(ws),
        "--only-step", "floor_plans",
        "--force",
    ])
    assert rc == 0
    assert [name for name, _ in calls] == ["floor_plans"]

    # A failed artifact is recorded while subsequent producers still run.
    calls.clear()
    fail_on.add("floor_plans")
    rc = run_pipeline.main([
        "--workspace", str(ws),
        "--from-step", "floor_plans",
        "--to-step", "best_views",
        "--force",
    ])
    assert rc == 2
    assert [name for name, _ in calls] == ["floor_plans", "best_views"]
    stats = read_pipeline_stats(ws)
    assert stats["floor_plans"]["status"] == "failed"
    assert stats["floor_plans"]["exit_code"] == 2
    assert not run_pipeline._stage08_is_done(ws, "floor_plans")
    failed_log = (ws / "pipeline_logs" / "floor_plans.log").read_text(encoding="utf-8")
    assert "boom in floor_plans" in failed_log
    assert "FINISH STEP: floor_plans | rc=2" in failed_log

    calls.clear()
    fail_on.add("alignment")
    assert run_pipeline.main([
        "--workspace", str(ws), "--from-step", "alignment", "--to-step", "floor_plans",
    ]) == 2
    assert [name for name, _ in calls] == ["alignment"]


def test_stage08_resume_reuses_usable_partial_artifacts(tmp_path):
    manifests = {
        "pictures_360": {"coverage_only_limited": True, "scans": [{"floors": [
            {"scan_id": "scan_0", "floor_level_name": "BASE", "point_count": 1},
        ]}]},
        "interactive_viewer": {"omitted_products": [
            {"product": "panoramas", "reason": "Upstream output is partial"},
        ]},
        "cinematic_flythrough": {"edited_tour": True},
    }
    for step, fields in manifests.items():
        path = tmp_path / run_pipeline.STAGE08_MANIFESTS[step]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"macro_step_status": "partial", **fields}))
        update_pipeline_stats(tmp_path, step, total_time=1, frames_processed=0, extra_metrics={"exit_code": 0})

    final = (tmp_path / run_pipeline.STAGE08_MANIFESTS["cinematic_flythrough"]).parent / "final"
    final.mkdir()
    (final / "mesh.mp4").touch()
    assert not run_pipeline._stage08_is_done(tmp_path, "cinematic_flythrough")
    (final / "gaussian.mp4").touch()
    panorama = (tmp_path / run_pipeline.STAGE08_MANIFESTS["pictures_360"]).parent / "scan_0/BASE"
    panorama.mkdir(parents=True)
    (panorama / "selected_points.json").touch()
    (panorama / "panorama_001_mesh.jpg").touch()
    assert not run_pipeline._stage08_is_done(tmp_path, "pictures_360")
    (panorama / "panorama_001_gaussian.jpg").touch()
    assert all(run_pipeline._stage08_is_done(tmp_path, step) for step in manifests)

    update_pipeline_stats(tmp_path, "pictures_360", total_time=1, frames_processed=0,
                          extra_metrics={"exit_code": 1})
    assert not run_pipeline._stage08_is_done(tmp_path, "pictures_360")
    assert not run_pipeline._stage08_is_done(tmp_path, "interactive_viewer")


def test_load_evicts_colliding_stage_local_scene_inputs():
    import importlib

    run_pipeline._load("05_semantic_segmentation/step_segmentation.py")
    seg_scene_inputs = sys.modules.get("scene_inputs")
    assert seg_scene_inputs is not None
    assert Path(seg_scene_inputs.__file__).resolve().parent == (BACKEND / "05_semantic_segmentation").resolve()

    run_pipeline._load("06_mesh_elaboration/run_phase06.py")
    assert "scene_inputs" not in sys.modules
    elab_scene_inputs = importlib.import_module("scene_inputs")
    assert Path(elab_scene_inputs.__file__).resolve().parent == (BACKEND / "06_mesh_elaboration").resolve()


def test_run_phase06_main_resume_force_and_stats(tmp_path: Path, monkeypatch):
    phase06 = _load_script("run_phase06_test", "06_mesh_elaboration/run_phase06.py")
    ws = tmp_path / "ws"
    scan0 = ws / "scan_0"
    scan1 = ws / "scan_1"
    scan0.mkdir(parents=True)
    scan1.mkdir(parents=True)

    run_calls: list[str] = []

    def fake_run_phase06(scan: Path) -> dict:
        run_calls.append(scan.name)
        delivery = scan / "mesh_elaboration"
        elements = delivery / "elements"
        elements.mkdir(parents=True, exist_ok=True)
        complete_ply = delivery / "complete.ply"
        complete_ply.write_bytes(b"ply")
        (elements / "walls.ply").write_bytes(b"ply")
        return {
            "workspace": str(scan),
            "output_dir": str(delivery),
            "complete_ply": str(complete_ply),
            "elements_dir": str(elements),
            "element_ply_count": 1,
            "topology": {"nonmanifold_edge_count": 0},
        }

    monkeypatch.setattr(phase06, "discover_scans", lambda _: [scan0, scan1])
    monkeypatch.setattr(phase06, "run_phase06", fake_run_phase06)

    assert phase06.main(["--workspace", str(ws)]) == 0
    assert run_calls == ["scan_0", "scan_1"]
    assert "mesh_elaboration" in read_pipeline_stats(scan0)
    assert "mesh_elaboration" in read_pipeline_stats(ws)
    assert read_pipeline_stats(ws)["mesh_elaboration"]["skipped_scans"] == 0

    # Resume skips both scans
    run_calls.clear()
    assert phase06.main(["--workspace", str(ws)]) == 0
    assert run_calls == []
    assert read_pipeline_stats(ws)["mesh_elaboration"]["skipped_scans"] == 2

    # Force rebuilds both scans
    run_calls.clear()
    assert phase06.main(["--workspace", str(ws), "--force"]) == 0
    assert run_calls == ["scan_0", "scan_1"]
    assert read_pipeline_stats(ws)["mesh_elaboration"]["skipped_scans"] == 0


def test_step_alignment_main_returns_code_supports_resume_force_and_stats(tmp_path: Path, monkeypatch):
    step_align = _load_script("step_alignment_test", "07_alignment/step_alignment.py")
    ws = tmp_path / "ws"
    ws.mkdir()
    calls: list[Path] = []
    status_to_return = "success"

    def fake_run_phase07(workspace: Path, output_dir: Path | None = None, **_kwargs) -> dict:
        calls.append(workspace)
        out = (output_dir or (workspace / "multi_room_alignment")).resolve()
        stats_dir = out / "stats"
        stats_dir.mkdir(parents=True, exist_ok=True)
        timing_path = stats_dir / "phase07_timing_report.json"
        transforms_path = stats_dir / "aligned_scans_transforms.json"
        timing_path.write_text("{}", encoding="utf-8")
        transforms_path.write_text("{}", encoding="utf-8")
        return {
            "status": status_to_return,
            "total_elapsed_seconds": 12.5,
            "timings": {"step1_scans_seconds": 5.0},
            "substep_timings_seconds": {},
            "exported_assets": {"phase07_timing_report": str(timing_path)},
        }

    monkeypatch.setattr(step_align, "run_phase07_alignment", fake_run_phase07)

    # First run succeeds and records pipeline_stats.json without SystemExit
    assert step_align.main(["--workspace", str(ws)]) == 0
    assert calls == [ws]
    assert "alignment" in read_pipeline_stats(ws)
    assert read_pipeline_stats(ws)["alignment"]["total_time"] == 12.5

    # Resume skips when outputs exist
    calls.clear()
    assert step_align.main(["--workspace", str(ws)]) == 0
    assert calls == []

    # --force re-runs
    calls.clear()
    assert step_align.main(["--workspace", str(ws), "--force"]) == 0
    assert calls == [ws]

    # Failure returns 1 without SystemExit
    status_to_return = "failed"
    assert step_align.main(["--workspace", str(ws), "--force"]) == 1


@pytest.mark.parametrize("retry", ["intact", "input_changed", "output_changed", "forced"])
def test_phase07_checkpoints_prepare_once_and_invalidate_before_publication(tmp_path, monkeypatch, retry):
    import os

    phase07 = _load_script("step_alignment_checkpoint_test", "07_alignment/step_alignment.py")
    workspace = tmp_path / "scene"
    scan_dir = workspace / "scan_0"
    scan_dir.mkdir(parents=True)
    source_mesh = scan_dir / "mesh.ply"
    source_mesh.write_bytes(b"old")
    output = workspace / "multi_room_alignment"
    checkpoint = output / "stats/phase07_inside_fit_checkpoint.json"
    calls = []

    def publish_json(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    def prepare(workspace, output, *args):
        calls.append("prepare")
        publish_json(output / "stats/aligned_scans_transforms.json",
                     {"scans": {"scan_0": {"transform_matrix": [[1, 0, 0, 0], [0, 1, 0, 0],
                                                             [0, 0, 1, 0], [0, 0, 0, 1]]}}})
        publish_json(output / "stats/aligned_objects_manifest.json", {"objects": [{"scan_id": "scan_0"}]})
        publish_json(output / "stats/multi_room_alignment_report.json", {"scans": ["scan_0"]})
        return {"scan_0": object()}, {}, phase07.MultiAssetSynchronizer(output), {}, 1.0, 2.0

    def detect(output, workspace):
        calls.append("contours")
        data = {"contact_contour_triangle_count": 1}
        publish_json(output / "outside_contact_contours/outside_contact_contours_report.json", data)
        return data

    inside_mesh = output / "contour_inside_fit/objects/inside.ply"

    def inside(output):
        calls.append("inside")
        data = {"objects": [{"output_path": "objects/inside.ply"}]}
        publish_json(output / "contour_inside_fit/contour_inside_fit_report.json", data)
        inside_mesh.parent.mkdir(exist_ok=True)
        inside_mesh.write_text("mesh")
        return data

    def verify_dataset(workspace, *, load_registration=True):
        assert not load_registration
        return SimpleNamespace(scans={"scan_0": object()})

    def fail_fit(*args, **kwargs):
        calls.append("nearest")
        assert checkpoint.is_file()
        raise RuntimeError("interrupted nearest fit")

    monkeypatch.setattr(phase07, "_prepare_aligned_assets", prepare)
    monkeypatch.setattr(phase07, "setup_logger", lambda: logging.getLogger("test_phase07_checkpoint"))
    monkeypatch.setattr(phase07, "detect_object_contours", detect)
    monkeypatch.setattr(phase07, "fit_contours_inside_shell", inside)
    monkeypatch.setattr(phase07, "fit_contours_near_planes", fail_fit)
    monkeypatch.setattr(phase07, "ScanDataset", verify_dataset)
    with pytest.raises(RuntimeError, match="interrupted nearest fit"):
        phase07.run_phase07_alignment(workspace)
    assert calls == ["prepare", "contours", "inside", "nearest"]
    assert checkpoint.is_file()

    if retry == "input_changed":
        stat = source_mesh.stat()
        source_mesh.write_bytes(b"new")
        os.utime(source_mesh, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    elif retry == "output_changed":
        inside_mesh.unlink()

    calls.clear()

    def nearest(*args, **kwargs):
        calls.append("nearest")
        assert checkpoint.is_file()
        return {}

    def refuse_publication(self, inside_report, plane_report):
        calls.append("publish")
        assert not checkpoint.exists()
        assert inside_report["objects"][0]["output_path"] == "objects/inside.ply"
        raise RuntimeError("interrupted publication")

    monkeypatch.setattr(phase07, "fit_contours_near_planes", nearest)
    monkeypatch.setattr(phase07.MultiAssetSynchronizer, "apply_object_placement_translations", refuse_publication)
    with pytest.raises(RuntimeError, match="interrupted publication"):
        phase07.run_phase07_alignment(workspace, resume=retry != "forced")
    expected = [] if retry == "intact" else ["prepare", "contours", "inside"]
    assert calls == [*expected, "nearest", "publish"]
    assert not checkpoint.exists()

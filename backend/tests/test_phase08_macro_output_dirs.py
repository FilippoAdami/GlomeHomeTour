import json
from pathlib import Path
import sys

import numpy as np
import pytest

STAGE = Path(__file__).resolve().parents[1] / "08_artifacts_generation"
sys.path.insert(0, str(STAGE))

import extract_best_views
import generate_floor_plans
import generate_floorplan_measurements


def test_generate_floor_plans_keeps_macro_outputs_under_named_folder(tmp_path, monkeypatch):
    scene = tmp_path / "scene"
    alignment = scene / "multi_room_alignment"
    output_root = scene / "artifacts" / "Generate Floor Plans"
    calls = {}

    monkeypatch.setattr(generate_floor_plans, "build_floor_level_metadata", lambda _: {"floor_planes": []})

    def floor_meshes(alignment_dir, metadata_path, output_dir):
        calls["mesh_dir"] = output_dir
        return {"levels": []}

    def floor_projections(mesh_dir, output_dir, resolution):
        calls["projection_dir"] = output_dir
        return {"projections": []}

    def classified_slices(mesh_dir, output_dir, resolution):
        calls["slice_dir"] = output_dir
        return {"levels": []}

    def floor_checks(scene_dir, output_dir, artifacts_dir=None):
        calls["floor_check_dir"] = output_dir
        calls["floor_check_artifacts"] = artifacts_dir
        return {"rejected_association_count": 0}

    def room_checks(scene_dir, output_dir, artifacts_dir=None):
        calls["room_check_dir"] = output_dir
        calls["room_check_artifacts"] = artifacts_dir
        return {"associations": [], "floor_checked_instance_count": 0,
                "final_instance_reports_written": 0}

    monkeypatch.setattr(generate_floor_plans, "generate_floor_level_meshes", floor_meshes)
    monkeypatch.setattr(generate_floor_plans, "generate_floor_level_projections", floor_projections)
    monkeypatch.setattr(generate_floor_plans, "generate_classified_object_slices", classified_slices)
    monkeypatch.setattr(generate_floor_plans, "check_instance_floor_distances", floor_checks)
    monkeypatch.setattr(generate_floor_plans, "check_instance_room_consistency", room_checks)
    def overlays(artifacts_dir, output_dir):
        calls["overlay_dir"] = output_dir
        intermediate_svg = output_dir / "floor_BASE_regularized_instances.svg"
        intermediate_svg.parent.mkdir(parents=True, exist_ok=True)
        intermediate_svg.write_text("overlay")
        calls["intermediate_svg"] = intermediate_svg
        (output_dir / "floorplan_instance_overlays_manifest.json").write_text(json.dumps({"output_dir": str(output_dir), "floor_levels": [{"output_svg": str(intermediate_svg)}]}))
        return {"output_dir": str(output_dir), "floor_levels": [{
            "floor_level_name": "BASE", "output_svg": str(intermediate_svg),
            "displayed_assigned_floor_count": 0, "displayed_visible_lower_floor_count": 0,
            "phase07_panel_count": 0, "door_passage_count": 0,
        }]}

    def measurements(artifacts_dir, output_dir=None, overlay_manifest=None):
        calls["measurement_input_path"] = overlay_manifest["floor_levels"][0]["output_svg"]
        return {
            "measurement_overlay_count": 0, "wall_segment_annotation_count": 0,
            "floor_levels": [{
                "floor_level_name": "BASE",
                "wall_segment_count": 0,
            }],
            "between_scan_segment_count": 0,
        }

    monkeypatch.setattr(generate_floor_plans, "generate_floorplan_instance_overlays", overlays)
    monkeypatch.setattr(generate_floor_plans, "generate_floorplan_measurements", measurements)

    result = generate_floor_plans.generate_floor_plans(alignment)

    assert (output_root / "generate_floor_plans_manifest.json").is_file()
    assert (output_root / "floor_level_metadata.json").is_file()
    output_path_keys = (
        "floor_level_metadata", "floor_level_mesh_manifest", "floor_level_projection_manifest",
        "classified_object_floor_slices_manifest", "instance_floor_distance_manifest",
        "room_category_consistency_manifest", "final_instance_associations",
        "final_instance_report_dir", "floorplan_instance_overlays_manifest",
        "floorplan_measurements_manifest",
    )
    assert all(Path(result[key]).is_relative_to(output_root) for key in output_path_keys)
    assert all(path == output_root / suffix for path, suffix in (
        (calls["mesh_dir"], "floor_level_meshes"),
        (calls["projection_dir"], "floor_level_projections"),
        (calls["slice_dir"], "classified_object_slice_experiment"),
        (calls["floor_check_dir"], "instance_floor_distance_check"),
        (calls["room_check_dir"], "room_category_consistency"),
        (calls["floor_check_artifacts"], ""),
        (calls["room_check_artifacts"], ""),
    ))
    assert calls["overlay_dir"] == output_root / "floorplan_instance_overlays"
    assert calls["intermediate_svg"].exists()
    published_overlay_manifest = json.loads(
        (output_root / "floorplan_instance_overlays/floorplan_instance_overlays_manifest.json").read_text()
    )
    assert published_overlay_manifest["output_dir"] == str(output_root / "floorplan_instance_overlays")
    assert published_overlay_manifest["floor_levels"][0]["output_svg"] == str(calls["intermediate_svg"])
    assert calls["measurement_input_path"] == str(calls["intermediate_svg"])
    assert list((output_root / "floorplan_instance_overlays").glob("*.svg"))


def test_extract_best_views_default_output_uses_named_folder(tmp_path, monkeypatch):
    alignment = tmp_path / "scene" / "multi_room_alignment"
    transforms = alignment / "stats" / "aligned_scans_transforms.json"
    transforms.parent.mkdir(parents=True)
    transforms.write_text(json.dumps({"scans": {
        "scan_0": {"transform_matrix": np.eye(4).tolist()},
    }}))
    output_root = tmp_path / "scene" / "artifacts" / "Extract Best Views"
    captured = {}

    def extract_scan(scan_dir, alignment_dir, output_dir, transform, device, batch_size):
        captured["output_dir"] = output_dir
        return {"scan_id": scan_dir.name, "status": "complete", "selected_count": 1,
                "candidate_count": 1, "weighted_utility": 0.8, "elapsed_seconds": 0.1}

    monkeypatch.setattr(extract_best_views, "extract_scan", extract_scan)
    manifest = extract_best_views.extract_best_views(alignment, device="cpu")

    assert captured["output_dir"] == output_root
    assert manifest["macro_step_status"] == "complete"
    assert (output_root / "extract_best_views_manifest.json").is_file()


def test_measurements_can_consume_staged_overlay_manifest_without_publishing_it(tmp_path):
    artifacts = tmp_path / "artifacts"
    mesh_manifest = artifacts / "floor_level_meshes/floor_level_meshes_manifest.json"
    mesh_manifest.parent.mkdir(parents=True)
    mesh_manifest.write_text(json.dumps({"levels": []}))

    result = generate_floorplan_measurements.generate_floorplan_measurements(
        artifacts,
        overlay_manifest={"floor_levels": []},
    )

    assert result["measurement_overlay_count"] == 0
    assert (artifacts / "floorplan_measurements/floorplan_measurements_manifest.json").is_file()
    assert not (artifacts / "floorplan_instance_overlays/floorplan_instance_overlays_manifest.json").exists()


@pytest.mark.parametrize("browser_available", [True, False])
def test_measurements_publish_overlay_and_remove_old_composites(tmp_path, monkeypatch, browser_available):
    from PIL import Image

    artifacts = tmp_path / "artifacts"
    mesh_manifest = artifacts / "floor_level_meshes/floor_level_meshes_manifest.json"
    mesh_manifest.parent.mkdir(parents=True)
    mesh_manifest.write_text(json.dumps({"levels": [{"floor_level_name": "BASE", "regularized_mesh": "mesh.ply", "scans": []}]}))
    source = artifacts / "floorplan_instance_overlays/unmeasured.svg"
    source.parent.mkdir()
    source.write_text('<svg xmlns="http://www.w3.org/2000/svg"/>')
    obsolete = artifacts / "floorplan_measurements/floor_BASE_regularized_instances_with_measures.svg"
    obsolete.parent.mkdir()
    obsolete.write_text("old measured output")
    projection = tmp_path / "plan.png"
    Image.new("RGB", (64, 64)).save(projection)

    def render(*args):
        if not browser_available:
            raise RuntimeError("Browser unavailable")
        return np.zeros((64, 64, 3), np.uint8)

    monkeypatch.setattr(generate_floorplan_measurements, "_render_svg_png", render)
    monkeypatch.setattr(generate_floorplan_measurements, "_read_mesh", lambda *_: (None, None, None))
    monkeypatch.setattr(generate_floorplan_measurements, "_projection_grid", lambda *_: {"pixel_size": 1, "x_min": 0, "z_max": 64})
    monkeypatch.setattr(generate_floorplan_measurements, "_wall_contours", lambda *_: (None, None, None))
    monkeypatch.setattr(generate_floorplan_measurements, "_measurement_clutter_mask", lambda *_: None)
    monkeypatch.setattr(generate_floorplan_measurements, "_wall_segment_measurements", lambda *_: [])
    result = generate_floorplan_measurements.generate_floorplan_measurements(artifacts, overlay_manifest={"floor_levels": [{"floor_level_name": "BASE", "output_svg": str(source), "source_projection": str(projection), "projection_resolution_px": [64, 64]}]})
    floor = result["floor_levels"][0]
    assert floor["label_placement_source"] == ("furnished_plan" if browser_available else "regularized_projection")
    with Image.open(floor["overlay_png"]) as overlay:
        assert overlay.mode == "RGBA" and overlay.size == (64, 64)
    assert source.read_text().startswith("<svg")
    assert not list((artifacts / "floorplan_measurements").glob("*.svg"))
    assert result["measurement_overlay_count"] == 1


def test_measurement_overlay_contains_rasterized_labels_and_transparency(tmp_path):
    from PIL import Image

    path = tmp_path / "overlay.png"
    measurement = {"label": "1.25 m", "label_center_px": [128, 50],
                   "extension_spans_px": [[[20, 174], [20, 182]], [[220, 174], [220, 182]]],
                   "dimension_span_px": [[20, 180], [220, 180]]}
    generate_floorplan_measurements._write_measurement_overlay_png(path, [measurement], 256)
    rgba = np.asarray(Image.open(path))
    assert rgba.shape == (256, 256, 4)
    assert rgba[0, 0, 3] == 0 and rgba[180, 128, 3] == 255
    label = rgba[35:65, :, :]
    assert np.any((label[:, :, 0] == 255) & (label[:, :, 1] == 113)
                  & (label[:, :, 2] == 0) & (label[:, :, 3] > 0))
    assert np.any((label[:, :, :3] == 255).all(axis=2) & (label[:, :, 3] > 0))
    measurement.update(label_center_px=[32, 18], extension_spans_px=[], dimension_span_px=[[5, 50], [59, 50]])
    generate_floorplan_measurements._write_measurement_overlay_png(path, [measurement], 64)
    small = np.asarray(Image.open(path))
    assert small[:35, 0, 3].max() == small[:35, -1, 3].max() == 0
    assert small[:35, :, 3].max() == 255


def test_floorplan_and_viewer_keep_usable_outputs_after_local_failures(tmp_path, monkeypatch):
    import hashlib

    from PIL import Image
    import trimesh
    import generate_interactive_viewer as viewer

    scene = tmp_path / "scene"
    alignment = scene / "multi_room_alignment"
    elements = alignment / "scans/scan_1/mesh_elaboration/elements"
    elements.mkdir(parents=True)
    (elements / "floor_level_000.ply").write_text("unreadable floor element")
    box = trimesh.creation.box(extents=[4, 3, 4])
    box.apply_translation([0, 1.5, 0])
    box.export(elements.parent / "complete.ply")
    box.export(elements.parent.parent / "mesh.ply")
    box.submesh([np.flatnonzero(box.face_normals[:, 1] > 0.9)], append=True).export(
        elements / "ceiling_group_000.ply"
    )
    # The lower-numbered scan also has a sealed mesh, but no recoverable floor.
    missing = alignment / "scans/scan_0"
    missing.mkdir()
    box.export(missing / "mesh.ply")
    transforms = alignment / "stats/aligned_scans_transforms.json"
    transforms.parent.mkdir()
    transforms.write_text(json.dumps({"scans": {
        scan_id: {"transform_matrix": np.eye(4).tolist()} for scan_id in ("scan_0", "scan_1")
    }}))

    def fail_semantic_work(*args):
        raise ValueError("isolated corrupt semantic input")

    monkeypatch.setattr(generate_floor_plans, "generate_classified_object_slices", fail_semantic_work)
    plans = generate_floor_plans.generate_floor_plans(alignment, resolution=64)
    assert plans["macro_step_status"] == "partial"
    assert plans["counts"]["floor_plan_images"] == 2
    assert "scan_0" in plans["omitted_scans"]
    assert "final_instance_associations" not in plans
    assert "floorplan_measurements_manifest" not in plans
    stages = {row["step"]: row["status"] for row in plans["timings"]}
    assert stages["classified_object_floor_slices"] == "failed"
    assert stages["instance_floor_distance_check"] == "skipped"
    metadata = json.loads(Path(plans["floor_level_metadata"]).read_text())
    assert metadata["floor_planes"][0]["source_method"] == "approximate_floor_from_regularized_mesh_base"
    assert metadata["floor_planes"][0]["mean_elevation_m"] == 0.0
    slices = json.loads(Path(plans["floor_level_mesh_manifest"]).read_text())
    assert slices["levels"][0]["generated_regularized_scan_ids"] == ["scan_1"]
    assert [row["output_status"] for row in slices["levels"][0]["scans"]] == [
        "not_present_on_floor_level", "generated_for_floor_level",
    ]
    assert slices["levels"][0]["scans"][1]["sealed"]["ownership_cut"]["unassigned_removal_skipped"]

    # A plans-only tour remains publishable before either media step succeeds.
    first = viewer.generate(scene)
    assert first["macro_step_status"] == "partial" and first["camera_count"] == 0
    target = scene / "artifacts/Generate Interactive Viewer"
    assert (target / "static/plans/BASE/regularized.png").is_file()

    # Publish a partial photo report containing a valid image and a broken sibling.
    photos = scene / "artifacts/Extract Best Views"
    selection = photos / "scan_1/selected_images.json"
    selection.parent.mkdir(parents=True)
    Image.new("RGB", (100, 80)).save(selection.parent / "good.jpg")
    (selection.parent / "truncated.jpg").write_bytes((selection.parent / "good.jpg").read_bytes()[:-30])
    camera_to_world = np.eye(4)
    camera_to_world[1, 3] = 1.5
    photo = {"camera_to_world": camera_to_world.tolist(), "width": 100, "height": 80,
             "intrinsics": [[50, 0, 50], [0, 50, 40], [0, 0, 1]]}
    selection.write_text(json.dumps({"scan_id": "scan_1", "coordinate_frame": "phase07_aligned_world",
                                    "images": [{**photo, "image_id": i, "image": name}
                                               for i, name in enumerate(("good.jpg", "missing.jpg", "truncated.jpg"), 1)]}))
    (photos / "extract_best_views_manifest.json").write_text(json.dumps({
        "macro_step_status": "partial", "alignment_dir": str(alignment),
        "source_transforms_sha256": hashlib.sha256(transforms.read_bytes()).hexdigest(),
        "scans": [{"scan_id": "scan_0", "status": "failed"},
                  {"scan_id": "scan_1", "status": "complete", "selected_images": str(selection)}],
    }))
    result = viewer.generate(scene)
    assert result["macro_step_status"] == "partial"
    assert result["camera_count"] == 1
    assert any(row["product"] == "scan_1/photo 2" for row in result["omitted_products"])
    assert any(row["product"] == "scan_1/photo 3" for row in result["omitted_products"])
    tour = (target / "tour.json").read_bytes()
    assert json.loads(tour)["styles"] == ["realistic", "regularized"]
    assert (target / "static/scan_1/001_photo/standard.jpg").is_file()

    # A failure during rendering must leave the published viewer readable.
    def fail_render(*args):
        raise OSError("isolated publication failure")

    monkeypatch.setattr(viewer, "marked_plan", fail_render)
    with pytest.raises(OSError, match="isolated publication failure"):
        viewer.generate(scene)
    assert (target / "tour.json").read_bytes() == tour
    assert (target / "assets/scan_1_001.jpg").is_file()

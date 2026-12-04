"""Regression tests for scene-agnostic hardening across run_pipeline and Phases 06-08."""
from __future__ import annotations

import io
import json
import logging
from pathlib import Path
import sys

import numpy as np
import open3d as o3d
import pytest
import trimesh
from PIL import ImageFont
from plyfile import PlyData, PlyElement

BACKEND_DIR = Path(__file__).resolve().parents[1]
for sub in ("", "06_mesh_elaboration", "07_alignment", "08_artifacts_generation"):
    path_str = str(BACKEND_DIR / sub if sub else BACKEND_DIR)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

import run_pipeline  # noqa: E402
from Utilities.pipeline_paths import bootstrap  # noqa: E402

bootstrap()

import cinematic_minimap  # noqa: E402
import cinematic_path_planning  # noqa: E402
import extract_best_views  # noqa: E402
import generate_360_pictures  # noqa: E402
import generate_floor_level_meshes  # noqa: E402
import generate_floor_level_projections  # noqa: E402
import generate_floorplan_instance_overlays  # noqa: E402
import generate_interactive_viewer  # noqa: E402
import generate_possible_views  # noqa: E402
import group_floor_instances_by_level  # noqa: E402
import regularize_ceiling_planes  # noqa: E402
import scan_loader  # noqa: E402
import single_scan_synchronizer  # noqa: E402
import slice_scene_by_floor  # noqa: E402


def _write_simple_ply(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    verts_arr = np.empty(
        len(vertices),
        dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")],
    )
    verts_arr["x"] = vertices[:, 0]
    verts_arr["y"] = vertices[:, 1]
    verts_arr["z"] = vertices[:, 2]
    verts_arr["red"] = 180
    verts_arr["green"] = 180
    verts_arr["blue"] = 180
    faces_arr = np.empty(len(faces), dtype=[("vertex_indices", "i4", (3,))])
    faces_arr["vertex_indices"] = faces
    PlyData([PlyElement.describe(verts_arr, "vertex"), PlyElement.describe(faces_arr, "face")]).write(str(path))


def test_capture_step_logs_restores_newly_attached_stream_handlers():
    logger = logging.getLogger("test_capture_step_logs_restores")
    logger.handlers.clear()
    logger.propagate = False

    master_log = io.StringIO()
    step_log = io.StringIO()
    with run_pipeline._capture_step_logs(master_log, step_log):
        # Simulate logging.basicConfig() / setup_logger() attaching a StreamHandler to redirected sys.stdout
        import sys

        handler = logging.StreamHandler(sys.stdout)
        logger.addHandler(handler)
        logger.info("inside context")

    # Closing the log buffers must not break subsequent logging on the handler
    master_log.close()
    step_log.close()
    assert handler.stream is not None
    logger.info("after context without closed-file error")
    logger.removeHandler(handler)


def test_phase06_optional_floor_count_inference(tmp_path):
    instances = [
        {"height": 0.02, "file_name": "floor_inst000.ply"},
        {"height": 0.05, "file_name": "floor_inst001.ply"},
        {"height": 2.65, "file_name": "floor_inst002.ply"},
    ]
    assert group_floor_instances_by_level._infer_floor_count(instances) == 2
    assert group_floor_instances_by_level._resolve_optional_floor_count(None, instances) == 2

    scene_size = tmp_path / "scene_size.json"
    scene_size.write_text(json.dumps({"other_field": "x"}), encoding="utf-8")
    assert group_floor_instances_by_level._resolve_optional_floor_count(scene_size, instances) == 2


def test_phase06_slice_class_roles_supports_structural_summary(tmp_path):
    meta_path = tmp_path / "class_metadata.json"
    meta_path.write_text(
        json.dumps({"structural_summary": {"floor": [3], "ceiling": [8, 12], "ramp": [19], "wall": [7]}}),
        encoding="utf-8",
    )
    role_ids, ceiling_ids = slice_scene_by_floor._class_roles(meta_path)
    assert role_ids[3] == slice_scene_by_floor.FLOOR_ROLE
    assert role_ids[19] == slice_scene_by_floor.RAMP_ROLE
    assert role_ids[7] == slice_scene_by_floor.OTHER_ROLE
    assert sorted(ceiling_ids) == [8, 12]


def test_phase06_regularize_ceiling_planes_empty_groups_manifest(tmp_path):
    scene = tmp_path / "scan_0"
    level_dir = scene / "mesh_elaboration_steps" / "intermediate_floor_levels"
    level_dir.mkdir(parents=True, exist_ok=True)
    (level_dir / "ceiling_plane_groups_manifest.json").write_text(json.dumps({"groups": []}), encoding="utf-8")

    result = regularize_ceiling_planes.regularize_ceiling_planes(scene)
    assert result["output_planes"] == []
    assert result["output_ply"] is None
    assert result["ceiling_group_count"] == 0
    assert (scene / "mesh_elaboration_steps" / regularize_ceiling_planes.MANIFEST_NAME).is_file()


def test_phase07_natural_scan_key_and_directory_discovery(tmp_path):
    assert sorted(["scan_10", "scan_2", "scan_0"], key=scan_loader.natural_scan_key) == [
        "scan_0",
        "scan_2",
        "scan_10",
    ]

    single = tmp_path / "single"
    (single / "segmentation").mkdir(parents=True)
    (single / "mesh.ply").write_text("", encoding="utf-8")
    ds_single = scan_loader.ScanDataset.__new__(scan_loader.ScanDataset)
    ds_single.workspace = single
    assert ds_single._find_scan_directories() == [single]

    multi = tmp_path / "multi"
    for name in ("scan_10", "scan_2", "scan_0"):
        (multi / name).mkdir(parents=True)
    ds_multi = scan_loader.ScanDataset.__new__(scan_loader.ScanDataset)
    ds_multi.workspace = multi
    assert [p.name for p in ds_multi._find_scan_directories()] == [
        "scan_0",
        "scan_2",
        "scan_10",
    ]


def test_phase07_split_oversized_door_mesh_south_fallback_and_north_preference():
    # Box shifted/sized to trigger oversized threshold (area > 8, X span > 1.2, Z span > 1.0)
    box = trimesh.creation.box(extents=[2.0, 2.5, 2.0])
    parts = scan_loader._split_oversized_door_mesh(box)
    assert parts is not None
    assert [p["name"] for p in parts] == ["west", "north", "east"]

    # Remove north faces so south fallback activates
    non_north = np.flatnonzero(box.face_normals[:, 2] <= 0.7)
    no_north = box.submesh([non_north], append=True)
    parts_south = scan_loader._split_oversized_door_mesh(no_north)
    assert parts_south is not None
    assert [p["name"] for p in parts_south] == ["west", "east", "south"]


def test_phase07_build_mesh_occupancy_scenes_skips_non_watertight():
    closed = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    open_mesh = trimesh.Trimesh(
        vertices=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        faces=np.array([[0, 1, 2]]),
        process=False,
    )
    assert not open_mesh.is_watertight
    scenes = single_scan_synchronizer.build_mesh_occupancy_scenes({"scan_0": closed, "scan_1": open_mesh})
    assert list(scenes.keys()) == ["scan_0"]


def test_phase08_empty_object_and_wall_ownership_masks_return_zeros(tmp_path):
    scan_dir = tmp_path / "scan_0"
    (scan_dir / "segmentation").mkdir(parents=True)
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    obj_mask, wall_mask, stats = generate_floor_level_meshes._ceiling_ownership_masks(
        tmp_path, "scan_0", verts, faces, np.eye(4, dtype=np.float64)
    )
    assert obj_mask.shape == (1,) and not obj_mask.any()
    assert wall_mask.shape == (1,) and not wall_mask.any()
    assert stats["object_source_triangles"] == 0 and stats["wall_source_triangles"] == 0


def test_phase08_not_present_on_floor_level_records(tmp_path):
    grid = {"x_min": -1.0, "z_max": 2.2, "pixel_size": 0.1, "width": 32, "height": 32}
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    scans = [
        {"scan_id": "scan_0", "output_status": "not_present_on_floor_level"},
        {"scan_id": "scan_1", "output_status": "generated_for_floor_level", "regularized": {"output_triangles": 1}},
    ]
    masks = generate_floorplan_instance_overlays._scan_footprint_masks(verts, faces, scans, 32, grid)
    assert not masks["scan_0"].any()
    assert masks["scan_1"].any()

    # Verify slice_targets sums preceding scan triangle counts even when an earlier scan is absent on this floor
    mesh_path = tmp_path / "level_sealed.ply"
    _write_simple_ply(mesh_path, verts, faces)
    level = {
        "sealed_mesh": str(mesh_path),
        "scans": [
            {"scan_id": "scan_0", "output_status": "not_present_on_floor_level"},
            {"scan_id": "scan_1", "output_status": "generated_for_floor_level", "sealed": {"output_triangles": 1}},
        ],
    }
    floor_records = [{"plane_equation": [0.0, 1.0, 0.0, 0.0]}]
    centers, report = generate_360_pictures.slice_targets(level, "scan_1", tmp_path, floor_records)
    assert len(centers) == 1
    assert report["scan_face_range"] == [0, 1]


def test_phase08_viewer_assign_floor_horizontal_fallback_and_font_fallback(monkeypatch):
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(pts), o3d.core.Tensor(np.array([[0, 1, 2]], dtype=np.uint32)))

    # Camera shifted 0.30 m past triangle edge in +X so vertical ray misses, triggering <=0.75 m fallback
    floor = generate_interactive_viewer.assign_floor([1.3, 1.5, 0.0], [("BASE", scene, pts)])
    assert floor == "BASE"

    real_truetype = ImageFont.truetype

    def fake_truetype(font=None, *args, **kwargs):
        if font == "DejaVuSans-Bold.ttf":
            raise OSError("no DejaVuSans-Bold")
        return real_truetype(font, *args, **kwargs)

    monkeypatch.setattr(ImageFont, "truetype", fake_truetype)
    assert generate_interactive_viewer._load_font(12) is not None
    assert cinematic_minimap._load_font(12) is not None


def test_phase08_natural_scan_order_and_narrow_door_crossing(tmp_path):
    raw = ["scan_10", "scan_2", "scan_0"]
    assert sorted(raw, key=extract_best_views._scan_sort_key) == ["scan_0", "scan_2", "scan_10"]
    assert sorted(raw, key=generate_360_pictures._scan_sort_key) == ["scan_0", "scan_2", "scan_10"]
    assert sorted(raw, key=generate_possible_views._scan_sort_key) == ["scan_0", "scan_2", "scan_10"]

    # Two opposing vertical walls / panel faces along Z=0
    verts = np.array(
        [[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 2.0, 0.0]],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(verts), o3d.core.Tensor(faces.astype(np.uint32)))
    narrow_panel = {
        "panel_index": 0,
        "panel_center_xyz_m": [0.0, 1.0, 0.0],
        "panel_plane_normal_xyz": [0.0, 0.0, 1.0],
        "panel_dimensions_m": {"width": 0.20, "height": 0.25, "depth": 0.10},
    }
    crossing = cinematic_path_planning.validate_door_crossing(
        scene,
        verts,
        faces,
        narrow_panel,
        np.array([0.0, 1.0, -0.5]),
        np.array([0.0, 1.0, 0.5]),
        crossing_center=np.array([0.0, 1.0, 0.0]),
    )
    assert crossing["panel_index"] == 0
    assert len(crossing["hit_points"]) == 1

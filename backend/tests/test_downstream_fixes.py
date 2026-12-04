"""Regression unit tests for Tier 1-3 downstream pipeline fixes across run_pipeline & Phases 03-08."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import open3d as o3d
import plyfile
import pytest
import torch
import trimesh
from PIL import Image

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))
from Utilities.pipeline_paths import bootstrap

bootstrap()


def _load_module(name: str, rel_path: str):
    path = BACKEND / rel_path
    parent = str(path.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# P0-1: run_pipeline.py has no missing 05_floor_plan step
# ---------------------------------------------------------------------------

def test_p0_1_run_pipeline_steps_all_exist():
    import run_pipeline

    assert "floorplan" not in run_pipeline.STEP_NAMES
    for step_name, rel_path in run_pipeline.STEPS:
        assert (BACKEND / rel_path).is_file(), f"Missing step script for {step_name}: {rel_path}"


# ---------------------------------------------------------------------------
# P3-1..P3-4: Phase 03 recovery manifest, pose restore order, PLY atomic, cap
# ---------------------------------------------------------------------------

def test_p3_1_and_p3_3_recovery_manifest_and_pose_order(tmp_path):
    import gsplat_train

    scan = tmp_path / "scan_0"
    (scan / "images").mkdir(parents=True)
    (scan / "sparse" / "0").mkdir(parents=True)
    (scan / "depth" / "frame_recovery" / "sig").mkdir(parents=True)
    (scan / "depth" / "depth_maps").mkdir(parents=True)
    (scan / "depth" / "normal_maps").mkdir(parents=True)

    Image.new("RGB", (64, 48), (120, 130, 140)).save(scan / "images" / "orig.jpg")
    Image.new("RGB", (64, 48), (200, 100, 50)).save(scan / "images" / "rec.jpg")
    (scan / "sparse" / "0" / "cameras.txt").write_text("1 PINHOLE 64 48 64 64 32 24\n")
    (scan / "sparse" / "0" / "images.txt").write_text("1 1 0 0 0 0 0 0 1 orig.jpg\n\n")
    (scan / "sparse" / "0" / "points3D.txt").write_text("")

    # Aligned mesh.json transform (shift X by +2m)
    T = np.eye(4, dtype=np.float64)
    T[0, 3] = 2.0
    (scan / "mesh.json").write_text(json.dumps({
        "mesh_alignment": {"poses_written_in_place": True, "transform_matrix": T.tolist()},
    }))

    c2w_rec = np.eye(4, dtype=np.float64)
    c2w_rec[2, 3] = 1.5
    K_rec = np.array([[64.0, 0.0, 32.0], [0.0, 64.0, 24.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    np.savez(
        scan / "depth" / "frame_recovery" / "sig" / "rec.npz",
        image_name=np.array("rec.jpg"),
        camera_to_world_cv=c2w_rec,
        intrinsics=K_rec,
        depth=np.full((48, 64), 2.5, dtype=np.float32),
    )
    np.save(scan / "depth" / "normal_maps" / "rec.npy", np.zeros((48, 64, 3), dtype=np.float16))
    # Include an original_accepted row WITHOUT 'recovered_data' (matches real Phase 02 manifests)
    manifest_path = scan / "depth" / "frame_recovery" / "sig" / "manifest.json"
    manifest_path.write_text(json.dumps({
        "complete": True,
        "frames": [
            {
                "image_name": "orig.jpg",
                "original_status": "depth_accepted",
                "recovery_status": "original_accepted",
                "pose_valid": True,
                "depth_valid": True,
                "color_training_eligible": True,
            },
            {
                "image_name": "rec.jpg",
                "original_status": "colmap_unregistered",
                "recovery_status": "recovered",
                "pose_valid": True,
                "depth_valid": True,
                "color_training_eligible": True,
                "recovered_data": "frame_recovery/sig/rec.npz",
            },
        ],
    }))
    (scan / "depth" / "frame_recovery_active.json").write_text(
        json.dumps({"manifest": "frame_recovery/sig/manifest.json"})
    )

    cams = gsplat_train.restore_source_frame_cameras(scan, gsplat_train.load_cameras(scan, 1))
    cams = gsplat_train.add_validated_recovery_cameras(scan, cams, resolution=1)
    by_name = {c["image_path"].name: c for c in cams}
    assert set(by_name) == {"orig.jpg", "rec.jpg"}
    # Original frame had restore transform applied; recovered frame stays in exact source frame.
    np.testing.assert_allclose(by_name["orig.jpg"]["viewmat"], T.astype(np.float32), atol=1e-5)
    np.testing.assert_allclose(by_name["rec.jpg"]["viewmat"], np.linalg.inv(c2w_rec).astype(np.float32), atol=1e-5)
    # Calling restore_source_frame_cameras again is a no-op on recovered frames.
    cams_after = gsplat_train.restore_source_frame_cameras(scan, cams)
    assert by_name["rec.jpg"] in cams_after
    np.testing.assert_allclose(by_name["rec.jpg"]["viewmat"], np.linalg.inv(c2w_rec).astype(np.float32), atol=1e-5)


def test_p3_2_npz_depth_cached_as_float16_and_p3_3_atomic_ply(tmp_path):
    import gsplat_train

    npz_path = tmp_path / "d.npz"
    np.savez(npz_path, depth=np.full((12, 16), 3.25, dtype=np.float32))
    cam = {
        "image_path": tmp_path / "img.jpg",
        "height": 12,
        "width": 16,
        "depth_supervision_available": True,
        "depth_map_path": npz_path,
    }
    cache = {"values": gsplat_train.OrderedDict(), "bytes": 0, "limit": 1024 * 1024}
    out = gsplat_train._map_tensor(tmp_path, cam, 1, torch.device("cpu"), cache)
    assert out is not None and out.dtype == torch.float32
    cached_val = next(iter(cache["values"].values()))
    assert cached_val.dtype == torch.float16

    xyz = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]], dtype=np.float32)
    splats = gsplat_train._make_splats(xyz, np.full_like(xyz, 0.5), torch.device("cpu"))
    ply_out = tmp_path / "gaussian_splat.ply"
    gsplat_train._export_ply(ply_out, splats)
    assert ply_out.is_file() and plyfile.PlyData.read(str(ply_out))["vertex"].count == 4


def test_p3_4_fastgs_strategy_max_gaussians_cap():
    fastgs = _load_module("fastgs_strategy_mod", "03_FastGS_DNSplatter/fastgs_strategy.py")
    FastGSStrategy = fastgs.FastGSStrategy

    n = 6
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.zeros(n, 3)),
        "scales": torch.nn.Parameter(torch.full((n, 3), -7.0)),
        "quats": torch.nn.Parameter(torch.tensor([[1.0, 0, 0, 0.]] * n)),
        "opacities": torch.nn.Parameter(torch.full((n,), 2.0)),
    })
    optimizers = {k: torch.optim.Adam([v]) for k, v in params.items()}
    for opt in optimizers.values():
        p = opt.param_groups[0]["params"][0]
        p.grad = torch.ones_like(p)
        opt.step()
        opt.zero_grad()

    strategy = FastGSStrategy(max_gaussians=8)
    state = strategy.initialize_state(1.0)
    means2d = torch.zeros(1, n, 2, requires_grad=True)
    means2d.grad = torch.tensor([[[0.001, 0.0]] * n])
    means2d.absgrad = torch.tensor([[[0.002, 0.0]] * n])
    info = {
        "means2d": means2d,
        "radii": torch.ones(1, n, 2),
        "width": 100,
        "height": 100,
        "importance_score": torch.full((n,), 6.0),
        "pruning_score": torch.zeros(n),
    }
    strategy._update_state(params, state, info, require_metrics=True)
    strategy._refine(params, optimizers, state)
    assert len(params["means"]) <= 8


# ---------------------------------------------------------------------------
# P4-1, P4-3, P4-5: Fast PLY IO, chunked sampler, pre-clean & crumb cap
# ---------------------------------------------------------------------------

def test_p4_fast_binary_ply_and_chunked_sampler(tmp_path):
    import fill_mesh_holes
    import scene_alignment

    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    cols = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0]], dtype=np.uint8)
    flags = np.array([0, 1], dtype=np.uint8)
    fill_r = np.array([10, 200], dtype=np.uint8)
    ply_path = tmp_path / "test.ply"
    assert fill_mesh_holes.export_ply_with_face_attributes(
        ply_path, verts, tris, cols,
        face_attributes={"is_hole_fill": ("uchar", flags), "fill_r": ("uchar", fill_r)},
    )
    props = fill_mesh_holes.read_ply_face_properties(ply_path, ("is_hole_fill", "fill_r", "missing"))
    np.testing.assert_array_equal(props["is_hole_fill"], flags)
    np.testing.assert_array_equal(props["fill_r"], fill_r)
    assert "missing" not in props

    # Fast binary transform matches expected coordinate transformation and preserves face props
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = [1.5, -0.5, 2.0]
    scene_alignment.transform_mesh_ply(ply_path, T)
    ply_out = plyfile.PlyData.read(str(ply_path))
    moved = np.column_stack([ply_out["vertex"][c] for c in ("x", "y", "z")])
    np.testing.assert_allclose(moved, verts + np.array([1.5, -0.5, 2.0]), atol=1e-5)
    np.testing.assert_array_equal(ply_out["face"]["fill_r"], fill_r)

    # Chunked CoplanarTextureSampler matches single-chunk execution exactly
    sampler = fill_mesh_holes.CoplanarTextureSampler(verts, tris, cols.astype(np.float64) / 255.0)
    rng = np.random.default_rng(0)
    q_pos = rng.uniform(-0.2, 1.0, size=(37, 3))
    q_nrm = rng.normal(size=(37, 3))
    ref = sampler.query(q_pos, q_nrm, k=2, chunk_size=100)
    chunked = sampler.query(q_pos, q_nrm, k=2, chunk_size=7)
    np.testing.assert_allclose(chunked, ref, atol=1e-12)


# ---------------------------------------------------------------------------
# P5-4A & P6-1: Dual graph deduplication & floor-instance count clamping
# ---------------------------------------------------------------------------

def test_p5_4a_dual_graph_deduplicates_duplicate_triangles():
    dsc = _load_module("dsc_mod", "05_semantic_segmentation/detect_structural_classes.py")
    # Two identical triangles share all 3 edges -> undirected pair (0, 1) must appear once per direction
    tris = np.array([[0, 1, 2], [0, 1, 2], [1, 2, 3]], dtype=np.int32)
    adj_u, adj_v = dsc.build_mesh_dual_graph(tris)
    pairs = set(zip(adj_u.tolist(), adj_v.tolist()))
    assert len(adj_u) == len(pairs)
    assert (0, 1) in pairs and (1, 0) in pairs


def test_p6_1_group_floor_instances_clamps_when_enabled(tmp_path):
    grp = _load_module("grp_floors_mod", "06_mesh_elaboration/group_floor_instances_by_level.py")
    ply_file = tmp_path / "floor_inst000.ply"
    grp.export_ply_with_face_attributes(
        ply_file,
        np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1]], dtype=float),
        np.array([[0, 1, 2]], dtype=np.int32),
        np.full((3, 3), 128, dtype=np.uint8),
        face_attributes={"is_hole_fill": ("uchar", np.array([0], dtype=np.uint8))},
    )
    (tmp_path / "structural_instances_manifest.json").write_text(
        json.dumps({"instances": [{"role": "floor", "file_name": "floor_inst000.ply"}]})
    )
    scene_size = tmp_path / "scene_size.txt"
    scene_size.write_text("floors: 2\n")

    with pytest.raises(ValueError, match="only 1 extracted floor instances"):
        grp.group_floor_instances(tmp_path, scene_size, allow_fewer_instances=False)

    out_dir = grp.group_floor_instances(tmp_path, scene_size, allow_fewer_instances=True)
    manifest = json.loads((out_dir / "floor_level_intermediate_manifest.json").read_text())
    assert manifest["floor_count"] == 1
    assert len(manifest["levels"]) == 1


# ---------------------------------------------------------------------------
# P7-1, P7-2, P8-1: 7-scan branching 2-story home + clean red regions + +1 viewer
# ---------------------------------------------------------------------------

def _make_fake_scan(
    tmp_path: Path,
    scan_id: str,
    floor_poly_xz: tuple[float, float, float, float],
    doors: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    y_range: tuple[float, float] = (0.0, 2.5),
    active_pt: np.ndarray | None = None,
    trans_pt: np.ndarray | None = None,
):
    from shapely.geometry import box as shapely_box
    scan_loader = _load_module("scan_loader", "07_alignment/scan_loader.py")

    sdir = tmp_path / scan_id
    (sdir / "mesh_elaboration" / "elements").mkdir(parents=True)
    x0, z0, x1, z1 = floor_poly_xz
    y0, y1 = y_range
    box = trimesh.creation.box(extents=[x1 - x0, y1 - y0, z1 - z0])
    box.apply_translation([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2])
    sealed_path = sdir / "mesh.ply"
    box.export(sealed_path)

    # Create floor facet mesh so regularized footprint/bounds work
    floor_box = trimesh.creation.box(extents=[x1 - x0, 0.02, z1 - z0])
    floor_box.apply_translation([(x0 + x1) / 2, y0, (z0 + z1) / 2])
    floor_box.export(sdir / "mesh_elaboration" / "elements" / "floor_level_000_area_000.ply")

    door_dicts = []
    for idx, (c, n, t) in enumerate(doors):
        door_dicts.append({
            "instance_idx": idx,
            "source_class_id": 10 + idx,
            "source_instance_id": idx,
            "description": f"{scan_id}_door_{idx}",
            "center": np.asarray(c, dtype=np.float64),
            "normal": np.asarray(n, dtype=np.float64),
            "tangent": np.asarray(t, dtype=np.float64),
            "width": 0.9,
            "area": 1.8,
        })

    floor_mesh = trimesh.Trimesh(
        vertices=np.array([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], dtype=np.float64),
        faces=np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64),
        process=False,
    )
    floor_dir = sdir / "mesh_elaboration" / "elements"
    floor_dir.mkdir(parents=True, exist_ok=True)
    floor_path = floor_dir / "floor_level_000_area_000.ply"
    floor_mesh.export(str(floor_path))

    info = scan_loader.ScanAssetPaths(
        scan_id=scan_id,
        scan_dir=sdir,
        sealed_mesh_path=sealed_path,
        regularized_complete_mesh_path=sealed_path,
        regularized_elements_dir=floor_dir,
        regularized_floor_paths=[floor_path],
    )
    return scan_loader.ScanData(
        info=info,
        mesh_bounds=(np.array([x0, y0, z0]), np.array([x1, y1, z1])),
        mesh_vertex_count=len(box.vertices),
        mesh_face_count=len(box.faces),
        door_classes=[10],
        door_instances=door_dicts,
        trajectory_poses=np.asarray([trans_pt if trans_pt is not None else [0, 0, 0], active_pt if active_pt is not None else [0, 0, 0]], dtype=np.float64),
        transition_poses=np.asarray([trans_pt if trans_pt is not None else [0, 0, 0]], dtype=np.float64),
        active_poses=np.asarray([active_pt if active_pt is not None else [0, 0, 0]], dtype=np.float64),
    )


def test_p7_2_branching_two_story_seven_scan_alignment(tmp_path):
    door_mod = _load_module("door_alignment_engine", "07_alignment/door_alignment_engine.py")
    coplanar_mod = _load_module("coplanar_planes_engine", "07_alignment/coplanar_planes_engine.py")

    # User's exact 7-scan 2-story double-hub topology:
    #   Base floor (Y~0..2.5): scan_4 (hub) <-> scan_5, scan_6
    #   Upper floor (Y~3.5..6.0): scan_1 (hub) <-> scan_0, scan_2, scan_3, and scan_4 stairwell <-> scan_1
    scans = {
        "scan_0": _make_fake_scan(tmp_path, "scan_0", (-1, -1, 1, 1), [(np.array([1.0, 1.0, 0.0]), np.array([1, 0, 0]), np.array([0, 0, 1]))]),
        "scan_1": _make_fake_scan(
            tmp_path, "scan_1", (-1, -3, 1, 3),
            [
                (np.array([-1.0, 1.0, 0.0]), np.array([-1, 0, 0]), np.array([0, 0, 1])),  # <-> scan_0
                (np.array([0.0, 1.0, -3.0]), np.array([0, 0, -1]), np.array([1, 0, 0])),  # <-> scan_2
                (np.array([1.0, 1.0, 0.0]), np.array([1, 0, 0]), np.array([0, 0, 1])),    # <-> scan_3
                (np.array([0.0, 1.0, 3.0]), np.array([0, 0, 1]), np.array([1, 0, 0])),    # <-> scan_4 upper stairwell
            ],
        ),
        "scan_2": _make_fake_scan(tmp_path, "scan_2", (-1, -1, 1, 1), [(np.array([0.0, 1.0, 1.0]), np.array([0, 0, 1]), np.array([1, 0, 0]))]),
        "scan_3": _make_fake_scan(tmp_path, "scan_3", (-1, -1, 1, 1), [(np.array([-1.0, 1.0, 0.0]), np.array([-1, 0, 0]), np.array([0, 0, 1]))]),
        "scan_4": _make_fake_scan(
            tmp_path, "scan_4", (-1, -3, 1, 3),
            [
                (np.array([0.0, 4.5, 3.0]), np.array([0, 0, 1]), np.array([1, 0, 0])),   # upper landing <-> scan_1
                (np.array([-1.0, 1.0, 0.0]), np.array([-1, 0, 0]), np.array([0, 0, 1])), # <-> scan_5
                (np.array([1.0, 1.0, 0.0]), np.array([1, 0, 0]), np.array([0, 0, 1])),   # <-> scan_6
            ],
            y_range=(0.0, 5.5),
        ),
        "scan_5": _make_fake_scan(tmp_path, "scan_5", (-1, -1, 1, 1), [(np.array([1.0, 1.0, 0.0]), np.array([1, 0, 0]), np.array([0, 0, 1]))]),
        "scan_6": _make_fake_scan(tmp_path, "scan_6", (-1, -1, 1, 1), [(np.array([-1.0, 1.0, 0.0]), np.array([-1, 0, 0]), np.array([0, 0, 1]))]),
    }

    topo = {
        "root_scan": "scan_4",
        "edges": [
            ["scan_4", "scan_5"],
            ["scan_4", "scan_6"],
            ["scan_4", "scan_1"],
            ["scan_1", "scan_0"],
            ["scan_1", "scan_2"],
            ["scan_1", "scan_3"],
        ],
    }
    engine = door_mod.DoorAlignmentEngine(max_overlap_pct=5.0)
    pairings = engine.pair_doors_via_trajectories(scans, topology=topo)
    assert len(pairings) == 6
    transforms, metrics = engine.solve_coaxial_alignment(scans, pairings)
    assert set(transforms) == set(scans)
    # Story-aware coplanar engine must keep upper floor (~+3.5m) separate from base floor (~0.0m)
    overlaps = coplanar_mod.CoplanarPlanesEngine._calculate_all_overlaps(scans, transforms)
    assert all(row["overlap_area_m2"] == 0.0 for row in overlaps.values())

    facets = {
        "scan_4": [coplanar_mod.PlanarFacet("scan_4", "floor", np.array([0.0, 1.0, 0.0]), 0.00, 4.0, (0, 1), (0, 0), (0, 1), tmp_path / "f4")],
        "scan_5": [coplanar_mod.PlanarFacet("scan_5", "floor", np.array([0.0, 1.0, 0.0]), 0.05, 4.0, (0, 1), (0, 0), (0, 1), tmp_path / "f5")],
        "scan_1": [coplanar_mod.PlanarFacet("scan_1", "floor", np.array([0.0, 1.0, 0.0]), 3.50, 4.0, (0, 1), (0, 0), (0, 1), tmp_path / "f1")],
        "scan_0": [coplanar_mod.PlanarFacet("scan_0", "floor", np.array([0.0, 1.0, 0.0]), 3.54, 4.0, (0, 1), (0, 0), (0, 1), tmp_path / "f0")],
    }
    cp_engine = coplanar_mod.CoplanarPlanesEngine()
    opt_tf, _ = cp_engine.optimize_all_planes(scans, transforms, [], door_pairings=pairings, all_scan_planes=facets)
    # scan_0 stays at upper floor (~+3.5m) and is NOT squashed onto scan_4's base floor (0.0m)
    assert abs((3.54 + (opt_tf["scan_0"][1, 3] - transforms["scan_0"][1, 3])) - 3.50) < 0.05

    # Also test automatic spanning tree (topology=None) when a dead-end scan has 1 door: must not KeyError
    auto_pairings = engine.pair_doors_via_trajectories(scans, topology=None)
    assert len(auto_pairings) == 6
    auto_tf, _ = engine.solve_coaxial_alignment(scans, auto_pairings)
    assert set(auto_tf) == set(scans)


def test_p7_1_and_p8_1_red_regions_empty_and_plus_one_viewer_regex(tmp_path):
    red_mod = _load_module("step_red_region_contours", "07_alignment/step_red_region_contours.py")
    scan_loader = _load_module("scan_loader", "07_alignment/scan_loader.py")
    viewer_mod = _load_module("generate_interactive_viewer", "08_artifacts_generation/generate_interactive_viewer.py")
    floor_meshes_mod = _load_module("generate_floor_level_meshes", "08_artifacts_generation/generate_floor_level_meshes.py")

    # P7-1: 0 marked outlier faces returns [] instead of crashing
    ply_path = tmp_path / "red.ply"
    verts = np.array([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
                     dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    faces = np.array([([0, 1, 2], 0)],
                     dtype=[("vertex_indices", "i4", (3,)), ("is_phase07_outlier", "u1")])
    plyfile.PlyData([plyfile.PlyElement.describe(verts, "vertex"), plyfile.PlyElement.describe(faces, "face")], text=False).write(str(ply_path))
    assert red_mod._red_regions(
        tmp_path,
        plyfile.PlyData.read(str(ply_path), known_list_len={"face": {"vertex_indices": 3}}),
        {},
    ) == []

    # P7-1: no hardcoded _0 -> [22] fallback when metadata is empty
    p_info = scan_loader.ScanAssetPaths(scan_id="scan_0", scan_dir=tmp_path)
    assert scan_loader.ScanDataset._extract_door_classes(p_info) == []

    # P8-1: interactive viewer regex accepts "+1" upper story names
    import inspect, re
    src = inspect.getsource(viewer_mod._build_viewer)
    assert src.count(r'r"[A-Za-z0-9_+-]+"') >= 2
    assert re.fullmatch(r"[A-Za-z0-9_+-]+", "+1")
    assert hasattr(floor_meshes_mod, "generate_floor_level_meshes")


def test_floor_projected_alignment_only_tolerates_small_overlap(monkeypatch):
    from shapely.geometry import box

    mod = _load_module("coplanar_planes_engine", "07_alignment/coplanar_planes_engine.py")
    a = SimpleNamespace(info=SimpleNamespace(approximate_wall_closure=False), shape=box(0, 0, 2, 2))
    b = SimpleNamespace(info=SimpleNamespace(approximate_wall_closure=False), shape=box(1.97, 0, 4, 2))
    monkeypatch.setattr(mod, "regularized_floor_footprint", lambda scan: scan.shape)
    transforms = {"scan_0": np.eye(4), "scan_1": np.eye(4)}
    scans = {"scan_0": a, "scan_1": b}
    measure = mod.CoplanarPlanesEngine._calculate_all_overlaps
    assert mod.has_blocking_floor_overlap(measure(scans, transforms))
    b.info.approximate_wall_closure = True
    assert not mod.has_blocking_floor_overlap(measure(scans, transforms))
    b.shape = box(1.7, 0, 4, 2)
    assert mod.has_blocking_floor_overlap(measure(scans, transforms))


def test_floor_artifact_retains_geometry_when_ceiling_cut_is_empty():
    mod = _load_module("generate_floor_level_meshes", "08_artifacts_generation/generate_floor_level_meshes.py")
    vertices = np.array([[0, 1, 0], [1, 1, 0], [0, 1, 1]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    colors = np.full((3, 4), 255, dtype=np.uint8)
    up = np.array([0., 1., 0.])
    _, out_faces, _, report = mod._clip_for_floor(
        vertices, faces, colors, np.array([False]), (up, 0.0), (up, 0.0)
    )
    assert len(out_faces) == 1
    assert report["cut_fallback"] == "empty_cut_retained_unclipped_scan"


def test_phase07_places_doorless_links_with_the_other_scans(tmp_path):
    door_mod = _load_module("door_alignment_engine", "07_alignment/door_alignment_engine.py")
    coplanar = _load_module("coplanar_planes_engine", "07_alignment/coplanar_planes_engine.py")
    east = (np.array([2., 1., 0.]), np.array([1., 0., 0.]), np.array([0., 0., 1.]))
    west = (np.array([-2., 1., 0.]), np.array([-1., 0., 0.]), np.array([0., 0., 1.]))
    scans = {
        "scan_0": _make_fake_scan(tmp_path, "scan_0", (-2, -1, 2, 1), [east]),
        "scan_1": _make_fake_scan(tmp_path, "scan_1", (-2, -1, 2, 1), [west]),
        "scan_2": _make_fake_scan(tmp_path, "scan_2", (-2, -1, 2, 1), [east]),
        "scan_3": _make_fake_scan(tmp_path, "scan_3", (-2, -1, 2, 1), []),
    }
    for scan in scans.values():
        scan.trajectory_poses = np.array([[-2., 1.5, 0.], [-1.6, 1.5, 0.],
                                          [1.6, 1.5, 0.], [2., 1.5, 0.]])
        scan.active_poses = scan.trajectory_poses[1:3]
        scan.transition_poses = scan.trajectory_poses[:2]

    engine = door_mod.DoorAlignmentEngine()
    edges = {"root_scan": "scan_0", "edges": [["scan_0", "scan_1"], ["scan_1", "scan_2"],
                                              ["scan_2", "scan_3"]]}
    pairings = engine.pair_doors_via_trajectories(scans, topology=edges)
    assert [(p.scan_from, p.scan_to) for p in pairings] == [("scan_0", "scan_1")]
    assert [(p.scan_from, p.scan_to) for p in engine.passage_links] == [
        ("scan_1", "scan_2"), ("scan_2", "scan_3"),
    ]

    transforms, metrics = engine.solve_coaxial_alignment(scans, pairings)
    assert set(transforms) == set(scans)
    assert np.allclose(transforms["scan_0"], np.eye(4))
    xs = [transforms[scan][0, 3] for scan in sorted(scans)]
    assert np.all(np.diff(xs) >= 4.)
    assert all(row["overlap_area_m2"] == 0.
               for row in coplanar.CoplanarPlanesEngine._calculate_all_overlaps(scans, transforms).values())
    assert len(metrics) == 1
    assert len(engine.passage_layout.report(transforms)) == 2

    overlapping = {name: tf.copy() for name, tf in transforms.items()}
    overlapping["scan_3"][0, 3] = transforms["scan_0"][0, 3]
    assert not engine.passage_layout.validate_adjustment(overlapping)

    further_apart = {name: tf.copy() for name, tf in transforms.items()}
    further_apart["scan_3"][0, 3] += 3.
    assert not engine.passage_layout.validate_adjustment(further_apart)


def test_phase07_passage_graph_revisits_earlier_placement(tmp_path, monkeypatch):
    mod = _load_module("passage_alignment", "07_alignment/passage_alignment.py")
    names = ["scan_0", "scan_1", "scan_2"]
    scans = {name: _make_fake_scan(tmp_path, name, (0., 0., 2., 2.), []) for name in names}
    layout = mod.PassageLayout(scans, max_overlap_pct=2.)
    empty = np.empty((0, 3))
    links = [mod.PassageLink("scan_0", name, empty, empty) for name in names[1:]]
    seen = []

    def candidates(link, _):
        for x in ([2.2, 4.5] if link.scan_to == "scan_1" else [2.2]):
            seen.append((link.scan_to, x))
            tf = np.eye(4)
            tf[0, 3] = x
            yield x, tf, np.zeros(3), np.zeros(3), np.array([1., 0., 0.])

    monkeypatch.setattr(layout, "_candidates", candidates)
    result = layout.solve([{name: np.eye(4)} for name in names],
                          {name: i for i, name in enumerate(names)}, links, names[0])
    assert seen == [("scan_1", 2.2), ("scan_2", 2.2), ("scan_1", 4.5), ("scan_2", 2.2)]
    assert result["scan_1"][0, 3] == 4.5
    assert result["scan_2"][0, 3] == 2.2
    low = layout._geometry("scan_0", np.eye(4))
    high = np.eye(4)
    high[1, 3] = 3.0
    assert layout._clear(low, layout._geometry("scan_1", high))
    high[1, 3] = 2.51
    assert not layout._clear(low, layout._geometry("scan_1", high))

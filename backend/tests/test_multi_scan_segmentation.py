from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
import pytest

import step_segmentation
import run_full_scene_pipeline
import run_non_structural_category_similarity


def test_multi_scan_segmentation_loads_models_once_across_scans(tmp_path, monkeypatch):
    scan_0 = tmp_path / "scan_0"
    scan_1 = tmp_path / "scan_1"
    for scan in (scan_0, scan_1):
        scan.mkdir()
        (scan / "images").mkdir()
        sparse = scan / "sparse" / "0"
        sparse.mkdir(parents=True)
        (sparse / "cameras.txt").write_text("# cameras")
        (sparse / "images.txt").write_text("# images")
        (scan / "mesh.ply").write_text("ply")

    sam_inits = []
    dino_inits = []
    gemma_inits = []
    execution_order = []

    def mock_init_sam2(device_str="cpu"):
        sam_inits.append(device_str)
        return MagicMock(name="MockSAM2")

    def mock_init_dino(device_str="cpu"):
        dino_inits.append(device_str)
        return MagicMock(name="MockDINORaw"), MagicMock(name="MockDINOModel")

    def mock_init_gemma():
        gemma_inits.append("gemma")
        return MagicMock(name="MockGemmaModel")

    def mock_run_stage1_and_2(image_paths, out_dir, sam_gen, recompute=False):
        scan_name = out_dir.parents[1].name
        execution_order.append(("sam2", scan_name))
        return 1.0, 0.5

    def mock_run_stage3_to_8(image_paths, scan, out_dir, dino_model, dino_raw=None, **kwargs):
        execution_order.append(("dino", scan.name))
        return {"num_frames": len(image_paths)}

    def mock_run_3d_and_delivery(scan_info, args, ctx):
        execution_order.append(("3d", scan_info["scan_dir"].name))
        return {"schema_version": 1}

    def mock_run_final_category(scan_dir, mesh_path, stage_out_dir, model=None, skip_extraction_if_present=False):
        execution_order.append(("gemma", scan_dir.name))
        assert model is not None, "Gemma model must be passed to category classification"
        return [(1, 5), (2, 7)]

    # Patch discover_scans
    monkeypatch.setattr(step_segmentation.scene_inputs, "discover_scans", lambda _: [scan_0, scan_1])

    # Patch inputs resolution
    def mock_resolve_inputs(scan_dir, mesh_path_arg=None, colmap_threshold=100, max_frames=None):
        return {
            "scan_dir": scan_dir,
            "sealed_mesh_path": scan_dir / "mesh.ply",
            "images_dir": scan_dir / "images",
            "sparse_dir": scan_dir / "sparse" / "0",
            "depth_dir": None,
            "scene_size_path": None,
            "stage_out_dir": scan_dir / "segmentation",
            "input_hashes": {},
            "expected_images": [scan_dir / "images" / "f1.jpg", scan_dir / "images" / "f2.jpg"],
            "panoptic_npz_dir": scan_dir / "segmentation" / "panoptic_data" / "npz_data",
            "panoptic_overlays_dir": scan_dir / "segmentation" / "panoptic_data" / "overlays",
        }

    monkeypatch.setattr(step_segmentation, "resolve_scan_segmentation_inputs", mock_resolve_inputs)
    monkeypatch.setattr(step_segmentation, "check_scan_needs_2d", lambda *_: True)
    monkeypatch.setattr(step_segmentation, "run_scan_3d_and_delivery", mock_run_3d_and_delivery)
    monkeypatch.setattr(step_segmentation, "run_final_category_classification", mock_run_final_category)

    # Patch model initializations and stages
    monkeypatch.setattr(run_full_scene_pipeline, "init_sam2_generator", mock_init_sam2)
    monkeypatch.setattr(run_full_scene_pipeline, "init_dinov2_model", mock_init_dino)
    monkeypatch.setattr(run_full_scene_pipeline, "run_stage1_and_2", mock_run_stage1_and_2)
    monkeypatch.setattr(run_full_scene_pipeline, "run_stage3_to_8", mock_run_stage3_to_8)
    monkeypatch.setattr(run_non_structural_category_similarity, "load_embedding_model", mock_init_gemma)

    # Execute main
    rc = step_segmentation.main(["--workspace", str(tmp_path), "--force"])
    assert rc == 0

    # Models must be initialized exactly once across the multi-scan acquisition
    assert len(sam_inits) == 1, f"SAM 2 initialized {len(sam_inits)} times (expected 1)"
    assert len(dino_inits) == 1, f"DINOv2 initialized {len(dino_inits)} times (expected 1)"
    assert len(gemma_inits) == 1, f"Gemma 2 initialized {len(gemma_inits)} times (expected 1)"

    # Sequential batched execution order: all SAM 2, then all DINOv2, then all 3D, then all Gemma 2
    assert execution_order == [
        ("sam2", "scan_0"),
        ("sam2", "scan_1"),
        ("dino", "scan_0"),
        ("dino", "scan_1"),
        ("3d", "scan_0"),
        ("3d", "scan_1"),
        ("gemma", "scan_0"),
        ("gemma", "scan_1"),
    ]


def test_only_category_matching_loads_gemma_once_and_skips_2d_and_3d(tmp_path, monkeypatch):
    scan_0 = tmp_path / "scan_0"
    scan_1 = tmp_path / "scan_1"
    for scan in (scan_0, scan_1):
        scan.mkdir()
        (scan / "images").mkdir()
        stage_out = scan / "segmentation"
        stage_out.mkdir()
        (stage_out / "mesh_segmented.ply").write_text("ply")
        (stage_out / "class_metadata.json").write_text("{}")
        sparse = scan / "sparse" / "0"
        sparse.mkdir(parents=True)
        (sparse / "cameras.txt").write_text("# cameras")
        (sparse / "images.txt").write_text("# images")
        (scan / "mesh.ply").write_text("ply")

    gemma_inits = []
    category_scans = []

    def mock_init_gemma():
        gemma_inits.append("gemma")
        return MagicMock(name="MockGemmaModel")

    def mock_run_final_category(scan_dir, mesh_path, stage_out_dir, model=None, skip_extraction_if_present=False):
        category_scans.append(scan_dir.name)
        assert model is not None, "Pre-loaded Gemma model must be passed"
        return [(1, 10)]

    monkeypatch.setattr(step_segmentation.scene_inputs, "discover_scans", lambda _: [scan_0, scan_1])
    monkeypatch.setattr(step_segmentation, "run_final_category_classification", mock_run_final_category)
    monkeypatch.setattr(run_non_structural_category_similarity, "load_embedding_model", mock_init_gemma)

    # Mock delivery manifest to make current_version True
    import hashlib
    import json
    for scan in (scan_0, scan_1):
        sparse = scan / "sparse" / "0"
        paths = (scan / "mesh.ply", sparse / "cameras.txt", sparse / "images.txt")
        hashes = {str(p): hashlib.file_digest(p.open("rb"), "sha256").hexdigest() for p in paths}
        manifest_data = {
            "algorithm_version": step_segmentation.ALGORITHM_VERSION,
            "input_hashes": hashes,
            "settings": {"colmap_threshold": 100, "max_frames": None, "min_instance_size": 2000},
        }
        (scan / "segmentation" / "segmentation.json").write_text(json.dumps(manifest_data))

    rc = step_segmentation.main(["--workspace", str(tmp_path), "--only-category-matching"])
    assert rc == 0

    assert len(gemma_inits) == 1, "Gemma model must be loaded exactly once"
    assert category_scans == ["scan_0", "scan_1"]


def test_run_stage1_and_2_caches_and_stage3_to_8_cleans(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    import torch
    from scene_inputs import dino_grid

    images_dir = tmp_path / "images"
    images_dir.mkdir()
    img_path = images_dir / "img1.jpg"
    dummy_img = np.zeros((64, 64, 3), dtype=np.uint8)
    cv2.imwrite(str(img_path), dummy_img)

    out_dir = tmp_path / "panoptic_data"
    out_dir.mkdir()

    # Mock sam_gen
    mock_sam = MagicMock()
    mask = np.zeros((1, 64, 64), dtype=bool)
    mask[0, 10:30, 10:30] = True
    meta = [{"predicted_iou": 0.95, "area_px": 400}]
    mock_sam.generate.return_value = (mask, meta)

    t_s1, t_s2 = run_full_scene_pipeline.run_stage1_and_2([img_path], out_dir, mock_sam)
    assert (out_dir / "stage2_cache").is_dir()
    assert (out_dir / "stage2_cache" / "img1.pkl").is_file()
    assert (out_dir / "stage2_cache" / "meta.json").is_file()

    # Test cache reuse (second call without recompute skips generation)
    mock_sam.generate.reset_mock()
    t_s1_cached, t_s2_cached = run_full_scene_pipeline.run_stage1_and_2([img_path], out_dir, mock_sam)
    mock_sam.generate.assert_not_called()

    # Mock dino_model
    grid = dino_grid(64, 64)
    num_tokens = grid[0] * grid[1]
    mock_dino = MagicMock()
    tokens = torch.zeros((1, 1 + num_tokens, 384), dtype=torch.float32, device=run_full_scene_pipeline.device)
    mock_dino.return_value = SimpleNamespace(last_hidden_state=tokens)

    # Mock create_final_triangular_matrix and render_and_save_frame to avoid UI rendering overhead
    monkeypatch.setattr(run_full_scene_pipeline, "create_final_triangular_matrix", lambda *_: None)
    monkeypatch.setattr(run_full_scene_pipeline, "render_and_save_frame", lambda args: (args[6].parent.mkdir(parents=True, exist_ok=True), args[6].touch()))

    summary = run_full_scene_pipeline.run_stage3_to_8(
        image_paths=[img_path],
        scan=tmp_path,
        out_dir=out_dir,
        dino_model=mock_dino,
        stage1_time=t_s1,
        stage2_time=t_s2,
        colmap_threshold=0,
    )

    assert summary["num_frames"] == 1
    assert (out_dir / "full_pipeline_benchmark_summary.json").is_file()
    assert (out_dir / "stage4_merged_cache.pkl").is_file()
    # Intermediate cache should be cleaned up
    assert not (out_dir / "stage2_cache").exists()

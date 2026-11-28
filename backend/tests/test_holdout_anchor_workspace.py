import json
from pathlib import Path

import pytest

import colmap_diagnostics
import build_holdout_anchor_workspace as anchor_builder


def _baseline(tmp_path: Path) -> Path:
    baseline = tmp_path / "baseline"
    images = baseline / "images"
    images.mkdir(parents=True)
    for name in ("a.jpg", "b.jpg", "target.jpg"):
        (images / name).write_bytes(name.encode())
    sparse = baseline / "sparse" / "0"
    sparse.mkdir(parents=True)
    (sparse / "images.txt").write_text("mock model", encoding="utf-8")
    frames = [
        {"file_path": f"images/{name}", "transform_matrix": [[1, 0, 0, 0]] * 4}
        for name in ("a.jpg", "b.jpg", "target.jpg")
    ]
    source_transforms = {"fl_x": 10, "w": 10, "h": 10, "frames": frames}
    (baseline / "source_transforms.json").write_text(json.dumps(source_transforms))
    (baseline / "transforms.json").write_text(json.dumps(source_transforms))
    (baseline / "ingestion_results.json").write_text(json.dumps({
        "source_format": "arcore_app_certified",
        "images_path": "images",
        "transforms_path": "transforms.json",
        "colmap_model_path": "sparse/0",
        "input_images_count": 3,
        "retained_images_count": 3,
    }))
    return baseline


def _split(tmp_path: Path, *, anchors=None, targets=None) -> Path:
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"calibration": {
        "phase1_signature": "phase1",
        "phase2_signature": "phase2",
        "registered_anchor_pool": anchors or ["a.jpg", "b.jpg"],
        "target_names": targets or ["target.jpg"],
    }}))
    return path


def _patch_loaders(monkeypatch):
    def load_result(path):
        result = json.loads(path.read_text())
        return result, path.parent / result["images_path"], path.parent / result["transforms_path"]

    monkeypatch.setattr(anchor_builder, "load_ingestion_result", load_result)
    monkeypatch.setattr(colmap_diagnostics, "parse_images_txt", lambda _: {
        name: {} for name in ("a.jpg", "b.jpg", "target.jpg")
    })


def test_target_free_workspace_contains_only_registered_anchor_images(tmp_path, monkeypatch):
    _patch_loaders(monkeypatch)
    baseline = _baseline(tmp_path)
    split = _split(tmp_path)
    output = tmp_path / "anchor_workspace"

    record = anchor_builder.build_holdout_anchor_workspace(
        baseline, split, "calibration", output)

    assert {p.name for p in (output / "images").iterdir()} == {"a.jpg", "b.jpg"}
    transforms = json.loads((output / "source_transforms.json").read_text())
    assert [Path(frame["file_path"]).name for frame in transforms["frames"]] == [
        "a.jpg", "b.jpg",
    ]
    assert record["heldout_target_names"] == ["target.jpg"]
    assert record["target_images_copied"] is False
    assert record["target_pose_metadata_copied"] is False
    assert record["baseline_phase2_depth_maps_copied"] is False


def test_target_free_workspace_rejects_overlapping_anchor_and_target_names(tmp_path, monkeypatch):
    _patch_loaders(monkeypatch)
    baseline = _baseline(tmp_path)
    split = _split(tmp_path, anchors=["a.jpg", "target.jpg"], targets=["target.jpg"])

    with pytest.raises(ValueError, match="must not occur in the anchor pool"):
        anchor_builder.build_holdout_anchor_workspace(
            baseline, split, "calibration", tmp_path / "anchor_workspace")


def test_target_free_workspace_refuses_to_overwrite_existing_output(tmp_path, monkeypatch):
    _patch_loaders(monkeypatch)
    baseline = _baseline(tmp_path)
    split = _split(tmp_path)
    output = tmp_path / "anchor_workspace"
    output.mkdir()

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        anchor_builder.build_holdout_anchor_workspace(
            baseline, split, "calibration", output)

#!/usr/bin/env python3
"""Build an isolated COLMAP workspace that contains no registered holdout images.

This utility prepares recovery-validation data; it is not called by the production
Phase 1/2 pipeline. The resulting workspace contains only the registered anchor
images and their source metadata. Holdout poses and depth maps are never copied.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from step_colmap import _image_files, load_ingestion_result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build_holdout_anchor_workspace(
    baseline_dir: Path,
    split_manifest: Path,
    split_name: str,
    output_dir: Path,
) -> dict[str, Any]:
    """Copy only split anchors and their source metadata into a new workspace."""
    baseline_dir = baseline_dir.resolve()
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing workspace: {output_dir}")
    if split_name not in {"calibration", "blind_final"}:
        raise ValueError("split_name must be 'calibration' or 'blind_final'")

    split = _read_json(split_manifest)
    dataset_split = split[split_name]
    if not isinstance(dataset_split, dict):
        raise ValueError(f"Split {split_name!r} is not an object")
    anchor_names = dataset_split["registered_anchor_pool"]
    target_names = dataset_split["target_names"]
    if (not isinstance(anchor_names, list) or not anchor_names
            or not all(isinstance(name, str) for name in anchor_names)):
        raise ValueError("registered_anchor_pool must be a nonempty list of image names")
    if (not isinstance(target_names, list)
            or not all(isinstance(name, str) for name in target_names)):
        raise ValueError("target_names must be a list of image names")
    if len(anchor_names) != len(set(anchor_names)) or len(target_names) != len(set(target_names)):
        raise ValueError("Anchor and target image names must be unique")
    if set(anchor_names) & set(target_names):
        raise ValueError("Held-out target names must not occur in the anchor pool")

    result_path = baseline_dir / "ingestion_results.json"
    result, images_dir, transforms_path = load_ingestion_result(result_path)
    source_transforms_path = baseline_dir / "source_transforms.json"
    if not source_transforms_path.is_file():
        raise FileNotFoundError(f"Source frame metadata missing: {source_transforms_path}")
    source_transforms = _read_json(source_transforms_path)
    source_frames = source_transforms.get("frames")
    if not isinstance(source_frames, list):
        raise ValueError("Source transforms must contain a frames list")

    frames_by_name: dict[str, dict[str, Any]] = {}
    for frame in source_frames:
        name = Path(frame["file_path"]).name
        if name in frames_by_name:
            raise ValueError(f"Source metadata contains duplicate image basename: {name}")
        frames_by_name[name] = frame

    model_path = baseline_dir / "sparse" / "0" / "images.txt"
    if not model_path.is_file():
        raise FileNotFoundError(f"Frozen reference COLMAP model missing: {model_path}")
    from colmap_diagnostics import parse_images_txt

    registered_names = set(parse_images_txt(model_path))
    registered_names = {Path(name).name for name in registered_names}
    if not set(anchor_names + target_names) <= registered_names:
        unknown = sorted(set(anchor_names + target_names) - registered_names)
        raise ValueError(f"Split includes non-registered baseline images: {unknown[:5]}")
    if set(anchor_names) | set(target_names) != registered_names:
        raise ValueError("Anchor and held-out names must partition the baseline registered images")
    if not set(anchor_names) <= set(frames_by_name):
        missing = sorted(set(anchor_names) - set(frames_by_name))
        raise ValueError(f"Anchor images have no source metadata: {missing[:5]}")

    source_images = {path.name: path for path in _image_files(images_dir)}
    missing_images = sorted(set(anchor_names) - set(source_images))
    if missing_images:
        raise FileNotFoundError(f"Anchor image files missing from baseline: {missing_images[:5]}")

    output_dir.mkdir(parents=True)
    output_images = output_dir / "images"
    output_images.mkdir()
    for name in anchor_names:
        shutil.copy2(source_images[name], output_images / name)

    filtered_transforms = dict(source_transforms)
    filtered_transforms["frames"] = [
        frames_by_name[Path(frame["file_path"]).name]
        for frame in source_frames
        if Path(frame["file_path"]).name in set(anchor_names)
    ]
    if len(filtered_transforms["frames"]) != len(anchor_names):
        raise ValueError("Source metadata did not produce exactly one frame per anchor image")
    _write_json(output_dir / "source_transforms.json", filtered_transforms)
    _write_json(output_dir / "transforms.json", filtered_transforms)

    output_result = {key: value for key, value in result.items() if not key.startswith("_")}
    output_result.update({
        "input_images_count": len(anchor_names),
        "retained_images_count": len(anchor_names),
        "quality_rejected_count": 0,
        "selection_removed_count": 0,
        "images_path": "images",
        "transforms_path": "transforms.json",
        "colmap_model_path": "sparse/0",
    })
    _write_json(output_dir / "ingestion_results.json", output_result)

    # Validate the new input layout with the same schema/path checks as production.
    validated_result, validated_images, validated_transforms = load_ingestion_result(
        output_dir / "ingestion_results.json")
    assert validated_result["source_format"] in {"arcore", "arcore_app_certified"}
    assert validated_images == output_images
    assert validated_transforms == output_dir / "transforms.json"
    assert {path.name for path in _image_files(output_images)} == set(anchor_names)

    record = {
        "schema_version": 1,
        "baseline_workspace": str(baseline_dir),
        "split_manifest": str(split_manifest.resolve()),
        "split_name": split_name,
        "baseline_phase1_signature": dataset_split["phase1_signature"],
        "baseline_phase2_signature": dataset_split["phase2_signature"],
        "anchor_names": anchor_names,
        "heldout_target_names": target_names,
        "anchor_image_sha256": {name: _sha256(output_images / name) for name in anchor_names},
        "target_images_copied": False,
        "target_pose_metadata_copied": False,
        "baseline_phase2_depth_maps_copied": False,
    }
    _write_json(output_dir / "holdout_anchor_manifest.json", record)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--split", choices=["calibration", "blind_final"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    record = build_holdout_anchor_workspace(
        args.baseline_dir, args.split_manifest, args.split, args.output_dir)
    print(f"Built {args.split} anchor workspace with {len(record['anchor_names'])} images")
    print(f"Held out {len(record['heldout_target_names'])} target images")
    print(f"Output: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Score isolated recovery candidates against withheld COLMAP pose labels.

Run only after inference has finished. This evaluator is the only recovery
component that reads target COLMAP poses.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
REFINEMENT_DIR = BACKEND_DIR / "01_poses_refinment"
for _path in (str(BACKEND_DIR), str(REFINEMENT_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from colmap_diagnostics import parse_images_txt, rotation_delta_deg  # noqa: E402


def transform_c2w(c2w: np.ndarray, similarity: dict[str, Any]) -> np.ndarray:
    rotation = np.asarray(similarity["rotation"], dtype=np.float64)
    translation = np.asarray(similarity["translation"], dtype=np.float64)
    scale = float(similarity["scale"])
    pose = np.asarray(c2w, dtype=np.float64)
    aligned = np.eye(4, dtype=np.float64)
    aligned[:3, :3] = rotation @ pose[:3, :3]
    aligned[:3, 3] = scale * rotation @ pose[:3, 3] + translation
    return aligned


def evaluate_holdout(
    candidate_path: Path,
    reference_images_path: Path,
    split_path: Path,
    alignment_path: Path,
    split_name: str,
    scan_name: str,
) -> dict[str, Any]:
    candidates_data = json.loads(candidate_path.read_text(encoding="utf-8"))
    is_da3 = "queries" in candidates_data
    is_reconciliation = candidates_data.get("stage") == "isolated_pnp_da3_reconciliation"
    if is_da3:
        candidates = {row["image"]: row for row in candidates_data["queries"]}
    else:
        candidates = {row["image"]: row for row in candidates_data["candidates"]}
    reference = {Path(name).name: value for name, value in parse_images_txt(reference_images_path).items()}
    split = json.loads(split_path.read_text(encoding="utf-8"))[split_name]
    alignment = json.loads(alignment_path.read_text(encoding="utf-8"))["scans"][scan_name]
    similarity = alignment["source_world_to_reference_world_similarity"]

    blocks: dict[str, str] = {}
    if split_name == "calibration":
        for block in split["blocks"]:
            for name in block["target_names"]:
                blocks[name] = block["block_id"]
    elif split_name == "blind_final":
        for block in split["blocks"]:
            for name in block["target_names"]:
                blocks[name] = block["block_id"]
    targets = split["target_names"]
    rows = []
    for name in targets:
        candidate = candidates.get(name)
        reference_pose = reference.get(name)
        if reference_pose is None:
            raise ValueError(f"Held-out label missing from frozen model: {name}")
        row: dict[str, Any] = {
            "image": name,
            "block_id": blocks.get(name),
            "estimate_status": candidate.get("status") if candidate else "NO_RESULT",
        }
        if is_reconciliation:
            if candidate:
                row["method"] = candidate.get("method")
                row["reason"] = candidate.get("reason")
                row["candidate_is_unambiguous"] = candidate.get("status") == "ACCEPTED"
                row["requires_independent_geometry_check"] = False
            pose_reference = candidate.get("camera_to_world_reference") if candidate else None
            predicted = np.asarray(pose_reference, dtype=np.float64) if pose_reference is not None else None
        elif is_da3 and candidate:
            hypotheses = []
            for hypothesis in candidate.get("hypotheses", []):
                predicted_hypothesis = transform_c2w(
                    hypothesis["camera_to_world_anchor"], similarity)
                hypotheses.append({
                    "window_id": hypothesis["window_id"],
                    "center_error_m": float(np.linalg.norm(
                        predicted_hypothesis[:3, 3] - reference_pose["t_c2w"])),
                    "orientation_error_deg": rotation_delta_deg(
                        predicted_hypothesis[:3, :3], reference_pose["R_c2w"]),
                })
            row["hypothesis_errors"] = hypotheses
            row["candidate_is_unambiguous"] = candidate.get("status") in {
                "SINGLE_HYPOTHESIS", "CONSISTENT_HYPOTHESES"}
            row["requires_independent_geometry_check"] = row["candidate_is_unambiguous"]
            if hypotheses:
                chosen = candidate["hypotheses"][0]
                predicted = transform_c2w(chosen["camera_to_world_anchor"], similarity)
            else:
                predicted = None
        elif candidate and candidate.get("camera_to_world_anchor") is not None:
            predicted = transform_c2w(candidate["camera_to_world_anchor"], similarity)
            row["candidate_is_unambiguous"] = candidate.get("status") == "POSE_CANDIDATE"
            row["requires_independent_geometry_check"] = True
        else:
            predicted = None

        if predicted is not None:
            row.update({
                "center_error_m": float(np.linalg.norm(predicted[:3, 3] - reference_pose["t_c2w"])),
                "orientation_error_deg": rotation_delta_deg(predicted[:3, :3], reference_pose["R_c2w"]),
                "camera_to_world_reference": predicted.tolist(),
            })
            if not is_da3:
                row.update({
                    "pnp_inliers": candidate.get("num_ransac_inliers"),
                    "pnp_inlier_ratio": candidate.get("inlier_ratio"),
                    "median_reprojection_error_px": candidate.get("median_reprojection_error_px"),
                    "p95_reprojection_error_px": candidate.get("p95_reprojection_error_px"),
                    "occupied_4x4_image_cells": candidate.get("occupied_4x4_image_cells"),
                    "inlier_anchor_support": candidate.get("inlier_anchor_support"),
                    "inlier_3d_condition_ratio": candidate.get("inlier_3d_condition_ratio"),
                })
        else:
            row["reason"] = candidate.get("reason") if candidate else "no recovery result"
        rows.append(row)

    valid = [row for row in rows if "center_error_m" in row]
    center = np.asarray([row["center_error_m"] for row in valid], dtype=np.float64)
    orientation = np.asarray([row["orientation_error_deg"] for row in valid], dtype=np.float64)
    summary = {
        "split": split_name,
        "scan": scan_name,
        "candidate_stage": candidates_data.get("stage", "pose_candidates"),
        "targets": len(targets),
        "pose_candidates": len(valid),
        "unresolved_or_missing": len(targets) - len(valid),
        "unambiguous_candidates_requiring_independent_check": sum(
            row.get("candidate_is_unambiguous", False)
            and row.get("requires_independent_geometry_check", False)
            for row in valid),
        "center_error_m": _percentiles(center),
        "orientation_error_deg": _percentiles(orientation),
        "within_2cm_and_2deg": int(np.sum((center <= 0.02) & (orientation <= 2.0))),
        "within_5cm_and_5deg": int(np.sum((center <= 0.05) & (orientation <= 5.0))),
    }
    return {
        "schema_version": 1,
        "evaluation_only_reads_withheld_colmap_poses": True,
        "candidate_file": str(candidate_path.resolve()),
        "reference_labels_file": str(reference_images_path.resolve()),
        "summary": summary,
        "per_target": rows,
    }


def _percentiles(values: np.ndarray) -> dict[str, float | None]:
    if not len(values):
        return {f"p{percentile}": None for percentile in (50, 90, 95, 100)}
    return {
        f"p{percentile}": float(np.percentile(values, percentile))
        for percentile in (50, 90, 95, 100)
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--reference-images", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--alignment-file", type=Path, required=True)
    parser.add_argument("--split", choices=["calibration", "blind_final"], required=True)
    parser.add_argument("--scan", choices=["scan_5", "scan_0"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate_holdout(
        args.candidates,
        args.reference_images,
        args.split_file,
        args.alignment_file,
        args.split,
        args.scan,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import json

import numpy as np

import evaluate_recovery_holdout as evaluator


def test_reconciled_reference_pose_is_scored_without_applying_alignment_twice(tmp_path, monkeypatch):
    pose = np.eye(4)
    candidate_path = tmp_path / "reconciliation.json"
    candidate_path.write_text(json.dumps({
        "stage": "isolated_pnp_da3_reconciliation",
        "candidates": [{
            "image": "frame_00015.jpg",
            "status": "ACCEPTED",
            "method": "lightglue_pnp",
            "reason": "passes independent gate",
            "camera_to_world_reference": pose.tolist(),
        }],
    }))
    split_path = tmp_path / "splits.json"
    split_path.write_text(json.dumps({"blind_final": {
        "target_names": ["frame_00015.jpg"],
        "blocks": [],
    }}))
    alignment_path = tmp_path / "alignment.json"
    alignment_path.write_text(json.dumps({"scans": {"scan_0": {
        "source_world_to_reference_world_similarity": {
            "scale": 2.0,
            "rotation": (np.eye(3)).tolist(),
            "translation": [10.0, 0.0, 0.0],
        },
    }}}))
    monkeypatch.setattr(evaluator, "parse_images_txt", lambda _: {
        "frame_00015.jpg": {"R_c2w": np.eye(3), "t_c2w": np.zeros(3)},
    })

    result = evaluator.evaluate_holdout(
        candidate_path,
        tmp_path / "reference_images.txt",
        split_path,
        alignment_path,
        "blind_final",
        "scan_0",
    )

    assert result["summary"]["candidate_stage"] == "isolated_pnp_da3_reconciliation"
    assert result["summary"]["pose_candidates"] == 1
    assert result["summary"]["within_2cm_and_2deg"] == 1
    assert result["summary"]["unambiguous_candidates_requiring_independent_check"] == 0
    assert result["per_target"][0]["center_error_m"] == 0.0

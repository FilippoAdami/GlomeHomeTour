from pathlib import Path
import json
import sys

import pytest
backend = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(backend))
from Utilities.pipeline_paths import bootstrap
bootstrap()
import export_keyframes
import step_colmap


def test_colmap_subprocess_preserves_path_and_sets_qt_platform(monkeypatch):
    monkeypatch.setenv("PATH", "/custom/colmap/bin")
    captured = {}

    def fake_run(command, *, check, env):
        captured.update(command=command, check=check, env=env)

    monkeypatch.setattr(step_colmap.subprocess, "run", fake_run)

    step_colmap._run_colmap(["colmap", "help"])

    assert captured["env"]["PATH"] == "/custom/colmap/bin"
    assert captured["env"]["QT_QPA_PLATFORM"] == "xcb"
    assert captured["check"] is True


def test_mapper_uses_only_images_in_the_feature_database(tmp_path, monkeypatch):
    monkeypatch.setenv("COLMAP_FEATURE_EXTRACTION_USE_GPU", "0")
    monkeypatch.setenv("COLMAP_FEATURE_MATCHING_TYPE", "SIFT_LIGHTGLUE")
    monkeypatch.setenv("COLMAP_FEATURE_MATCHING_USE_GPU", "0")
    images = tmp_path / "images"
    images.mkdir()
    frame = images / "frame.jpg"
    frame.touch()
    work = tmp_path / "work"
    work.mkdir()
    commands = []

    def fake_run_colmap(command):
        commands.append(command)
        if command[1] == "mapper":
            output = Path(command[command.index("--output_path") + 1])
            assert output.is_dir()
            (output / "0").mkdir()

    def fake_write_model_text(_model_path, output_path):
        output_path.mkdir(parents=True)
        (output_path / "images.txt").write_text(
            "1 1 0 0 0 0 0 0 1 frame.jpg\n\n", encoding="utf-8")

    monkeypatch.setattr(step_colmap, "_run_colmap", fake_run_colmap)
    monkeypatch.setattr(step_colmap, "write_model_text", fake_write_model_text)

    result, low_sift = step_colmap.run_image_only_colmap(
        images, [frame], work, "sequential", camera_params=(1411.5, 546.75, 967.19))

    mapper = next(command for command in commands if command[1] == "mapper")
    extractor = next(command for command in commands if command[1] == "feature_extractor")
    matcher = next(command for command in commands if command[1] == "sequential_matcher")
    assert extractor[extractor.index("--FeatureExtraction.use_gpu") + 1] == "0"
    assert matcher[matcher.index("--FeatureMatching.type") + 1] == "SIFT_LIGHTGLUE"
    assert matcher[matcher.index("--FeatureMatching.guided_matching") + 1] == "0"
    assert matcher[matcher.index("--FeatureMatching.use_gpu") + 1] == "0"
    assert extractor[extractor.index("--ImageReader.camera_params") + 1] == "1411.5,546.75,967.19"
    assert "--image_list_path" not in mapper
    assert result == work / "text_models" / "0"
    assert low_sift == set()


def test_default_feature_matcher_uses_lightglue_on_cpu(monkeypatch):
    monkeypatch.delenv("COLMAP_FEATURE_MATCHING_TYPE", raising=False)
    monkeypatch.delenv("COLMAP_FEATURE_MATCHING_USE_GPU", raising=False)

    args = step_colmap._feature_matching_args()

    assert args[args.index("--FeatureMatching.type") + 1] == "SIFT_LIGHTGLUE"
    assert args[args.index("--FeatureMatching.guided_matching") + 1] == "0"
    assert args[args.index("--FeatureMatching.use_gpu") + 1] == "0"


def test_feature_matcher_can_force_cpu(monkeypatch):
    monkeypatch.setenv("COLMAP_FEATURE_MATCHING_TYPE", "SIFT_LIGHTGLUE")
    monkeypatch.setenv("COLMAP_FEATURE_MATCHING_USE_GPU", "0")

    args = step_colmap._feature_matching_args()

    assert args[args.index("--FeatureMatching.type") + 1] == "SIFT_LIGHTGLUE"
    assert args[args.index("--FeatureMatching.use_gpu") + 1] == "0"


def test_scene_passes_recorded_intrinsics_to_colmap(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    (images / "frame.jpg").touch()
    transforms = tmp_path / "transforms.json"
    transforms.write_text(json.dumps({
        "fl_x": 1400, "fl_y": 1420, "cx": 540, "cy": 960, "w": 1080, "h": 1920,
        "frames": [{"file_path": "images/frame.jpg"}],
    }))
    monkeypatch.setattr(step_colmap, "load_ingestion_result", lambda _: (
        {"source_format": "arcore"}, images, transforms))
    captured = {}

    def capture(*args, **kwargs):
        captured.update(kwargs)
        raise RuntimeError("captured")

    monkeypatch.setattr(step_colmap, "run_image_only_colmap", capture)
    with pytest.raises(RuntimeError, match="captured"):
        step_colmap.process_scene(tmp_path, tmp_path / "result.json", tmp_path, "spatial", None)
    assert captured["camera_params"] == (1410, 540, 960)

    invalid = json.loads(transforms.read_text())
    invalid["fl_x"] = 0
    transforms.write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match="Invalid camera intrinsics"):
        step_colmap.process_scene(tmp_path, tmp_path / "result.json", tmp_path, "spatial", None)



def test_model_pruning_preserves_colmap_path(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "/custom/colmap/bin")
    sparse = tmp_path / "sparse"
    sparse.mkdir()
    (sparse / "images.txt").write_text(
        "1 1 0 0 0 0 0 0 1 frame.jpg\n\n", encoding="utf-8")
    captured = []

    def fake_run(command, *, check, stdout, env):
        captured.append((command, check, env))

    monkeypatch.setattr(export_keyframes.subprocess, "run", fake_run)

    export_keyframes.prune_model(str(sparse), {"frame.jpg"})

    assert len(captured) == 2
    assert all(env["PATH"] == "/custom/colmap/bin" for _, _, env in captured)
    assert all(env["QT_QPA_PLATFORM"] == "xcb" for _, _, env in captured)

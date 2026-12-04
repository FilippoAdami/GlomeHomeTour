#!/usr/bin/env python3
"""The one entry point: a compressed capture in, full Stages 00-08 scene and artifacts out.

    .venv/bin/python run_pipeline.py scenes/Bedroom3.zip

Every step is also a standalone script; this sequences them, tees stdout/stderr
incrementally into ``<workspace>/pipeline_log.txt`` and
``<workspace>/pipeline_logs/<step>.log``, and refreshes
``<workspace>/pipeline_stats.json`` and ``<workspace>/pipeline_summary.txt``
after every step.

Resuming is the default: each step records itself in ``pipeline_stats.json`` and
skips if its outputs are already present. ``--force`` re-runs a step; stages
with discard folders restore their saved frames first, while COLMAP reruns from
the images currently present in each scan.

    --from-step colmap      start there, skip everything earlier
    --to-step alignment     stop after alignment
    --only-step depth       run exactly one step
    --force                 re-run even if already complete
    --keep-workspace        do not delete current_scene/ on success
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import importlib.util
import json
import logging
import sys
import time
import traceback
from pathlib import Path
from typing import Any

_backend_dir = Path(__file__).resolve().parent
if str(_backend_dir) not in sys.path:
    sys.path.insert(0, str(_backend_dir))
from Utilities.pipeline_paths import bootstrap

bootstrap()

from Utilities.pipeline_step import read_pipeline_stats, update_pipeline_stats

DEFAULT_WORKSPACE = _backend_dir / "current_scene"
DEFAULT_SCENE_NAME = "Bedroom3"
DEFAULT_SOURCE = f"scenes/{DEFAULT_SCENE_NAME}.zip"
if not Path(DEFAULT_SOURCE).exists() and Path("scenes/Bedroom2.zip").exists():
    DEFAULT_SOURCE = "scenes/Bedroom2.zip"

# (state name, module path) in execution order.
STEPS: tuple[tuple[str, str], ...] = (
    ("extract", "Utilities/step_extract.py"),
    ("panoptic2d", "05_semantic_segmentation/step_panoptic2d.py"),
    ("colmap", "01_poses_refinment/step_colmap.py"),
    ("depth", "02_depth_estimation/step_depth.py"),
    ("train", "03_FastGS_DNSplatter/step_train.py"),
    ("mesh", "04_3DGS_to_mesh/step_mesh.py"),
    ("segmentation", "05_semantic_segmentation/step_segmentation.py"),
    ("mesh_elaboration", "06_mesh_elaboration/run_phase06.py"),
    ("alignment", "07_alignment/step_alignment.py"),
    ("floor_plans", "08_artifacts_generation/generate_floor_plans.py"),
    ("best_views", "08_artifacts_generation/extract_best_views.py"),
    ("pictures_360", "08_artifacts_generation/generate_360_pictures.py"),
    ("interactive_viewer", "08_artifacts_generation/generate_interactive_viewer.py"),
    ("cinematic_flythrough", "08_artifacts_generation/generate_cinematic_flythrough.py"),
    ("possible_views", "08_artifacts_generation/generate_possible_views.py"),
)
STEP_NAMES = [name for name, _ in STEPS]

STAGE08_MANIFESTS: dict[str, str] = {
    "floor_plans": "artifacts/Generate Floor Plans/generate_floor_plans_manifest.json",
    "best_views": "artifacts/Extract Best Views/extract_best_views_manifest.json",
    "pictures_360": "artifacts/Generate 360 Pictures/generate_360_pictures_manifest.json",
    "interactive_viewer": "artifacts/Generate Interactive Viewer/generate_interactive_viewer_manifest.json",
    "cinematic_flythrough": "artifacts/Generate Cinematic Flythrough/generate_cinematic_flythrough_manifest.json",
    "possible_views": "artifacts/Generate Possible Views/generate_possible_views_manifest.json",
}
STAGE08_INPUT_STEPS = {
    "pictures_360": ("floor_plans",),
    "interactive_viewer": ("floor_plans", "best_views", "pictures_360"),
    "cinematic_flythrough": ("floor_plans", "pictures_360", "interactive_viewer"),
    "possible_views": ("floor_plans",),
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class _TeeStream:
    """Mirror writes across console, master pipeline log, and per-step log."""

    def __init__(self, primary, *mirrors):
        self._primary = primary
        self._streams = (primary, *mirrors)

    def write(self, data: str) -> int:
        for stream in self._streams:
            stream.write(data)
        for stream in self._streams[1:]:
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self._streams:
            stream.flush()

    def isatty(self) -> bool:
        return bool(getattr(self._primary, "isatty", lambda: False)())

    def fileno(self) -> int:
        return self._primary.fileno()

    @property
    def encoding(self) -> str:
        return getattr(self._primary, "encoding", "utf-8")

    @property
    def errors(self) -> str | None:
        return getattr(self._primary, "errors", None)


@contextmanager
def _capture_step_logs(master_log, step_log):
    """Redirect stdout, stderr, and existing logging StreamHandlers to tee streams."""
    orig_stdout = sys.stdout
    orig_stderr = sys.stderr
    tee_out = _TeeStream(orig_stdout, master_log, step_log)
    tee_err = _TeeStream(orig_stderr, master_log, step_log)

    retargeted: list[tuple[logging.StreamHandler, Any]] = []
    seen_handlers: set[int] = set()
    loggers: list[logging.Logger] = [logging.getLogger()]
    for obj in logging.Logger.manager.loggerDict.values():
        if isinstance(obj, logging.Logger):
            loggers.append(obj)
    for logger in loggers:
        for handler in logger.handlers:
            if id(handler) in seen_handlers:
                continue
            seen_handlers.add(id(handler))
            if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
                if handler.stream is orig_stdout:
                    retargeted.append((handler, orig_stdout))
                    handler.stream = tee_out
                elif handler.stream is orig_stderr:
                    retargeted.append((handler, orig_stderr))
                    handler.stream = tee_err

    sys.stdout = tee_out
    sys.stderr = tee_err
    try:
        yield
    finally:
        for handler, orig_stream in retargeted:
            handler.stream = orig_stream
        current_loggers: list[logging.Logger] = [logging.getLogger()]
        for obj in logging.Logger.manager.loggerDict.values():
            if isinstance(obj, logging.Logger):
                current_loggers.append(obj)
        for logger in current_loggers:
            for handler in logger.handlers:
                if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
                    if handler.stream is tee_out:
                        handler.stream = orig_stdout
                    elif handler.stream is tee_err:
                        handler.stream = orig_stderr
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        master_log.flush()
        step_log.flush()


def _load(module_path: str):
    """Import a step by file path, isolating stage-local modules across stages."""
    path = (_backend_dir / module_path).resolve()
    stage_dir = path.parent
    stage_dir_str = str(stage_dir)
    if stage_dir_str in sys.path:
        sys.path.remove(stage_dir_str)
    sys.path.insert(0, stage_dir_str)

    for sibling in stage_dir.glob("*.py"):
        if sibling.name == "__init__.py":
            continue
        existing = sys.modules.get(sibling.stem)
        if existing is None:
            continue
        existing_file = getattr(existing, "__file__", None)
        if existing_file is None or Path(existing_file).resolve().parent != stage_dir:
            del sys.modules[sibling.stem]

    mod_name = path.stem
    existing = sys.modules.get(mod_name)
    if existing is not None:
        existing_file = getattr(existing, "__file__", None)
        if existing_file is not None and Path(existing_file).resolve() == path:
            return existing
        del sys.modules[mod_name]

    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def _build_step_args(name: str, args: argparse.Namespace, workspace: Path) -> list[str]:
    """Construct CLI arguments for each pipeline step."""
    if name == "extract":
        step_args = [args.source, "--workspace", str(workspace)]
        if args.force:
            step_args.append("--force")
        return step_args
    if name in (
        "panoptic2d",
        "colmap",
        "depth",
        "train",
        "mesh",
        "segmentation",
        "mesh_elaboration",
        "alignment",
    ):
        step_args = ["--workspace", str(workspace)]
        if args.force:
            step_args.append("--force")
        return step_args
    if name in ("floor_plans", "best_views", "pictures_360", "possible_views"):
        return ["--alignment-dir", str(workspace / "multi_room_alignment")]
    if name == "interactive_viewer":
        return ["--scene-dir", str(workspace)]
    if name == "cinematic_flythrough":
        return ["--scene-dir", str(workspace), "--mode", "both", "--overwrite"]
    raise ValueError(f"Unknown pipeline step: {name}")


def _stage08_is_done(workspace: Path, name: str) -> bool:
    manifest_rel = STAGE08_MANIFESTS[name]
    manifest_path = workspace / manifest_rel
    recorded = read_pipeline_stats(workspace).get(name)
    if not isinstance(recorded, dict) or recorded.get("exit_code", 0) != 0:
        return False
    try:
        published = manifest_path.stat().st_mtime_ns
        inputs = [workspace / "multi_room_alignment/stats/aligned_scans_transforms.json"]
        inputs.extend(workspace / STAGE08_MANIFESTS[step] for step in STAGE08_INPUT_STEPS.get(name, ()))
        if any(path.is_file() and path.stat().st_mtime_ns > published for path in inputs):
            return False
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    if data.get("macro_step_status") == "partial":
        if name == "pictures_360" and data.get("coverage_only_limited") is True:
            try:
                floors = [floor for scan in data["scans"] for floor in scan["floors"]]
                for floor in floors:
                    directory = manifest_path.parent / floor["scan_id"] / floor["floor_level_name"]
                    count = floor["point_count"]
                    if count < 1 or not (directory / "selected_points.json").is_file() or not all(
                        (directory / f"panorama_{i:03d}_{kind}.jpg").is_file()
                        for i in range(1, count + 1)
                        for kind in ("mesh", "gaussian")
                    ):
                        return False
            except (KeyError, OSError, TypeError, ValueError):
                return False
            return bool(floors)
        if name == "interactive_viewer":
            return (data.get("omitted_products") == [{"product": "panoramas", "reason": "Upstream output is partial"}]
                    and _stage08_is_done(workspace, "pictures_360"))
        if name == "cinematic_flythrough" and data.get("edited_tour"):
            return all((manifest_path.parent / f"final/{kind}.mp4").is_file() for kind in ("mesh", "gaussian"))
    if "macro_step_status" in data:
        return data.get("macro_step_status") == "complete"
    return True


def _extract_stage08_metrics(name: str, manifest_path: Path) -> dict[str, Any]:
    metrics: dict[str, Any] = {"manifest_path": str(manifest_path)}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return metrics
    if not isinstance(data, dict):
        return metrics
    for key in (
        "macro_step_status",
        "counts",
        "camera_count",
        "floor_count",
        "point_count",
        "total_wall_seconds",
        "total_duration_seconds",
        "elapsed_seconds",
    ):
        if key in data:
            metrics[key] = data[key]
    if name == "possible_views" and isinstance(data.get("selected_pose_ids"), list):
        metrics["selected_pose_count"] = len(data["selected_pose_ids"])
    return metrics


def format_stats_summary(workspace: Path, order: list[str]) -> str:
    """Format high-level pipeline_stats.json summary text."""
    stats = read_pipeline_stats(workspace)
    lines = ["=" * 70, " PIPELINE STATS SUMMARY", "=" * 70, f"Workspace: {workspace}", ""]
    total_recorded = 0.0
    for name in order:
        entry = stats.get(name)
        if entry:
            step_time = float(entry.get("total_time", 0) or 0)
            total_recorded += step_time
            status = entry.get("status")
            suffix = f" | status: {status}" if status in ("partial", "failed") else ""
            lines.append(
                f"{name:<22} total_time: {step_time:>7.2f}s | "
                f"frames: {entry.get('frames_processed', 0):>4} | "
                f"time_per_frame: {entry.get('time_per_frame', 0):>8.4f}s{suffix}"
            )
        else:
            lines.append(f"{name:<22} (not run)")

    lines += ["", f"Total recorded time: {total_recorded:.2f}s ({total_recorded / 60:.2f} min)", "=" * 70]
    return "\n".join(lines)


def write_stats_summary(workspace: Path, order: list[str] | None = None) -> Path:
    """Write <workspace>/pipeline_summary.txt incrementally after each step."""
    summary_path = workspace / "pipeline_summary.txt"
    summary_text = format_stats_summary(workspace, order or STEP_NAMES)
    summary_path.write_text(summary_text + "\n", encoding="utf-8")
    return summary_path


def print_stats_summary(workspace: Path, order: list[str]) -> None:
    """Print high-level pipeline_stats.json summary to stdout."""
    print(format_stats_summary(workspace, order))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", nargs="?", default=DEFAULT_SOURCE,
                        help=f"Capture .zip or extracted directory (default: {DEFAULT_SOURCE})")
    parser.add_argument("--workspace", default=str(DEFAULT_WORKSPACE))
    parser.add_argument("--from-step", choices=STEP_NAMES)
    parser.add_argument("--to-step", choices=STEP_NAMES)
    parser.add_argument("--only-step", choices=STEP_NAMES)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--keep-workspace", action="store_true")
    args = parser.parse_args(argv)

    workspace = Path(args.workspace)

    if args.only_step:
        selected = [args.only_step]
    else:
        start = STEP_NAMES.index(args.from_step) if args.from_step else 0
        end = STEP_NAMES.index(args.to_step) + 1 if args.to_step else len(STEP_NAMES)
        selected = STEP_NAMES[start:end]

    if "extract" in selected and not args.source:
        parser.error("source is required when running the extract step "
                     "(use --from-step/--only-step to skip it)")

    workspace.mkdir(parents=True, exist_ok=True)
    logs_dir = workspace / "pipeline_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    master_log_path = workspace / "pipeline_log.txt"

    print(f"Steps: {' -> '.join(selected)}")
    t0 = time.perf_counter()
    artifact_failures = {}
    partial_artifacts = []

    with master_log_path.open("a", encoding="utf-8") as master_log:
        master_log.write(
            f"\n{'=' * 70}\n"
            f"=== PIPELINE RUN START {_utc_now()} | workspace={workspace.resolve()} | "
            f"steps={' -> '.join(selected)} | force={args.force} ===\n"
            f"{'=' * 70}\n"
        )
        master_log.flush()

        for name, module_path in STEPS:
            if name not in selected:
                continue

            if name in STAGE08_MANIFESTS and not args.force and _stage08_is_done(workspace, name):
                if read_pipeline_stats(workspace).get(name, {}).get("status") == "partial":
                    partial_artifacts.append(name)
                skip_msg = f"[{_utc_now()}] Step '{name}' already completed and verified. Skipping (use --force to re-run)."
                print(skip_msg)
                master_log.write(skip_msg + "\n")
                master_log.flush()
                write_stats_summary(workspace, STEP_NAMES)
                continue

            step_args = _build_step_args(name, args, workspace)
            step_log_path = logs_dir / f"{name}.log"
            step_t0 = time.perf_counter()
            rc = 0
            manifest_path = workspace / STAGE08_MANIFESTS[name] if name in STAGE08_MANIFESTS else None
            previous_manifest = manifest_path.stat().st_mtime_ns if manifest_path and manifest_path.is_file() else None

            with step_log_path.open("w", encoding="utf-8") as step_log:
                with _capture_step_logs(master_log, step_log):
                    print(f"\n=== [{_utc_now()}] START STEP: {name} ===")
                    try:
                        ret = _load(module_path).main(step_args)
                        rc = 0 if ret is None else int(ret)
                    except SystemExit as exc:
                        if exc.code in (None, 0):
                            rc = 0
                        elif isinstance(exc.code, int):
                            rc = exc.code
                        else:
                            print(exc.code, file=sys.stderr)
                            rc = 1
                    except Exception:
                        traceback.print_exc()
                        rc = 1

                    step_elapsed = time.perf_counter() - step_t0
                    if manifest_path is not None:
                        published = manifest_path.is_file() and manifest_path.stat().st_mtime_ns != previous_manifest
                        metrics = _extract_stage08_metrics(name, manifest_path) if published or rc == 0 else {}
                        if metrics.get("macro_step_status") == "partial":
                            partial_artifacts.append(name)
                        metrics.update(exit_code=rc, status="failed" if rc else metrics.get("macro_step_status", "complete"))
                        update_pipeline_stats(workspace, name, total_time=step_elapsed, frames_processed=0,
                                              extra_metrics=metrics)
                    elif rc == 0 and name not in read_pipeline_stats(workspace):
                        update_pipeline_stats(
                            workspace,
                            name,
                            total_time=step_elapsed,
                            frames_processed=0,
                        )

                    print(
                        f"=== [{_utc_now()}] FINISH STEP: {name} | rc={rc} | "
                        f"elapsed={step_elapsed:.2f}s ==="
                    )

            write_stats_summary(workspace, STEP_NAMES)
            gc.collect()
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()

            if rc != 0:
                if name in STAGE08_MANIFESTS and len(selected) > 1:
                    artifact_failures[name] = rc
                    warning = f"Artifact step '{name}' returned {rc}. Continuing with the remaining Phase 08 steps."
                    print(warning)
                    master_log.write(warning + "\n")
                    master_log.flush()
                    continue
                err_msg = (
                    f"\nStep '{name}' returned {rc}; stopping. "
                    f"The workspace is intact at {workspace} -- inspect the console error, "
                    f"pipeline_log.txt, pipeline_logs/{name}.log, pipeline_stats.json, "
                    f"and the affected scan outputs, then re-run to resume."
                )
                print(err_msg)
                master_log.write(err_msg + "\n")
                master_log.flush()
                print_stats_summary(workspace, selected)
                return rc

        total = time.perf_counter() - t0
        outcome = "COMPLETE"
        if artifact_failures:
            outcome += " WITH ARTIFACT FAILURES"
        elif partial_artifacts:
            outcome += " WITH PARTIAL ARTIFACTS"
        master_log.write(f"\n=== PIPELINE RUN {outcome} {_utc_now()} | elapsed={total / 60:.2f} min ===\n")
        master_log.flush()

    write_stats_summary(workspace, STEP_NAMES)
    print(f"\nPipeline finished in {total / 60:.1f} min")
    print_stats_summary(workspace, selected)
    if partial_artifacts:
        print(f"Phase 08 steps with partial outputs: {', '.join(partial_artifacts)}. See {logs_dir}.")
    if artifact_failures:
        print(f"Phase 08 steps to retry: {', '.join(artifact_failures)}. See {logs_dir}.")
        return next(iter(artifact_failures.values()))

    ran_everything = selected == STEP_NAMES
    if ran_everything and not partial_artifacts and not args.keep_workspace:
        print(f"\nAll steps succeeded. current_scene/ holds the only copy of the "
              f"trained scene; copy it out, then delete {workspace} by hand.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""The one entry point: a compressed capture in, a trained FastGS scene and mesh out.

    .venv/bin/python run_pipeline.py scenes/Bedroom3.zip

Every step is also a standalone script; this only sequences them and summarises.
Steps run **in-process** (imported and called), so a failure raises here with a
real traceback instead of an exit code.

Most steps move rejected frames into a discard folder. The COLMAP phase removes
unregistered and low-feature images in place and prunes each scan's model to
match; those images are not restored by ``--force``. Other stage outputs remain
available for resume. ``current_scene/`` is removed only after a fully
successful run, and ``--keep-workspace`` keeps even that.

Resuming is the default: each step records itself in ``pipeline_stats.json`` and
skips if its outputs are already present. ``--force`` re-runs a step; stages
with discard folders restore their saved frames first, while COLMAP reruns from
the images currently present in each scan.

    --from-step colmap      start there, skip everything earlier
    --only-step depth       run exactly one step
    --force                 re-run even if already complete
    --keep-workspace        do not delete current_scene/ on success
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

_backend_dir = Path(__file__).resolve().parent
if str(_backend_dir) not in sys.path:
    sys.path.insert(0, str(_backend_dir))
from Utilities.pipeline_paths import bootstrap

bootstrap()

from Utilities.pipeline_step import read_pipeline_stats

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
    ("floorplan", "05_floor_plan/step_floorplan.py"),
    ("segmentation", "05_semantic_segmentation/step_segmentation.py"),
)
STEP_NAMES = [name for name, _ in STEPS]


def _load(module_path: str):
    """Import a step by file path -- the numbered stage folders are not packages."""
    path = _backend_dir / module_path
    mod_name = path.stem
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def print_stats_summary(workspace: Path, order: list[str]) -> None:
    """Print high-level pipeline_stats.json summary to stdout."""
    stats = read_pipeline_stats(workspace)
    lines = ["=" * 70, " PIPELINE STATS SUMMARY", "=" * 70, f"Workspace: {workspace}", ""]

    for name in order:
        entry = stats.get(name)
        if entry:
            lines.append(f"{name:<16} total_time: {entry.get('total_time', 0):>7.2f}s | "
                         f"frames: {entry.get('frames_processed', 0):>4} | "
                         f"time_per_frame: {entry.get('time_per_frame', 0):>8.4f}s")
        else:
            lines.append(f"{name:<16} (not run)")

    lines += ["", "=" * 70]
    print("\n".join(lines))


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

    print(f"Steps: {' -> '.join(selected)}")
    t0 = time.perf_counter()

    for name, module_path in STEPS:
        if name not in selected:
            continue
        step_args = [args.source] if name == "extract" else []
        step_args += ["--workspace", str(workspace)]
        if args.force:
            step_args.append("--force")

        rc = _load(module_path).main(step_args)
        if rc != 0:
            print(f"\nStep '{name}' returned {rc}; stopping. "
                  f"The workspace is intact at {workspace} -- inspect the console error, "
                  f"pipeline_stats.json, and the affected scan outputs, then re-run to resume.")
            print_stats_summary(workspace, selected)
            return rc

    total = time.perf_counter() - t0
    print(f"\nPipeline finished in {total / 60:.1f} min")
    print_stats_summary(workspace, selected)

    ran_everything = selected == STEP_NAMES
    if ran_everything and not args.keep_workspace:
        print(f"\nAll steps succeeded. current_scene/ holds the only copy of the "
              f"trained scene; copy it out, then delete {workspace} by hand.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Fingerprint the reusable, pre-publication portion of Phase 07."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import stat

from scan_loader import discover_scan_directories


CHECKPOINT_VERSION = 1
STAGE = Path(__file__).resolve().parent
PREPARATION_MODULES = (
    "scan_loader.py", "door_alignment_engine.py", "passage_alignment.py",
    "coplanar_planes_engine.py", "multi_asset_synchronizer.py", "single_scan_synchronizer.py",
    "object_alignment_geometry.py", "temporary_alternative_pipeline/contour_outlier_geometry.py",
    "temporary_alternative_pipeline/detect_outside_contact_contours.py",
    "temporary_alternative_pipeline/fit_contours_inside_regularized_mesh.py",
    "temporary_object_contact_contours/align_contours_to_regularized_planes.py",
    "temporary_object_contact_contours/detect_large_outside_surface_patches.py",
    "temporary_object_contact_contours/discover_contact_contours.py",
)
SCAN_INPUTS = (
    "mesh.ply", "trajectory.csv", "transforms.json", "pipeline_stats.json",
    ".raw_unaligned", "gaussian_splat", "sparse", "mesh_elaboration",
    "segmentation/mesh_segmented.ply", "segmentation/segmentation.json",
    "segmentation/instances_summary.csv", "segmentation/triangle_class_labels.npy",
    "segmentation/valid_class_associations.json",
    "segmentation/non_structural_similarity/valid_class_associations.json",
    "segmentation/non_structural_similarity/valid_instance_associations.json",
    "segmentation/non_structural_similarity/fixed_class_object_copies.json",
    "segmentation/3d_masks", "segmentation/Instances PLYs",
    "objects_alignment/aligned_instances/manifest.json",
)
PREPARED_OUTPUTS = (
    "aligned_objects.ply", "aligned_regularized_meshes.ply", "aligned_sealed_meshes.ply",
    "aligned_sealed_gaussians.ply", "objects", "scans", "outside_contact_contours", "contour_inside_fit",
    "stats/aligned_objects_manifest.json", "stats/aligned_scans_transforms.json",
    "stats/multi_room_alignment_report.json",
)


def _fingerprint(paths: list[Path]) -> str:
    """Bind large assets to their local file identities and hash small metadata and code."""
    digest = hashlib.sha256()

    def record(path: Path, ancestors: frozenset[tuple[int, int]]) -> None:
        digest.update(json.dumps(str(path)).encode() + b"\n")
        try:
            info = path.stat()
        except FileNotFoundError:
            digest.update(b"missing\n")
            return
        identity = (info.st_dev, info.st_ino)
        if stat.S_ISDIR(info.st_mode):
            if identity in ancestors:
                raise ValueError(f"Cyclic asset directory: {path}")
            for child in sorted(path.iterdir()):
                record(child, ancestors | {identity})
        elif stat.S_ISREG(info.st_mode):
            digest.update(repr((identity, info.st_size, info.st_mtime_ns, info.st_ctime_ns)).encode() + b"\n")
            if path.suffix in {".json", ".py", ".csv", ".txt"}:
                with path.open("rb") as stream:
                    digest.update(hashlib.file_digest(stream, "sha256").digest())
        else:
            raise ValueError(f"Unsupported checkpoint asset: {path}")

    for path in sorted(set(paths)):
        record(path, frozenset())
    return digest.hexdigest()


def preparation_inputs(workspace: Path, topology_path: Path) -> str:
    paths = [topology_path, workspace / "aligned_scans_transforms.json"]
    paths.extend(scan / name for scan in discover_scan_directories(workspace) for name in SCAN_INPUTS)
    paths.extend(STAGE / name for name in PREPARATION_MODULES)
    return _fingerprint(paths)


def prepared_outputs(output_dir: Path) -> str:
    return _fingerprint([output_dir / name for name in PREPARED_OUTPUTS])

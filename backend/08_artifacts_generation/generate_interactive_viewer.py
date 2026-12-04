#!/usr/bin/env python3
"""Build a self-contained local tour and static comparison images from Phase 08 outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont

from generate_floor_level_meshes import _read_mesh
from generate_floorplan_measurements import (
    _render_svg_png,
    _flip_measurements_vertically,
    _write_measurement_overlay_png,
)

STAGE = Path(__file__).resolve().parent
DEFAULT_SCENE = STAGE.parent / "current_scene"
STYLES = ("realistic", "objects", "regularized")
LOG = logging.getLogger("interactive_viewer")


def load_json(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Required viewer input missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def projection_grid(row):
    w, h = row["resolution_px"]
    if w != h or w <= 0:
        raise ValueError("Expected a square floor projection")
    lo, hi, size = row["mesh_bounds_min_xyz"], row["mesh_bounds_max_xyz"], row["pixel_size_m"]
    if not math.isfinite(size) or size <= 0:
        raise ValueError("Invalid projection pixel size")
    return {"x_min": (lo[0] + hi[0] - w * size) / 2,
            "z_max": (lo[2] + hi[2] + h * size) / 2, "size": size, "width": w, "height": h}


def project(position, grid):
    return [(position[0] - grid["x_min"]) / grid["size"],
            grid["height"] - (grid["z_max"] - position[2]) / grid["size"]]


def _flip_floorplan_vertically(image: Image.Image) -> Image.Image:
    return image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)


def photo_direction(camera):
    matrix = np.asarray(camera["camera_to_world"], dtype=float)
    intrinsic = np.asarray(camera["intrinsics"], dtype=float)
    if matrix.shape != (4, 4) or intrinsic.shape != (3, 3) or not np.isfinite(matrix).all() or intrinsic[0, 0] <= 0:
        raise ValueError("Invalid camera pose or intrinsics")
    forward = matrix[:3, 2]
    if np.linalg.norm(forward[[0, 2]]) < 1e-6:
        raise ValueError("Camera points vertically; horizontal direction is undefined")
    # Principal point may be off-center: project both calibrated horizontal edge rays.
    rays = [matrix[:3, :3] @ np.array([(x - intrinsic[0, 2]) / intrinsic[0, 0], 0, 1]) for x in (0, camera["width"])]
    angles = [math.atan2(ray[2], ray[0]) for ray in rays]
    yaw = math.atan2(forward[2], forward[0])
    delta = [(a - yaw + math.pi) % (2 * math.pi) - math.pi for a in angles]
    return yaw, delta


def floor_geometry(records, alignment):
    triangles = []
    for record in records:
        v, f, _ = _read_mesh(alignment / record["source_mesh"])
        plane = np.asarray(record["plane_equation"], dtype=float)
        norm = np.linalg.norm(plane[:3])
        if not norm:
            raise ValueError(f"Invalid floor plane: {record['plane_id']}")
        n, d = plane[:3] / norm, plane[3] / norm
        tri = v[f]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        lengths = np.linalg.norm(cross, axis=1)
        good = (np.abs(cross @ n) / np.maximum(lengths, 1e-20) >= math.cos(math.radians(5))) & (np.max(np.abs(tri @ n + d), axis=1) <= max(float(np.ptp(v, axis=0).max()) * 1e-5, 1e-6))
        if not good.any():
            raise ValueError(f"No attributed floor triangles: {record['plane_id']}")
        triangles.append(v[f[good]])
    points = np.concatenate(triangles).reshape(-1, 3).astype(np.float32)
    faces = np.arange(len(points), dtype=np.uint32).reshape(-1, 3)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(points), o3d.core.Tensor(faces))
    return scene, points


def _load_font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


def assign_floor(position, candidates):
    hits = []
    ray = o3d.core.Tensor([list(position) + [0, -1, 0]], dtype=o3d.core.Dtype.Float32)
    for name, scene, _ in candidates:
        distance = float(scene.cast_rays(ray)["t_hit"].numpy()[0])
        if math.isfinite(distance) and distance > 0:
            hits.append((distance, name))
    if hits:
        return min(hits)[1]
    pos = np.asarray(position, dtype=np.float32)
    fallback_hits = []
    for name, _, points in candidates:
        if points is None or not len(points):
            continue
        xz_dist = float(np.linalg.norm(points[:, [0, 2]] - pos[[0, 2]], axis=1).min())
        if xz_dist > 0.75:
            continue
        floor_y_val = float(points[:, 1].mean())
        if floor_y_val > pos[1] + 0.15:
            continue
        fallback_hits.append((round(max(0.0, pos[1] - floor_y_val), 3), xz_dist, name))
    if fallback_hits:
        return min(fallback_hits)[2]
    raise ValueError(f"No floor below camera at {position}")


def crop_for(points, grid):
    coords = np.array([project(p, grid) for p in points])
    pad = 0.35 / grid["size"]
    left, top = np.maximum(np.floor(coords.min(axis=0) - pad), 0).astype(int)
    right, bottom = np.minimum(np.ceil(coords.max(axis=0) + pad), [grid["width"], grid["height"]]).astype(int)
    if right <= left or bottom <= top:
        raise ValueError("Scan footprint lies outside its floor projection")
    return [int(left), int(top), int(right), int(bottom)]


def versioned_asset_url(relative_path, output):
    digest = hashlib.sha256((Path(output) / relative_path).read_bytes()).hexdigest()[:16]
    return f"{relative_path}?v={digest}"


def scan_number(scan_id):
    match = re.fullmatch(r"scan_(\d+)", scan_id)
    if not match:
        raise ValueError(f"Invalid scan identity: {scan_id}")
    return int(match.group(1))


def scan_start_position(alignment, scan_id):
    scan_number(scan_id)
    frames = load_json(Path(alignment) / "scans" / scan_id / "transforms.json").get("frames", [])
    if not frames:
        raise ValueError(f"No timestamped capture poses for {scan_id}")
    first = min(frames, key=lambda frame: int(frame["timestamp_ns"]))
    matrix = np.asarray(first["transform_matrix"], dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"Invalid first capture pose for {scan_id}")
    return matrix[:3, 3]


def incoming_door_centers(alignment, scan_ids):
    path = Path(alignment) / "stats/aligned_door_panels.json"
    if not path.is_file():
        LOG.warning("Door panel data is missing; camera order will use capture-start distances")
        return {}
    panels = load_json(path).get("panels", [])
    centers = {}
    for previous, current in zip(scan_ids, scan_ids[1:]):
        paired = [panel for panel in panels
                  if {source["scan_id"] for source in panel["source_instances"]} >= {previous, current}]
        if len(paired) != 1:
            if paired:
                LOG.warning("Expected one paired door for %s -> %s, found %d; using capture-start order",
                            previous, current, len(paired))
            continue
        panel = paired[0]
        center = np.asarray(panel["panel_center_xyz_m"], dtype=float)
        if panel.get("coordinate_frame") != "phase07_aligned_global_y_up" or center.shape != (3,) or not np.isfinite(center).all():
            LOG.warning("Invalid paired door center for %s -> %s; using capture-start order", previous, current)
            continue
        centers[current] = center
    return centers


def number_cameras(cameras, scan_starts, door_centers):
    entry_cameras = {}
    for scan_id, center in door_centers.items():
        scan_cameras = [camera for camera in cameras if camera["scan"] == scan_id]
        if scan_cameras:
            entry_cameras[scan_id] = min(scan_cameras, key=lambda camera: (
                float(np.linalg.norm(np.asarray(camera["position"], dtype=float) - center)),
                camera["kind"] != "photo", camera["source_id"],
            ))
    cameras.sort(key=lambda camera: (
        scan_number(camera["scan"]),
        camera is not entry_cameras.get(camera["scan"]),
        float(np.linalg.norm(np.asarray(camera["position"], dtype=float) - scan_starts[camera["scan"]])),
        camera["kind"] != "photo", camera["source_id"],
    ))
    for number, camera in enumerate(cameras, 1):
        camera["number"] = number
    return cameras


def marked_plan(image, cameras, style, current=None, crop=None):
    image = image.copy().convert("RGB")
    draw = ImageDraw.Draw(image, "RGBA")
    font = _load_font(18)
    for camera in cameras:
        x, y = camera["pixels"][style]
        if camera["kind"] == "photo":
            angles = [-(camera["yaw"] + d) for d in camera["edges"]]
            points = [(x, y)] + [(x + 90 * math.cos(a), y - 90 * math.sin(a)) for a in angles]
            draw.polygon(points, fill=(30, 115, 225, 85), outline=(20, 80, 190, 210))
        else:
            draw.ellipse((x-23, y-23, x+23, y+23), outline=(220, 110, 15, 230), width=3)
        color = (205, 85, 0, 255) if camera["kind"] == "panorama" else (10, 80, 180, 255)
        radius = 15 if camera is current else 13
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color, outline="white", width=2)
        draw.text((x, y), str(camera["number"]), font=font, anchor="mm", fill="white", stroke_width=0)
    if crop:
        image = image.crop(tuple(crop))
    return image


def _build_viewer(scene_dir, output):
    started = time.perf_counter()
    artifacts = scene_dir / "artifacts"
    plans, photos, panoramas = [artifacts / name for name in ("Generate Floor Plans", "Extract Best Views", "Generate 360 Pictures")]
    plan_path = plans / "generate_floor_plans_manifest.json"
    plan_manifest = load_json(plan_path)
    if plan_manifest.get("macro_step_status") not in {"complete", "partial"}:
        raise ValueError(f"No usable floor plans: {plan_path}")
    alignment = Path(plan_manifest["alignment_dir"]).resolve()
    if alignment != (scene_dir / "multi_room_alignment").resolve():
        raise ValueError("Floor plans refer to another scene alignment")

    issues = []
    manifests = [plan_path]

    def omit(context, reason):
        LOG.warning("%s: %s", context, reason)
        issues.append({"product": context, "reason": str(reason)})

    def optional_manifest(path, label):
        if not path:
            omit(label, "No current manifest was published")
            return {}
        try:
            manifest = load_json(path)
        except (OSError, ValueError) as error:
            omit(label, error)
            return {}
        if manifest.get("macro_step_status") not in {None, "complete", "partial"}:
            omit(label, f"Upstream status is {manifest.get('macro_step_status')}")
            return {}
        if manifest.get("macro_step_status") == "partial":
            omit(label, "Upstream output is partial")
        manifests.append(Path(path))
        return manifest

    photo_manifest = optional_manifest(photos / "extract_best_views_manifest.json", "photos")
    pano_manifest = optional_manifest(panoramas / "generate_360_pictures_manifest.json", "panoramas")
    for manifest in (photo_manifest, pano_manifest):
        if manifest and Path(manifest["alignment_dir"]).resolve() != alignment:
            raise ValueError("Upstream artifacts refer to different scene alignments")
    transform_path = alignment / "stats/aligned_scans_transforms.json"
    if photo_manifest and hashlib.sha256(transform_path.read_bytes()).hexdigest() != photo_manifest["source_transforms_sha256"]:
        raise ValueError("Photo selection refers to stale scan transforms; rerun Extract Best Views")
    if pano_manifest:
        for path in (transform_path, plans / "floor_level_metadata.json", plans / "floor_level_meshes/floor_level_meshes_manifest.json"):
            expected = pano_manifest.get("source_hashes", {}).get(str(path))
            if expected is None or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Panoramas refer to missing or stale input: {path}; rerun Generate 360 Pictures")
        panel_path = alignment / "stats/phase07_region_replacements.json"
        panel_hash = pano_manifest.get("source_hashes", {}).get(str(panel_path))
        if ((panel_hash is None and pano_manifest.get("schema_version", 0) >= 5 and panel_path.is_file())
                or (panel_hash is not None and (not panel_path.is_file() or hashlib.sha256(panel_path.read_bytes()).hexdigest() != panel_hash))):
            raise ValueError(f"Panoramas refer to missing or stale panel data: {panel_path}; rerun Generate 360 Pictures")
    metadata = load_json(plans / "floor_level_metadata.json")
    projections = load_json(plans / "floor_level_projections/floor_level_projections_manifest.json")["projections"]
    overlays = optional_manifest(plan_manifest.get("floorplan_instance_overlays_manifest"), "furnished floorplans")
    measurements = optional_manifest(plan_manifest.get("floorplan_measurements_manifest"), "measurements")
    if overlays.get("furnished_views_measured"):
        omit("furnished floorplans", "Unmeasured furnished floorplans are missing")
        overlays = {}
    levels = {}
    for row in projections:
        if not re.fullmatch(r"[A-Za-z0-9_+-]+", row["floor_level_name"]):
            raise ValueError(f"Invalid floor identity: {row['floor_level_name']}")
        style = {"sealed": "realistic", "regularized": "regularized"}.get(row["mesh_type"])
        if style is None:
            continue
        try:
            grid = projection_grid(row)
            with Image.open(row["projection_image"]) as image:
                if image.size != (grid["width"], grid["height"]):
                    raise ValueError("Floorplan dimensions do not match its projection grid")
                image.load()
        except (OSError, ValueError) as error:
            omit(f"{row['floor_level_name']}/{style}", error)
            continue
        level = levels.setdefault(row["floor_level_name"], {"name": row["floor_level_name"], "styles": {}})
        if style in level["styles"]:
            raise ValueError(f"Duplicate {style} projection for {level['name']}")
        level["styles"][style] = {"source": row["projection_image"], "grid": grid}
    if not levels:
        raise ValueError("No readable floorplan projections")
    for row in overlays.get("floor_levels", []):
        level = levels.get(row["floor_level_name"])
        if level and "regularized" in level["styles"]:
            level["styles"]["objects"] = {"source": row["output_svg"], "grid": level["styles"]["regularized"]["grid"]}
    measurement_sources = {}
    for row in measurements.get("floor_levels", []):
        name = row["floor_level_name"]
        grid = row["projection_grid"]
        regularized = levels.get(name, {}).get("styles", {}).get("regularized")
        try:
            if regularized is None or name in measurement_sources:
                raise ValueError("Missing or duplicate reference floorplan")
            if (Path(row["source_regularized_projection_png"]).resolve() != Path(regularized["source"]).resolve()
                    or any(not math.isclose(float(grid[key]), float(regularized["grid"][key]), rel_tol=1e-9, abs_tol=1e-9)
                           for key in ("x_min", "z_max", "size", "width", "height"))):
                raise ValueError("Measurement overlay grid does not match floor projection")
            source = Path(row["overlay_png"])
            with Image.open(source) as image:
                if image.mode != "RGBA" or image.size != (grid["width"], grid["height"]):
                    raise ValueError(f"Invalid transparent measurement overlay: {source}")
            measurement_sources[name] = row
        except (OSError, ValueError, KeyError) as error:
            omit(f"{name}/measurements", error)
    floor_groups = defaultdict(list)
    for floor in metadata["floor_planes"]:
        if not all(re.fullmatch(r"[A-Za-z0-9_+-]+", floor[key]) for key in ("scan_id", "floor_level_name")):
            raise ValueError(f"Invalid scan or floor identity: {floor['plane_id']}")
        floor_groups[(floor["scan_id"], floor["floor_level_name"])].append(floor)
    geometries = {}
    for key, records in floor_groups.items():
        if key[1] in levels:
            try:
                geometries[key] = floor_geometry(records, alignment)
            except (OSError, ValueError, RuntimeError) as error:
                omit("/".join(key), error)

    cameras = []
    for scan in photo_manifest.get("scans", []):
        scan_id = scan["scan_id"]
        scan_number(scan_id)
        if scan["status"] != "complete":
            continue
        try:
            selection_path = Path(scan["selected_images"])
            selection = load_json(selection_path)
            if selection["scan_id"] != scan_id or selection["coordinate_frame"] != "phase07_aligned_world":
                raise ValueError(f"Inconsistent photo selection: {selection_path}")
            rows = selection["images"]
        except (OSError, ValueError, KeyError, TypeError) as error:
            omit(f"{scan_id}/photos", error)
            continue
        candidates = [(name, *geometry) for (owner, name), geometry in geometries.items() if owner == scan_id]
        for photo in rows:
            try:
                yaw, edges = photo_direction(photo)
                position = np.asarray(photo["camera_to_world"], dtype=float)[:3, 3].tolist()
                floor = assign_floor(position, candidates)
                image_path = selection_path.parent / photo["image"]
                with Image.open(image_path) as image:
                    if image.size != (photo["width"], photo["height"]):
                        raise ValueError(f"Photo dimensions do not match calibration: {image_path}")
                    image.load()
                cameras.append({"scan": scan_id, "floor": floor, "kind": "photo", "source_id": photo["image_id"],
                                "position": position, "yaw": yaw, "edges": edges, "source": str(image_path)})
            except (OSError, ValueError, KeyError, TypeError) as error:
                omit(f"{scan_id}/photo {photo.get('image_id')}", error)
    for scan in pano_manifest.get("scans", []):
        scan_id = scan["scan_id"]
        scan_number(scan_id)
        for floor in scan["floors"]:
            if floor.get("status") == "failed":
                continue
            level = floor["floor_level_name"]
            label = f"{scan_id}/{level}/panoramas"
            try:
                report_path = Path(floor["report"])
                report = load_json(report_path)
                convention = report["panorama"]
                if (report["scan_id"] != scan_id or report["floor_level_name"] != level
                        or report["coordinate_frame"] != "phase07_aligned_world"
                        or any(convention.get(key) != value for key, value in {
                            "projection": "equirectangular", "longitude_zero": "+X",
                            "positive_longitude": "+Z", "up": "+Y",
                        }.items())):
                    raise ValueError(f"Inconsistent panorama geometry: {report_path}")
                candidates = [(level, *geometries[(scan_id, level)])]
                points = report["points"]
            except (OSError, ValueError, KeyError, TypeError) as error:
                omit(label, error)
                continue
            for point in points:
                try:
                    assign_floor(point["position_world"], candidates)
                    panorama_images = {}
                    for kind in ("gaussian", "mesh"):
                        image_path = report_path.parent / point[f"{kind}_image"]
                        with Image.open(image_path) as image:
                            if image.size != (convention["width"], convention["height"]) or image.width != 2 * image.height:
                                raise ValueError(f"Panorama dimensions do not match its metadata: {image_path}")
                            image.load()
                        panorama_images[kind] = image_path
                    cameras.append({"scan": scan_id, "floor": level, "kind": "panorama", "source_id": point["id"],
                                    "position": point["position_world"], "yaw": 0, "edges": [-math.pi/4, math.pi/4],
                                    "source": str(panorama_images["gaussian"]), "mesh_source": str(panorama_images["mesh"])})
                except (OSError, ValueError, KeyError, TypeError) as error:
                    omit(f"{label}/{point.get('id')}", error)
    if not cameras:
        omit("camera views", "No usable photo or panorama; publishing the plans")
    scan_ids = sorted({camera["scan"] for camera in cameras}, key=scan_number)
    scan_starts = {}
    for scan_id in scan_ids:
        try:
            scan_starts[scan_id] = scan_start_position(alignment, scan_id)
        except (OSError, ValueError, KeyError, TypeError) as error:
            omit(f"{scan_id}/capture start", error)
            scan_starts[scan_id] = np.asarray(next(c["position"] for c in cameras if c["scan"] == scan_id))
    try:
        door_centers = incoming_door_centers(alignment, scan_ids) if scan_ids else {}
    except (OSError, ValueError, KeyError, TypeError) as error:
        omit("incoming door centers", error)
        door_centers = {}
    number_cameras(cameras, scan_starts, door_centers)
    for name in ("assets", "static"):
        (output / name).mkdir()
    for file in ("index.html", "viewer.js", "viewer.css"):
        shutil.copy2(STAGE / "interactive_viewer" / file, output / file)
    index_path = output / "index.html"
    index = index_path.read_text(encoding="utf-8")
    script_url = versioned_asset_url("viewer.js", output)
    index_path.write_text(index.replace('src="viewer.js"', f'src="{script_url}"'), encoding="utf-8")
    images = {}
    for level in levels.values():
        name = level["name"]
        if name in measurement_sources:
            row = measurement_sources[name]
            grid = row["projection_grid"]
            dest = output / "assets" / f"{name}_measurements.png"
            try:
                flipped = _flip_measurements_vertically(row["measurements"], grid["height"])
                _write_measurement_overlay_png(dest, flipped, grid["width"])
                level["measurements"] = {"grid": grid, "image": dest.relative_to(output).as_posix()}
            except (OSError, ValueError, KeyError, TypeError) as error:
                omit(f"{name}/measurements", error)
        for style, info in list(level["styles"].items()):
            source = Path(info["source"])
            dest = output / "assets" / f"{name}_{style}.png"
            if style == "objects":
                try:
                    image = Image.fromarray(_render_svg_png(source, info["grid"]["width"])[:, :, ::-1])
                except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                    omit(f"{name}/{style}", error)
                    del level["styles"][style]
                    continue
            else:
                image = Image.open(source)
            with image:
                _flip_floorplan_vertically(image).save(dest)
            with Image.open(dest) as plan_image:
                images[(name, style)] = plan_image.convert("RGB")
            info["image"] = dest.relative_to(output).as_posix()
            info["crops"] = {}
            for (scan, floor), (_, points) in geometries.items():
                if floor == name:
                    try:
                        info["crops"][scan] = crop_for(points, info["grid"])
                    except ValueError as error:
                        omit(f"{scan}/{name}/{style} minimap crop", error)
    for camera in cameras:
        camera["pixels"] = {style: project(camera["position"], info["grid"])
                            for style, info in levels[camera["floor"]]["styles"].items()}
    for camera in cameras:
        source = Path(camera["source"])
        dest = output / "assets" / f"{camera['scan']}_{camera['number']:03d}{source.suffix.lower()}"
        shutil.copy2(source, dest)
        camera["image"] = dest.relative_to(output).as_posix()
        if camera["kind"] == "panorama":
            source = Path(camera["mesh_source"])
            dest = output / "assets" / f"{camera['scan']}_{camera['number']:03d}_mesh{source.suffix.lower()}"
            shutil.copy2(source, dest)
            camera["mesh_image"] = dest.relative_to(output).as_posix()
    for level in levels.values():
        rows = [c for c in cameras if c["floor"] == level["name"]]
        plan_dir = output / "static" / "plans" / level["name"]
        plan_dir.mkdir(parents=True, exist_ok=True)
        for style in level["styles"]:
            marked_plan(images[(level["name"], style)], rows, style).save(plan_dir / f"{style}.png")
        if "measurements" not in level:
            continue
        measurement_grid = level["measurements"]["grid"]
        with Image.open(output / level["measurements"]["image"]) as source_overlay:
            source_overlay = source_overlay.convert("RGBA")
            for style, info in level["styles"].items():
                plan = images[(level["name"], style)]
                grid = info["grid"]
                scale = measurement_grid["size"] / grid["size"]
                overlay = source_overlay.resize((max(1, round(measurement_grid["width"] * scale)), max(1, round(measurement_grid["height"] * scale))), Image.Resampling.BILINEAR)
                x = round((measurement_grid["x_min"] - grid["x_min"]) / grid["size"])
                y = round(grid["height"] - (grid["z_max"] - measurement_grid["z_max"]) / grid["size"] - overlay.height)
                overlay_layer = Image.new("RGBA", plan.size)
                overlay_layer.paste(overlay, (x, y))
                measured = Image.alpha_composite(plan.convert("RGBA"), overlay_layer)
                marked_plan(measured.convert("RGB"), rows, style).save(plan_dir / f"{style}_with_measures.png")
    for camera in cameras:
        level = levels[camera["floor"]]
        base = Image.open(output / camera["image"]).convert("RGB")
        style = next(style for style in ("objects", "regularized", "realistic") if style in level["styles"])
        crop = level["styles"][style]["crops"].get(camera["scan"])
        minimap = marked_plan(images[(camera["floor"], style)], [camera], style, current=camera, crop=crop)
        minimap.thumbnail((max(200, base.width // 4), max(160, base.height // 3)))
        result = base.copy()
        pad = max(10, base.width // 100)
        draw = ImageDraw.Draw(result)
        x, y = base.width - minimap.width - pad, pad * 3
        draw.rectangle((x-4, y-4, x+minimap.width+4, y+minimap.height+4), fill="white")
        result.paste(minimap, (x, y))
        font = _load_font(max(18, base.width // 65))
        draw.text((pad, pad), f"{camera['scan']}  camera {camera['number']}  |  {camera['floor']}", font=font, fill="white", stroke_width=2, stroke_fill="black")
        dest = output / "static" / camera["scan"] / f"{camera['number']:03d}_{camera['kind']}" / "standard.jpg"
        dest.parent.mkdir(parents=True, exist_ok=True)
        result.save(dest, quality=94, subsampling=0)
    data = {"levels": [{**level, "styles": {style: {k: v for k, v in info.items() if k != "source"} for style, info in level["styles"].items()}} for level in levels.values()],
            "cameras": [{k: versioned_asset_url(v, output) if k in {"image", "mesh_image"} else v
                         for k, v in camera.items() if k not in {"source", "mesh_source"}} for camera in cameras], "styles": [style for style in STYLES if any(style in level["styles"] for level in levels.values())],
            "measurement_warning": measurements.get("warning_text", "")}
    (output / "tour.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    result = {"schema_version": 1, "phase_status": "in_progress", "macro_step": "Generate Interactive Viewer", "macro_step_status": "partial" if issues else "complete", "omitted_products": issues, "source_manifests": [str(p) for p in manifests], "sources": [{"scan": c["scan"], "number": c["number"], "source": c["source"], **({"mesh_source": c["mesh_source"]} if "mesh_source" in c else {})} for c in cameras], "camera_order": "numeric scan ID; nearest camera to the incoming paired door first when available, then 3D distance from the scan's first timestamped capture pose; photos and panoramas share one continuous numbering sequence", "tour_data": "tour.json", "entry_point": "index.html", "static_dir": "static", "camera_count": len(cameras), "floor_count": len(levels), "elapsed_seconds": round(time.perf_counter()-started, 3)}
    (output / "generate_interactive_viewer_manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    LOG.info("Generated %s cameras on %s levels in %.2f s", len(cameras), len(levels), time.perf_counter()-started)
    return result


def generate(scene_dir):
    scene_dir = Path(scene_dir).resolve()
    artifacts = scene_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    target = artifacts / "Generate Interactive Viewer"
    manifest_name = "generate_interactive_viewer_manifest.json"
    if target.is_symlink() or (target.exists() and not (target / manifest_name).is_file()):
        raise ValueError(f"Refusing to replace unrelated output: {target}")
    with tempfile.TemporaryDirectory(prefix=".viewer-", dir=artifacts) as temporary:
        root = Path(temporary)
        staged = root / "viewer"
        staged.mkdir()
        handler = logging.FileHandler(staged / "generate_interactive_viewer.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        root_logger = logging.getLogger()
        root_logger.addHandler(handler)
        try:
            result = _build_viewer(scene_dir, staged)
        finally:
            root_logger.removeHandler(handler)
            handler.close()
        previous = root / "previous"
        if target.exists():
            target.rename(previous)
        try:
            staged.rename(target)
        except BaseException:
            if previous.exists():
                previous.rename(target)
            raise
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-dir", type=Path, default=DEFAULT_SCENE)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    generate(args.scene_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Reconstruct a wall perimeter from observed floor slices when the wall fit is open."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import open3d as o3d
from shapely.geometry import Polygon, box
import trimesh

import assemble_wall_region_planes as walls
from assemble_final_regularized_mesh import _append_ply_mesh, _write_element_ply
from fit_enclosing_walls_to_regularized_contours import _fit_panels
from group_floor_instances_by_level import _height_groups, _load_instances, _resolve_optional_floor_count
from fill_mesh_holes import export_ply_with_face_attributes
from structural_geometry import polygon_triangles
from surface_footprints import (observed_footprint, polygons, regularize_orthogonal_footprint,
                                snap_footprint_to_walls, validate_orthogonal_footprint)

AXES = np.array([[1., 0., 0.], [0., 0., 1.]])
APPROXIMATE_FEATURE_M = .30


def _project_slice(members):
    vertices, faces, start = [], [], 0
    for item in members:
        points = item["vertices"]
        # The observed floor samples define the envelope independently of Phase 04 hole fills.
        used = item["triangles"][item["flags"] == 0]
        if len(used):
            vertices.append(points)
            faces.append(used + start)
            start += len(points)
    if not faces:
        raise ValueError("Floor closure requires observed floor triangles")
    vertices, faces = np.vstack(vertices), np.vstack(faces)
    used_points = vertices[np.unique(faces)]
    try:
        projected, observed = observed_footprint(
            vertices, faces, *AXES, cell_size=.03, min_feature=APPROXIMATE_FEATURE_M, return_contour=True)
        exterior = max(polygons(projected), key=lambda part: part.area)
        outline = regularize_orthogonal_footprint(Polygon(exterior.exterior), min_edge=APPROXIMATE_FEATURE_M)
        if (outline.geom_type == "Polygon" and not outline.interiors
                and outline.intersection(observed).area >= 0.80 * observed.area):
            return outline, "orthogonal_floor_projection"
    except ValueError:
        pass
    # Keep a robust coarse envelope if the occupied contour fragments or has tiny turns.
    low, high = np.quantile(used_points[:, [0, 2]], [.005, .995], axis=0)
    if np.any(high - low < .10):
        raise ValueError("Projected floor slice is too narrow to provide a wall perimeter")
    return box(*low, *high), "floor_projection_bounds"


def _world_wall_lines(diagnostic, fit_result):
    if not diagnostic or not fit_result:
        return []
    basis = np.asarray(fit_result["orthogonal_horizontal_normal_directions"])[:2]
    result = []
    for plane in diagnostic["planes"]:
        family = 0 if plane["axis"] == "Dir A" else 1
        axis = int(np.argmax(np.abs(basis[family, [0, 2]])))
        if abs(basis[family] @ AXES[axis]) < .999:
            continue
        for rect in plane["trim_regions"]:
            if plane["plane_id"] < 0:
                continue
            endpoints = (plane["offset_m"] * basis[family]
                         + np.asarray(rect["span_m"])[:, None] * basis[1 - family])
            result.append({
                "id": plane["plane_id"], "normal_unit": AXES[axis].tolist(),
                "offset_m": float((endpoints @ AXES[axis]).mean()),
                "span_w_m" if axis == 0 else "span_u_m":
                    sorted((endpoints @ AXES[1 - axis]).tolist()),
                "bounds_y": rect["bounds_y_m"],
            })
    return result


def build_floor_projected_shell(instances_dir, shell_path, scene_size_file=None, *,
                                fitted_diagnostic=None, fit_result=None):
    floors = _load_instances(instances_dir, "floor", required=True)
    count = min(len(floors), _resolve_optional_floor_count(scene_size_file, floors))
    groups = _height_groups(np.array([item["height"] for item in floors]), count)
    measured_walls = _world_wall_lines(fitted_diagnostic, fit_result)
    levels = []
    for level, indices in enumerate(groups):
        members = [floors[index] for index in indices]
        y = float(np.median(np.concatenate([m["vertices"][:, 1] for m in members])))
        outline, method = _project_slice(members)
        nearby = [p for p in measured_walls if p["bounds_y"][0] <= y + 0.5 <= p["bounds_y"][1]]
        snapped = snap_footprint_to_walls(outline, nearby, *AXES, tolerance=.20)
        if (snapped.geom_type == "Polygon" and not snapped.interiors
                and snapped.symmetric_difference(outline).area <= .15 * outline.area):
            try:
                validate_orthogonal_footprint(snapped)
            except ValueError:
                pass
            else:
                outline = snapped
        contour = np.asarray(outline.exterior.coords[:-1])
        values = [m["colors"] for m in members if len(m["colors"])]
        color = np.rint(255 * np.median(np.concatenate(values), axis=0)).astype(int) if values else [170]*3
        levels.append({"level": level, "floor_y_m": y, "contour_xz_m": contour.tolist(),
                       "projection_method": method, "floor_color_rgb": list(map(int, color)),
                       "wall_line_candidates": nearby})

    wall_meshes = _load_instances(instances_dir, "wall", required=False)
    ceilings = _load_instances(instances_dir, "ceiling", required=False)
    top_floor = levels[-1]["floor_y_m"]
    supported_heights = [item["height"] for item in ceilings if item["height"] > top_floor + .35]
    wall_heights = [item["vertices"][:, 1] for item in wall_meshes]
    wall_top = float(np.quantile(np.concatenate(wall_heights), .98)) if wall_heights else top_floor
    candidates = [y for y in [wall_top, *supported_heights] if y > top_floor + .35]
    top_y = max(candidates) if candidates else top_floor + 2.5
    cuts = [record["floor_y_m"] for record in levels] + [top_y]
    bands = list(zip(cuts, cuts[1:]))

    # Reuse the production wall and ledge triangulation instead of independently extruding each storey.
    records = [{"level": item["level"], "floor_y_m": item["floor_y_m"],
                "areas": [{"contour": np.asarray(item["contour_xz_m"])}]} for item in levels]
    mesh, _ = _fit_panels(o3d.geometry.TriangleMesh(), records, bands, apply_patterns=False)
    shell, topology = walls._weld_shell([_as_trimesh(mesh)], cuts[0], top_y)
    shell.export(shell_path)

    panels = []
    for level, (lo, hi) in zip(levels, bands):
        contour = np.asarray(level["contour_xz_m"])
        for start, end in zip(contour, np.roll(contour, -1, axis=0)):
            axis = int(np.argmin(np.abs(end - start)))
            offset, span = float(start[axis]), sorted([start[1-axis], end[1-axis]])
            matched = [item["id"] for item in level["wall_line_candidates"]
                       if item["normal_unit"] == AXES[axis].tolist()
                       and abs(item["offset_m"] - offset) <= .05
                       and min(span[1], item["span_w_m" if axis == 0 else "span_u_m"][1])
                       - max(span[0], item["span_w_m" if axis == 0 else "span_u_m"][0])
                       >= .50 * (span[1] - span[0])]
            panels.append({
                "id": len(panels), "name": f"floor_closure_{len(panels):03d}",
                "family": axis, "axis": ("Dir A", "Dir B")[axis], "offset_m": offset,
                "normal_unit": AXES[axis].tolist(), "plane_equation": [*AXES[axis], -offset],
                "span_w_m" if axis == 0 else "span_u_m": span, "bounds_y": [lo, hi],
                "trim_regions": [{"span_m": span, "bounds_y": [lo, hi]}],
                "matched_wall_plane_ids": sorted(set(matched)), "inferred_connector": not bool(matched),
            })
        del level["wall_line_candidates"]
    return {
        "algorithm": "floor_projected_wall_closure",
        "orthogonal_basis": {"dir_A_east_west": AXES[0].tolist(), "dir_B_north_south": AXES[1].tolist()},
        "wall_vertical_bounds_m": [cuts[0], top_y],
        "wall_planes": panels, "total_wall_planes_count": len(panels), "shell_topology": topology,
        "artifacts": {"enclosing_shell": str(shell_path)},
        "floor_projected_closure": {
            "levels": levels, "inferred_panel_count": sum(p["inferred_connector"] for p in panels),
            "wall_top_source": "observed_wall_or_ceiling" if candidates else "default_headroom",
            "ceiling_observed": bool(supported_heights),
        },
    }


def _as_trimesh(mesh):
    return trimesh.Trimesh(vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.triangles),
                           vertex_colors=np.rint(255 * np.asarray(mesh.vertex_colors)).astype(np.uint8),
                           process=False)


def write_approximate_delivery(wall_path: Path, manifest: dict, directory: Path) -> dict:
    """Deliver planar level surfaces with the audited shell if later refinement fails."""
    shell = trimesh.load(wall_path, force="mesh", process=False)
    closure = manifest["floor_projected_closure"]
    elements = directory / "elements"
    elements.mkdir(parents=True)
    parts = [(shell, 0, -1, "walls.ply")]
    for item in closure["levels"]:
        level = item["level"]
        footprint = Polygon(item["contour_xz_m"])
        # Keep independent floor elements clear of wall ledges at storey transitions.
        surfaces = [(1, item["floor_y_m"], f"floor_level_{level:03d}_area_000.ply")]
        if item is closure["levels"][-1] and closure["ceiling_observed"]:
            surfaces.append((2, manifest["wall_vertical_bounds_m"][1], "ceiling_group_000.ply"))
        for role, y, name in surfaces:
            inset = footprint.buffer(-.001, join_style=2) if role == 1 and level > 0 else footprint
            if role == 1 and level > 0:
                y += .001  # Separate the usable floor surface from the transition ledge.
            xy, faces = polygon_triangles(inset)
            vertices = np.column_stack((xy[:, 0], np.full(len(xy), y), xy[:, 1]))
            corners = vertices[faces]
            normal_y = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 1]
            flip = normal_y < 0 if role == 1 else normal_y > 0
            faces[flip] = faces[flip, ::-1]
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False,
                                   vertex_colors=item["floor_color_rgb"] if role == 1 else [200]*3)
            parts.append((mesh, role, level if role == 1 else -1, name))
    buffers = ([], [], [], [], [])
    for mesh, role, level, name in parts:
        _append_ply_mesh(*buffers, mesh, role, level)
        _write_element_ply(elements / name, [(mesh, None, None)])
    vertices, faces, colors, roles, levels = [np.concatenate(part) for part in buffers]
    combined = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    combined.merge_vertices()
    counts = np.bincount(combined.edges_unique_inverse)
    nonmanifold = int(np.count_nonzero(counts > 2))
    if nonmanifold:
        raise ValueError(f"Approximate delivery has {nonmanifold} non-manifold edges")
    path = directory / "complete.ply"
    if not export_ply_with_face_attributes(
        path, vertices, faces, colors, face_attributes={
            "element_role": ("uchar", roles), "source_floor_level": ("int", levels),
        },
    ):
        raise OSError(f"Could not write approximate delivery: {path}")
    return {"output_ply": str(path), "topology": {
        "is_watertight": bool(combined.is_watertight),
        "nonmanifold_edge_count": nonmanifold, "boundary_edge_count": int(np.count_nonzero(counts == 1)),
        "floor_wall_base_y_m": manifest["wall_vertical_bounds_m"][0],
    }}

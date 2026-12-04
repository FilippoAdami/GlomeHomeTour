#!/usr/bin/env python3
"""Assemble fitted wall-region planes into a supported, closed side shell."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
from plyfile import PlyData
from planar_pattern_regularization import regularize_planar_patches
from shapely.geometry import LineString
from shapely.ops import polygonize, unary_union

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_wall_planes as wall_fit  # noqa: E402

JUNCTION_DISTANCE_M = 0.20
PARALLEL_CARVE_DISTANCE_M = 0.30
MIN_CARVE_DIMENSION_M = 0.20
MIN_CARVE_LONG_DIMENSION_M = 1.0
FLOOR_CEILING_SEARCH_DISTANCE_M = 1.0
TOPOLOGY_TOLERANCE_M = 0.01
FLOOR_CONTOUR_HEIGHT_M = 0.30
CORNER_EXTENSION_SUPPORT_DISTANCE_M = 0.05
CORNER_EXTENSION_MIN_AREA_COVERAGE = 0.35
CORNER_EXTENSION_MIN_LENGTH_COVERAGE = 0.75
CORNER_EXTENSION_MIN_HEIGHT_COVERAGE = 0.50
CORNER_EXTENSION_CELL_LENGTH_M = 0.10
CORNER_EXTENSION_CELL_HEIGHT_M = 0.50
CORNER_EXTENSION_NORMAL_COS = float(np.cos(np.deg2rad(35.0)))
RECOVERY_MAX_CORNER_EXTENSION_M = 0.50


class WallLoopError(ValueError):
    """The fitted panels cannot be assembled into a supported side shell."""


class WallWeldError(ValueError):
    """The assembled panel mesh failed the side shell topology audit."""

    def __init__(self, message: str, *, nonmanifold_edges: int = 0):
        super().__init__(message)
        self.nonmanifold_edges = nonmanifold_edges


def _triangle_areas(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    corners = vertices[triangles]
    return np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0],
                                   corners[:, 2] - corners[:, 0]), axis=1) * 0.5


def _plane_regions(plane: dict) -> list[dict]:
    return plane["trim_regions"]


def _write_cycle_failure_diagnostic(
    path: Path | None, planes: list[dict], vertical_bounds: tuple[float, float] | None,
    bands: list[dict], reason: str,
) -> None:
    if path is None:
        return
    report = {
        "failure": reason,
        "topology_tolerance_m": TOPOLOGY_TOLERANCE_M,
        "vertical_bounds_m": list(map(float, vertical_bounds)) if vertical_bounds else None,
        "planes": [{
            "plane_id": int(plane.get("id", index)),
            "name": plane.get("name"),
            "axis": plane.get("axis"),
            "offset_m": float(plane["offset_m"]),
            "source_region_ids": list(map(int, plane.get("source_region_ids", []))),
            "trim_regions": [{
                "span_m": list(map(float, region["span_m"])),
                "bounds_y_m": list(map(float, region["bounds_y"])),
            } for region in _plane_regions(plane)],
        } for index, plane in enumerate(planes)],
        "height_bands": bands,
    }
    try:
        path.write_text(json.dumps(report, indent=2) + "\n")
    except OSError as error:
        print(f"[wall enclosure] Could not save topology diagnostics to {path}: {error}",
              file=sys.stderr)


def _rect_intersection(a: dict, b: dict) -> tuple[float, float, float, float] | None:
    u0, u1 = max(a["span_m"][0], b["span_m"][0]), min(a["span_m"][1], b["span_m"][1])
    y0, y1 = max(a["bounds_y"][0], b["bounds_y"][0]), min(a["bounds_y"][1], b["bounds_y"][1])
    return (u0, u1, y0, y1) if u1 > u0 + 1e-8 and y1 > y0 + 1e-8 else None


def _subtract_rect(rect: dict, cut: tuple[float, float, float, float]) -> list[dict]:
    u0, u1, y0, y1 = rect["span_m"] + rect["bounds_y"]
    overlap = _rect_intersection(rect, {"span_m": list(cut[:2]), "bounds_y": list(cut[2:])})
    if overlap is None:
        return [rect]
    c0, c1, d0, d1 = overlap
    result = []
    for span, height in (([u0, c0], [y0, y1]), ([c1, u1], [y0, y1]),
                         ([c0, c1], [y0, d0]), ([c0, c1], [d1, y1])):
        if span[1] > span[0] + 1e-8 and height[1] > height[0] + 1e-8:
            result.append({"span_m": span, "bounds_y": height})
    return result


def _support_score(plane: dict, faces: np.ndarray, vertices: np.ndarray,
                   triangles: np.ndarray, areas: np.ndarray,
                   rect: tuple[float, float, float, float], tangent: np.ndarray,
                   axis: np.ndarray) -> tuple[float, float]:
    if not len(faces):
        return float("inf"), 0.0
    corners = vertices[triangles[faces]]
    centers = corners.mean(axis=1)
    u, y = centers @ tangent, centers[:, 1]
    selected = ((u >= rect[0]) & (u <= rect[1]) & (y >= rect[2]) & (y <= rect[3]))
    if not selected.any():
        return float("inf"), 0.0
    ids = faces[selected]
    positive_area = areas[ids] > 1e-12
    if not positive_area.any():
        return float("inf"), 0.0
    ids = ids[positive_area]
    distances = wall_fit._triangle_plane_distances(
        vertices, triangles, ids, axis, plane["offset_m"]
    )
    return float(np.average(distances, weights=areas[ids])), float(areas[ids].sum())


def _make_connector(first: dict, second: dict, edge: float,
                    bounds_y: list[float], axes: np.ndarray) -> dict:
    other_family = 1 - int(first["family"])
    axis = axes[other_family]
    normal = np.asarray(first["normal_unit"])
    other_normal = np.asarray(second["normal_unit"])
    if np.dot(other_normal - normal, axis) < 0.0:
        axis = -axis
    key = "span_w_m" if other_family == 0 else "span_u_m"
    return {
        "id": -1, "name": "wall_closure_connector", "axis": "Dir A" if other_family == 0 else "Dir B",
        "family": other_family, "offset_m": edge, "normal_unit": axis.tolist(),
        key: sorted([first["offset_m"], second["offset_m"]]), "bounds_y": list(bounds_y),
        "trim_regions": [{"span_m": sorted([first["offset_m"], second["offset_m"]]),
                          "bounds_y": list(bounds_y)}],
        "source_faces": np.empty(0, dtype=int), "source_region_ids": [], "support_area_m2": 0.0,
        "color_rgb": list(map(int, (np.asarray(first["color_rgb"])
                                    + np.asarray(second["color_rgb"])) // 2)),
        "inferred_connector": True,
        "local_connector": True,
    }


def _make_horizontal_transition(transition: dict, axes: np.ndarray) -> trimesh.Trimesh:
    normal_axis, tangent = axes[transition["family"]], axes[1 - transition["family"]]
    offset0, offset1 = transition["offsets_m"]
    u0, u1 = transition["span_m"]
    y = transition["y_m"]
    vertices = np.asarray([
        offset0 * normal_axis + u0 * tangent + np.array([0., y, 0.]),
        offset0 * normal_axis + u1 * tangent + np.array([0., y, 0.]),
        offset1 * normal_axis + u1 * tangent + np.array([0., y, 0.]),
        offset1 * normal_axis + u0 * tangent + np.array([0., y, 0.]),
    ])
    faces = np.asarray([[0, 1, 2], [0, 2, 3]])
    if np.dot(np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0]),
              np.array([0., transition["normal_y"], 0.])) < 0.:
        faces = faces[:, ::-1]
    rgba = np.tile([*transition["color_rgb"], 128], (4, 1))
    return trimesh.Trimesh(vertices=vertices, faces=faces,
                           visual=trimesh.visual.ColorVisuals(vertex_colors=rgba),
                           process=False)


def _mesh_supports_panel_extension(
    plane: dict, extension: tuple[float, float], bounds_y: tuple[float, float],
    support: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> tuple[bool, dict]:
    """Measure mesh support across the proposed strip beyond the fitted panel span."""
    low, high = sorted(map(float, extension))
    y0, y1 = map(float, bounds_y)
    length, height = high - low, y1 - y0
    if length <= TOPOLOGY_TOLERANCE_M or height <= TOPOLOGY_TOLERANCE_M:
        return True, {"area_coverage": 1.0, "length_coverage": 1.0, "height_coverage": 1.0}

    offsets, along, heights, normal_alignment, areas = support
    selected = (
        (along >= low) & (along <= high) & (heights >= y0) & (heights <= y1)
        & (np.abs(offsets - float(plane["offset_m"])) <= CORNER_EXTENSION_SUPPORT_DISTANCE_M)
        & (normal_alignment >= CORNER_EXTENSION_NORMAL_COS) & (areas > 1e-12)
    )

    expected_area = length * height
    if not np.any(selected):
        return False, {"area_coverage": 0.0, "length_coverage": 0.0, "height_coverage": 0.0}

    along_bins = max(1, min(32, int(np.ceil(length / CORNER_EXTENSION_CELL_LENGTH_M))))
    height_bins = max(1, min(32, int(np.ceil(height / CORNER_EXTENSION_CELL_HEIGHT_M))))
    bins = np.histogram2d(
        along[selected], heights[selected],
        bins=(np.linspace(low, high, along_bins + 1), np.linspace(y0, y1, height_bins + 1)),
        weights=areas[selected],
    )[0]
    cell_area = expected_area / (along_bins * height_bins)
    covered = bins >= 0.20 * cell_area
    length_coverage = float(np.mean(np.any(covered, axis=1)))
    height_coverage = float(np.mean(np.any(covered, axis=0)))
    area_coverage = float(areas[selected].sum() / expected_area)
    endpoints_supported = bool(np.any(covered[0]) and np.any(covered[-1]))
    metrics = {
        "area_coverage": area_coverage,
        "length_coverage": length_coverage,
        "height_coverage": height_coverage,
    }
    supported = (
        area_coverage >= CORNER_EXTENSION_MIN_AREA_COVERAGE
        and length_coverage >= CORNER_EXTENSION_MIN_LENGTH_COVERAGE
        and height_coverage >= CORNER_EXTENSION_MIN_HEIGHT_COVERAGE
        and endpoints_supported
    )
    return supported, metrics


def _corner_mesh_support(
    centers: np.ndarray, normals: np.ndarray, areas: np.ndarray, axes: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    return [
        (centers @ axes[family], centers @ axes[1 - family], centers[:, 1],
         np.abs(normals @ axes[family]), areas)
        for family in range(2)
    ]


def _has_long_corner_gap(planes: list[dict]) -> bool:
    limit = JUNCTION_DISTANCE_M + TOPOLOGY_TOLERANCE_M
    for first in (plane for plane in planes if plane["family"] == 0):
        for second in (plane for plane in planes if plane["family"] == 1):
            y_overlap = min(first["bounds_y"][1], second["bounds_y"][1]) - max(
                first["bounds_y"][0], second["bounds_y"][0]
            )
            if y_overlap <= TOPOLOGY_TOLERANCE_M:
                continue
            x, z = first["offset_m"], second["offset_m"]
            first_span, second_span = first["span_w_m"], second["span_u_m"]
            dist_first = max(first_span[0] - z, 0.0, z - first_span[1])
            dist_second = max(second_span[0] - x, 0.0, x - second_span[1])
            if max(dist_first, dist_second) > limit:
                return True
    return False


def _snap_panel_junctions(
    planes: list[dict],
    corner_mesh_support: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> list[dict]:
    """Close near corners; require mesh support for extensions beyond the legacy snap range."""
    changed = True
    extensions = []
    extension_keys = set()
    while changed:
        changed = False
        for first in (p for p in planes if p["family"] == 0):
            for second in (p for p in planes if p["family"] == 1):
                first_key, second_key = "span_w_m", "span_u_m"
                first_span, second_span = first[first_key], second[second_key]
                first_y, second_y = first["bounds_y"], second["bounds_y"]
                if first_y[0] > second_y[1] and first_y[0] - second_y[1] <= JUNCTION_DISTANCE_M:
                    first_y[0] = second_y[1]; changed = True
                elif second_y[0] > first_y[1] and second_y[0] - first_y[1] <= JUNCTION_DISTANCE_M:
                    second_y[0] = first_y[1]; changed = True
                if first_y[1] < second_y[0] and second_y[0] - first_y[1] <= JUNCTION_DISTANCE_M:
                    first_y[1] = second_y[0]; changed = True
                elif second_y[1] < first_y[0] and first_y[0] - second_y[1] <= JUNCTION_DISTANCE_M:
                    second_y[1] = first_y[0]; changed = True
                if min(first_y[1], second_y[1]) - max(first_y[0], second_y[0]) < -1e-8:
                    continue
                x, z = first["offset_m"], second["offset_m"]
                dist_first = max(first_span[0] - z, 0.0, z - first_span[1])
                dist_second = max(second_span[0] - x, 0.0, x - second_span[1])
                existing_limit = JUNCTION_DISTANCE_M + TOPOLOGY_TOLERANCE_M
                needs_mesh_support = max(dist_first, dist_second) > existing_limit
                evidence = []
                if needs_mesh_support:
                    if corner_mesh_support is None:
                        continue
                    y_overlap = (max(first_y[0], second_y[0]), min(first_y[1], second_y[1]))
                    if y_overlap[1] <= y_overlap[0] + TOPOLOGY_TOLERANCE_M:
                        continue
                    for plane, coordinate, span, distance in (
                        (first, z, first_span, dist_first),
                        (second, x, second_span, dist_second),
                    ):
                        if distance <= existing_limit:
                            continue
                        endpoint = span[0] if coordinate < span[0] else span[1]
                        supported, metrics = _mesh_supports_panel_extension(
                            plane, (endpoint, coordinate), y_overlap,
                            corner_mesh_support[int(plane["family"])],
                        )
                        evidence.append({"plane_id": int(plane.get("id", -1)),
                                         "supported": bool(supported), **metrics})
                    if len(evidence) != sum(
                        distance > existing_limit for distance in (dist_first, dist_second)
                    ) or not all(item["supported"] for item in evidence):
                        continue
                new_first = [min(first_span[0], z), max(first_span[1], z)]
                new_second = [min(second_span[0], x), max(second_span[1], x)]
                changed_first, changed_second = new_first != first_span, new_second != second_span
                if needs_mesh_support and (changed_first or changed_second):
                    key = (int(first.get("id", -1)), int(second.get("id", -1)),
                           round(float(x), 5), round(float(z), 5))
                    if key not in extension_keys:
                        extensions.append({
                            "plane_ids": [key[0], key[1]],
                            "intersection_xz_m": [float(x), float(z)],
                            "extensions_m": [float(dist_first), float(dist_second)],
                            "mesh_support": evidence,
                        })
                        extension_keys.add(key)
                if new_first != first_span:
                    first[first_key] = new_first; changed = True
                if new_second != second_span:
                    second[second_key] = new_second; changed = True
    return extensions


def _add_parallel_carves(planes: list[dict], owner: np.ndarray, vertices: np.ndarray,
                         triangles: np.ndarray, areas: np.ndarray,
                         axes: np.ndarray, vertical_bounds: tuple[float, float]) -> tuple[list[dict], list[dict]]:
    connectors, transitions = [], []
    for plane in planes:
        plane["base_trim_regions"] = [
            {"span_m": list(region["span_m"]), "bounds_y": list(region["bounds_y"])}
            for region in plane["trim_regions"]
        ]
        plane["carve_rects"] = []
    for i, first in enumerate(planes):
        for j in range(i):
            second = planes[j]
            if (first["family"] != second["family"]
                    or np.dot(first["normal_unit"], second["normal_unit"]) < 0.99
                    or abs(first["offset_m"] - second["offset_m"]) >= PARALLEL_CARVE_DISTANCE_M):
                continue
            tangent = axes[1 - first["family"]]
            cuts: dict[int, list[tuple[float, float, float, float]]] = {i: [], j: []}
            overlaps = []
            for first_region in first["trim_regions"]:
                for second_region in second["trim_regions"]:
                    overlap = _rect_intersection(first_region, second_region)
                    if (overlap is None
                            or min(overlap[1] - overlap[0], overlap[3] - overlap[2])
                            <= MIN_CARVE_DIMENSION_M
                            or max(overlap[1] - overlap[0], overlap[3] - overlap[2])
                            <= MIN_CARVE_LONG_DIMENSION_M):
                        continue
                    first_score = _support_score(
                        first, np.flatnonzero(owner == i), vertices, triangles, areas,
                        overlap, tangent, axes[first["family"]]
                    )
                    second_score = _support_score(
                        second, np.flatnonzero(owner == j), vertices, triangles, areas,
                        overlap, tangent, axes[second["family"]]
                    )
                    # Preserve the surface with more local mesh support; residual breaks ties.
                    first_wins = (first_score[1], -first_score[0], first["support_area_m2"]) >= (
                        second_score[1], -second_score[0], second["support_area_m2"]
                    )
                    winner, loser, winner_id, loser_id = (
                        (first, second, i, j) if first_wins else (second, first, j, i)
                    )
                    winner_region = first_region if winner is first else second_region
                    cut_y = [max(winner_region["bounds_y"][0], vertical_bounds[0]),
                             min(winner_region["bounds_y"][1], vertical_bounds[1])]
                    if cut_y[1] <= cut_y[0]:
                        continue
                    loser_cut = (overlap[0], overlap[1], *cut_y)
                    cuts[loser_id].append(loser_cut)
                    loser.setdefault("carve_rects", []).append(loser_cut)
                    overlaps.append((loser_cut, winner, loser, cut_y.copy()))
            for loser_id in (i, j):
                if not cuts[loser_id]:
                    continue
                loser = planes[loser_id]
                remaining = []
                for region in loser["trim_regions"]:
                    pieces = [region]
                    for cut in cuts[loser_id]:
                        pieces = [piece for part in pieces for piece in _subtract_rect(part, cut)]
                    remaining.extend(pieces)
                loser["trim_regions"] = remaining
            for overlap, overlap_winner, overlap_loser, local_y in overlaps:
                if not overlap_loser["trim_regions"]:
                    continue
                overlap_winner["local_support_panel"] = True
                carved_ids = overlap_winner.setdefault("local_support_carved_plane_ids", [])
                loser_plane_id = int(overlap_loser["id"])
                if loser_plane_id not in carved_ids:
                    carved_ids.append(loser_plane_id)
                if abs(first["offset_m"] - second["offset_m"]) > 1e-6:
                    for edge in (overlap[0], overlap[1]):
                        connector = _make_connector(
                            first, second, edge, local_y, axes
                        )
                        connector["connected_plane_ids"] = [int(overlap_winner["id"]), loser_plane_id]
                        connectors.append(connector)
                    color = list(map(int, (np.asarray(first["color_rgb"])
                                           + np.asarray(second["color_rgb"])) // 2))
                    for edge_index, y in enumerate(local_y):
                        if vertical_bounds[0] + 1e-6 < y < vertical_bounds[1] - 1e-6:
                            transitions.append({
                                "plane_ids": [int(overlap_winner["id"]), loser_plane_id],
                                "family": int(first["family"]),
                                "offsets_m": [float(first["offset_m"]), float(second["offset_m"])],
                                "span_m": [float(overlap[0]), float(overlap[1])],
                                "y_m": float(y), "normal_y": -1 if edge_index == 0 else 1,
                                "color_rgb": color,
                            })
    return connectors, transitions


def _cross_section_cycles(
    planes: list[dict], vertical_bounds: tuple[float, float] | None = None,
    diagnostics_path: Path | None = None,
    *, exterior_only: bool = False,
) -> tuple[list[dict], dict]:
    """Keep only panel intervals that belong to a closed loop at each height band."""
    events = sorted({float(y) for plane in planes for region in _plane_regions(plane)
                     for y in region["bounds_y"]})
    kept: dict[int, list[dict]] = {i: [] for i in range(len(planes))}
    band_reports = []
    diagnostic_bands = []
    for y0, y1 in zip(events, events[1:]):
        if y1 - y0 <= 1e-8:
            continue
        y = (y0 + y1) * 0.5
        segments = []
        for pidx, plane in enumerate(planes):
            spans = sorted((r["span_m"] for r in plane["trim_regions"]
                            if r["bounds_y"][0] <= y <= r["bounds_y"][1]))
            merged = []
            for lo, hi in spans:
                if merged and lo <= merged[-1][1] + TOPOLOGY_TOLERANCE_M:
                    merged[-1][1] = max(merged[-1][1], hi)
                else:
                    merged.append([lo, hi])
            segments.extend({"plane": pidx, "axis": plane["axis"], "offset": plane["offset_m"],
                             "span": span, "crossings": []} for span in merged)

        for idx, first in enumerate(segments):
            for second in segments[:idx]:
                if first["axis"] == second["axis"]:
                    continue
                a, b = (first, second) if first["axis"] == "Dir A" else (second, first)
                x, z = a["offset"], b["offset"]
                if (a["span"][0] - TOPOLOGY_TOLERANCE_M <= z <= a["span"][1] + TOPOLOGY_TOLERANCE_M
                        and b["span"][0] - TOPOLOGY_TOLERANCE_M <= x <= b["span"][1] + TOPOLOGY_TOLERANCE_M):
                    node = (round(x, 5), round(z, 5))
                    a["crossings"].append((z, node)); b["crossings"].append((x, node))

        nodes, edges, seen_edges = set(), [], set()
        for segment in segments:
            crossings = sorted(set(segment["crossings"]))
            for (lo, first), (hi, second) in zip(crossings, crossings[1:]):
                if first == second:
                    continue
                key = tuple(sorted((first, second)))
                if key in seen_edges:
                    continue
                seen_edges.add(key)
                nodes.update((first, second))
                edges.append({"a": first, "b": second, "plane": segment["plane"], "span": [lo, hi]})

        adjacency = {node: [] for node in nodes}
        for edge_id, edge in enumerate(edges):
            adjacency[edge["a"]].append((edge["b"], edge_id))
            adjacency[edge["b"]].append((edge["a"], edge_id))
        cycle_edges = set()
        for edge_id, edge in enumerate(edges):
            seen, stack = {edge["a"]}, [edge["a"]]
            while stack:
                node = stack.pop()
                for neighbor, used in adjacency[node]:
                    if used == edge_id or neighbor in seen:
                        continue
                    seen.add(neighbor); stack.append(neighbor)
            if edge["b"] in seen:
                cycle_edges.add(edge_id)

        removed_partitions = 0
        if exterior_only and cycle_edges:
            lines = {i: LineString([edges[i]["a"], edges[i]["b"]]) for i in sorted(cycle_edges)}
            cells = list(polygonize(list(lines.values())))
            if any(cell.interiors for cell in cells):
                raise WallLoopError("Nested wall loops cannot be treated as internal partitions")
            footprint = unary_union(cells)
            if footprint.geom_type != "Polygon" or footprint.interiors or not footprint.is_valid:
                raise WallLoopError("Wall partitions do not have one simple exterior boundary")
            exterior = {i for i, line in lines.items() if footprint.exterior.covers(line)}
            removed_partitions = len(cycle_edges) - len(exterior)
            cycle_edges = exterior
        for edge_id in sorted(cycle_edges):
            edge = edges[edge_id]
            kept[edge["plane"]].append({"span_m": edge["span"], "bounds_y": [y0, y1]})
        # Every surviving connected component must contain a cycle; bridge edges were removed above.
        cyclic_nodes = {node for edge_id in cycle_edges
                        for node in (edges[edge_id]["a"], edges[edge_id]["b"])}
        component_count = 0
        remaining = set(cyclic_nodes)
        while remaining:
            component_count += 1
            stack = [remaining.pop()]
            while stack:
                node = stack.pop()
                for neighbor, edge_id in adjacency[node]:
                    if edge_id in cycle_edges and neighbor in remaining:
                        remaining.remove(neighbor); stack.append(neighbor)
        cycle_rank = len(cycle_edges) - len(cyclic_nodes) + component_count
        simple = component_count == 1 and all(
            sum(edge_id in cycle_edges for _, edge_id in adjacency[node]) == 2
            for node in cyclic_nodes
        )
        band_reports.append({"y_bounds": [y0, y1], "cycle_edge_count": len(cycle_edges),
                             "closed_component_count": component_count if cycle_edges else 0,
                             "cycle_rank": max(0, cycle_rank), "is_closed": bool(cycle_edges),
                             "is_simple_loop": simple, "removed_partition_edges": removed_partitions})
        diagnostic_bands.append({
            "y_bounds_m": [float(y0), float(y1)],
            "sample_y_m": float(y),
            "segments": [{
                "plane_index": int(segment["plane"]),
                "plane_id": int(planes[segment["plane"]].get("id", segment["plane"])),
                "axis": segment["axis"],
                "offset_m": float(segment["offset"]),
                "span_m": list(map(float, segment["span"])),
                "corner_crossings": [{
                    "coordinate_m": float(coordinate),
                    "point_xz_m": list(map(float, point)),
                } for coordinate, point in segment["crossings"]],
            } for segment in segments],
            "candidate_edges": [{
                "a_xz_m": list(map(float, edge["a"])),
                "b_xz_m": list(map(float, edge["b"])),
                "plane_index": int(edge["plane"]),
                "span_m": list(map(float, edge["span"])),
            } for edge in edges],
            "cycle_edge_indices": sorted(map(int, cycle_edges)),
            "cycle_edge_count": len(cycle_edges),
            "closed_component_count": component_count if cycle_edges else 0,
            "cycle_rank": max(0, cycle_rank),
        })

    if not any(band["cycle_edge_count"] for band in band_reports):
        reason = "Fitted planes do not contain a closed, supported horizontal loop"
        _write_cycle_failure_diagnostic(
            diagnostics_path, planes, vertical_bounds, diagnostic_bands, reason
        )
        print(f"[wall enclosure] {reason}; height bands={len(band_reports)}, "
              f"segments={sum(len(band['segments']) for band in diagnostic_bands)}, "
              f"candidate edges={sum(len(band['candidate_edges']) for band in diagnostic_bands)}")
        raise WallLoopError(reason)
    active_bands = [i for i, band in enumerate(band_reports) if band["cycle_edge_count"]]
    participating = [i for i, regions in kept.items() if regions]
    if vertical_bounds is not None:
        floor_y, ceiling_y = map(float, vertical_bounds)
        if ceiling_y <= floor_y:
            raise ValueError("Measured ceiling is not above the measured floor")
        closed_runs = []
        for band in band_reports:
            y0, y1 = map(float, band["y_bounds"])
            if not band["is_closed"]:
                continue
            if closed_runs and abs(y0 - closed_runs[-1][-1][1]) <= 1e-4:
                closed_runs[-1].append((y0, y1))
            else:
                closed_runs.append([(y0, y1)])
        supported_runs = [run for run in closed_runs
                          if run[0][0] <= floor_y + 0.10 and run[-1][1] > floor_y + 1e-4]
        if not supported_runs:
            bands = [(item["y_bounds"], item["is_closed"]) for item in band_reports]
            reason = f"No closed wall run reaches fitted floor height {floor_y:.4f} m"
            _write_cycle_failure_diagnostic(
                diagnostics_path, planes, vertical_bounds, diagnostic_bands, reason
            )
            raise WallLoopError(
                f"Wall planes do not form a closed loop at the fitted floor height {floor_y:.4f}; "
                f"height bands: {bands}"
            )
        wall_run = max(supported_runs, key=lambda run: run[-1][1] - run[0][0])
        floor_y = max(floor_y, wall_run[0][0])
        participating_ids = {
            int(planes[pidx]["id"])
            for pidx in participating
            if not planes[pidx].get("inferred_connector")
        }
        extended = []
        for pidx in participating:
            plane = planes[pidx]
            if plane.get("local_connector"):
                connected_ids = plane.get("connected_plane_ids")
                if connected_ids is not None and not all(cid in participating_ids for cid in connected_ids):
                    continue
            keep_local = bool(plane.get("local_connector"))
            if plane.get("local_support_panel"):
                carved_ids = plane.get("local_support_carved_plane_ids")
                keep_local = True if carved_ids is None else any(cid in participating_ids for cid in carved_ids)
            base_regions = plane.get("base_trim_regions", plane["trim_regions"])
            if keep_local:
                regions = [
                    {"span_m": list(region["span_m"]),
                     "bounds_y": [max(region["bounds_y"][0], floor_y),
                                  min(region["bounds_y"][1], ceiling_y)]}
                    for region in base_regions
                    if min(region["bounds_y"][1], ceiling_y)
                    > max(region["bounds_y"][0], floor_y)
                ]
            else:
                regions = [{"span_m": list(region["span_m"]),
                            "bounds_y": [floor_y, ceiling_y]}
                           for region in base_regions]
            for cut in plane.get("carve_rects", []):
                regions = [piece for region in regions for piece in _subtract_rect(region, cut)]
            plane["trim_regions"] = regions
            if not regions:
                continue
            extended.append(plane)
        final, final_topology = _cross_section_cycles(
            extended, diagnostics_path=diagnostics_path, exterior_only=exterior_only)
        open_bands = [band["y_bounds"] for band in final_topology["height_bands"]
                      if not band["is_closed"]]
        if open_bands:
            raise WallLoopError(f"Extended wall enclosure has open height bands: {open_bands}")
        return final, {
            "supported_height_bands": band_reports,
            "closed_height_band_count": len(active_bands),
            "extended_to_floor_ceiling": [floor_y, ceiling_y],
            "pruned_panel_count": len(planes) - len(participating),
            "final_topology": final_topology,
        }
    for pidx, plane in enumerate(planes):
        plane["trim_regions"] = kept[pidx]
    return [p for p in planes if p["trim_regions"]], {
        "height_bands": band_reports,
        "closed_height_band_count": len(active_bands),
        "pruned_panel_count": len(planes) - len(participating),
    }


def _copy_planes_for_topology(planes: list[dict]) -> list[dict]:
    return [
        {**plane, "trim_regions": [
            {**region, "span_m": list(region["span_m"]),
             "bounds_y": list(region["bounds_y"])}
            for region in plane["trim_regions"]
        ]}
        for plane in planes
    ]


def _recover_wall_loop(planes, bounds, support_loader):
    """Retry with fitted planes before optional overlap carves and supported corner repairs."""
    trial = _copy_planes_for_topology(planes)
    extensions = []
    try:
        recovered, topology = _cross_section_cycles(_copy_planes_for_topology(trial), bounds)
    except WallLoopError:
        support = support_loader()
        # Measure each proposed corner against the original spans. Repairs cannot chain.
        for i, first in enumerate(planes):
            for j, second in enumerate(planes[:i]):
                if first["family"] == second["family"]:
                    continue
                y0 = max(bounds[0], first["bounds_y"][0], second["bounds_y"][0])
                y1 = min(bounds[1], first["bounds_y"][1], second["bounds_y"][1])
                if y1 - y0 < max(1.0, 0.5 * (bounds[1] - bounds[0])):
                    continue
                additions = []
                for k, plane, coordinate in ((i, first, second["offset_m"]),
                                              (j, second, first["offset_m"])):
                    span = plane["trim_regions"][0]["span_m"]
                    endpoint = min(max(coordinate, span[0]), span[1])
                    distance = abs(endpoint - coordinate)
                    if distance <= 1e-8:
                        continue
                    if distance > min(RECOVERY_MAX_CORNER_EXTENSION_M, 0.25 * (span[1] - span[0])):
                        break
                    # Check actual position evidence even for a short extension in this retry.
                    supported, metrics = _mesh_supports_panel_extension(
                        plane, (endpoint, coordinate), (y0, y1), support[plane["family"]]
                    )
                    other = second if k == i else first
                    # A near miss of the existing snap can recover from partial observed wall support.
                    near_legacy_limit = distance <= JUNCTION_DISTANCE_M + 3 * TOPOLOGY_TOLERANCE_M
                    other_reaches_corner = (
                        other["trim_regions"][0]["span_m"][0] <= plane["offset_m"]
                        <= other["trim_regions"][0]["span_m"][1]
                    )
                    if (not supported and near_legacy_limit and other_reaches_corner
                            and metrics["area_coverage"] >= 0.05
                            and metrics["length_coverage"] >= 0.50
                            and metrics["height_coverage"] >= 0.25):
                        supported = True
                        metrics["partial_support_near_snap_limit"] = True
                    if not supported:
                        break
                    additions.append((k, coordinate, distance, metrics))
                else:
                    for k, coordinate, distance, metrics in additions:
                        span = trial[k]["trim_regions"][0]["span_m"]
                        span[:] = [min(span[0], coordinate), max(span[1], coordinate)]
                        extensions.append({
                            "plane_id": planes[k]["id"], "target_m": coordinate,
                            "length_m": distance, "support_y_m": [y0, y1], **metrics,
                        })
        if not extensions:
            raise WallLoopError("No corner extension fits the recovery limits and has observed wall support")
        if sum(item.get("partial_support_near_snap_limit", False) for item in extensions) > 1:
            raise WallLoopError("Wall recovery needs more than one partially observed corner")
        recovered, topology = _cross_section_cycles(trial, bounds)
    if not all(band["is_simple_loop"] for band in topology["final_topology"]["height_bands"]):
        raise WallLoopError("Wall recovery did not produce one simple loop at every height")
    topology["wall_loop_recovery"] = {"corner_extensions": extensions,
                                      "used_uncarved_panels": True}
    return recovered, topology


def _observed_corner_support(regions_dir, vertices, triangles, areas, info):
    manifest = json.loads((regions_dir / "wall_regions_manifest.json").read_text())
    observed = []
    for path in manifest["wall_meshes"]:
        data = PlyData.read(path, known_list_len={"face": {"vertex_indices": 3}})["face"].data
        if not len(data):
            continue
        use = np.ones(len(data), dtype=bool)
        for flag in ("is_hole_fill", "semantic_category_id"):
            if flag in data.dtype.names:
                use &= data[flag] == 0
        observed.append(use)
    mask = np.concatenate(observed) if observed else np.empty(0, dtype=bool)
    if len(mask) != len(triangles):
        raise WallLoopError("Observed wall evidence does not align with fitted triangles")
    corners = vertices[triangles[mask]]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.maximum(2 * areas[mask, None], 1e-12)
    return _corner_mesh_support(info["centers"][mask], normals, areas[mask], info["axes"])


def _extend_supported_plane_to_close_floor_slice(
    planes: list[dict], floor_y: float,
) -> list[dict]:
    """Close the floor slice with supported panel extensions, preserving overlap cuts."""
    target_y = floor_y + FLOOR_CONTOUR_HEIGHT_M
    try:
        _, topology = _cross_section_cycles(_copy_planes_for_topology(planes))
    except ValueError:
        return []
    if any(band["is_closed"] and band["y_bounds"][0] <= target_y <= band["y_bounds"][1]
           for band in topology["height_bands"]):
        return []

    options = []
    for plane_index, plane in enumerate(planes):
        if plane.get("inferred_connector"):
            continue
        for region_index, region in enumerate(plane["trim_regions"]):
            lower, upper = map(float, region["bounds_y"])
            if lower <= target_y or upper <= target_y:
                continue
            span_length = float(region["span_m"][1] - region["span_m"][0])
            options.append(((lower - floor_y) * span_length, plane_index, region_index, lower))

    def closes_floor(extensions: list[tuple]) -> bool:
        trial = _copy_planes_for_topology(planes)
        for _, plane_index, region_index, _ in extensions:
            trial[plane_index]["trim_regions"][region_index]["bounds_y"][0] = floor_y
        for plane in trial:
            for cut in plane.get("carve_rects", []):
                plane["trim_regions"] = [piece for region in plane["trim_regions"]
                                         for piece in _subtract_rect(region, cut)]
        try:
            _, trial_topology = _cross_section_cycles(trial)
        except ValueError:
            return False
        return any(band["is_closed"] and band["y_bounds"][0] <= target_y <= band["y_bounds"][1]
                   for band in trial_topology["height_bands"])

    candidates = [[option] for option in options if closes_floor([option])]
    if not candidates and options and closes_floor(options):
        # Several missing panels may need to reach the floor together; prune redundant extensions.
        group = options.copy()
        for option in sorted(options, reverse=True):
            without = [item for item in group if item != option]
            if closes_floor(without):
                group = without
        candidates.append(group)

    if not candidates:
        return []
    selected = min(candidates, key=lambda group: sum(item[0] for item in group))
    repairs = []
    for _, plane_index, region_index, original_lower in selected:
        plane = planes[plane_index]
        plane["trim_regions"][region_index]["bounds_y"][0] = floor_y
        plane["bounds_y"][0] = min(float(plane["bounds_y"][0]), floor_y)
        repairs.append({
            "plane_id": int(plane["id"]),
            "source_region_ids": list(map(int, plane.get("source_region_ids", []))),
            "extended_from_y_m": original_lower,
            "extended_to_y_m": floor_y,
            "reason": "required to close the wall contour at the floor projection height",
        })
    for plane_index in {item[1] for item in selected}:
        plane = planes[plane_index]
        for cut in plane.get("carve_rects", []):
            plane["trim_regions"] = [piece for region in plane["trim_regions"]
                                     for piece in _subtract_rect(region, cut)]
        if "base_trim_regions" in plane:
            plane["base_trim_regions"] = [
                {"span_m": list(region["span_m"]), "bounds_y": list(region["bounds_y"])}
                for region in plane["trim_regions"]
            ]
    return repairs


def _split_panels_at_transitions(planes: list[dict], transitions: list[dict]) -> None:
    height_cuts = sorted({float(item["y_m"]) for item in transitions})
    span_cuts: dict[int, set[float]] = {}
    for item in transitions:
        for plane_id in item["plane_ids"]:
            span_cuts.setdefault(plane_id, set()).update(item["span_m"])
    for plane in planes:
        for item in transitions:
            if int(plane["id"]) not in item["plane_ids"] and int(plane["family"]) != item["family"]:
                span_cuts.setdefault(int(plane["id"]), set()).update(item["offsets_m"])
        split_regions = []
        for region in plane["trim_regions"]:
            u0, u1 = region["span_m"]
            y0, y1 = region["bounds_y"]
            us = sorted({u0, u1, *(u for u in span_cuts.get(int(plane["id"]), ())
                                      if u0 + 1e-8 < u < u1 - 1e-8)})
            ys = sorted({y0, y1, *(y for y in height_cuts if y0 + 1e-8 < y < y1 - 1e-8)})
            split_regions.extend(
                {"span_m": [lo, hi], "bounds_y": [bottom, top]}
                for lo, hi in zip(us, us[1:])
                for bottom, top in zip(ys, ys[1:])
            )
        plane["trim_regions"] = split_regions


def _build_planes(regions_dir: Path) -> tuple[list[dict], np.ndarray, np.ndarray, np.ndarray,
                                               np.ndarray, np.ndarray, dict]:
    source_mesh = regions_dir / "wall_regions_colored.ply"
    region_manifest = json.loads((regions_dir / "wall_regions_manifest.json").read_text())
    fit_manifest = json.loads((regions_dir / "wall_region_planes_manifest.json").read_text())
    label_path = regions_dir / region_manifest.get("triangle_labels_file", "wall_regions_triangle_labels.npy")
    if not source_mesh.is_file() or not label_path.is_file():
        raise ValueError(f"Expected colored PLY and triangle-label sidecar in {regions_dir}")
    mesh = o3d.io.read_triangle_mesh(str(source_mesh))
    vertices, triangles, labels = np.asarray(mesh.vertices), np.asarray(mesh.triangles), np.load(label_path)
    if not len(triangles) or labels.ndim != 1 or len(labels) != len(triangles):
        raise ValueError("Wall-region PLY and triangle-label sidecar are empty or misaligned")
    axes = np.asarray(fit_manifest["orthogonal_horizontal_normal_directions"], dtype=float)
    if axes.shape == (3, 3):
        axes = axes[:2]
    if axes.shape != (2, 3):
        raise ValueError("Plane manifest must contain two horizontal normal directions")
    axis_lengths = np.linalg.norm(axes, axis=1)
    if not np.isfinite(axes).all() or np.any(axis_lengths <= 1e-8):
        raise ValueError("Plane manifest contains invalid horizontal directions")
    axes /= axis_lengths[:, None]
    areas = _triangle_areas(vertices, triangles)
    centers = vertices[triangles].mean(axis=1)
    instances_dir = regions_dir.parent
    floor_y, ceiling_y, _, floor_center_xz, floor_points, floor_weights, ceiling_points, ceiling_weights = (
        wall_fit._vertical_enclosure_bounds(
            instances_dir, vertices, centers, areas, include_ceilings=False
        )
    )
    owner = np.full(len(triangles), -1, dtype=int)
    planes, excluded_small_support, excluded_nonvertical = [], [], []
    for pidx, item in enumerate(fit_manifest.get("planes", [])):
        region_ids = sorted(set(map(int, item["source_region_ids"])))
        if float(item.get("fit_area_scene_units_squared", 0.0)) < wall_fit.MIN_WALL_PLANE_FINAL_SUPPORT_AREA_M2:
            excluded_small_support.append({"region_id": int(item["region_id"]),
                                           "support_area_scene_units_squared": float(
                                               item.get("fit_area_scene_units_squared", 0.0))})
            continue
        faces = np.flatnonzero(np.isin(labels, region_ids))
        if not len(faces):
            continue
        family = int(item["orientation_family"])
        if family not in (0, 1):
            excluded_nonvertical.append({"region_id": int(item["region_id"]),
                                         "orientation_family": family})
            continue
        if np.any(owner[faces] >= 0):
            raise ValueError("A source triangle belongs to more than one fitted plane")
        pidx = len(planes)
        owner[faces] = pidx
        normal = np.asarray(item["normal"], dtype=float)
        normal_length = np.linalg.norm(normal)
        if not np.isfinite(normal).all() or normal_length <= 1e-8:
            raise ValueError(f"Plane {item['region_id']} has an invalid normal")
        normal /= normal_length
        denominator = float(normal @ axes[family])
        if abs(denominator) < 0.99:
            raise ValueError(f"Plane {item['region_id']} is not aligned to its declared direction")
        coordinate = -float(item["offset"]) / denominator
        tangent = axes[1 - family]
        points = vertices[triangles[faces]].reshape(-1, 3)
        # shortcut: support uses a projected bounding interval; preserve holes as polygons if needed.
        span = [float((points @ tangent).min()), float((points @ tangent).max())]
        source_bounds = [float(points[:, 1].min()), float(points[:, 1].max())]
        plane = {
            "id": pidx, "name": f"wall_plane_{int(item['region_id']):03d}",
            "axis": "Dir A" if family == 0 else "Dir B", "family": family,
            "offset_m": coordinate, "normal_unit": normal.tolist(),
            ("span_w_m" if family == 0 else "span_u_m"): span,
            "bounds_y": source_bounds, "source_bounds_y": source_bounds,
            "source_faces": faces, "source_region_ids": region_ids,
            "support_area_m2": float(areas[faces].sum()),
            "color_rgb": list(map(int, item["color_rgb"])), "inferred_connector": False,
        }
        lo, hi, source = wall_fit._local_vertical_bounds(
            plane, floor_points, floor_weights, ceiling_points, ceiling_weights,
            (floor_y, ceiling_y), axes[family], tangent,
            support_distance_m=FLOOR_CEILING_SEARCH_DISTANCE_M,
        )
        plane["bounds_y"] = [float(lo), float(hi)]
        plane["vertical_bounds_source"] = source
        plane["trim_regions"] = [{"span_m": span.copy(), "bounds_y": [float(lo), float(hi)]}]
        planes.append(plane)
    if not planes:
        raise ValueError("Plane manifest contains no supported wall planes")
    # The region labels are already a one-owner partition; retained owners are audited again after carving.
    mesh_supported_corner_extensions = []
    if len(planes) > 1:
        _snap_panel_junctions(planes)
    if _has_long_corner_gap(planes):
        triangle_normals = np.cross(
            vertices[triangles[:, 1]] - vertices[triangles[:, 0]],
            vertices[triangles[:, 2]] - vertices[triangles[:, 0]],
        )
        normal_lengths = np.linalg.norm(triangle_normals, axis=1)
        triangle_normals = np.divide(
            triangle_normals, normal_lengths[:, None], out=np.zeros_like(triangle_normals),
            where=normal_lengths[:, None] > 1e-12,
        )
        corner_mesh_support = _corner_mesh_support(centers, triangle_normals, areas, axes)
        mesh_supported_corner_extensions = _snap_panel_junctions(planes, corner_mesh_support)
    if len(planes) > 1:
        for plane in planes:
            span_key = "span_w_m" if plane["family"] == 0 else "span_u_m"
            plane["trim_regions"] = [{"span_m": list(plane[span_key]),
                                      "bounds_y": list(plane["bounds_y"])}]
    return planes, owner, vertices, triangles, labels, areas, {
        "axes": axes, "mesh": mesh, "source_mesh": source_mesh, "centers": centers,
        "floor_y": float(floor_y), "ceiling_y": float(ceiling_y),
        "floor_center_xz": floor_center_xz.tolist(),
        "mesh_supported_corner_extensions": mesh_supported_corner_extensions,
        "excluded_small_support": excluded_small_support,
        "excluded_nonvertical": excluded_nonvertical,
        "black_region_ids": [int(region["region_id"]) for region in region_manifest.get("regions", [])
                             if region.get("painted_black", region.get("color_rgb") == [0, 0, 0])],
    }


def _weld_shell(plane_meshes: list[trimesh.Trimesh], floor_y: float,
                ceiling_y: float, diagnostics_path: Path | None = None) -> tuple[trimesh.Trimesh, dict]:
    shell = trimesh.util.concatenate(plane_meshes)
    face_colors = np.asarray(shell.visual.face_colors).copy()
    shell.merge_vertices(digits_vertex=5)
    shell.remove_unreferenced_vertices()
    edge_counts = np.bincount(shell.edges_unique_inverse, minlength=len(shell.edges_unique))
    duplicate_count = 0
    face_sources = None
    if np.any(edge_counts > 2):
        face_sources = np.repeat(np.arange(len(plane_meshes)), [len(mesh.faces) for mesh in plane_meshes])
        faces = np.asarray(shell.faces)
        # A cyclic rotation preserves winding. Oppositely wound faces need a geometry diagnosis.
        columns = (np.argmin(faces, axis=1)[:, None] + np.arange(3)) % 3
        _, keep = np.unique(np.take_along_axis(faces, columns, axis=1), axis=0, return_index=True)
        duplicate_count = len(faces) - len(keep)
        if duplicate_count:
            keep.sort()
            face_sources = face_sources[keep]
            face_colors = face_colors[keep]
            shell.update_faces(keep)
            shell.remove_unreferenced_vertices()
            edge_counts = np.bincount(shell.edges_unique_inverse, minlength=len(shell.edges_unique))
    boundary = shell.edges_unique[edge_counts == 1]
    nonmanifold_count = int(np.count_nonzero(edge_counts > 2))
    if len(boundary):
        y = shell.vertices[boundary, 1]
        at_caps = (((np.abs(y[:, 0] - floor_y) <= 1e-5)
                    & (np.abs(y[:, 1] - floor_y) <= 1e-5))
                   | ((np.abs(y[:, 0] - ceiling_y) <= 1e-5)
                      & (np.abs(y[:, 1] - ceiling_y) <= 1e-5)))
        cap_count = int(at_caps.sum())
    else:
        cap_count = 0
    side_count = int(len(boundary) - cap_count)
    report = {
        "is_closed_between_floor_and_ceiling": side_count == 0 and nonmanifold_count == 0,
        "floor_ceiling_boundary_edge_count": cap_count,
        "side_boundary_edge_count": side_count,
        "nonmanifold_edge_count": nonmanifold_count,
        "removed_duplicate_face_count": duplicate_count,
        "welded_vertex_count": int(len(shell.vertices)),
    }
    if not report["is_closed_between_floor_and_ceiling"]:
        side_edges = boundary[~at_caps] if len(boundary) else np.empty((0, 2), dtype=np.int64)
        side_edge_vertices = np.round(shell.vertices[side_edges], 5).tolist()
        nonmanifold_ids = np.flatnonzero(edge_counts > 2)
        nonmanifold_vertices = np.round(shell.vertices[shell.edges_unique[nonmanifold_ids]], 5).tolist()
        if diagnostics_path is not None:
            try:
                # Group face incidences once, including all faces on each rejected edge.
                edge_order = np.argsort(shell.edges_unique_inverse, kind="stable")
                offsets = np.r_[0, edge_counts.cumsum()]
                diagnostics_path.write_text(json.dumps({
                    **report, "side_edges_xyz_m": side_edge_vertices,
                    "nonmanifold_edges": [
                        {"vertices_xyz_m": points, "incident_patch_indices":
                         face_sources[edge_order[offsets[index]:offsets[index + 1]] // 3].tolist()}
                        for index, points in zip(nonmanifold_ids, nonmanifold_vertices)
                    ],
                }, indent=2) + "\n")
                shell.export(diagnostics_path.with_suffix(".ply"))
            except (OSError, ValueError) as error:
                print(f"[wall enclosure] Could not save welded shell diagnostics: {error}",
                      file=sys.stderr)
        raise WallWeldError(
            f"Assembled shell has {side_count} open side edges and "
            f"{nonmanifold_count} non-manifold edges in [{floor_y:.5f}, {ceiling_y:.5f}]; "
            f"open edge samples: {side_edge_vertices[:4]}; "
            f"non-manifold edge samples: {nonmanifold_vertices[:4]}",
            nonmanifold_edges=nonmanifold_count,
        )

    # PLY vertex colors interpolate across shared vertices; split color seams after topology validation.
    corner_ids = shell.faces.reshape(-1)
    corner_colors = np.repeat(face_colors, 3, axis=0)
    unique_corners, inverse = np.unique(
        np.column_stack((corner_ids, corner_colors)), axis=0, return_inverse=True
    )
    colored_shell = trimesh.Trimesh(
        vertices=shell.vertices[unique_corners[:, 0]],
        faces=inverse.reshape(-1, 3),
        visual=trimesh.visual.ColorVisuals(
            vertex_colors=unique_corners[:, 1:].astype(np.uint8)
        ),
        process=False,
    )
    report["color_seam_vertex_count"] = int(len(colored_shell.vertices) - len(shell.vertices))
    report["export_vertex_count"] = int(len(colored_shell.vertices))
    return colored_shell, report


def _source_triangle_colors(region_manifest: dict) -> np.ndarray:
    colors = []
    for path in region_manifest.get("wall_meshes", []):
        mesh = o3d.io.read_triangle_mesh(str(path))
        vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
        if not len(vertices) or not len(faces):
            continue
        vertex_colors = np.asarray(mesh.vertex_colors)
        if len(vertex_colors) != len(vertices):
            vertex_colors = np.full((len(vertices), 3), 0.7, dtype=np.float64)
        colors.append(vertex_colors[faces].mean(axis=1))
    return np.vstack(colors) if colors else np.empty((0, 3), dtype=np.float64)


def _assemble(
    regions_dir: Path, diagnostics_path: Path | None = None,
) -> tuple[Path, Path, dict]:
    loaded = _build_planes(regions_dir)
    try:
        return _assemble_loaded(regions_dir, loaded, diagnostics_path)
    except WallWeldError as original:
        if not original.nonmanifold_edges:
            raise
        try:
            result = _assemble_loaded(regions_dir, loaded, diagnostics_path, exterior_only=True)
        except ValueError as recovery_error:
            raise WallWeldError(f"{original}. Exterior repair rejected: {recovery_error}") from recovery_error
        print("[wall enclosure] removed internal partitions from wall shell")
        return result


def _assemble_loaded(regions_dir, loaded, diagnostics_path, *, exterior_only=False):
    original_planes, owner, vertices, triangles, labels, areas, info = loaded
    planes, info = _copy_planes_for_topology(original_planes), info.copy()
    axes, source_mesh = info["axes"], info["source_mesh"]
    connectors, transitions = _add_parallel_carves(
        planes, owner, vertices, triangles, areas, axes,
        (info["floor_y"], info["ceiling_y"]),
    )
    planes.extend(connectors)
    inferred_floor_closures = _extend_supported_plane_to_close_floor_slice(
        planes, info["floor_y"]
    )
    bounds = (info["floor_y"], info["ceiling_y"])
    try:
        planes, topology = _cross_section_cycles(
            planes, bounds, diagnostics_path, exterior_only=exterior_only)
    except WallLoopError as original:
        if exterior_only:
            raise
        try:
            planes, topology = _recover_wall_loop(
                original_planes, bounds,
                lambda: _observed_corner_support(regions_dir, vertices, triangles, areas, info),
            )
        except WallLoopError as recovery_error:
            raise WallLoopError(f"{original}. Recovery rejected: {recovery_error}") from recovery_error
        # The retry uses the original panel spans and has no carved transitions.
        transitions, inferred_floor_closures = [], []
    if exterior_only:
        bands = topology["final_topology"]["height_bands"]
        if not all(band["is_simple_loop"] for band in bands) or not any(
            band["removed_partition_edges"] for band in [*bands, *topology["supported_height_bands"]]
        ):
            raise WallLoopError("No internal partition can be removed while preserving a simple exterior")
        topology["removed_internal_partitions"] = True
    topology["inferred_floor_closure_planes"] = inferred_floor_closures
    info["floor_y"], info["ceiling_y"] = topology["extended_to_floor_ceiling"]
    transitions = [item for item in transitions
                   if info["floor_y"] + 1e-4 < float(item["y_m"])
                   < info["ceiling_y"] - 1e-4]
    surviving_ids = {int(plane["id"]) for plane in planes if not plane["inferred_connector"]}
    transitions = [transition for transition in transitions
                   if set(transition["plane_ids"]).issubset(surviving_ids)]
    _split_panels_at_transitions(planes, transitions)
    # Reindex surviving panels while keeping one source-region owner per triangle.
    owner_map = {int(plane["id"]): i for i, plane in enumerate(planes) if not plane["inferred_connector"]}
    final_owner = np.full(len(triangles), -1, dtype=np.int32)
    for old_id, new_id in owner_map.items():
        final_owner[owner == old_id] = new_id
    if final_owner.ndim != 1 or len(final_owner) != len(triangles):
        raise ValueError("Assembled support ownership lost triangle alignment")

    plane_meshes = []
    manifest_planes = []
    for index, plane in enumerate(planes):
        source_plane_id = int(plane["id"])
        plane["id"] = index + 1
        plane["name"] = f"wall_panel_{index + 1:03d}"
        plane_vertices, plane_faces = wall_fit._plane_quad_geometry(plane, axes[0], axes[1])
        rgba = np.tile([*plane["color_rgb"], 128], (len(plane_vertices), 1))
        plane_meshes.append(trimesh.Trimesh(vertices=plane_vertices, faces=plane_faces,
                                             visual=trimesh.visual.ColorVisuals(vertex_colors=rgba),
                                             process=False))
        source_ids = sorted(map(int, np.unique(labels[final_owner == index]))) if not plane["inferred_connector"] else []
        owned_count = int(np.count_nonzero(final_owner == index)) if not plane["inferred_connector"] else 0
        manifest_planes.append({
            "name": plane["name"], "source_plane_id": source_plane_id,
            "source_region_ids": source_ids, "triangle_count": owned_count,
            "axis": plane["axis"], "normal": plane["normal_unit"],
            "offset_m": float(plane["offset_m"]), "trim_regions": plane["trim_regions"],
            "equation": {
                "normal": axes[plane["family"]].tolist(),
                "constant": -float(plane["offset_m"]),
                "form": "normal dot position + constant = 0",
            },
            "color_rgb": plane["color_rgb"], "inferred_connector": bool(plane["inferred_connector"]),
            "vertical_bounds_source": plane.get("vertical_bounds_source", "parallel overlap connector"),
            "trim_region_count": len(plane["trim_regions"]),
        })

    region_manifest = json.loads((regions_dir / "wall_regions_manifest.json").read_text())
    support_colors = _source_triangle_colors(region_manifest)
    support_centers = info["centers"]
    if len(support_colors) != len(final_owner):
        raise ValueError("Original wall colors are not aligned with assembled support triangles")
    category_ids_file = region_manifest.get("semantic_category_ids_file")
    if category_ids_file:
        category_ids_path = regions_dir / category_ids_file
        semantic_category_ids = np.load(category_ids_path)
        if semantic_category_ids.shape != (len(final_owner),):
            raise ValueError("Semantic category IDs are not aligned with assembled wall triangles")
    else:
        semantic_category_ids = np.zeros(len(final_owner), dtype=np.uint8)
    wall_color_support = semantic_category_ids == 0

    patches = []
    for index, (plane, mesh) in enumerate(zip(planes, plane_meshes)):
        owned = final_owner == index
        equation = manifest_planes[index]["equation"]
        panel_center = np.asarray(mesh.vertices).mean(axis=0)
        floor_center_xz = np.asarray(info["floor_center_xz"], dtype=np.float64)
        wall_normal = np.asarray(equation["normal"], dtype=np.float64)
        inward_hint = np.array([floor_center_xz[0] - panel_center[0], 0.0,
                                floor_center_xz[1] - panel_center[2]])
        relief_direction = wall_normal * (1.0 if inward_hint @ wall_normal >= 0 else -1.0)
        color_support = owned & wall_color_support
        patches.append({
            "name": plane["name"], "mesh": mesh,
            "plane_equation": [*equation["normal"], equation["constant"]],
            "relief_direction": relief_direction.tolist(),
            "support_centers": support_centers[color_support],
            "support_areas": areas[color_support],
            "support_colors": support_colors[color_support],
        })

    transition_meshes = [_make_horizontal_transition(transition, axes) for transition in transitions]
    for index, mesh in enumerate(transition_meshes):
        if len(mesh.faces):
            triangle = np.asarray(mesh.vertices)[np.asarray(mesh.faces)[0]]
            normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
            normal /= max(float(np.linalg.norm(normal)), 1e-12)
            offset = -float(normal @ triangle[0])
        else:
            normal, offset = np.array([0.0, 1.0, 0.0]), 0.0
        patches.append({
            "name": f"wall_transition_{index + 1:03d}", "mesh": mesh,
            "plane_equation": [*normal, offset],
            "support_centers": np.empty((0, 3)),
            "support_areas": np.empty(0),
            "support_colors": np.empty((0, 3)),
        })

    regularize_planar_patches(patches, neutral_reference_rgb=(0.88, 0.88, 0.86))
    for index, patch in enumerate(patches[:len(planes)]):
        manifest_planes[index]["pattern_classification"] = patch["pattern_classification"]
        manifest_planes[index]["color_split"] = patch["color_split"]
        manifest_planes[index]["regularization"] = patch["regularization"]
    plane_meshes = [patch["mesh"] for patch in patches[:len(planes)]]
    transition_meshes = [patch["mesh"] for patch in patches[len(planes):]]
    base = trimesh.load(source_mesh, force="mesh", process=False)
    combined = trimesh.util.concatenate([base, *plane_meshes, *transition_meshes])
    shell, shell_topology = _weld_shell(
        [*plane_meshes, *transition_meshes], info["floor_y"], info["ceiling_y"],
        regions_dir / "wall_weld_failure.json" if diagnostics_path is not None else None,
    )
    if "wall_loop_recovery" in topology:
        print(f"[wall enclosure] recovered supported side loop: {topology['wall_loop_recovery']}")
    output_ply = regions_dir / "wall_regions_assembled.ply"
    output_shell = regions_dir / "wall_regions_assembled_shell.ply"
    output_manifest = regions_dir / "wall_region_assembly_manifest.json"
    combined.export(output_ply)
    shell.export(output_shell)
    assigned_count = int(np.count_nonzero(final_owner >= 0))
    black_mask = np.isin(labels, info["black_region_ids"])
    topology_pruned_mask = ((owner >= 0) & ~np.isin(owner, list(owner_map))
                            & (final_owner < 0))
    trimmed_mask = ((owner >= 0) & np.isin(owner, list(owner_map)) & (final_owner < 0))
    fit_unassigned_mask = (final_owner < 0) & ~black_mask & ~topology_pruned_mask & ~trimmed_mask
    result = {
        "algorithm": "local_support_preserving_carves_with_closed_shell_transitions",
        "input_plane_manifest": str(regions_dir / "wall_region_planes_manifest.json"),
        "input_mesh": str(source_mesh), "triangle_owner_file": "wall_regions_assembled_triangle_owners.npy",
        "triangle_count": int(len(triangles)), "assigned_triangle_count": assigned_count,
        "unassigned_triangle_count": int(len(triangles) - assigned_count),
        "unassigned_triangle_reasons": {
            "black_region": int(black_mask.sum()),
            "plane_removed_for_lack_of_closed_loop": int(topology_pruned_mask.sum()),
            "support_trimmed_outside_closed_panel": int(trimmed_mask.sum()),
            "no_fitted_plane": int(fit_unassigned_mask.sum()),
        },
        "semantic_category_color_samples_excluded": int(np.count_nonzero(semantic_category_ids)),
        "junction_extension_distance_m": JUNCTION_DISTANCE_M,
        "mesh_supported_corner_extensions": info["mesh_supported_corner_extensions"],
        "topology_tolerance_m": TOPOLOGY_TOLERANCE_M,
        "parallel_carve_distance_m": PARALLEL_CARVE_DISTANCE_M,
        "floor_ceiling_search_distance_m": FLOOR_CEILING_SEARCH_DISTANCE_M,
        "excluded_small_support_planes": info["excluded_small_support"],
        "excluded_nonvertical_planes": info["excluded_nonvertical"],
        "floor_y": info["floor_y"], "ceiling_y": info["ceiling_y"],
        "topology": topology, "panel_count": len(manifest_planes),
        "connector_count": (sum(p["inferred_connector"] for p in manifest_planes)
                            + len(transitions)),
        "horizontal_transition_count": len(transitions),
        "horizontal_transitions": transitions,
        "shell_topology": shell_topology, "planes": manifest_planes,
        "combined_ply": str(output_ply), "shell_ply": str(output_shell),
    }
    np.save(regions_dir / result["triangle_owner_file"], final_owner)
    output_manifest.write_text(json.dumps(result, indent=2) + "\n")
    return output_ply, output_manifest, result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regions-dir", type=Path, required=True,
                        help="Directory containing wall-region and fitted-plane artifacts")
    args = parser.parse_args()
    try:
        ply, manifest_path, result = _assemble(args.regions_dir)
    except (OSError, ValueError, KeyError, IndexError, json.JSONDecodeError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Assembled {result['panel_count']} wall panels, including {result['connector_count']} connectors; "
          f"{result['assigned_triangle_count']} / {result['triangle_count']} triangles have one panel owner")
    print(f"Preview PLY: {ply}\nWelded shell PLY: {result['shell_ply']}\nManifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

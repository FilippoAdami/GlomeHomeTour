"""Generic inter-room doorway correspondence matcher and coaxial portal alignment engine.

Pairs doorways across scans using mobile ARCore camera transit paths, enforces exact
coaxial portal alignment (zero lateral error along opening tangents), and automatically
discovers physical partition wall thicknesses under non-penetration / bounded overlap constraints.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import trimesh

try:
    from .scan_loader import (
        REGULARIZED_FLOOR_OVERLAP_TOLERANCE_M2,
        ScanData,
        regularized_floor_footprint,
        transform_floor_footprint,
    )
except (ImportError, ValueError):
    from scan_loader import (
        REGULARIZED_FLOOR_OVERLAP_TOLERANCE_M2,
        ScanData,
        regularized_floor_footprint,
        transform_floor_footprint,
    )

try:
    from .passage_alignment import PassageLayout, PassageLink, tracking_continuity, tracking_prior
except ImportError:
    from passage_alignment import PassageLayout, PassageLink, tracking_continuity, tracking_prior

logger = logging.getLogger("door_alignment")
MAX_PASSAGE_DOOR_DISTANCE_M = .85


class DoorClearanceError(RuntimeError):
    def __init__(self, scan_from, scan_to, message):
        super().__init__(message)
        self.scan_from, self.scan_to = scan_from, scan_to



@dataclass
class DoorPairing:
    """Pairing correspondence between two doorways across adjacent rooms."""
    scan_from: str
    scan_to: str
    door_from: Dict[str, Any]
    door_to: Dict[str, Any]
    pierce_point_from: np.ndarray
    pierce_point_to: np.ndarray
    relative_rotation: np.ndarray       # 3x3 cardinal rotation matrix
    yaw_deg: float
    description: str


class DoorAlignmentEngine:
    """Solves inter-room door correspondences and coaxial portal registrations."""

    def __init__(self, max_overlap_pct: float = 2.0):
        self.max_overlap_pct = max_overlap_pct
        self.passage_links: list[PassageLink] = []
        self.root_scan: str | None = None
        self.passage_layout: PassageLayout | None = None
        self.active_door_pairings: list[DoorPairing] = []

    @staticmethod
    def _scan_sort_key(name: str) -> Tuple[int, str]:
        tail = name.split("_")[-1]
        return (int(tail) if tail.isdigit() else 10**9, name)

    @staticmethod
    def _make_pairing(
        s_from_name: str,
        s_to_name: str,
        door_from: Dict[str, Any],
        door_to: Dict[str, Any],
        exit_point_from: np.ndarray,
        walk_start_to: np.ndarray,
    ) -> DoorPairing:
        n_from = door_from["normal"]
        n_to = door_to["normal"]
        R_rel, yaw_deg = DoorAlignmentEngine._solve_cardinal_rotation(n_from, n_to)
        desc = (
            f"{s_from_name} ({door_from['description']}) <-> "
            f"{s_to_name} ({door_to['description']})"
        )
        logger.info(f"Paired: {desc} | Yaw={yaw_deg:.0f}°")
        return DoorPairing(
            scan_from=s_from_name,
            scan_to=s_to_name,
            door_from=door_from,
            door_to=door_to,
            pierce_point_from=exit_point_from,
            pierce_point_to=walk_start_to,
            relative_rotation=R_rel,
            yaw_deg=yaw_deg,
            description=desc,
        )

    @staticmethod
    def _entry_exit_points(scan_from: ScanData, scan_to: ScanData) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        trans_to = scan_to.transition_poses
        if trans_to is not None and len(trans_to) > 0:
            walk_start_to = trans_to[0]
            walk_end_to = trans_to[-1]
        elif scan_to.trajectory_poses is not None and len(scan_to.trajectory_poses) > 0:
            walk_start_to = scan_to.trajectory_poses[0]
            walk_end_to = scan_to.trajectory_poses[min(30, len(scan_to.trajectory_poses) - 1)]
        else:
            walk_start_to = np.zeros(3)
            walk_end_to = np.array([0.0, 0.0, 0.5])

        active_from = scan_from.active_poses
        if active_from is not None and len(active_from) > 0:
            exit_point_from = active_from[-1]
        elif scan_from.trajectory_poses is not None and len(scan_from.trajectory_poses) > 0:
            exit_point_from = scan_from.trajectory_poses[-1]
        else:
            exit_point_from = np.zeros(3)
        return exit_point_from, walk_start_to, walk_end_to

    @staticmethod
    def _passage_track(scan: ScanData, entering: bool) -> np.ndarray:
        active = scan.active_poses
        poses = scan.trajectory_poses
        if active is not None and len(active):
            focus = active[0 if entering else -1]
        elif poses is not None and len(poses):
            focus = poses[0 if entering else -1]
        else:
            return np.empty((0, 3))
        if poses is None or not len(poses):
            return np.asarray([focus])
        # Trace only the segment nearest the scan handoff, even if the captured walk spans rooms.
        distances = np.sum((poses - focus) ** 2, axis=1)
        focus_index = int(np.argmin(distances)) if entering else len(poses) - 1 - int(np.argmin(distances[::-1]))
        route = poses[focus_index::-1] if entering else poses[focus_index:]
        distance = np.r_[0., np.linalg.norm(np.diff(route, axis=0), axis=1).cumsum()]
        route = route[distance <= 1.5]
        return route[np.linspace(0, len(route) - 1, min(len(route), 32), dtype=int)]

    @staticmethod
    def _near_passage_doors(scan: ScanData, track: np.ndarray) -> list:
        if not len(track):
            return []
        # A single repeated origin may be a placeholder when trajectory data is unavailable.
        if np.max(np.abs(track)) < 1e-8:
            return list(scan.door_instances)
        nearby = []
        for door in scan.door_instances:
            relative = track - door["center"]
            end_offset = np.abs(relative @ door["tangent"]) - float(door.get("width", .9)) / 2.
            distance = np.hypot(relative @ door["normal"], np.maximum(0., end_offset))
            valid = np.abs(relative[:, 1]) <= 1.35
            if np.any(valid & (distance <= MAX_PASSAGE_DOOR_DISTANCE_M)):
                nearby.append(door)
        return nearby

    def _edge_match(self, source, target, paired_doors, track_from, track_to):
        def available(scan, track):
            doors = self._near_passage_doors(scan, track)
            return [d for d in doors if (scan.info.scan_id, d["instance_idx"]) not in paired_doors] or doors

        from_doors, to_doors = available(source, track_from), available(target, track_to)
        if not from_doors or not to_doors:
            return None
        exit_pt, walk_start, walk_end = self._entry_exit_points(source, target)
        exit_anchor = track_from[0] if len(track_from) else exit_pt
        entry_anchor = track_to[0] if len(track_to) else walk_start
        return (self._find_closest_door(from_doors, exit_anchor),
                self._find_closest_door(to_doors, entry_anchor) if len(track_to)
                else self._find_traversed_door(to_doors, walk_start, walk_end),
                exit_anchor, entry_anchor)

    @staticmethod
    def _trajectory_continuity_score(scan_from: ScanData, scan_to: ScanData) -> float:
        """Estimate ARCore spatial continuity cost between `scan_from` and `scan_to` (lower is closer)."""
        pts_from = scan_from.active_poses if (scan_from.active_poses is not None and len(scan_from.active_poses)) else scan_from.trajectory_poses
        pts_to = scan_to.transition_poses if (scan_to.transition_poses is not None and len(scan_to.transition_poses)) else scan_to.trajectory_poses
        if pts_from is None or len(pts_from) == 0 or pts_to is None or len(pts_to) == 0:
            return 1e6
        sub_from = pts_from[:: max(1, len(pts_from) // 128)]
        start_to = pts_to[0]
        return float(np.linalg.norm(sub_from - start_to, axis=1).min())

    def pair_doors_via_trajectories(
        self,
        scans: Dict[str, ScanData],
        coarse_transforms: Optional[Dict[str, np.ndarray]] = None,
        topology: Optional[Dict[str, Any]] = None,
    ) -> List[DoorPairing]:
        """Discover the registration tree, retaining passages with no nearby door pair."""
        self.passage_links = []
        self.passage_layout = None
        pairings = []
        scan_keys = sorted(scans, key=self._scan_sort_key)
        self.root_scan = scan_keys[0] if scan_keys else None
        if len(scan_keys) < 2:
            return pairings
        paired_doors: set[Tuple[str, int]] = set()
        exits = {key: self._passage_track(scan, False) for key, scan in scans.items()}
        entries = {key: self._passage_track(scan, True) for key, scan in scans.items()}

        def prior(a, b):
            if coarse_transforms and a in coarse_transforms and b in coarse_transforms:
                return np.linalg.inv(coarse_transforms[a]) @ coarse_transforms[b]
            return tracking_prior(scans[a], scans[b])

        def register_edge(a, b, match, relative):
            if match is None:
                self.passage_links.append(PassageLink(
                    a, b, exits[a], entries[b], relative, getattr(scans[b].info, "tracking_entry_dy", 0.)))
                logger.info("Using a trajectory passage for %s → %s (no nearby door pair)", a, b)
            else:
                door_a, door_b, exit_point, entry_point = match
                paired_doors.update(((a, door_a["instance_idx"]), (b, door_b["instance_idx"])))
                pairings.append(self._make_pairing(a, b, door_a, door_b, exit_point, entry_point))

        if topology and topology.get("edges"):
            edges = [(str(edge[0]), str(edge[1])) for edge in topology["edges"] if len(edge) >= 2]
            if not edges:
                raise ValueError("Phase 07 topology has no valid edges")
            self.root_scan = str(topology.get("root_scan") or edges[0][0])
            if self.root_scan not in scans or any(a not in scans or b not in scans for a, b in edges):
                raise ValueError("Phase 07 topology references unknown scans")
            visited = {self.root_scan}
            queue = [self.root_scan]
            for a in queue:
                for first, second in edges:
                    b = second if a == first else first if a == second else None
                    if b is None or b in visited:
                        continue
                    visited.add(b)
                    queue.append(b)
                    register_edge(a, b, self._edge_match(scans[a], scans[b], paired_doors, exits[a], entries[b]),
                                  prior(a, b))
            if visited != set(scans):
                raise ValueError(f"Phase 07 topology is disconnected: {sorted(set(scans) - visited)}")
            return pairings

        placed, unplaced = [scan_keys[0]], scan_keys[1:]
        priors = {(a, b): prior(a, b) for a in scan_keys for b in scan_keys if a != b}
        continuous = {(a, b) for a in scan_keys for b in scan_keys if a != b
                      and tracking_continuity(scans[a], scans[b])}
        while unplaced:
            choices = []
            for b in unplaced:
                # Enter a tracked capture chain at its first reachable scan, rather than
                # attaching an interior room to a similarly sized door from another session.
                if (any((other, b) in continuous for other in unplaced)
                        and not any((other, b) in continuous for other in placed)):
                    continue
                for a in placed:
                    match = self._edge_match(scans[a], scans[b], paired_doors, exits[a], entries[b])
                    continuity = self._trajectory_continuity_score(scans[a], scans[b])
                    if (a, b) in continuous:
                        score = (-1, scan_keys.index(b), continuity)
                    elif match is None:
                        # Local origins are not a shared reference. In the absence of a shared session,
                        # capture order is the weak prior used for the missing connection.
                        score = (2 if priors[a, b] is not None else 3,
                                 abs(scan_keys.index(b) - scan_keys.index(a)), continuity)
                    else:
                        used = sum((key, door["instance_idx"]) in paired_doors
                                   for key, door in zip((a, b), match[:2]))
                        spare = sum((a, door["instance_idx"]) not in paired_doors for door in scans[a].door_instances)
                        hub_bonus = -.1 * spare if continuity > 5. else 0.
                        score = (1 if used else 0, round(continuity + hub_bonus, 4), -spare)
                    choices.append((score, a, b, match))
            _, a, b, match = min(choices, key=lambda item: item[:3])
            register_edge(a, b, match, priors[a, b])
            placed.append(b)
            unplaced.remove(b)
        return pairings

    def solve_coaxial_alignment(self, scans: Dict[str, ScanData], pairings: List[DoorPairing]):
        self.passage_layout = None
        self.active_door_pairings = list(pairings)
        if not self.passage_links:
            return self._solve_door_tree(scans, pairings)
        links = self.passage_links.copy()
        rejected = {}
        layout = PassageLayout(scans, self.max_overlap_pct)
        while True:
            try:
                transforms, metrics = self._solve_passage_graph(scans, self.active_door_pairings, links, layout)
                return transforms, {**metrics, **rejected}
            except DoorClearanceError as error:
                pair = next(p for p in self.active_door_pairings
                            if {p.scan_from, p.scan_to} == {error.scan_from, error.scan_to})
                self.active_door_pairings.remove(pair)
                source, target = scans[pair.scan_from], scans[pair.scan_to]
                links.append(PassageLink(pair.scan_from, pair.scan_to, self._passage_track(source, False),
                                         self._passage_track(target, True), tracking_prior(source, target),
                                         getattr(target.info, "tracking_entry_dy", 0.)))
                rejected[f"{pair.scan_from}_{pair.scan_to}"] = {
                    "status": "DOOR_CLEARANCE_REJECTED", "reason": str(error),
                }
                logger.info("%s Using the passage constraint instead.", error)

    def _solve_passage_graph(self, scans, pairings, links, layout):
        # A measured doorway cluster moves as a rigid unit while the uncertain links are searched.
        neighbours = {key: set() for key in scans}
        for pair in pairings:
            neighbours[pair.scan_from].add(pair.scan_to)
            neighbours[pair.scan_to].add(pair.scan_from)
        components, component_of, metrics = [], {}, {}
        root = self.root_scan or min(scans, key=self._scan_sort_key)
        for key in [root, *sorted(scans, key=self._scan_sort_key)]:
            if key in component_of:
                continue
            members = [key]
            component_of[key] = len(components)
            for member in members:
                for neighbour in sorted(neighbours[member], key=self._scan_sort_key):
                    if neighbour not in component_of:
                        component_of[neighbour] = len(components)
                        members.append(neighbour)
            edges = [p for p in pairings if p.scan_from in members]
            if edges:
                group, report = self._solve_door_tree({name: scans[name] for name in members}, edges, layout=layout)
                frame = np.linalg.inv(group[key])
                components.append({name: frame @ transform for name, transform in group.items()})
                metrics.update(report)
            else:
                components.append({key: np.eye(4)})

        transforms = layout.solve(components, component_of, links, root)
        self.passage_layout = layout
        return transforms, metrics

    def _solve_door_tree(
        self,
        scans: Dict[str, ScanData],
        pairings: List[DoorPairing],
        *, layout: PassageLayout | None = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Align door openings in tree order while keeping same-story floor footprints disjoint."""
        from scipy.spatial import ConvexHull, QhullError
        from shapely.affinity import translate
        from shapely.geometry import MultiPoint, Polygon

        scan_keys = sorted(list(scans.keys()), key=self._scan_sort_key)
        root = pairings[0].scan_from if pairings else scan_keys[0]
        transforms: Dict[str, np.ndarray] = {root: np.eye(4, dtype=np.float64)}
        metrics: Dict[str, Any] = {}

        local_floor_polys = (layout.floors if layout is not None
                             else {sname: regularized_floor_footprint(scans[sname]) for sname in scan_keys})
        local_sealed_polys = {}
        local_y_bounds: Dict[str, Tuple[float, float]] = {}
        for sname in scan_keys:
            if layout is not None:
                local_sealed_polys[sname] = layout.sealed[sname]
                local_y_bounds[sname] = tuple(layout.bounds[sname][:, 1])
                continue
            mesh_path = scans[sname].info.sealed_mesh_path or scans[sname].info.regularized_complete_mesh_path
            mesh = trimesh.load(mesh_path, process=False)
            verts = np.asarray(mesh.vertices)
            points = verts[:, [0, 2]]
            try:
                local_sealed_polys[sname] = Polygon(points[ConvexHull(points).vertices])
            except QhullError:
                hull = MultiPoint(points).convex_hull
                local_sealed_polys[sname] = hull if isinstance(hull, Polygon) else hull.buffer(0.05)
            local_y_bounds[sname] = (float(verts[:, 1].min()), float(verts[:, 1].max()))

        global_floor_polys = {
            root: transform_floor_footprint(local_floor_polys[root], transforms[root])
        }
        global_sealed_polys = {root: local_sealed_polys[root]}
        global_y_bounds: Dict[str, Tuple[float, float]] = {root: local_y_bounds[root]}

        def _same_story(yb_a: Tuple[float, float], yb_b: Tuple[float, float]) -> bool:
            return (min(yb_a[1], yb_b[1]) - max(yb_a[0], yb_b[0])) > 0.5

        pending = list(pairings)
        while pending:
            progressed = False
            next_pending: List[DoorPairing] = []
            for p in pending:
                if p.scan_from in transforms and p.scan_to not in transforms:
                    s_from, s_to = p.scan_from, p.scan_to
                    d_from, d_to = p.door_from, p.door_to
                    R_to_rel = p.relative_rotation
                    desc = p.description
                elif p.scan_to in transforms and p.scan_from not in transforms:
                    s_from, s_to = p.scan_to, p.scan_from
                    d_from, d_to = p.door_to, p.door_from
                    R_to_rel = p.relative_rotation.T
                    desc = f"{s_from} <-> {s_to}"
                elif p.scan_from in transforms and p.scan_to in transforms:
                    continue
                else:
                    next_pending.append(p)
                    continue
                progressed = True
                T_from = transforms[s_from]

                c_from_local = d_from["center"]
                c_to_local = d_to["center"]
                c_from_glob = (T_from[:3, :3] @ c_from_local) + T_from[:3, 3]

                norm_glob = T_from[:3, :3] @ d_from["normal"]
                norm_glob /= np.linalg.norm(norm_glob)
                tang_glob = T_from[:3, :3] @ d_from["tangent"]
                tang_glob /= np.linalg.norm(tang_glob)

                R_180_y = np.diag([-1.0, 1.0, -1.0])
                yaw_candidates = (R_to_rel, R_to_rel @ R_180_y)
                found_nonoverlapping_placement = False
                best_t_wall = 0.15
                best_t_to = np.zeros(3, dtype=np.float64)
                best_sealed_pct = 0.0
                best_sealed_area = 0.0
                best_floor_area = 0.0
                best_R_to_glob = T_from[:3, :3] @ R_to_rel
                best_yb_to = local_y_bounds[s_to]

                for R_rel_candidate in yaw_candidates:
                    R_to_glob = T_from[:3, :3] @ R_rel_candidate
                    rotation_only = np.eye(4, dtype=np.float64)
                    rotation_only[:3, :3] = R_to_glob
                    floor_to_rot = transform_floor_footprint(local_floor_polys[s_to], rotation_only)
                    sealed_to_rot = transform_floor_footprint(local_sealed_polys[s_to], rotation_only)
                    sealed_area_to = float(sealed_to_rot.area)

                    c_to_rot = R_to_glob @ c_to_local
                    t_to_lat = c_from_glob - c_to_rot
                    t_to_lat = t_to_lat - np.dot(t_to_lat, norm_glob) * norm_glob

                    base_t_to = t_to_lat + (np.dot(c_from_glob, norm_glob) - np.dot(c_to_rot, norm_glob)) * norm_glob
                    dy_door = float(c_from_glob[1] - c_to_rot[1])
                    y_shift = dy_door if abs(dy_door) > 0.5 else 0.0
                    base_t_to[1] = y_shift
                    yb_to = (local_y_bounds[s_to][0] + y_shift, local_y_bounds[s_to][1] + y_shift)

                    test_pos = base_t_to + 0.10 * norm_glob
                    p_pos = translate(sealed_to_rot, xoff=test_pos[0], yoff=test_pos[2])
                    ov_pos = sum(
                        g.intersection(p_pos).area
                        for g_sname, g in global_sealed_polys.items()
                        if _same_story(global_y_bounds[g_sname], yb_to) and g.intersects(p_pos)
                    )

                    test_neg = base_t_to - 0.10 * norm_glob
                    p_neg = translate(sealed_to_rot, xoff=test_neg[0], yoff=test_neg[2])
                    ov_neg = sum(
                        g.intersection(p_neg).area
                        for g_sname, g in global_sealed_polys.items()
                        if _same_story(global_y_bounds[g_sname], yb_to) and g.intersects(p_neg)
                    )

                    sign = 1.0 if ov_pos <= ov_neg else -1.0

                    thickness_candidates = np.linspace(0.08, 0.45, 75)
                    for test_w in thickness_candidates:
                        t_test = base_t_to + (sign * test_w) * norm_glob
                        t_test[1] = y_shift

                        floor_test = translate(floor_to_rot, xoff=t_test[0], yoff=t_test[2])
                        sealed_test = translate(sealed_to_rot, xoff=t_test[0], yoff=t_test[2])
                        total_floor_overlap = 0.0
                        total_sealed_overlap = 0.0
                        max_sealed_pct = 0.0
                        for g_sname, g_poly in global_floor_polys.items():
                            if not _same_story(global_y_bounds[g_sname], yb_to):
                                continue
                            if g_poly.intersects(floor_test):
                                total_floor_overlap += float(g_poly.intersection(floor_test).area)
                        for g_sname, g_poly in global_sealed_polys.items():
                            if not _same_story(global_y_bounds[g_sname], yb_to):
                                continue
                            if g_poly.intersects(sealed_test):
                                inter_area = float(g_poly.intersection(sealed_test).area)
                                min_a = min(float(g_poly.area), sealed_area_to)
                                pct = (inter_area / min_a) * 100.0 if min_a > 0 else 0.0
                                total_sealed_overlap += inter_area
                                max_sealed_pct = max(max_sealed_pct, pct)

                        if (
                            total_floor_overlap <= REGULARIZED_FLOOR_OVERLAP_TOLERANCE_M2
                            and max_sealed_pct <= self.max_overlap_pct
                        ):
                            best_t_wall = float(test_w)
                            best_t_to = t_test
                            best_sealed_pct = max_sealed_pct
                            best_sealed_area = total_sealed_overlap
                            best_floor_area = total_floor_overlap
                            best_R_to_glob = R_to_glob
                            best_yb_to = yb_to
                            found_nonoverlapping_placement = True
                            break
                    if found_nonoverlapping_placement:
                        break

                if not found_nonoverlapping_placement:
                    raise DoorClearanceError(
                        s_from, s_to,
                        f"Could not place {s_to} beside {s_from} without overlapping regularized floor footprints "
                        f"and within {self.max_overlap_pct:.1f}% sealed-mesh overlap "
                        "within the 8–45 cm doorway clearance search."
                    )

                R_to_glob = best_R_to_glob
                yb_to = best_yb_to
                rotation_only = np.eye(4, dtype=np.float64)
                rotation_only[:3, :3] = R_to_glob
                floor_to_rot = transform_floor_footprint(local_floor_polys[s_to], rotation_only)
                sealed_to_rot = transform_floor_footprint(local_sealed_polys[s_to], rotation_only)

                T_to_final = np.eye(4, dtype=np.float64)
                T_to_final[:3, :3] = R_to_glob
                T_to_final[:3, 3] = best_t_to
                transforms[s_to] = T_to_final

                global_floor_polys[s_to] = translate(floor_to_rot, xoff=best_t_to[0], yoff=best_t_to[2])
                global_sealed_polys[s_to] = translate(sealed_to_rot, xoff=best_t_to[0], yoff=best_t_to[2])
                global_y_bounds[s_to] = yb_to

                c_to_glob_final = (R_to_glob @ c_to_local) + best_t_to
                lat_err = abs(float(np.dot(c_to_glob_final - c_from_glob, tang_glob)))

                metrics[f"{s_from}_{s_to}"] = {
                    "pair_description": desc,
                    "lateral_error_cm": round(lat_err * 100.0, 2),
                    "discovered_wall_thickness_cm": round(best_t_wall * 100.0, 2),
                    "mesh_overlap_area_m2": round(best_sealed_area, 4),
                    "mesh_overlap_percent": round(best_sealed_pct, 2),
                    "regularized_floor_overlap_area_m2": round(best_floor_area, 8),
                    "overlap_basis": "regularized floors must be disjoint; sealed hull clearance remains capped",
                    "status": "COAXIALLY_ALIGNED",
                }
                logger.info(
                    f"Solved {s_from} <-> {s_to}: Lateral error = {lat_err*100:.2f} cm | "
                    f"Wall thickness = {best_t_wall*100:.1f} cm | Sealed overlap = {best_sealed_pct:.2f}% | "
                    f"Regularized floor overlap = {best_floor_area:.8f} m²"
                )

            if not progressed:
                missing_edges = [(p.scan_from, p.scan_to) for p in next_pending]
                raise RuntimeError(f"Disconnected door-pairing graph; could not reach edges: {missing_edges}")
            pending = next_pending

        missing_scans = [s for s in scan_keys if s not in transforms]
        if missing_scans:
            raise RuntimeError(f"Door alignment did not place scans: {missing_scans}")

        return transforms, metrics


    @staticmethod
    def _find_closest_door(doors: List[Dict[str, Any]], point: np.ndarray) -> Optional[Dict[str, Any]]:
        """Finds the door whose center is closest to a given trajectory point in Manhattan XZ plane."""
        if not doors:
            return None
        return min(doors, key=lambda d: np.linalg.norm(d["center"][[0, 2]] - point[[0, 2]]))

    @staticmethod
    def _find_traversed_door(doors: List[Dict[str, Any]], start_pt: np.ndarray, end_pt: np.ndarray) -> Optional[Dict[str, Any]]:
        """Finds the door pierced or closest to the transition walk line in Manhattan XZ plane."""
        if not doors:
            return None
        # Closest door to the walk midpoint or start in 2D
        mid_pt = (start_pt + end_pt) / 2.0
        return min(doors, key=lambda d: min(
            np.linalg.norm(d["center"][[0, 2]] - mid_pt[[0, 2]]),
            np.linalg.norm(d["center"][[0, 2]] - start_pt[[0, 2]])
        ))

    @staticmethod
    def _solve_cardinal_rotation(n_from: np.ndarray, n_to: np.ndarray) -> Tuple[np.ndarray, float]:
        """Finds the Manhattan cardinal yaw rotation (0, 90, 180, 270 deg) that satisfies R * n_to = -n_from."""
        target_n_to = -n_from
        best_R = np.eye(3, dtype=np.float64)
        best_yaw = 0.0
        best_dot = -999.0

        for deg in [0.0, 90.0, 180.0, 270.0]:
            rad = np.radians(deg)
            cos_y = np.cos(rad)
            sin_y = np.sin(rad)
            R_candidate = np.array([
                [cos_y, 0.0, sin_y],
                [0.0,   1.0, 0.0],
                [-sin_y, 0.0, cos_y],
            ], dtype=np.float64)

            rotated_n = R_candidate @ n_to
            dot = np.dot(rotated_n, target_n_to)
            if dot > best_dot:
                best_dot = dot
                best_R = R_candidate
                best_yaw = deg

        return best_R, best_yaw

    @staticmethod
    def _get_scan_polygon(scan: ScanData, transform: np.ndarray):
        """Extracts 2D floor boundary polygon in global Manhattan XZ frame."""
        return transform_floor_footprint(regularized_floor_footprint(scan), transform)

"""Place door-connected groups using trajectory passages and scan geometry."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString, Point
from shapely.geometry.polygon import orient

try:
    from .scan_loader import regularized_floor_footprint, transform_floor_footprint
except ImportError:
    from scan_loader import regularized_floor_footprint, transform_floor_footprint


FLOOR_OVERLAP_M2 = 1e-8
VERTICAL_CLEARANCE_M = .05
HORIZONTAL_CLEARANCE_M = .02
MAX_LAYOUT_TRIALS = 600
MAX_GEOMETRY_TRIALS = 30000


@dataclass
class PassageLink:
    scan_from: str
    scan_to: str
    exit_track: np.ndarray
    entry_track: np.ndarray
    relative_prior: np.ndarray | None = None
    entry_dy: float = 0.


def tracking_continuity(source, target):
    """Test capture continuity in the raw tracker frame, before scan-local calibration."""
    a, b = source.info, target.info
    if any(getattr(info, "tracking_times_s", None) is None for info in (a, b)):
        return False
    elapsed = b.tracking_times_s[0] - a.tracking_times_s[1]
    return (0 <= elapsed <= 180.0
            and np.linalg.norm(a.tracking_endpoints[1] - b.tracking_endpoints[0]) <= .60)


def tracking_prior(source, target):
    """Return a relative pose only when capture continuity and both calibrations are usable."""
    a, b = source.info, target.info
    if (getattr(a, "tracking_to_mesh", None) is not None
            and getattr(b, "tracking_to_mesh", None) is not None
            and (tracking_continuity(source, target) or tracking_continuity(target, source))):
        return a.tracking_to_mesh @ np.linalg.inv(b.tracking_to_mesh)
    return None


def _transform(rotation, translation):
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = rotation, translation
    return result


def _yaw(turn):
    cos, sin = ((1., 0.), (0., 1.), (-1., 0.), (0., -1.))[turn % 4]
    return np.array([[cos, 0., sin], [0., 1., 0.], [-sin, 0., cos]])


def _passage_sites(footprint, track, y):
    """Find finite boundary segments near the passage and points on those segments."""
    # The fallback uses floor boundaries as wall proxies. Keep the polygon for overlap tests unchanged.
    geometry = footprint.simplify(.04, preserve_topology=True)
    if geometry.is_empty or not hasattr(geometry, "geoms") and geometry.geom_type != "Polygon":
        return []
    parts = [geometry] if geometry.geom_type == "Polygon" else list(geometry.geoms)
    focus = Point(track[0, [0, 2]]) if len(track) else geometry.representative_point()
    route = LineString(track[:, [0, 2]]) if len(track) > 1 else focus
    choices = []
    for part in parts:
        if part.geom_type != "Polygon":
            continue
        coords = np.asarray(orient(part).exterior.coords)
        for start, end in zip(coords[:-1], coords[1:]):
            edge = end - start
            length = float(np.linalg.norm(edge))
            if length < .25:
                continue
            line = LineString([start, end])
            point = line.interpolate(line.project(focus))
            distance = line.distance(route) + .35 * line.distance(focus)
            normal = np.array([edge[1], 0., -edge[0]]) / length
            choices.append((distance, -length, np.array([point.x, y, point.y]), normal))
    choices.sort(key=lambda item: item[:2])
    if not choices:
        return []
    # Keep alternatives at corners and at inset walls close to the same route.
    return [item for item in choices[:8] if item[0] <= choices[0][0] + 1.30]


class PassageLayout:
    """Bounded search over adjacent placements of groups joined by real door pairs."""

    def __init__(self, scans, max_overlap_pct):
        self.floors = {k: regularized_floor_footprint(scan) for k, scan in scans.items()}
        self.bounds = {k: np.asarray(scan.mesh_bounds, dtype=float) for k, scan in scans.items()}
        self.max_overlap_pct = max_overlap_pct
        self.links = []
        self.sealed = {}
        self.floor_y = {}
        # A convex hull is conservative for clearance around unmeasured walls.
        from scipy.spatial import ConvexHull, QhullError
        from shapely.geometry import MultiPoint
        from shapely.geometry import Polygon
        import trimesh
        for key, scan in scans.items():
            heights = []
            for floor_path in scan.info.regularized_floor_paths:
                surface = trimesh.load(floor_path, process=False)
                if len(surface.vertices):
                    heights.append(float(np.median(surface.vertices[:, 1])))
            self.floor_y[key] = sorted(heights) or [self.bounds[key][0, 1]]
            path = scan.info.sealed_mesh_path or scan.info.regularized_complete_mesh_path
            if path:
                mesh = trimesh.load(path, process=False)
                points = np.asarray(mesh.vertices)[:, [0, 2]]
                try:
                    self.sealed[key] = Polygon(points[ConvexHull(points).vertices])
                except QhullError:
                    self.sealed[key] = MultiPoint(points).convex_hull
            else:
                self.sealed[key] = self.floors[key].convex_hull

    def _geometry(self, key, transform):
        y = self.bounds[key][:, 1] + transform[1, 3]
        return (y, transform_floor_footprint(self.floors[key], transform),
                transform_floor_footprint(self.sealed[key], transform))

    def _clear(self, first, second):
        a_y, a_floor, a_mesh = first
        b_y, b_floor, b_mesh = second
        common_y = min(a_y[1], b_y[1]) - max(a_y[0], b_y[0])
        if common_y <= -VERTICAL_CLEARANCE_M:
            return True
        if a_floor.intersection(b_floor).area > FLOOR_OVERLAP_M2:
            return False
        if common_y <= 0.0:
            return True
        if a_floor.distance(b_floor) < HORIZONTAL_CLEARANCE_M:
            return False
        min_area = min(a_mesh.area, b_mesh.area)
        return a_mesh.intersection(b_mesh).area * 100.0 <= self.max_overlap_pct * min_area + 1e-8

    def _candidates(self, link, parent):
        a, b = link.scan_from, link.scan_to

        def nearby_floor(key, track):
            heights = self.floor_y[key]
            below = [y for y in heights if len(track) and y <= track[0, 1] - .40]
            return below[-1] if below else heights[0]

        exits = _passage_sites(self.floors[a], link.exit_track, nearby_floor(a, link.exit_track))
        entries = _passage_sites(self.floors[b], link.entry_track, nearby_floor(b, link.entry_track))
        prior = parent @ link.relative_prior if link.relative_prior is not None else None
        candidates = []
        if prior is not None:
            # A continuous captured walk may cross an already placed hallway. Keep the
            # measured room offset as a candidate even if the endpoints are not adjacent.
            rotation = min((parent[:3, :3] @ _yaw(i) for i in range(4)),
                           key=lambda r: np.linalg.norm(r - prior[:3, :3]))
            center = self.floors[b].centroid
            point = np.array([center.x, nearby_floor(b, link.entry_track), center.y])
            base = prior[:3, 3] + (prior[:3, :3] - rotation) @ point
            for dx in (0., -.20, .20, -.45, .45, -.75, .75, -1.10, 1.10):
                for dz in (0., -.20, .20, -.45, .45, -.75, .75, -1.10, 1.10):
                    delta = np.array([dx, 0., dz])
                    if np.linalg.norm(delta) > 1.15:
                        continue
                    candidates.append((.25 + float(np.linalg.norm(delta)),
                                       _transform(rotation, base + delta),
                                       np.array([0., nearby_floor(a, link.exit_track), 0.]),
                                       np.array([0., nearby_floor(b, link.entry_track), 0.]), None))
        for source_cost, _, source, normal in exits:
            center = parent[:3, :3] @ source + parent[:3, 3]
            normal = parent[:3, :3] @ normal
            tangent = np.array([-normal[2], 0., normal[0]])
            for target_cost, _, target, target_normal in entries:
                relative = max((_yaw(i) for i in range(4)),
                               key=lambda r: -float((parent[:3, :3] @ r @ target_normal) @ normal))
                rotation = parent[:3, :3] @ relative
                base = center - rotation @ target
                if prior is not None:
                    # A linked tracking session can supply the storey offset and help choose a wall.
                    base[1] = prior[1, 3]
                    if abs((base + rotation @ target)[1] - center[1]) < .5:
                        base[1] = center[1] - target[1]
                elif abs(link.entry_dy) >= 1.25:
                    base[1] += link.entry_dy
                elif len(link.exit_track) and len(link.entry_track):
                    delta = ((link.exit_track[0, 1] - source[1])
                             - (link.entry_track[0, 1] - target[1]))
                    if abs(delta) >= 1.25:
                        base[1] += delta
                min_gap = .08
                preferred_gap, preferred_lateral = .15, 0.
                if prior is not None:
                    error = prior[:3, 3] - base
                    preferred_gap = float(np.clip(error @ normal, min_gap, 1.30))
                    preferred_lateral = float(np.clip(error @ tangent, -.60, .60))
                for gap in sorted({min_gap, .15, .25, .38, .50, .70, .95, 1.30, preferred_gap}):
                    for lateral in sorted({-.60, -.35, -.15, 0., .15, .35, .60, preferred_lateral}):
                        translation = base + gap * normal + lateral * tangent
                        cost = source_cost + target_cost + 2. * abs(lateral) + abs(gap - .15)
                        if prior is not None:
                            cost += (.6 * np.linalg.norm(translation[[0, 2]] - prior[[0, 2], 3])
                                     + .50 * np.linalg.norm(rotation - prior[:3, :3]))
                        candidates.append((cost, _transform(rotation, translation), source, target, normal))
        return sorted(candidates, key=lambda item: item[0])

    def solve(self, components, component_of, links, root):
        """Keep measured door groups rigid and revisit prior choices when later scans collide."""
        self.component_of = component_of
        transforms = dict(components[component_of[root]])
        occupied = {key: self._geometry(key, tf) for key, tf in transforms.items()}
        trials = 0
        geometry_trials = 0
        deepest = (0, None)

        def place():
            nonlocal trials, geometry_trials, deepest
            if len(transforms) == len(self.floors):
                return True
            link = next((edge for edge in links if (edge.scan_from in transforms) !=
                         (edge.scan_to in transforms)), None)
            if link is None:
                return False
            if link.scan_to in transforms:
                link = PassageLink(link.scan_to, link.scan_from, link.entry_track, link.exit_track,
                                   None if link.relative_prior is None else np.linalg.inv(link.relative_prior),
                                   -link.entry_dy)
            if len(transforms) > deepest[0]:
                deepest = (len(transforms), f"{link.scan_from} → {link.scan_to}")
            group = components[component_of[link.scan_to]]
            target_inv = np.linalg.inv(group[link.scan_to])
            seen = set()
            for _, trial, source, target, normal in self._candidates(link, transforms[link.scan_from]):
                signature = tuple(np.round(trial.ravel(), 5))
                if signature in seen:
                    continue
                seen.add(signature)
                # Count placements by which a later scan can cause backtracking, not rejected grid points.
                if trials >= MAX_LAYOUT_TRIALS or geometry_trials >= MAX_GEOMETRY_TRIALS:
                    return False
                geometry_trials += 1
                candidate = {key: trial @ target_inv @ tf for key, tf in group.items()}
                areas = {key: self._geometry(key, tf) for key, tf in candidate.items()}
                if not all(self._clear(item, other) for item in areas.values() for other in occupied.values()):
                    continue
                trials += 1
                transforms.update(candidate)
                occupied.update(areas)
                self.links.append((link, source, target, normal))
                if place():
                    return True
                self.links.pop()
                for key in group:
                    del transforms[key]
                    del occupied[key]
            return False

        if not place():
            raise RuntimeError(
                f"No non-overlapping alignment found in the passage graph rooted at {root} "
                f"after {trials} accepted placement trials. Deepest unresolved passage: {deepest[1]}."
            )
        self.reference_offsets = {(edge.scan_from, edge.scan_to): delta.copy()
                                  for edge, delta, _ in self._link_offsets(transforms)}
        return transforms

    def validate_adjustment(self, transforms):
        """Keep inferred passages and global clearance intact during coplanar refinement."""
        staged = {key: self._geometry(key, tf) for key, tf in transforms.items()}
        # Measured door-only pairs retain their existing policy.
        keys = list(staged)
        if any(not self._clear(staged[a], staged[b]) for i, a in enumerate(keys) for b in keys[:i]
               if self.component_of[a] != self.component_of[b]):
            return False
        for edge, delta, normal in self._link_offsets(transforms):
            reference = self.reference_offsets[edge.scan_from, edge.scan_to]
            if abs(delta[1] - reference[1]) > .25:
                return False
            if normal is None:
                if np.linalg.norm((delta - reference)[[0, 2]]) > .25:
                    return False
            elif (not .075 <= delta @ normal <= 1.35
                    or abs(delta @ np.array([-normal[2], 0., normal[0]])) > .65):
                return False
        return True

    def _link_offsets(self, transforms):
        for link, source, target, normal in self.links:
            a, b = transforms[link.scan_from], transforms[link.scan_to]
            delta = b[:3, :3] @ target + b[:3, 3] - a[:3, :3] @ source - a[:3, 3]
            yield link, delta, normal

    def report(self, transforms):
        return [{
            "scan_from": link.scan_from, "scan_to": link.scan_to,
            "constraint": "shared_tracking_pose" if normal is None else "trajectory_and_floor_boundary",
            "shared_tracking_prior": link.relative_prior is not None,
            "wall_gap_m": float(delta @ normal) if normal is not None else None,
            "vertical_offset_m": float(delta[1]),
        } for link, delta, normal in self._link_offsets(transforms)]

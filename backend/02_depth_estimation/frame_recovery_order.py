"""Order frames omitted from dense fusion using nearby localization quality."""

from __future__ import annotations

import heapq
import re
from pathlib import Path
from typing import Iterable

DEPTH_ACCEPTED = "depth_accepted"
DEPTH_REJECTED = "depth_rejected"
COLMAP_UNREGISTERED = "colmap_unregistered"
RECOVERED_ACCEPTED = "recovered_accepted"


def natural_image_key(name: str) -> tuple[tuple[tuple[int, int | str], ...], str]:
    """Sort image names in sequence order, so frame_9 precedes frame_10."""
    parts = re.findall(r"\d+|\D+", name.casefold())
    natural_parts = tuple((0, int(part)) if part.isdigit() else (1, part) for part in parts)
    return natural_parts, name


def _frame_number_key(name: str, sequence_index: int) -> tuple[bool, int, tuple, int]:
    numeric_parts = re.findall(r"\d+", Path(name).stem)
    number = int(numeric_parts[-1]) if numeric_parts else 0
    return (not bool(numeric_parts), number, natural_image_key(name), sequence_index)


def _neighbor_shell_score(neighbors: list[str | None]) -> tuple[int, int, int]:
    """Prefer accepted, then rejected, and finally fewer unregistered neighbors."""
    return (
        sum(status in {DEPTH_ACCEPTED, RECOVERED_ACCEPTED} for status in neighbors),
        sum(status == DEPTH_REJECTED for status in neighbors),
        -sum(status == COLMAP_UNREGISTERED for status in neighbors),
    )


def dense_cloud_exclusion_reasons(
    registered_names: Iterable[str],
    depth_rejected_names: Iterable[str],
    unreliable_names: Iterable[str],
    upward_names: Iterable[str] = (),
    *,
    enable_tsdf: bool = False,
) -> dict[str, str]:
    """Return registered frame exclusions for the selected Phase-2 cloud path."""
    registered = set(registered_names)
    depth_rejected = set(depth_rejected_names)
    unreliable = set(unreliable_names)
    upward = set(upward_names)
    if not depth_rejected.issubset(registered):
        raise ValueError("depth-rejected frames must be COLMAP registered")
    if not unreliable.issubset(registered) or not upward.issubset(registered):
        raise ValueError("unreliable and upward frames must be COLMAP registered")

    reasons = {name: "local_depth_alignment" for name in depth_rejected}
    if not enable_tsdf:
        reasons.update({
            name: "surfel_unreliable"
            for name in unreliable - upward - depth_rejected
        })
    return reasons


def order_recovery_frames(
    image_names: Iterable[str],
    registered_names: Iterable[str],
    depth_rejected_names: Iterable[str],
) -> list[dict]:
    """Return unregistered and depth-rejected frames in neighbor-quality order.

    Original order is natural filename order. Each candidate is compared first
    by the previous/next frames at distance 1, then distance 2, then distance 3.
    At each distance, accepted neighbors outrank rejected registered neighbors,
    which outrank unregistered neighbors; absent neighbors at sequence edges
    are ignored. Remaining ties go to the lowest final number in the filename.
    """
    names = list(image_names)
    if any(not isinstance(name, str) or not name or Path(name).name != name for name in names):
        raise ValueError("image_names must contain non-empty filenames, not paths")
    if len(names) != len(set(names)):
        raise ValueError("image_names contains duplicate filenames")

    registered_values = list(registered_names)
    rejected_values = list(depth_rejected_names)
    if any(not isinstance(name, str) or not name or Path(name).name != name
           for name in registered_values + rejected_values):
        raise ValueError("registered and rejected metadata must contain filenames, not paths")
    if len(registered_values) != len(set(registered_values)):
        raise ValueError("registered_names contains duplicate filenames")
    if len(rejected_values) != len(set(rejected_values)):
        raise ValueError("depth_rejected_names contains duplicate filenames")
    registered = set(registered_values)
    rejected = set(rejected_values)
    known = set(names)
    unknown_registered = registered - known
    unknown_rejected = rejected - known
    if unknown_registered:
        raise ValueError(f"registered frames are missing from images: {sorted(unknown_registered)}")
    if unknown_rejected:
        raise ValueError(f"depth-rejected frames are missing from images: {sorted(unknown_rejected)}")
    if not rejected.issubset(registered):
        raise ValueError("depth-rejected frames must be COLMAP registered")

    ordered_names = sorted(names, key=natural_image_key)
    statuses = {
        name: (DEPTH_REJECTED if name in rejected else DEPTH_ACCEPTED)
        if name in registered else COLMAP_UNREGISTERED
        for name in ordered_names
    }
    sequence_index = {name: index for index, name in enumerate(ordered_names)}
    candidates = [name for name in ordered_names if statuses[name] != DEPTH_ACCEPTED]

    records = []
    for name in candidates:
        index = sequence_index[name]
        neighbors = []
        shell_scores = []
        for distance in (1, 2, 3):
            previous = ordered_names[index - distance] if index >= distance else None
            following = ordered_names[index + distance] if index + distance < len(ordered_names) else None
            previous_status = statuses[previous] if previous is not None else None
            next_status = statuses[following] if following is not None else None
            shell_scores.append(_neighbor_shell_score([previous_status, next_status]))
            neighbors.append({
                "distance": distance,
                "previous": {"image_name": previous, "status": previous_status}
                if previous is not None else None,
                "next": {"image_name": following, "status": next_status}
                if following is not None else None,
                "quality_counts": {
                    "depth_accepted": sum(s == DEPTH_ACCEPTED for s in (previous_status, next_status)),
                    "depth_rejected": sum(s == DEPTH_REJECTED for s in (previous_status, next_status)),
                    "colmap_unregistered": sum(
                        s == COLMAP_UNREGISTERED for s in (previous_status, next_status)
                    ),
                },
            })
        records.append({
            "image_name": name,
            "status": statuses[name],
            "_quality_signature": tuple(shell_scores),
            "_frame_number_key": _frame_number_key(name, index),
            "neighbors": neighbors,
        })

    # Stable two-pass ordering keeps the explicit numeric tie-break ascending
    # while ranking the distance-1 shell ahead of distance-2 and distance-3.
    records.sort(key=lambda record: record["_frame_number_key"])
    records.sort(key=lambda record: record["_quality_signature"], reverse=True)
    return [
        {"rank": rank, "image_name": record["image_name"], "status": record["status"],
         "neighbors": record["neighbors"]}
        for rank, record in enumerate(records, start=1)
    ]


class DynamicRecoveryOrder:
    """Deterministic priority queue whose local scores change as frames recover."""

    def __init__(
        self,
        image_names: Iterable[str],
        registered_names: Iterable[str],
        depth_rejected_names: Iterable[str],
        *,
        max_attempts: int = 2,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        image_values = list(image_names)
        registered_values = list(registered_names)
        rejected_values = list(depth_rejected_names)
        initial = order_recovery_frames(image_values, registered_values, rejected_values)
        ordered_names = sorted(image_values, key=natural_image_key)
        rejected = set(rejected_values)
        registered = set(registered_values)
        self.names = ordered_names
        self.position = {name: index for index, name in enumerate(ordered_names)}
        self.original_status = {
            name: (DEPTH_REJECTED if name in rejected else DEPTH_ACCEPTED)
            if name in registered else COLMAP_UNREGISTERED
            for name in ordered_names
        }
        self.recovery_status = {
            name: "original_accepted" if status == DEPTH_ACCEPTED else "pending"
            for name, status in self.original_status.items()
        }
        self.anchor_eligible = {name: status == DEPTH_ACCEPTED
                                for name, status in self.original_status.items()}
        self.attempts = {row["image_name"]: 0 for row in initial}
        self._candidate_names = set(self.attempts)
        self.reasons: dict[str, str] = {}
        self.max_attempts = max_attempts
        self._heap: list[tuple] = []
        self._generation = {name: 0 for name in self.attempts}
        self.priority_recomputations = 0
        self.final_reasons: dict[str, str] = {}
        for name in self.attempts:
            self._push(name)

    def _neighbor_status(self, name: str) -> str:
        if self.recovery_status.get(name) == "recovered":
            return RECOVERED_ACCEPTED
        if self.recovery_status.get(name) == "pose_valid_depth_rejected":
            return DEPTH_REJECTED
        return self.original_status[name]

    def _priority_signature(self, name: str) -> tuple[tuple[int, int, int], ...]:
        index = self.position[name]
        scores = []
        for distance in (1, 2, 3):
            neighbors = [
                self._neighbor_status(self.names[neighbor_index])
                for neighbor_index in (index - distance, index + distance)
                if 0 <= neighbor_index < len(self.names)
            ]
            scores.append(_neighbor_shell_score(neighbors))
        return tuple(scores)

    def _heap_key(self, name: str) -> tuple:
        signature = self._priority_signature(name)
        quality = tuple(-component for shell in signature for component in shell)
        return quality + _frame_number_key(name, self.position[name])

    def _push(self, name: str) -> None:
        self._generation[name] += 1
        heapq.heappush(self._heap, (*self._heap_key(name), self._generation[name], name))

    def next_candidate(self) -> dict | None:
        while self._heap:
            *_, generation, name = heapq.heappop(self._heap)
            if (generation != self._generation[name]
                    or self.recovery_status[name] != "pending"):
                continue
            self.recovery_status[name] = "in_progress"
            self.attempts[name] += 1
            return self._record(name)
        return None

    def defer(self, name: str, reason: str) -> str:
        self._require_in_progress(name)
        self.reasons[name] = reason
        if self.attempts[name] >= self.max_attempts:
            self.recovery_status[name] = "permanently_rejected"
        else:
            self.recovery_status[name] = "deferred"
        return self.recovery_status[name]

    def retry_deferred(self, name: str) -> bool:
        """Requeue a deferred candidate when another valid anchor set is available."""
        if name not in self.attempts:
            raise ValueError(f"Frame is not a recovery candidate: {name}")
        if (self.recovery_status[name] != "deferred"
                or self.attempts[name] >= self.max_attempts):
            return False
        self.recovery_status[name] = "pending"
        self._push(name)
        return True

    def reject(self, name: str, reason: str) -> None:
        self._require_in_progress(name)
        self.recovery_status[name] = "permanently_rejected"
        self.reasons[name] = reason

    def accept_pose_only(self, name: str, reason: str) -> None:
        """Keep a validated pose for color use without making it a depth anchor."""
        self._require_in_progress(name)
        self.recovery_status[name] = "pose_valid_depth_rejected"
        self.anchor_eligible[name] = False
        self.reasons[name] = reason
        index = self.position[name]
        for neighbor_index in range(max(0, index - 3), min(len(self.names), index + 4)):
            candidate = self.names[neighbor_index]
            if (candidate in self._candidate_names and candidate != name
                    and self.recovery_status[candidate] == "pending"):
                self.priority_recomputations += 1
                self._push(candidate)

    def accept(
        self,
        name: str,
        *,
        anchor_eligible: bool,
        reason: str = "validated pose and depth",
        retry_candidates: Iterable[str] = (),
    ) -> list[str]:
        """Promote a validated frame and refresh only candidates within 3 slots."""
        self._require_in_progress(name)
        self.recovery_status[name] = "recovered"
        self.anchor_eligible[name] = bool(anchor_eligible)
        self.reasons[name] = reason
        index = self.position[name]
        affected = []
        for neighbor_index in range(max(0, index - 3), min(len(self.names), index + 4)):
            candidate = self.names[neighbor_index]
            if (candidate in self._candidate_names and candidate != name
                    and self.recovery_status[candidate] in {"pending", "deferred"}):
                affected.append(candidate)
        for candidate in affected:
            self.priority_recomputations += 1
            if self.recovery_status[candidate] == "pending":
                self._push(candidate)

        retryable = set(retry_candidates)
        unknown = retryable - set(self.attempts)
        if unknown:
            raise ValueError(f"Retry candidates are not recovery targets: {sorted(unknown)}")
        retried = []
        for candidate in sorted(retryable, key=lambda item: self.position[item]):
            if (self.recovery_status[candidate] == "deferred"
                    and self.attempts[candidate] < self.max_attempts):
                self.recovery_status[candidate] = "pending"
                self._push(candidate)
                retried.append(candidate)
        return affected + retried

    def mark_no_evidence(self, name: str, reason: str = "no valid feature correspondences") -> None:
        """Record optional matcher absence without changing candidate eligibility."""
        if name not in self.attempts:
            raise ValueError(f"Frame is not a recovery candidate: {name}")
        self.reasons.setdefault(name, reason)

    def finalize_deferred(self) -> list[str]:
        """Permanently exclude deferred frames after no further anchor updates remain."""
        finalized = []
        for name in self.attempts:
            if self.recovery_status[name] != "deferred":
                continue
            self.recovery_status[name] = "permanently_rejected"
            self.final_reasons[name] = "no new eligible anchor evidence remains for another attempt"
            finalized.append(name)
        return finalized

    def snapshot(self) -> list[dict]:
        names = [name for name in self.attempts
                 if self.recovery_status[name] in {"pending", "deferred", "in_progress"}]
        names.sort(key=lambda name: (tuple(-value for shell in self._priority_signature(name)
                                          for value in shell),
                                    _frame_number_key(name, self.position[name])))
        return [self._record(name, rank=rank) for rank, name in enumerate(names, start=1)]

    def frame_states(self) -> list[dict]:
        return [self._record(name) for name in self.names]

    def _record(self, name: str, rank: int | None = None) -> dict:
        index = self.position[name]
        neighbors = []
        for distance in (1, 2, 3):
            previous = self.names[index - distance] if index >= distance else None
            following = self.names[index + distance] if index + distance < len(self.names) else None
            neighbors.append({
                "distance": distance,
                "previous": {"image_name": previous, "status": self._neighbor_status(previous)}
                if previous is not None else None,
                "next": {"image_name": following, "status": self._neighbor_status(following)}
                if following is not None else None,
            })
        record = {
            "image_name": name,
            "original_status": self.original_status[name],
            "recovery_status": self.recovery_status[name],
            "anchor_eligible": self.anchor_eligible.get(name, False),
            "attempt_count": self.attempts.get(name, 0),
            "neighbor_signature": self._priority_signature(name),
            "neighbors": neighbors,
        }
        if rank is not None:
            record["rank"] = rank
        if name in self.reasons:
            record["reason"] = self.reasons[name]
        if name in self.final_reasons:
            record["final_reason"] = self.final_reasons[name]
        return record

    def _require_in_progress(self, name: str) -> None:
        if self.recovery_status.get(name) != "in_progress":
            raise ValueError(f"Frame {name} is not currently being recovered")

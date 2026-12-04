from itertools import product

import pytest

from frame_recovery_order import (
    COLMAP_UNREGISTERED,
    DEPTH_ACCEPTED,
    DEPTH_REJECTED,
    RECOVERED_ACCEPTED,
    DynamicRecoveryOrder,
    dense_cloud_exclusion_reasons,
    natural_image_key,
    order_recovery_frames,
)


def _names(count):
    return [f"frame_{index:03}.jpg" for index in range(count)]


def _ordered_with_states(states):
    names = list(states)
    registered = {name for name, status in states.items() if status != COLMAP_UNREGISTERED}
    rejected = {name for name, status in states.items() if status == DEPTH_REJECTED}
    return order_recovery_frames(names, registered, rejected)


def _candidate(records, image_name):
    return next(record for record in records if record["image_name"] == image_name)


def test_neighbor_priority_matches_registered_depth_quality_example():
    names = [f"frame_{index}.jpg" for index in range(118, 133)]
    states = {name: DEPTH_ACCEPTED for name in names}
    for name in ("frame_120.jpg", "frame_130.jpg", "frame_131.jpg"):
        states[name] = COLMAP_UNREGISTERED
    states["frame_119.jpg"] = states["frame_129.jpg"] = DEPTH_REJECTED

    records = _ordered_with_states(states)

    assert _candidate(records, "frame_120.jpg")["rank"] < _candidate(records, "frame_130.jpg")["rank"]


def test_immediate_neighbors_outweigh_better_distant_neighborhood():
    names = _names(20)
    states = {name: DEPTH_ACCEPTED for name in names}
    first, second = names[5], names[14]
    states[first] = states[second] = DEPTH_REJECTED
    states.update({names[i]: COLMAP_UNREGISTERED for i in (2, 3, 7, 8)})
    states.update({names[i]: DEPTH_REJECTED for i in (13, 15)})
    states.update({names[i]: DEPTH_ACCEPTED for i in (11, 12, 16, 17)})

    records = _ordered_with_states(states)

    assert _candidate(records, first)["rank"] < _candidate(records, second)["rank"]


def test_distance_two_breaks_an_immediate_neighbor_tie():
    names = _names(20)
    states = {name: DEPTH_ACCEPTED for name in names}
    first, second = names[5], names[14]
    states[first] = states[second] = DEPTH_REJECTED
    states.update({names[i]: DEPTH_REJECTED for i in (4, 6, 13, 15)})
    states.update({names[i]: DEPTH_ACCEPTED for i in (3, 7)})
    states.update({names[i]: COLMAP_UNREGISTERED for i in (12, 16)})

    records = _ordered_with_states(states)

    assert _candidate(records, first)["rank"] < _candidate(records, second)["rank"]


def test_distance_three_breaks_distance_one_and_two_ties():
    names = _names(20)
    states = {name: DEPTH_ACCEPTED for name in names}
    first, second = names[5], names[14]
    states[first] = states[second] = DEPTH_REJECTED
    states.update({names[i]: DEPTH_REJECTED for i in (4, 6, 3, 7, 13, 15, 12, 16)})
    states.update({names[i]: DEPTH_ACCEPTED for i in (2, 8)})
    states.update({names[i]: COLMAP_UNREGISTERED for i in (11, 17)})

    records = _ordered_with_states(states)

    assert _candidate(records, first)["rank"] < _candidate(records, second)["rank"]


def test_remaining_tie_uses_lowest_number_in_filename():
    names = [f"frame_{index}.jpg" for index in range(16)]
    states = {name: COLMAP_UNREGISTERED for name in names}

    records = _ordered_with_states(states)

    assert _candidate(records, "frame_5.jpg")["rank"] < _candidate(records, "frame_10.jpg")["rank"]


def test_missing_edge_neighbors_are_ignored_and_reported_as_missing():
    names = _names(6)
    states = {name: DEPTH_ACCEPTED for name in names}
    states[names[0]] = COLMAP_UNREGISTERED
    states[names[2]] = DEPTH_REJECTED
    states[names[3]] = COLMAP_UNREGISTERED
    states[names[4]] = COLMAP_UNREGISTERED

    records = _ordered_with_states(states)
    edge_record = _candidate(records, names[0])

    assert edge_record["rank"] < _candidate(records, names[3])["rank"]
    assert edge_record["neighbors"][0]["previous"] is None
    assert edge_record["neighbors"][0]["next"]["status"] == DEPTH_ACCEPTED
    assert edge_record["neighbors"][0]["quality_counts"] == {
        "depth_accepted": 1,
        "depth_rejected": 0,
        "colmap_unregistered": 0,
    }


def test_missing_neighbor_is_better_than_an_unregistered_neighbor():
    names = _names(7)
    states = {name: DEPTH_ACCEPTED for name in names}
    edge_candidate, interior_candidate = names[0], names[3]
    states[edge_candidate] = states[interior_candidate] = COLMAP_UNREGISTERED
    states[names[4]] = COLMAP_UNREGISTERED

    records = _ordered_with_states(states)

    assert _candidate(records, edge_candidate)["rank"] < _candidate(records, interior_candidate)["rank"]
    assert _candidate(records, edge_candidate)["neighbors"][0]["quality_counts"]["colmap_unregistered"] == 0
    assert (
        _candidate(records, interior_candidate)["neighbors"][0]["quality_counts"]["colmap_unregistered"]
        == 1
    )


def test_original_sequence_uses_natural_filename_order():
    names = [f"frame_{i}.jpg" for i in (1, 10, 2, 11, 9, 3, 8, 4, 7, 5, 6)]
    records = order_recovery_frames(names, set(names) - {"frame_10.jpg"}, set())

    assert natural_image_key("frame_2.jpg") < natural_image_key("frame_10.jpg")
    neighbors = _candidate(records, "frame_10.jpg")["neighbors"][0]
    assert neighbors["previous"]["image_name"] == "frame_9.jpg"
    assert neighbors["next"]["image_name"] == "frame_11.jpg"


def test_all_neighbor_quality_combinations_are_reported_and_ordered():
    side_statuses = (DEPTH_ACCEPTED, DEPTH_REJECTED, COLMAP_UNREGISTERED)
    combinations = list(product(side_statuses, repeat=6))
    names = [f"frame_{index:05}.jpg" for index in range(7 * len(combinations))]
    states = {}
    center_signatures = {}

    # Each isolated seven-frame block realizes one of the 3^6 possible quality
    # assignments around a rejected candidate. This validates ordering and the
    # emitted neighbor metadata without image, pose, or depth fixtures.
    for block, combination in enumerate(combinations):
        center_index = block * 7 + 3
        center_name = names[center_index]
        states[center_name] = DEPTH_REJECTED
        for distance in (1, 2, 3):
            states[names[center_index - distance]] = combination[3 - distance]
            states[names[center_index + distance]] = combination[2 + distance]
        for distance in range(1, 4):
            previous, following = combination[3 - distance], combination[2 + distance]
            center_signatures.setdefault(center_name, []).append((
                sum(status == DEPTH_ACCEPTED for status in (previous, following)),
                sum(status == DEPTH_REJECTED for status in (previous, following)),
                -sum(status == COLMAP_UNREGISTERED for status in (previous, following)),
            ))

    ordered = _ordered_with_states(states)
    rank = {row["image_name"]: row["rank"] for row in ordered}
    record_by_name = {row["image_name"]: row for row in ordered}
    for block, combination in enumerate(combinations):
        center_name = names[block * 7 + 3]
        center = record_by_name[center_name]
        assert center["status"] == DEPTH_REJECTED
        for distance in range(1, 4):
            neighbors = center["neighbors"][distance - 1]
            previous, following = combination[3 - distance], combination[2 + distance]
            assert neighbors["previous"]["status"] == previous
            assert neighbors["next"]["status"] == following
            assert neighbors["quality_counts"] == {
                "depth_accepted": sum(s == DEPTH_ACCEPTED for s in (previous, following)),
                "depth_rejected": sum(s == DEPTH_REJECTED for s in (previous, following)),
                "colmap_unregistered": sum(s == COLMAP_UNREGISTERED for s in (previous, following)),
            }

    # The production rule compares distance 1, then 2, then 3, and uses the
    # lower filename number only when all three shell scores match.
    expected = list(center_signatures)
    expected.sort(key=lambda name: int(name.split("_")[1].split(".")[0]))
    expected.sort(key=lambda name: tuple(center_signatures[name]), reverse=True)
    actual = sorted(expected, key=rank.__getitem__)
    assert actual == expected


def test_empty_and_no_candidate_inputs():
    assert order_recovery_frames([], set(), set()) == []
    names = _names(4)
    assert order_recovery_frames(names, names, set()) == []


def test_dense_cloud_exclusions_follow_surfel_and_tsdf_policies():
    registered = {"f1.jpg", "f2.jpg", "f3.jpg", "f4.jpg"}
    depth_rejected = {"f1.jpg"}
    unreliable = {"f1.jpg", "f2.jpg", "f3.jpg"}
    upward = {"f1.jpg", "f3.jpg"}

    surfel_reasons = dense_cloud_exclusion_reasons(
        registered, depth_rejected, unreliable, upward,
    )
    tsdf_reasons = dense_cloud_exclusion_reasons(
        registered, depth_rejected, unreliable, upward, enable_tsdf=True,
    )

    assert surfel_reasons == {
        "f1.jpg": "local_depth_alignment",
        "f2.jpg": "surfel_unreliable",
    }
    assert tsdf_reasons == {"f1.jpg": "local_depth_alignment"}


def test_cloud_exclusion_metadata_must_reference_registered_frames():
    with pytest.raises(ValueError, match="COLMAP registered"):
        dense_cloud_exclusion_reasons({"f1.jpg"}, {"missing.jpg"}, set())


def test_dynamic_order_accepts_generator_inputs_and_promotes_recovered_neighbors():
    names = [f"frame_{index}.jpg" for index in range(1, 8)]
    order = DynamicRecoveryOrder((name for name in names), iter(()), iter(()))

    first = order.next_candidate()
    assert first["image_name"] == names[0]
    order.accept(first["image_name"], anchor_eligible=True)

    frame_two = next(row for row in order.snapshot() if row["image_name"] == names[1])
    assert frame_two["neighbors"][0]["previous"]["status"] == RECOVERED_ACCEPTED
    assert order.next_candidate()["image_name"] == names[1]


def test_pose_only_recovery_improves_neighbor_status_without_becoming_an_anchor():
    names = [f"frame_{index:05d}.jpg" for index in range(5)]
    order = DynamicRecoveryOrder(names, {names[0], names[4]}, set())
    candidate = order.next_candidate()

    order.accept_pose_only(candidate["image_name"], "independent pose hypotheses agree")
    state = {row["image_name"]: row for row in order.frame_states()}
    assert state[candidate["image_name"]]["recovery_status"] == "pose_valid_depth_rejected"
    assert not state[candidate["image_name"]]["anchor_eligible"]
    assert state[names[2]]["neighbors"][0]["previous"]["status"] == DEPTH_REJECTED


def test_dynamic_order_bounds_deferred_attempts_and_keeps_no_match_candidates():
    names = [f"frame_{index}.jpg" for index in range(1, 4)]
    order = DynamicRecoveryOrder(names, set(), set(), max_attempts=2)

    first = order.next_candidate()["image_name"]
    assert first == names[0]
    order.mark_no_evidence(first)
    assert order.reasons[first] == "no valid feature correspondences"
    assert order.defer(first, "insufficient geometry") == "deferred"

    accepted = order.next_candidate()["image_name"]
    order.accept(accepted, anchor_eligible=True, retry_candidates=[first])
    other = order.next_candidate()["image_name"]
    order.reject(other, "invalid pose")
    retry = order.next_candidate()
    assert retry["image_name"] == first
    assert retry["attempt_count"] == 2
    assert order.defer(first, "still insufficient") == "permanently_rejected"

    assert order.next_candidate() is None
    assert order.frame_states()[0]["recovery_status"] == "permanently_rejected"


def test_deferred_candidate_can_be_requeued_for_a_different_anchor_set():
    names = _names(3)
    order = DynamicRecoveryOrder(names, set(), set(), max_attempts=2)
    first = order.next_candidate()
    assert first["image_name"] == names[0]
    assert order.defer(names[0], "first four-anchor set failed") == "deferred"
    assert order.retry_deferred(names[0]) is True

    retry = order.next_candidate()
    assert retry["image_name"] == names[0]
    assert retry["attempt_count"] == 2
    assert order.defer(names[0], "alternate four-anchor set failed") == "permanently_rejected"
    assert order.retry_deferred(names[0]) is False


def test_deferred_candidates_are_permanently_excluded_when_no_new_anchor_evidence_remains():
    names = _names(3)
    order = DynamicRecoveryOrder(names, set(), set(), max_attempts=2)
    candidate = order.next_candidate()["image_name"]
    order.defer(candidate, "not enough independent references")

    assert order.finalize_deferred() == [candidate]
    state = next(row for row in order.frame_states() if row["image_name"] == candidate)
    assert state["recovery_status"] == "permanently_rejected"
    assert state["reason"] == "not enough independent references"
    assert "no new eligible anchor evidence" in state["final_reason"]


@pytest.mark.parametrize(
    ("names", "registered", "rejected", "message"),
    [
        (["frame.jpg", "frame.jpg"], set(), set(), "duplicate"),
        (["frame.jpg"], {"missing.jpg"}, set(), "missing from images"),
        (["frame.jpg"], {"frame.jpg"}, {"missing.jpg"}, "missing from images"),
        (["frame.jpg"], set(), {"frame.jpg"}, "must be COLMAP registered"),
        (["folder/frame.jpg"], set(), set(), "filenames"),
    ],
)
def test_rejects_inconsistent_or_ambiguous_metadata(names, registered, rejected, message):
    with pytest.raises(ValueError, match=message):
        order_recovery_frames(names, registered, rejected)

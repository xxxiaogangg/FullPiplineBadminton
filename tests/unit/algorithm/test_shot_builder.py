from badminton_platform.contracts import EventProposal, Provenance
from badminton_platform.shot_builder import build_shots_from_hits


def test_build_shots_from_hit_candidates():
    provenance = Provenance(producer="test")
    events = [
        EventProposal(
            event_id="hit_0001",
            event_type="hit_candidate",
            frame_index=6,
            timestamp_s=0.2,
            confidence=0.8,
            provenance=provenance,
            metadata={"side": "near"},
        ),
        EventProposal(
            event_id="noise_0001",
            event_type="pose_update",
            frame_index=8,
            timestamp_s=0.26,
            confidence=0.9,
            provenance=provenance,
        ),
    ]

    shots = build_shots_from_hits(events, fps=30.0)

    assert len(shots) == 1
    assert shots[0].shot_id == "shot_0001"
    assert shots[0].start_frame == 3
    assert shots[0].hit_frame == 6
    assert shots[0].end_frame == 11
    assert shots[0].rally_id == "rally_0001"
    assert shots[0].window == {"start_frame": 3, "end_frame": 11}
    assert shots[0].hitter["role_hint"] == "near"
    assert shots[0].event_ids == ["hit_0001"]
    assert shots[0].summary["side"] == "near"

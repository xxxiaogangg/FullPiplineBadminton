from __future__ import annotations

import pytest

from badminton_platform.adapters.solo_trajectory_event import run_solo_trajectory_event
from badminton_platform.contracts import EventProposal, FrameObservation, Provenance


PROVENANCE = Provenance(producer="test_tracknet")


def test_y_direction_turn_produces_hit_candidate():
    observations = [
        _observation(10, 120),
        _observation(11, 106),
        _observation(12, 92),
        _observation(13, 80),
        _observation(14, 91),
        _observation(15, 104),
        _observation(16, 118),
    ]

    result = run_solo_trajectory_event(observations)

    assert len(result.events) == 1
    event = result.events[0]
    assert event.event_type == "hit_candidate"
    assert event.frame_index == 13
    assert event.timestamp_s == pytest.approx(13 / 25)
    assert event.metadata["source"] == "solo_trajectory_v0"
    assert event.metadata["basis"] == "y_direction_turn"
    assert event.metadata["trajectory_window"] == {
        "start_frame": 11,
        "end_frame": 15,
        "window_frames": 2,
    }
    assert event.metadata["x"] == 100.0
    assert event.metadata["y"] == 80.0
    assert event.metadata["confidence"] == pytest.approx(event.confidence)
    assert result.summary["hit_candidate_count"] == 1
    assert result.summary["denoised_shuttle_count"] == len(observations)


def test_short_trajectory_does_not_produce_candidate():
    observations = [
        _observation(0, 100),
        _observation(1, 90),
        _observation(2, 100),
    ]

    result = run_solo_trajectory_event(observations)

    assert result.events == []
    assert result.summary["hit_candidate_count"] == 0


def test_candidate_preserves_global_frame_and_observation_timestamp():
    observations = [
        _observation(100, 200, timestamp_s=4.0),
        _observation(101, 185, timestamp_s=4.04),
        _observation(102, 170, timestamp_s=4.08),
        _observation(103, 160, timestamp_s=4.12),
        _observation(104, 171, timestamp_s=4.16),
        _observation(105, 184, timestamp_s=4.20),
        _observation(106, 198, timestamp_s=4.24),
    ]

    result = run_solo_trajectory_event(observations)

    assert len(result.events) == 1
    assert result.events[0].frame_index == 103
    assert result.events[0].timestamp_s == pytest.approx(4.12)
    assert [observation.frame_index for observation in result.observations] == list(range(100, 107))


def test_output_event_conforms_to_contract_schema():
    observations = [
        _observation(20, 110),
        _observation(21, 100),
        _observation(22, 90),
        _observation(23, 84),
        _observation(24, 92),
        _observation(25, 103),
        _observation(26, 116),
    ]

    result = run_solo_trajectory_event(observations)

    dumped = result.events[0].model_dump(mode="json")
    validated = EventProposal.model_validate(dumped)
    assert validated.event_type == "hit_candidate"
    assert validated.provenance.method_id == "solo_trajectory_v0"
    assert validated.metadata["source"] == "solo_trajectory_v0"


def test_boundary_gap_reentry_starts_new_segment_without_interpolation():
    observations = [
        _observation(0, 100, x=8, width=200, height=120),
        _observation(1, 96, x=4, width=200, height=120),
        _observation(2, None, visible=False, width=200, height=120),
        _observation(3, None, visible=False, width=200, height=120),
        _observation(4, 92, x=6, width=200, height=120),
        _observation(5, 88, x=12, width=200, height=120),
    ]

    result = run_solo_trajectory_event(
        observations,
        {
            "edge_margin_px": 10.0,
            "max_edge_gap_frames": 4,
            "max_interpolation_gap_frames": 3,
        },
    )

    shuttles = _shuttles_by_frame(result.observations)
    assert shuttles[1]["near_boundary"] is True
    assert shuttles[2]["visible"] is False
    assert shuttles[2]["offscreen_gap"] is True
    assert "xy" not in shuttles[2]
    assert shuttles[4]["trajectory_segment_id"] == 2
    assert shuttles[4]["segment_break_reason"] == "edge_offscreen_gap"
    assert shuttles[4]["metadata"]["trajectory_segment_id"] == 2
    assert shuttles[4]["metadata"]["segment_break_reason"] == "edge_offscreen_gap"
    assert shuttles[5]["trajectory_segment_id"] == 2


def test_right_boundary_gap_reentry_uses_image_shape_for_new_segment():
    observations = [
        _observation(0, 80, x=180, width=200, height=120),
        _observation(1, 76, x=196, width=200, height=120),
        _observation(2, None, visible=False, width=200, height=120),
        _observation(3, None, visible=False, width=200, height=120),
        _observation(4, 74, x=194, width=200, height=120),
        _observation(5, 70, x=178, width=200, height=120),
    ]

    result = run_solo_trajectory_event(
        observations,
        {
            "edge_margin_px": 10.0,
            "max_edge_gap_frames": 4,
            "max_interpolation_gap_frames": 3,
        },
    )

    shuttles = _shuttles_by_frame(result.observations)
    assert shuttles[1]["near_boundary"] is True
    assert shuttles[2]["visible"] is False
    assert shuttles[2]["offscreen_gap"] is True
    assert shuttles[4]["trajectory_segment_id"] == 2
    assert shuttles[4]["segment_break_reason"] == "edge_offscreen_gap"


def test_internal_short_gap_still_interpolates_within_segment():
    observations = [
        _observation(0, 100, x=80, width=200, height=140),
        _observation(1, 90, x=80, width=200, height=140),
        _observation(2, None, visible=False, width=200, height=140),
        _observation(3, 70, x=80, width=200, height=140),
        _observation(4, 60, x=80, width=200, height=140),
        _observation(5, 50, x=80, width=200, height=140),
    ]

    result = run_solo_trajectory_event(
        observations,
        {
            "edge_margin_px": 10.0,
            "max_edge_gap_frames": 4,
            "max_interpolation_gap_frames": 3,
        },
    )

    shuttles = _shuttles_by_frame(result.observations)
    assert shuttles[2]["visible"] is True
    assert shuttles[2]["xy"] == pytest.approx([80.0, 80.0])
    assert shuttles[2]["trajectory_segment_id"] == 1
    assert shuttles[2]["offscreen_gap"] is False
    assert result.observations[2].features["solo_trajectory_event"]["interpolated"] is True


def test_single_boundary_endpoint_short_gap_still_interpolates():
    observations = [
        _observation(0, 100, x=4, width=200, height=140),
        _observation(1, 90, x=4, width=200, height=140),
        _observation(2, None, visible=False, width=200, height=140),
        _observation(3, 70, x=40, width=200, height=140),
        _observation(4, 60, x=60, width=200, height=140),
        _observation(5, 50, x=80, width=200, height=140),
    ]

    result = run_solo_trajectory_event(
        observations,
        {
            "edge_margin_px": 10.0,
            "max_edge_gap_frames": 4,
            "max_interpolation_gap_frames": 3,
        },
    )

    shuttles = _shuttles_by_frame(result.observations)
    assert shuttles[1]["near_boundary"] is True
    assert shuttles[2]["visible"] is True
    assert shuttles[2]["xy"] == pytest.approx([22.0, 80.0])
    assert shuttles[2]["trajectory_segment_id"] == 1
    assert shuttles[2]["offscreen_gap"] is False
    assert shuttles[3]["trajectory_segment_id"] == 1
    assert "segment_break_reason" not in shuttles[3]


def test_short_tracknet_excursion_is_removed_and_interpolated():
    observations = [
        _observation(0, 433.75, x=788.75, width=1280, height=720),
        _observation(1, 333.75, x=596.25, width=1280, height=720),
        _observation(2, 333.75, x=593.75, width=1280, height=720),
        _observation(3, 333.75, x=593.75, width=1280, height=720),
        _observation(4, 506.25, x=823.75, width=1280, height=720),
        _observation(5, 528.75, x=836.25, width=1280, height=720),
    ]

    result = run_solo_trajectory_event(observations)

    shuttles = _shuttles_by_frame(result.observations)
    assert shuttles[1]["xy"] == pytest.approx([797.5, 451.875])
    assert shuttles[2]["xy"] == pytest.approx([806.25, 470.0])
    assert shuttles[3]["xy"] == pytest.approx([815.0, 488.125])
    assert all(result.observations[index].features["solo_trajectory_event"]["interpolated"] for index in (1, 2, 3))
    assert all(result.observations[index].features["solo_trajectory_event"]["outlier_removed"] for index in (1, 2, 3))
    assert result.summary["denoised_shuttle_outlier_count"] == 3


def test_two_frame_tracknet_excursion_is_removed_and_interpolated():
    observations = [
        _observation(0, 306.25, x=421.25, width=1280, height=720),
        _observation(1, 311.25, x=421.25, width=1280, height=720),
        _observation(2, 318.75, x=421.25, width=1280, height=720),
        _observation(3, 316.25, x=641.25, width=1280, height=720),
        _observation(4, 308.75, x=631.25, width=1280, height=720),
        _observation(5, 333.75, x=418.75, width=1280, height=720),
        _observation(6, 341.25, x=418.75, width=1280, height=720),
    ]

    result = run_solo_trajectory_event(observations)

    shuttles = _shuttles_by_frame(result.observations)
    assert shuttles[3]["xy"] == pytest.approx([420.4166666667, 323.75])
    assert shuttles[4]["xy"] == pytest.approx([419.5833333333, 328.75])
    assert all(result.observations[index].features["solo_trajectory_event"]["interpolated"] for index in (3, 4))
    assert all(result.observations[index].features["solo_trajectory_event"]["outlier_removed"] for index in (3, 4))
    assert result.summary["denoised_shuttle_outlier_count"] == 2


def test_remaining_single_frame_speed_spike_is_removed_when_bridge_is_plausible():
    observations = [
        _observation(0, 258.75, x=548.75, width=1280, height=720),
        _observation(1, 178.75, x=538.75, width=1280, height=720),
        _observation(2, 178.75, x=518.75, width=1280, height=720),
        _observation(3, 178.75, x=471.25, width=1280, height=720),
        _observation(4, 393.75, x=568.75, width=1280, height=720),
        _observation(5, 326.25, x=526.25, width=1280, height=720),
        _observation(6, 321.25, x=511.25, width=1280, height=720),
    ]

    result = run_solo_trajectory_event(observations)

    shuttles = _shuttles_by_frame(result.observations)
    assert shuttles[4]["xy"] == pytest.approx([498.75, 252.5])
    assert result.observations[4].features["solo_trajectory_event"]["interpolated"] is True
    assert result.observations[4].features["solo_trajectory_event"]["outlier_removed"] is True
    assert result.summary["denoised_shuttle_outlier_count"] == 1


def test_hit_detection_does_not_cross_edge_segment_break():
    observations = [
        _observation(0, 140, x=4, width=200, height=200),
        _observation(1, 120, x=4, width=200, height=200),
        _observation(2, None, visible=False, width=200, height=200),
        _observation(3, 80, x=4, width=200, height=200),
        _observation(4, 100, x=50, width=200, height=200),
        _observation(5, 120, x=70, width=200, height=200),
        _observation(6, 140, x=90, width=200, height=200),
    ]

    result = run_solo_trajectory_event(
        observations,
        {
            "edge_margin_px": 10.0,
            "max_edge_gap_frames": 2,
            "max_interpolation_gap_frames": 3,
        },
    )

    assert result.events == []
    assert _shuttles_by_frame(result.observations)[3]["trajectory_segment_id"] == 2


def test_speed_gate_removes_high_confidence_spike_and_keeps_reason_after_interpolation():
    observations = [
        _observation(0, 50, x=300, confidence=0.95),
        _observation(1, 50, x=420, confidence=0.99),
        _observation(2, 50, x=320, confidence=0.95),
        _observation(3, 50, x=330, confidence=0.95),
        _observation(4, 50, x=340, confidence=0.95),
    ]

    result = run_solo_trajectory_event(
        observations,
        {
            "max_outlier_jump_px": 500.0,
            "max_single_frame_speed_px": 80.0,
            "max_acceleration_px": 1000.0,
            "max_interpolation_gap_frames": 2,
        },
    )

    shuttles = _shuttles_by_frame(result.observations)
    assert shuttles[1]["visible"] is True
    assert shuttles[1]["xy"] == pytest.approx([310.0, 50.0])
    assert shuttles[1]["filter_reason"] == "speed_gate"
    assert shuttles[1]["metadata"]["filter_reason"] == "speed_gate"
    assert shuttles[1]["metadata"]["trajectory_segment_id"] == shuttles[1]["trajectory_segment_id"]
    assert result.observations[1].features["solo_trajectory_event"]["filter_reason"] == "speed_gate"
    assert result.observations[1].features["solo_trajectory_event"]["interpolated"] is True
    assert result.summary["denoised_shuttle_filter_reasons"] == {"speed_gate": 1}


def test_acceleration_gate_removes_high_confidence_kink_below_speed_limit():
    observations = [
        _observation(0, 50, x=0, confidence=0.95),
        _observation(1, 50, x=70, confidence=0.99),
        _observation(2, 50, x=100, confidence=0.95),
        _observation(3, 50, x=130, confidence=0.95),
        _observation(4, 50, x=160, confidence=0.95),
    ]

    result = run_solo_trajectory_event(
        observations,
        {
            "max_outlier_jump_px": 500.0,
            "max_single_frame_speed_px": 200.0,
            "max_acceleration_px": 30.0,
            "max_interpolation_gap_frames": 2,
        },
    )

    shuttles = _shuttles_by_frame(result.observations)
    assert shuttles[1]["visible"] is True
    assert shuttles[1]["xy"] == pytest.approx([50.0, 50.0])
    assert shuttles[1]["filter_reason"] == "acceleration_gate"
    assert result.observations[1].features["solo_trajectory_event"]["filter_reason"] == "acceleration_gate"
    assert result.summary["denoised_shuttle_filter_reasons"] == {"acceleration_gate": 1}


def test_optional_association_runs_before_denoise_and_keeps_summary():
    observations = [
        _observation(0, 100, x=100),
        _observation(1, 500, x=500, candidates=[
            {"rank": 1, "visible": True, "xy": [500, 500], "confidence": 0.99},
            {"rank": 2, "visible": True, "xy": [110, 102], "confidence": 0.72},
        ]),
        _observation(2, 104, x=120),
        _observation(3, 106, x=130),
        _observation(4, 108, x=140),
    ]

    result = run_solo_trajectory_event(
        observations,
        {
            "association": {
                "enabled": True,
                "max_speed_px_per_frame": 80.0,
                "max_acceleration_px": 120.0,
            }
        },
    )

    assert result.observations[1].features["shuttle_association"]["selected_candidate_rank"] == 2
    assert result.summary["trajectory_association"]["secondary_candidate_count"] == 1


def _observation(
    frame_index: int,
    y: float | None,
    *,
    x: float = 100.0,
    visible: bool = True,
    timestamp_s: float | None = None,
    width: int | None = None,
    height: int | None = None,
    confidence: float = 0.9,
    candidates: list[dict] | None = None,
) -> FrameObservation:
    shuttle = {"visible": visible, "confidence": confidence}
    if visible and y is not None:
        shuttle["xy"] = [float(x), float(y)]
    if candidates is not None:
        shuttle["candidates"] = candidates
    if width is not None and height is not None:
        shuttle["image_shape"] = [height, width]
    return FrameObservation(
        frame_index=frame_index,
        timestamp_s=timestamp_s if timestamp_s is not None else frame_index / 25,
        confidence=confidence,
        provenance=PROVENANCE,
        shuttle=shuttle,
    )


def _shuttles_by_frame(observations: list[FrameObservation]) -> dict[int, dict]:
    return {observation.frame_index: observation.shuttle for observation in observations if observation.shuttle is not None}

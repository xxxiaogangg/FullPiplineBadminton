from __future__ import annotations

import pytest

from badminton_platform.adapters.pose_temporal_smoother import run_pose_temporal_smoother
from badminton_platform.contracts import FrameObservation, Provenance


PROVENANCE = Provenance(producer="test_pose")


def test_pose_smoother_interpolates_short_role_gap_and_preserves_raw():
    observations = [
        _pose_observation(0, "top", x=0.0),
        _empty_observation(1),
        _pose_observation(2, "top", x=10.0),
    ]

    result = run_pose_temporal_smoother(observations, {"alpha": 1.0, "max_gap_frames": 3})

    assert result.summary["pose_temporal_smoother"] == "pose_temporal_ema_v0"
    assert result.summary["pose_interpolated_instances"] == 1
    assert result.summary["pose_selected_instances"] == 2
    assert result.summary["pose_smoothed_observations"] == 3
    assert "pose_coco17_raw" in result.observations[0].features
    assert result.observations[0].features["pose_coco17_raw"]["instances"][0]["keypoints"][0] == [0.0, 1.0]
    assert "pose_coco17_raw" in result.observations[2].features

    assert result.observations[1].features["pose_coco17"]["instances"] == []
    frame_one_pose = result.observations[1].features["pose_coco17_smoothed"]
    frame_one_instance = frame_one_pose["instances"][0]
    assert frame_one_instance["role"] == "top"
    assert frame_one_instance["interpolated"] is True
    assert frame_one_instance["keypoints"][0] == pytest.approx([5.0, 6.0])
    assert result.observations[1].frame_index == 1
    assert result.observations[1].timestamp_s == pytest.approx(1 / 25)


def test_pose_smoother_applies_ema_to_same_role_sequence():
    observations = [
        _pose_observation(0, "top", x=0.0),
        _pose_observation(1, "top", x=10.0),
    ]

    result = run_pose_temporal_smoother(observations, {"alpha": 0.5, "max_gap_frames": 3})

    first = result.observations[0].features["pose_coco17"]["instances"][0]
    second = result.observations[1].features["pose_coco17"]["instances"][0]
    second_smoothed = result.observations[1].features["pose_coco17_smoothed"]["instances"][0]
    assert first["keypoints"][0] == pytest.approx([0.0, 1.0])
    assert second["keypoints"][0] == pytest.approx([10.0, 11.0])
    assert second_smoothed["keypoints"][0] == pytest.approx([5.0, 6.0])
    assert second_smoothed["temporal_smoothing"]["source"] == "pose_temporal_ema_v0"


def test_pose_smoother_resets_segment_on_large_spatial_jump():
    observations = [
        _pose_observation(0, "top", x=0.0),
        _pose_observation(1, "top", x=400.0),
    ]

    result = run_pose_temporal_smoother(
        observations,
        {
            "alpha": 0.5,
            "max_gap_frames": 3,
            "max_center_jump_px": 50.0,
            "max_center_jump_bbox_height_ratio": 1.0,
            "max_keypoint_mean_jump_px": 50.0,
        },
    )

    second = result.observations[1].features["pose_coco17"]["instances"][0]
    assert second["keypoints"][0] == pytest.approx([400.0, 401.0])
    assert result.summary["pose_rejected_track_links"] == 1
    assert result.summary["pose_segment_resets"] == 1


def test_pose_smoother_does_not_interpolate_across_large_spatial_jump():
    observations = [
        _pose_observation(0, "top", x=0.0),
        _empty_observation(1),
        _pose_observation(2, "top", x=400.0),
    ]

    result = run_pose_temporal_smoother(
        observations,
        {
            "alpha": 1.0,
            "max_gap_frames": 3,
            "max_center_jump_px": 50.0,
            "max_center_jump_bbox_height_ratio": 1.0,
            "max_keypoint_mean_jump_px": 50.0,
        },
    )

    assert "pose_coco17" not in result.observations[1].features
    assert result.summary["pose_interpolated_instances"] == 0
    assert result.summary["pose_rejected_track_links"] >= 1
    assert result.summary["pose_segment_resets"] >= 1


def test_pose_smoother_skips_low_role_confidence_instances():
    observations = [
        _pose_observation(0, "top", x=0.0),
        _pose_observation(1, "top", x=400.0, role_confidence=0.1),
        _pose_observation(2, "top", x=10.0),
    ]

    result = run_pose_temporal_smoother(
        observations,
        {"alpha": 1.0, "max_gap_frames": 3, "min_role_confidence": 0.25},
    )

    assert result.observations[1].features["pose_coco17"]["instances"] == []
    assert result.observations[1].features["pose_coco17_smoothed"]["instances"] == []
    assert "pose_coco17_raw" in result.observations[1].features
    assert result.summary["pose_low_role_confidence_skipped"] == 1
    assert result.summary["pose_interpolated_instances"] == 0


def test_pose_smoother_rejects_off_court_judge_candidate_and_interpolates_gap():
    observations = [
        _pose_observation(0, "top", x=200.0, court=True),
        _pose_observation(1, "top", x=20.0, court=True, confidence=0.99),
        _pose_observation(2, "top", x=210.0, court=True),
    ]

    result = run_pose_temporal_smoother(
        observations,
        {
            "alpha": 1.0,
            "max_gap_frames": 3,
            "court_filter_enabled": True,
            "court_margin_ratio": 0.02,
        },
    )

    assert result.observations[1].features["pose_coco17"]["instances"] == []
    frame_one_instance = result.observations[1].features["pose_coco17_smoothed"]["instances"][0]
    assert frame_one_instance["interpolated"] is True
    assert frame_one_instance["court_filter_status"] == "interpolated"
    assert frame_one_instance["keypoints"][0] == pytest.approx([205.0, 206.0])
    assert result.observations[1].features["pose_coco17_raw"]["instances"][0]["bbox"] == [
        20.0,
        21.0,
        30.0,
        40.0,
    ]
    assert result.summary["pose_court_filtered_skipped"] == 1


def test_pose_smoother_keeps_continuous_player_when_court_filter_marks_outside():
    observations = [
        _pose_observation(0, "top", x=105.0, court=True),
        _pose_observation(1, "top", x=90.0, court=True),
    ]

    result = run_pose_temporal_smoother(
        observations,
        {
            "alpha": 1.0,
            "max_gap_frames": 3,
            "court_margin_ratio": 0.0,
            "court_filter_continuity_override_score": 0.75,
        },
    )

    selected = result.observations[1].features["pose_coco17"]["instances"][0]
    assert selected["bbox"] == [90.0, 91.0, 100.0, 110.0]
    assert selected["court_filter_status"] == "outside_continuity_override"
    assert selected["track_score_components"]["court_filter_override"] is True
    assert selected["track_score_components"]["status"] == "stable"
    assert result.summary["pose_court_filtered_skipped"] == 0


def test_pose_smoother_rejects_continuous_candidate_far_from_court():
    outside_official = _pose_instance_bbox("top", [623.0, 209.0, 662.0, 265.0])
    observations = [
        _pose_observation_with_instances(0, [outside_official], court=_court_top_y(180.0)),
        _pose_observation_with_instances(1, [outside_official], court=_court_top_y(349.0)),
    ]

    result = run_pose_temporal_smoother(
        observations,
        {
            "alpha": 1.0,
            "max_gap_frames": 3,
            "court_margin_ratio": 0.0,
            "court_filter_continuity_override_score": 0.75,
            "court_filter_continuity_override_margin_ratio": 0.08,
        },
    )

    assert result.observations[1].features["pose_coco17"]["instances"] == []
    assert result.summary["pose_court_filtered_skipped"] == 1


def test_pose_smoother_uses_continuity_score_to_keep_jittered_role_candidate():
    observations = [
        _pose_observation(0, "top", x=200.0),
        _pose_observation(
            1,
            "top",
            x=215.0,
            confidence=0.45,
            extra_instances=[_pose_instance("top", x=420.0, confidence=0.99)],
        ),
    ]

    result = run_pose_temporal_smoother(
        observations,
        {
            "alpha": 1.0,
            "max_gap_frames": 3,
            "max_center_jump_px": 80.0,
            "continuity_weight": 0.75,
        },
    )

    selected = result.observations[1].features["pose_coco17"]["instances"][0]
    assert selected["bbox"] == [215.0, 216.0, 225.0, 235.0]
    assert selected["track_score_components"]["status"] == "stable"
    assert selected["track_score_components"]["center_distance_px"] < 80.0


def test_pose_smoother_keeps_confidence_selection_when_court_is_missing():
    observations = [
        _pose_observation(
            0,
            "top",
            x=0.0,
            confidence=0.3,
            extra_instances=[_pose_instance("top", x=300.0, confidence=0.95)],
        )
    ]

    result = run_pose_temporal_smoother(observations, {"alpha": 1.0, "max_gap_frames": 3})

    selected = result.observations[0].features["pose_coco17"]["instances"][0]
    assert selected["bbox"] == [300.0, 301.0, 310.0, 320.0]
    assert selected["court_filter_status"] == "missing_court"


def test_pose_smoother_selects_distinct_top_bottom_from_shared_candidates():
    shared = _pose_instance_bbox("candidate", [200.0, 260.0, 260.0, 340.0], confidence=0.99)
    shared["candidate_id"] = "shared"
    top_player = _pose_instance_bbox("top", [210.0, 140.0, 270.0, 220.0], confidence=0.75)
    top_player["candidate_id"] = "top_player"
    bottom_player = _pose_instance_bbox("bottom", [230.0, 520.0, 290.0, 640.0], confidence=0.74)
    bottom_player["candidate_id"] = "bottom_player"

    result = run_pose_temporal_smoother(
        [_pose_observation_with_instances(0, [shared, top_player, bottom_player], court=_court())],
        {"alpha": 1.0, "court_filter_enabled": True, "court_margin_ratio": 0.02},
    )

    selected = result.observations[0].features["pose_coco17"]["instances"]
    assert [instance["role"] for instance in selected] == ["top", "bottom"]
    candidate_ids = [instance["candidate_id"] for instance in selected]
    assert len(candidate_ids) == len(set(candidate_ids))


def test_pose_smoother_outputs_raw_selected_and_smoothed_layers():
    observations = [
        _pose_observation(0, "top", x=0.0, extra_instances=[_pose_instance("bottom", x=500.0)]),
        _pose_observation(1, "top", x=10.0, extra_instances=[_pose_instance("bottom", x=510.0)]),
    ]

    result = run_pose_temporal_smoother(observations, {"alpha": 0.5, "max_gap_frames": 3})

    frame_one = result.observations[1].features
    assert len(frame_one["pose_coco17_raw"]["instances"]) == 2
    assert frame_one["pose_coco17"]["instances"][0]["keypoints"][0] == [10.0, 11.0]
    assert frame_one["pose_coco17_smoothed"]["instances"][0]["keypoints"][0] == pytest.approx([5.0, 6.0])
    assert frame_one["pose_coco17_smoothed"]["instances"][1]["keypoints"][0] == pytest.approx([505.0, 506.0])


def test_pose_smoother_output_conforms_to_frame_observation_contract():
    result = run_pose_temporal_smoother(
        [_pose_observation(0, "bottom", x=20.0)],
        {"alpha": 1.0, "max_gap_frames": 3},
    )

    dumped = result.observations[0].model_dump(mode="json")
    validated = FrameObservation.model_validate(dumped)
    assert validated.features["pose_coco17"]["instances"][0]["role"] == "bottom"
    assert validated.features["pose_coco17_raw"]["instances"][0]["keypoints"][0] == [20.0, 21.0]
    assert validated.features["pose_coco17_smoothed"]["instances"][0]["role"] == "bottom"


def _empty_observation(frame_index: int) -> FrameObservation:
    return FrameObservation(
        frame_index=frame_index,
        timestamp_s=frame_index / 25,
        confidence=0.8,
        provenance=PROVENANCE,
    )


def _pose_observation(
    frame_index: int,
    role: str,
    *,
    x: float,
    role_confidence: float | None = None,
    confidence: float = 0.9,
    court: bool = False,
    extra_instances: list[dict] | None = None,
) -> FrameObservation:
    instance = _pose_instance(role, x=x, confidence=confidence)
    if role_confidence is not None:
        instance["role_confidence"] = role_confidence
    instances = [instance, *(extra_instances or [])]
    return FrameObservation(
        frame_index=frame_index,
        timestamp_s=frame_index / 25,
        confidence=0.9,
        provenance=PROVENANCE,
        court=_court() if court else None,
        features={
            "pose_coco17": {
                "schema": "coco17",
                "image_shape": [720, 1280],
                "instances": instances,
                "provenance": PROVENANCE.model_dump(mode="json"),
            }
        },
    )


def _pose_observation_with_instances(
    frame_index: int,
    instances: list[dict],
    *,
    court: dict | None = None,
) -> FrameObservation:
    return FrameObservation(
        frame_index=frame_index,
        timestamp_s=frame_index / 25,
        confidence=0.9,
        provenance=PROVENANCE,
        court=court,
        features={
            "pose_coco17": {
                "schema": "coco17",
                "image_shape": [720, 1280],
                "instances": instances,
                "provenance": PROVENANCE.model_dump(mode="json"),
            }
        },
    )


def _pose_instance(role: str, *, x: float, confidence: float = 0.9) -> dict:
    return {
        "role": role,
        "bbox": [x, x + 1.0, x + 10.0, x + 20.0],
        "bbox_score": confidence,
        "keypoints": [[x, x + 1.0]] * 17,
        "scores": [confidence] * 17,
        "confidence": confidence,
    }


def _pose_instance_bbox(role: str, bbox: list[float], confidence: float = 0.9) -> dict:
    x1, y1, x2, y2 = bbox
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    return {
        "role": role,
        "bbox": bbox,
        "bbox_score": confidence,
        "keypoints": [[center_x, center_y]] * 17,
        "scores": [confidence] * 17,
        "confidence": confidence,
    }


def _court() -> dict:
    court_info = [
        [100.0, 100.0],
        [1180.0, 100.0],
        [160.0, 360.0],
        [1120.0, 360.0],
        [220.0, 680.0],
        [1060.0, 680.0],
    ]
    return {
        "schema": "solo_reference_v0",
        "court_info": court_info,
        "grid_points": _grid_points(court_info),
    }


def _court_top_y(top_y: float) -> dict:
    court_info = [
        [435.0, top_y],
        [844.0, top_y],
        [384.0, 469.0],
        [898.0, 469.0],
        [281.0, 668.0],
        [995.0, 668.0],
    ]
    return {
        "schema": "solo_reference_v0",
        "court_info": court_info,
        "grid_points": _grid_points(court_info),
    }


def _grid_points(court_info: list[list[float]]) -> list[list[float]]:
    top_left, top_right, mid_left, mid_right, bottom_left, bottom_right = court_info
    rows = [
        (top_left, top_right),
        (_lerp_point(top_left, mid_left, 1 / 3), _lerp_point(top_right, mid_right, 1 / 3)),
        (_lerp_point(top_left, mid_left, 2 / 3), _lerp_point(top_right, mid_right, 2 / 3)),
        (mid_left, mid_right),
        (_lerp_point(mid_left, bottom_left, 1 / 3), _lerp_point(mid_right, bottom_right, 1 / 3)),
        (_lerp_point(mid_left, bottom_left, 2 / 3), _lerp_point(mid_right, bottom_right, 2 / 3)),
        (bottom_left, bottom_right),
    ]
    return [_lerp_point(left, right, ratio) for left, right in rows for ratio in (0.0, 0.25, 0.5, 0.75, 1.0)]


def _lerp_point(left: list[float], right: list[float], ratio: float) -> list[float]:
    return [
        left[0] + (right[0] - left[0]) * ratio,
        left[1] + (right[1] - left[1]) * ratio,
    ]

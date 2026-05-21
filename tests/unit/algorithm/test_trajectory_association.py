from __future__ import annotations

import pytest

from badminton_platform.contracts import FrameObservation, Provenance
from badminton_platform.trajectory.association import associate_shuttle_candidates, associate_shuttle_observations


PROVENANCE = Provenance(producer="test_tracknet")


def test_association_selects_secondary_candidate_when_motion_is_plausible():
    observations = [
        _observation(0, [100, 100]),
        _observation(
            1,
            [500, 500],
            candidates=[
                {"rank": 1, "visible": True, "xy": [500, 500], "confidence": 0.99},
                {"rank": 2, "visible": True, "xy": [110, 102], "confidence": 0.72},
            ],
        ),
        _observation(2, [120, 104]),
    ]

    result = associate_shuttle_observations(
        observations,
        {
            "max_candidates": 3,
            "max_speed_px_per_frame": 60.0,
            "max_acceleration_px": 80.0,
            "rank_weight": 0.05,
        },
    )

    assert result.observations[1].shuttle["xy"] == pytest.approx([110, 102])
    assert result.observations[1].shuttle["association"]["selected_candidate_rank"] == 2
    assert result.summary["secondary_candidate_count"] == 1


def test_association_can_choose_missing_state_for_isolated_spike():
    observations = [
        _observation(0, [100, 100]),
        _observation(
            1,
            [500, 500],
            candidates=[
                {"rank": 1, "visible": True, "xy": [500, 500], "confidence": 0.99},
            ],
        ),
        _observation(2, [120, 104]),
    ]

    result = associate_shuttle_observations(
        observations,
        {
            "max_candidates": 3,
            "max_speed_px_per_frame": 60.0,
            "max_acceleration_px": 80.0,
            "missing_penalty": 1.0,
        },
    )

    assert result.observations[1].shuttle["visible"] is False
    assert "xy" not in result.observations[1].shuttle
    assert result.summary["associated_missing_count"] == 1


def test_association_accepts_pose_prior_as_soft_cost():
    observation = _observation(
        0,
        [100, 100],
        candidates=[
            {"rank": 1, "visible": True, "xy": [100, 100], "confidence": 0.8},
            {"rank": 2, "visible": True, "xy": [180, 180], "confidence": 0.7},
        ],
    )
    observation = observation.model_copy(
        update={
            "features": {
                "pose_coco17": {
                    "instances": [
                        {
                            "bbox": [160, 160, 200, 220],
                            "keypoints": [[0, 0] for _ in range(17)],
                            "scores": [0.0 for _ in range(17)],
                        }
                    ]
                }
            }
        }
    )
    result = associate_shuttle_observations(
        [observation],
        {"pose_prior_weight": 1.0, "pose_prior_max_distance_px": 100.0, "rank_weight": 0.0},
    )

    assert result.observations[0].features["shuttle_association"]["schema"] == "trajectory_association_v0"
    assert result.summary["associated_frame_count"] == 1


def test_candidate_association_entry_returns_selected_diagnostics_and_quality():
    result = associate_shuttle_candidates(
        [
            {
                "frame_index": 0,
                "timestamp_s": 0.0,
                "shuttle": {
                    "visible": True,
                    "confidence": 0.8,
                    "xy": [100, 100],
                    "candidates": [{"rank": 1, "visible": True, "xy": [100, 100], "confidence": 0.8}],
                },
            }
        ]
    )

    assert result["selected"] == [
        {
            "frame_index": 0,
            "visible": True,
            "confidence": 0.8,
            "candidate_rank": 1,
            "cost": pytest.approx(0.2231435513142097),
            "xy": [100.0, 100.0],
        }
    ]
    assert result["diagnostics"]["selected_count"] == 1
    assert result["diagnostics"]["missing_count"] == 0
    assert result["quality"]["status"] == "ok"


def _observation(
    frame_index: int,
    xy: list[float],
    *,
    candidates: list[dict] | None = None,
) -> FrameObservation:
    shuttle = {
        "visible": True,
        "confidence": 0.9,
        "xy": xy,
        "image_shape": [720, 1280],
    }
    if candidates is not None:
        shuttle["candidates"] = candidates
    return FrameObservation(
        frame_index=frame_index,
        timestamp_s=frame_index / 25.0,
        confidence=0.9,
        provenance=PROVENANCE,
        shuttle=shuttle,
    )

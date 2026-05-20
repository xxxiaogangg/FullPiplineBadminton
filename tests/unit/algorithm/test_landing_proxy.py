from __future__ import annotations

import pytest

from badminton_platform.contracts import FrameObservation, Provenance, ShotRecord
from badminton_platform.landing_proxy import build_landing_proxies, estimate_landing_proxy


PROVENANCE = Provenance(producer="test")


def test_non_last_shot_uses_last_visible_samples_before_next_hit() -> None:
    first = _shot("shot_0001", 10)
    second = _shot("shot_0002", 30)
    observations = [
        _observation(11, [10, 10], 0.2),
        _observation(25, [100, 200], 0.7),
        _observation(27, [110, 210], 0.8),
        _observation(29, [120, 220], 0.9),
        _observation(30, [999, 999], 1.0),
    ]

    proxy = estimate_landing_proxy(first, observations, next_shot=second)

    assert proxy["status"] == "ok"
    assert proxy["source"] == "tracknet_pre_next_hit"
    assert proxy["pixel"] == {"x": 110.0, "y": 210.0}
    assert proxy["sample_frame_indices"] == [25, 27, 29]
    assert proxy["confidence"] == pytest.approx(0.8)
    assert proxy["window"]["end_frame"] == 29


def test_last_shot_uses_last_visible_samples_before_rally_end() -> None:
    shot = _shot("shot_0002", 30)
    observations = [
        _observation(32, [30, 30], 0.4),
        _observation(37, [200, 300], 0.7),
        _observation(38, [210, 310], 0.8),
        _observation(39, [220, 320], 0.9),
        _observation(40, [999, 999], 1.0),
        _observation(41, [999, 999], 1.0),
    ]

    proxy = estimate_landing_proxy(shot, observations, rally_end_frame=40)

    assert proxy["status"] == "ok"
    assert proxy["source"] == "tracknet_rally_end"
    assert proxy["pixel"] == {"x": 210.0, "y": 310.0}
    assert proxy["frame_index"] == 39
    assert proxy["sample_frame_indices"] == [37, 38, 39]
    assert proxy["window"]["rally_end_frame"] == 40


def test_missing_when_no_visible_samples_in_window() -> None:
    first = _shot("shot_0001", 10)
    second = _shot("shot_0002", 20)
    observations = [
        _observation(11, [10, 10], 0.4, visible=False),
        _observation(20, [20, 20], 0.9),
        _observation(21, [30, 30], 0.9),
    ]

    proxy = estimate_landing_proxy(first, observations, next_shot=second)

    assert proxy["status"] == "missing"
    assert proxy["source"] == "missing_tracknet_window"
    assert proxy["reason"] == "no_visible_tracknet_samples"
    assert "pixel" not in proxy


def test_court_payload_adds_normalized_court_point_and_zone() -> None:
    shot = _shot("shot_0001", 10)
    next_shot = _shot("shot_0002", 20)
    observations = [
        _observation(17, [40, 70], 0.7),
        _observation(18, [50, 75], 0.8),
        _observation(19, [60, 80], 0.9),
    ]

    proxy = estimate_landing_proxy(
        shot,
        observations,
        next_shot=next_shot,
        court_payload=_court_payload(),
    )

    assert proxy["status"] == "ok"
    assert proxy["pixel"] == {"x": 50.0, "y": 75.0}
    assert proxy["court"] == pytest.approx({"x": 0.5, "y": 0.75, "unit": "normalized"})
    assert proxy["zone"]["normalized"] == pytest.approx({"x": 0.5, "y": 0.75})
    assert proxy["zone"]["tactical_zone_label"]


def test_homography_only_court_payload_adds_normalized_court_point_and_zone() -> None:
    shot = _shot("shot_0001", 10)
    next_shot = _shot("shot_0002", 20)
    observations = [
        _observation(17, [40, 70], 0.7),
        _observation(18, [50, 75], 0.8),
        _observation(19, [60, 80], 0.9),
    ]

    proxy = estimate_landing_proxy(
        shot,
        observations,
        next_shot=next_shot,
        court_payload={
            "homography": [
                [0.01, 0.0, 0.0],
                [0.0, 0.01, 0.0],
                [0.0, 0.0, 1.0],
            ],
        },
    )

    assert proxy["status"] == "ok"
    assert proxy["court"] == pytest.approx({"x": 0.5, "y": 0.75, "unit": "normalized"})
    assert proxy["zone"]["normalized"] == pytest.approx({"x": 0.5, "y": 0.75})


def test_missing_court_geometry_does_not_fail_or_drop_pixel() -> None:
    shot = _shot("shot_0001", 10)
    next_shot = _shot("shot_0002", 20)

    proxy = estimate_landing_proxy(
        shot,
        [_observation(19, [50, 75], 0.8)],
        next_shot=next_shot,
        court_payload={"source": "empty"},
    )

    assert proxy["status"] == "ok"
    assert proxy["source"] == "tracknet_pre_next_hit"
    assert proxy["pixel"] == {"x": 50.0, "y": 75.0}
    assert proxy["court_status"] == "missing_court_mapping"
    assert "court" not in proxy
    assert "zone" not in proxy


def test_outside_court_geometry_is_not_reported_as_missing_geometry() -> None:
    shot = _shot("shot_0001", 10)
    next_shot = _shot("shot_0002", 20)

    proxy = estimate_landing_proxy(
        shot,
        [_observation(19, [150, 75], 0.8)],
        next_shot=next_shot,
        court_payload={
            "homography": [
                [0.01, 0.0, 0.0],
                [0.0, 0.01, 0.0],
                [0.0, 0.0, 1.0],
            ],
        },
    )

    assert proxy["status"] == "ok"
    assert proxy["source"] == "tracknet_pre_next_hit"
    assert proxy["pixel"] == {"x": 150.0, "y": 75.0}
    assert proxy["court_status"] == "outside_court_geometry"
    assert "court" not in proxy
    assert "zone" not in proxy


def test_without_court_payload_keeps_pixel_only() -> None:
    shot = _shot("shot_0001", 10)
    next_shot = _shot("shot_0002", 20)

    proxy = estimate_landing_proxy(
        shot,
        [_observation(19, [50, 75], 0.8)],
        next_shot=next_shot,
    )

    assert proxy["status"] == "ok"
    assert proxy["pixel"] == {"x": 50.0, "y": 75.0}
    assert "court" not in proxy
    assert "zone" not in proxy


def test_build_landing_proxies_groups_by_rally_and_uses_rally_end_frame() -> None:
    shots = [
        _shot("shot_0001", 10),
        _shot("shot_0002", 30),
    ]
    observations = [
        _observation(27, [100, 100], 0.8),
        _observation(29, [110, 110], 0.8),
        _observation(35, [300, 300], 0.8),
        _observation(39, [320, 320], 0.8),
        _observation(40, [999, 999], 0.8),
    ]

    proxies = build_landing_proxies(
        shots,
        observations,
        rally_end_frames={"rally_0001": 40},
        sample_count=2,
    )

    assert sorted(proxies) == ["shot_0001", "shot_0002"]
    assert proxies["shot_0001"]["source"] == "tracknet_pre_next_hit"
    assert proxies["shot_0001"]["pixel"] == {"x": 105.0, "y": 105.0}
    assert proxies["shot_0002"]["source"] == "tracknet_rally_end"
    assert proxies["shot_0002"]["pixel"] == {"x": 310.0, "y": 310.0}


def _shot(shot_id: str, hit_frame: int) -> ShotRecord:
    return ShotRecord(
        shot_id=shot_id,
        rally_id="rally_0001",
        start_frame=max(0, hit_frame - 2),
        hit_frame=hit_frame,
        end_frame=hit_frame + 2,
        start_time_s=max(0, hit_frame - 2) / 25,
        hit_time_s=hit_frame / 25,
        end_time_s=(hit_frame + 2) / 25,
        confidence=1.0,
        provenance=PROVENANCE,
    )


def _observation(
    frame_index: int,
    xy: list[float],
    confidence: float,
    *,
    visible: bool = True,
) -> FrameObservation:
    return FrameObservation(
        frame_index=frame_index,
        timestamp_s=frame_index / 25,
        confidence=confidence,
        provenance=PROVENANCE,
        shuttle={"xy": xy, "visible": visible, "confidence": confidence},
    )


def _court_payload() -> dict:
    return {
        "court_info": [
            [0, 0],
            [100, 0],
            [0, 50],
            [100, 50],
            [0, 100],
            [100, 100],
        ],
    }

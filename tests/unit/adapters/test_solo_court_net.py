from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from badminton_platform.adapters import solo_court_net
from badminton_platform.adapters.solo_court_net import (
    SoloDetectors,
    run_solo_court_net,
    sample_first_n_frames,
    sample_frames_for_detection,
)
from badminton_platform.contracts import FrameObservation, Provenance


PROVENANCE = Provenance(producer="test_visual")


def test_solo_court_net_populates_court_from_observation_median(monkeypatch):
    detections = {20: _detection()}
    read_frames: list[int] = []
    _patch_fake_runtime(monkeypatch, detections, read_frames)
    observations = [_observation(10), _observation(20), _observation(30)]

    result = run_solo_court_net(
        "input.mp4",
        observations,
        {"frame_count": 100, "height": 720, "width": 1280},
        {"sample_offsets_frames": [0]},
    )

    assert read_frames == [20]
    assert result.summary["court_detector_status"] == "ok"
    assert result.summary["court_detector_frame"] == 20
    assert result.summary["court_detector_count"] == len(observations)
    for observation in result.observations:
        assert observation.court is not None
        assert observation.court["schema"] == "solo_court_net_v0"
        assert observation.court["source"] == "solo_court_net_v0"
        assert observation.court["method"] == "solo_court_net_v0"
        assert observation.court["court_reference_id"].startswith("court_ref_")
        assert observation.court["confidence"] == 1.0
        assert observation.court["homography_confidence"] == 1.0
        assert len(observation.court["homography"]) == 3
        assert observation.court["court_info"][0] == [100.0, 100.0]
        assert observation.court["net_info"] == [
            [140.0, 340.0],
            [1140.0, 340.0],
            [150.0, 360.0],
            [1130.0, 360.0],
        ]
        assert len(observation.court["grid_points"]) == 35
        assert observation.court["image_shape"] == [720, 1280]
        assert observation.court["provenance"]["method_id"] == "solo_court_net_v0"


def test_sample_offsets_use_first_rally_and_select_consensus_detection(monkeypatch):
    detections = {
        108: _detection(x_shift=-80.0),
        110: _detection(x_shift=0.0),
        112: _detection(x_shift=2.0),
    }
    read_frames: list[int] = []
    _patch_fake_runtime(monkeypatch, detections, read_frames)
    observations = [_observation(10), _observation(20), _observation(30)]
    rallies = [_Rally(start_frame=100, end_frame=120)]

    result = run_solo_court_net(
        "input.mp4",
        observations,
        {"frame_count": 200, "height": 720, "width": 1280},
        {"sample_offsets_frames": [-2, 0, 2]},
        rallies,
    )

    assert read_frames == [108, 110, 112]
    assert result.summary["court_detector_sample_frames"] == [108, 110, 112]
    assert result.summary["court_detector_success_frames"] == [108, 110, 112]
    assert result.summary["court_detector_frame"] == 110
    assert result.observations[0].court is not None
    assert result.observations[0].court["court_info"][0] == [100.0, 100.0]


def test_first_n_strategy_reads_local_frames_and_averages_consensus(monkeypatch):
    detections = {frame: _detection(x_shift=float(frame)) for frame in range(10)}
    read_frames: list[int] = []
    _patch_fake_runtime(monkeypatch, detections, read_frames)
    observations = [_observation(100), _observation(110), _observation(120)]
    rallies = [_Rally(start_frame=1000, end_frame=1200)]

    result = run_solo_court_net(
        "input.mp4",
        observations,
        {"frame_count": 2000, "height": 720, "width": 1280},
        {"reference_strategy": "first_n", "reference_frame_count": 10},
        rallies,
    )

    court = result.observations[0].court
    assert read_frames == list(range(10))
    assert result.summary["court_detector_sample_frames"] == list(range(10))
    assert result.summary["court_detector_success_frames"] == list(range(10))
    assert result.summary["court_detector_reference_strategy"] == "first_n"
    assert result.summary["court_detector_detection_count"] == 10
    assert result.summary["court_detector_court_reference_id"].startswith("court_ref_")
    assert court is not None
    assert court["reference_strategy"] == "first_n"
    assert court["sample_frames"] == list(range(10))
    assert court["success_frames"] == list(range(10))
    assert court["rejected_frames"] == []
    assert court["rejection_threshold"] == 25.0
    assert court["court_info"][0] == [104.5, 100.0]
    assert court["net_info"][0] == [144.5, 340.0]
    assert court["detection_count"] == 10
    assert court["consensus_detection_count"] == 10
    assert 0.9 <= court["confidence"] <= 1.0
    assert court["homography_confidence"] == court["confidence"]
    assert len(court["homography"]) == 3
    assert court["provenance"]["config"]["reference_frame_count"] == 10


def test_first_n_strategy_rejects_outlier_before_consensus_mean(monkeypatch):
    detections = {frame: _detection(x_shift=float(frame)) for frame in range(9)}
    detections[9] = _detection(x_shift=400.0)
    read_frames: list[int] = []
    _patch_fake_runtime(monkeypatch, detections, read_frames)
    observations = [_observation(100), _observation(110), _observation(120)]

    result = run_solo_court_net(
        "input.mp4",
        observations,
        {"frame_count": 2000, "height": 720, "width": 1280},
        {"reference_strategy": "first_n", "reference_frame_count": 10},
    )

    court = result.observations[0].court
    assert read_frames == list(range(10))
    assert court is not None
    assert court["court_info"][0] == [104.0, 100.0]
    assert court["net_info"][0] == [144.0, 340.0]
    assert court["success_frames"] == list(range(10))
    assert court["rejected_frames"] == [9]
    assert court["rejection_threshold"] == 25.0
    assert court["detection_count"] == 10
    assert court["consensus_detection_count"] == 9
    assert result.summary["court_detector_rejected_frames"] == [9]
    assert result.summary["court_detector_consensus_detection_count"] == 9
    assert result.summary["court_detector_consensus_rms_px"] < 3.0


def test_sample_video_override_reads_local_frames_and_reports_global_frames(monkeypatch):
    detections = {
        151: _detection(x_shift=-80.0),
        166: _detection(x_shift=0.0),
        181: _detection(x_shift=2.0),
    }
    read_requests: list[tuple[str, int]] = []
    monkeypatch.setattr(
        solo_court_net,
        "_load_solo_detectors",
        lambda _config: SoloDetectors(
            court=_FakeCourtDetector(detections),
            net=_FakeNetDetector(detections),
            device="cpu",
        ),
    )

    def read_video_frame(video_path: str, frame_index: int) -> _Frame:
        read_requests.append((str(video_path), frame_index))
        return _Frame(frame_index)

    monkeypatch.setattr(solo_court_net, "_read_video_frame", read_video_frame)
    observations = [_observation(17192), _observation(17358), _observation(17524)]
    rallies = [_Rally(start_frame=17192, end_frame=17524)]

    result = run_solo_court_net(
        "full_source.mp4",
        observations,
        {"frame_count": 20000, "height": 720, "width": 1280},
        {
            "sample_offsets_frames": [-15, 0, 15],
            "sample_video_path": "/tmp/clip_01.mp4",
            "sample_frame_indices": [151, 166, 181],
        },
        rallies,
    )

    assert read_requests == [("/tmp/clip_01.mp4", 151), ("/tmp/clip_01.mp4", 166), ("/tmp/clip_01.mp4", 181)]
    assert result.summary["court_detector_sample_frames"] == [17343, 17358, 17373]
    assert result.summary["court_detector_success_frames"] == [17343, 17358, 17373]
    assert result.summary["court_detector_frame"] == 17358


def test_sample_frame_without_detection_can_continue_to_success(monkeypatch):
    detections = {22: _detection()}
    read_frames: list[int] = []
    _patch_fake_runtime(monkeypatch, detections, read_frames)
    observations = [_observation(10), _observation(20), _observation(30)]

    result = run_solo_court_net(
        "input.mp4",
        observations,
        {"frame_count": 100, "height": 720, "width": 1280},
        {"sample_offsets_frames": [-2, 0, 2]},
    )

    assert read_frames == [18, 20, 22]
    assert result.summary["court_detector_status"] == "ok"
    assert result.summary["court_detector_frame"] == 22
    assert result.summary["court_detector_success_frames"] == [22]


def test_sample_frame_exception_fails_fast(monkeypatch):
    detections = {22: _detection()}
    read_frames: list[int] = []
    monkeypatch.setattr(
        solo_court_net,
        "_load_solo_detectors",
        lambda _config: SoloDetectors(
            court=_FakeCourtDetector(detections),
            net=_FakeNetDetector(detections),
            device="cpu",
        ),
    )

    def read_video_frame(_video_path: str, frame_index: int) -> _Frame:
        read_frames.append(frame_index)
        if frame_index == 20:
            raise RuntimeError("frame read failed")
        return _Frame(frame_index)

    monkeypatch.setattr(solo_court_net, "_read_video_frame", read_video_frame)
    observations = [_observation(10), _observation(20), _observation(30)]

    with pytest.raises(RuntimeError, match="frame read failed"):
        run_solo_court_net(
            "input.mp4",
            observations,
            {"frame_count": 100, "height": 720, "width": 1280},
            {"sample_offsets_frames": [-2, 0, 2]},
        )

    assert read_frames == [18, 20]


def test_no_observations_returns_empty_without_loading_detector(monkeypatch):
    monkeypatch.setattr(
        solo_court_net,
        "_load_solo_detectors",
        lambda _config: (_ for _ in ()).throw(AssertionError("should not load detector")),
    )

    result = run_solo_court_net("input.mp4", [], {"frame_count": 100}, {"sample_offsets_frames": [0]})

    assert result.observations == []
    assert result.summary["court_detector_status"] == "empty"
    assert result.summary["court_detector_reason"] == "no_observations"


def test_all_sample_frames_without_detection_raises(monkeypatch):
    read_frames: list[int] = []
    _patch_fake_runtime(monkeypatch, {}, read_frames)
    observations = [_observation(10), _observation(20), _observation(30)]

    with pytest.raises(RuntimeError, match="did not return court/net"):
        run_solo_court_net(
            "input.mp4",
            observations,
            {"frame_count": 100, "height": 720, "width": 1280},
            {"sample_offsets_frames": [0]},
        )

    assert read_frames == [20]


def test_missing_weights_raises_setup_error(tmp_path):
    solo_root = tmp_path / "SoloShuttlePose"
    models_dir = solo_root / "src" / "models"
    models_dir.mkdir(parents=True)
    (models_dir / "CourtDetect.py").write_text("", encoding="utf-8")
    (models_dir / "NetDetect.py").write_text("", encoding="utf-8")
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()

    with pytest.raises(FileNotFoundError, match="court_kpRCNN.pth"):
        run_solo_court_net(
            "input.mp4",
            [_observation(0)],
            {"frame_count": 1, "height": 720, "width": 1280},
            {
                "solo_root": str(solo_root),
                "weights_dir": str(weights_dir),
                "sample_offsets_frames": [0],
            },
        )


def test_sample_frames_clamp_to_video_bounds():
    frames = sample_frames_for_detection(
        [_observation(1), _observation(3), _observation(5)],
        {"frame_count": 6},
        None,
        [-10, 0, 10],
    )

    assert frames == [0, 3, 5]


def test_first_n_frames_clamp_to_video_bounds():
    assert sample_first_n_frames({"frame_count": 6}, 10) == [0, 1, 2, 3, 4, 5]
    assert sample_first_n_frames({"frame_count": 0}, 10) == []


def _patch_fake_runtime(
    monkeypatch: Any,
    detections: dict[int, dict[str, list[list[float]]]],
    read_frames: list[int],
) -> None:
    monkeypatch.setattr(
        solo_court_net,
        "_load_solo_detectors",
        lambda _config: SoloDetectors(
            court=_FakeCourtDetector(detections),
            net=_FakeNetDetector(detections),
            device="cpu",
        ),
    )

    def read_video_frame(_video_path: str, frame_index: int) -> _Frame:
        read_frames.append(frame_index)
        return _Frame(frame_index)

    monkeypatch.setattr(solo_court_net, "_read_video_frame", read_video_frame)


class _FakeCourtDetector:
    def __init__(self, detections: dict[int, dict[str, list[list[float]]]]) -> None:
        self._detections = detections

    def get_court_info(self, frame: "_Frame") -> tuple[list[list[float]] | None, bool]:
        detection = self._detections.get(frame.frame_index)
        if detection is None:
            return None, False
        return detection["court"], True


class _FakeNetDetector:
    def __init__(self, detections: dict[int, dict[str, list[list[float]]]]) -> None:
        self._detections = detections

    def get_net_info(self, frame: "_Frame") -> tuple[list[list[float]] | None, bool]:
        detection = self._detections.get(frame.frame_index)
        if detection is None:
            return None, False
        return detection["net"], True


@dataclass(frozen=True)
class _Frame:
    frame_index: int
    shape: tuple[int, int, int] = (720, 1280, 3)


@dataclass(frozen=True)
class _Rally:
    start_frame: int
    end_frame: int


def _detection(x_shift: float = 0.0) -> dict[str, list[list[float]]]:
    return {
        "court": [
            [100.0 + x_shift, 100.0],
            [1180.0 + x_shift, 100.0],
            [160.0 + x_shift, 360.0],
            [1120.0 + x_shift, 360.0],
            [220.0 + x_shift, 680.0],
            [1060.0 + x_shift, 680.0],
        ],
        "net": [
            [140.0 + x_shift, 340.0],
            [150.0 + x_shift, 360.0],
            [1130.0 + x_shift, 360.0],
            [1140.0 + x_shift, 340.0],
        ],
    }


def _observation(frame_index: int) -> FrameObservation:
    return FrameObservation(
        frame_index=frame_index,
        timestamp_s=frame_index / 25,
        confidence=0.8,
        provenance=PROVENANCE,
    )

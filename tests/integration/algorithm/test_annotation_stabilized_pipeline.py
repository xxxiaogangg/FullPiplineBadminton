from __future__ import annotations

import json
from pathlib import Path

import pytest

from badminton_platform import annotation_pipeline
from badminton_platform.adapters import solo_court_net
from badminton_platform.adapters.solo_court_net import SoloDetectors
from badminton_platform.annotation_pipeline import run_annotation_pipeline
from badminton_platform.contracts import FrameObservation, Provenance
from badminton_platform.io import read_json, read_jsonl


ROOT = Path(__file__).resolve().parents[3]
ANNOTATION = ROOT / "tests" / "fixtures" / "annotations" / "synthetic_bwf_shots.json"
PROVENANCE = Provenance(producer="test_visual")


def test_stabilized_pipeline_preserves_gold_outputs_and_adds_stability_artifacts(tmp_path, monkeypatch):
    reference = tmp_path / "court_reference.json"
    reference.write_text(
        json.dumps(
            {
                "frame": 0,
                "court_info": [
                    [100, 100],
                    [1180, 100],
                    [160, 360],
                    [1120, 360],
                    [220, 680],
                    [1060, 680],
                ],
                "net_info": [
                    [140, 340],
                    [1140, 340],
                    [150, 360],
                    [1130, 360],
                ],
            }
        ),
        encoding="utf-8",
    )
    config = tmp_path / "stabilized.yaml"
    config.write_text(
        f"""
pipeline:
  name: test_stabilized
  mode: bwf_annotation
  rally_limit: 1
  include_serves: true
  shot_window_before_frames: 12
  shot_window_after_frames: 12
  court_reference: solo_reference_v0
  court_reference_file: {reference}
  pose_temporal_smoother: temporal_ema_v0
  pose_temporal_smoother_config:
    alpha: 1.0
    max_gap_frames: 3
    max_center_jump_px: 160.0
    max_center_jump_bbox_height_ratio: 2.5
    max_keypoint_mean_jump_px: 180.0
    min_role_confidence: 0.25
  trajectory_event_detector: solo_trajectory_v0
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(annotation_pipeline, "_make_observations", _synthetic_observations)
    video = tmp_path / "input.mp4"
    video.write_bytes(b"mp4 placeholder")

    run_dir = run_annotation_pipeline(video, ANNOTATION, config, tmp_path / "runs")

    observations = read_jsonl(run_dir / "observations" / "frame_observations.jsonl")
    events = read_jsonl(run_dir / "events" / "event_proposals.jsonl")
    shots = read_jsonl(run_dir / "shots" / "shot_records.jsonl")
    actions = read_jsonl(run_dir / "shots" / "action_predictions.jsonl")
    court_reference = read_json(run_dir / "analysis" / "court_reference.json")
    manifest = read_json(run_dir / "run_manifest.json")
    quality = read_json(run_dir / "qa" / "quality_report.json")

    event_types = [event["event_type"] for event in events]
    assert "hit_candidate" in event_types
    assert "shot_annotation" in event_types
    assert len(shots) == len(actions) > 0
    assert all(action["provenance"]["method_id"] == "bwf_annotation_gold_v1" for action in actions)
    assert observations[0]["court"]["schema"] == "solo_reference_v0"
    assert len(observations[0]["court"]["grid_points"]) == 35
    assert court_reference == observations[0]["court"]
    assert manifest["artifacts"]["court_reference"]["path"] == "analysis/court_reference.json"
    assert all(shot["summary"]["landing_proxy"]["schema"] == "landing_proxy_v0" for shot in shots)
    assert "pose_coco17_raw" in observations[0]["features"]
    assert observations[1]["features"]["pose_coco17_smoothed"]["instances"][0]["interpolated"] is True
    assert observations[0]["shuttle"]["trajectory_segment_id"] == 1
    assert observations[0]["shuttle"]["metadata"]["trajectory_segment_id"] == 1
    assert observations[0]["features"]["solo_trajectory_event"]["trajectory_segment_id"] == 1
    assert quality["summary"]["court_reference_status"] == "ok"
    assert quality["summary"]["court_reference_count"] == len(observations)
    assert quality["summary"]["pose_interpolated_instances"] == 1
    assert quality["summary"]["hit_candidate_count"] == 1


def test_stabilized_pipeline_can_run_solo_court_detector(tmp_path, monkeypatch):
    config = tmp_path / "stabilized_detector.yaml"
    config.write_text(
        """
pipeline:
  name: test_stabilized_detector
  mode: bwf_annotation
  rally_limit: 1
  include_serves: true
  shot_window_before_frames: 12
  shot_window_after_frames: 12
  court_detector: solo_court_net_v0
  solo_court_net:
    sample_offsets_frames: [0]
  pose_temporal_smoother: temporal_ema_v0
  pose_temporal_smoother_config:
    alpha: 1.0
    max_gap_frames: 3
    max_center_jump_px: 160.0
    max_center_jump_bbox_height_ratio: 2.5
    max_keypoint_mean_jump_px: 180.0
    min_role_confidence: 0.25
  trajectory_event_detector: solo_trajectory_v0
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(annotation_pipeline, "_make_observations", _synthetic_observations)
    monkeypatch.setattr(
        solo_court_net,
        "_load_solo_detectors",
        lambda _config: SoloDetectors(_FakeCourtDetector(), _FakeNetDetector(), "cpu"),
    )
    monkeypatch.setattr(solo_court_net, "_read_video_frame", lambda _video_path, frame_index: _Frame(frame_index))
    video = tmp_path / "input.mp4"
    video.write_bytes(b"mp4 placeholder")

    run_dir = run_annotation_pipeline(video, ANNOTATION, config, tmp_path / "runs")

    observations = read_jsonl(run_dir / "observations" / "frame_observations.jsonl")
    court_reference = read_json(run_dir / "analysis" / "court_reference.json")
    quality = read_json(run_dir / "qa" / "quality_report.json")

    assert observations[0]["court"]["schema"] == "solo_court_net_v0"
    assert observations[0]["court"]["method"] == "solo_court_net_v0"
    assert observations[0]["court"]["frame"] == 87
    assert len(observations[0]["court"]["grid_points"]) == 35
    assert court_reference == observations[0]["court"]
    assert quality["summary"]["court_detector_status"] == "ok"
    assert quality["summary"]["court_detector_frame"] == 87
    assert quality["summary"]["court_detector_count"] == len(observations)


def test_annotation_pipeline_without_tracknet_writes_missing_landing_proxy_and_skips_court_reference(tmp_path):
    config = tmp_path / "baseline.yaml"
    config.write_text(
        """
pipeline:
  name: test_baseline_no_tracknet
  mode: bwf_annotation
  rally_limit: 1
  include_serves: true
  shot_window_before_frames: 12
  shot_window_after_frames: 12
""",
        encoding="utf-8",
    )
    video = tmp_path / "input.mp4"
    video.write_bytes(b"mp4 placeholder")

    run_dir = run_annotation_pipeline(video, ANNOTATION, config, tmp_path / "runs")

    shots = read_jsonl(run_dir / "shots" / "shot_records.jsonl")
    manifest = read_json(run_dir / "run_manifest.json")
    quality = read_json(run_dir / "qa" / "quality_report.json")

    assert manifest["status"] == "ok"
    assert "court_reference" not in manifest["artifacts"]
    assert not (run_dir / "analysis" / "court_reference.json").exists()
    assert len(shots) > 0
    assert all(shot["summary"]["landing_proxy"]["schema"] == "landing_proxy_v0" for shot in shots)
    assert all(shot["summary"]["landing_proxy"]["status"] == "missing" for shot in shots)
    assert quality["summary"]["visual_observations"] == "skipped"


def test_landing_proxy_uses_court_reference_for_clamped_normalized_zone(tmp_path, monkeypatch):
    reference = tmp_path / "court_reference.json"
    reference.write_text(
        json.dumps(
            {
                "frame": 0,
                "image_shape": [120, 200],
                "court_info": [
                    [0, 50],
                    [200, 50],
                    [0, 75],
                    [200, 75],
                    [0, 100],
                    [200, 100],
                ],
                "net_info": [
                    [0, 74],
                    [200, 74],
                    [0, 76],
                    [200, 76],
                ],
            }
        ),
        encoding="utf-8",
    )
    config = tmp_path / "court_landing_proxy.yaml"
    config.write_text(
        f"""
pipeline:
  name: test_court_landing_proxy
  mode: bwf_annotation
  rally_limit: 1
  include_serves: true
  shot_window_before_frames: 12
  shot_window_after_frames: 12
  court_reference: solo_reference_v0
  court_reference_file: {reference}
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(annotation_pipeline, "_make_observations", _outside_court_landing_observations)
    video = tmp_path / "input.mp4"
    video.write_bytes(b"mp4 placeholder")

    run_dir = run_annotation_pipeline(video, ANNOTATION, config, tmp_path / "runs")

    shots = read_jsonl(run_dir / "shots" / "shot_records.jsonl")
    proxy = shots[0]["summary"]["landing_proxy"]

    assert proxy["status"] == "ok"
    assert proxy["pixel"] == {"x": 100.0, "y": 25.0}
    assert proxy["court"] == {"x": 0.5, "y": 0.0, "unit": "normalized"}
    assert proxy["zone"]["normalized"] == {"x": 0.5, "y": 0.0}
    assert "court_status" not in proxy


def test_stabilized_pipeline_fails_when_solo_detector_returns_no_court(tmp_path, monkeypatch):
    config = tmp_path / "stabilized_detector_failure.yaml"
    config.write_text(
        """
pipeline:
  name: test_stabilized_detector_failure
  mode: bwf_annotation
  rally_limit: 1
  include_serves: true
  shot_window_before_frames: 12
  shot_window_after_frames: 12
  court_detector: solo_court_net_v0
  solo_court_net:
    sample_offsets_frames: [0]
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(annotation_pipeline, "_make_observations", _synthetic_observations)
    monkeypatch.setattr(
        solo_court_net,
        "_load_solo_detectors",
        lambda _config: SoloDetectors(_EmptyCourtDetector(), _EmptyNetDetector(), "cpu"),
    )
    monkeypatch.setattr(solo_court_net, "_read_video_frame", lambda _video_path, frame_index: _Frame(frame_index))
    video = tmp_path / "input.mp4"
    video.write_bytes(b"mp4 placeholder")

    with pytest.raises(RuntimeError, match="Solo court/net detector did not return court/net"):
        run_annotation_pipeline(video, ANNOTATION, config, tmp_path / "runs")


def _synthetic_observations(_config: dict) -> tuple[list[FrameObservation], dict]:
    observations = [
        _shuttle_observation(0, 120.0, pose_x=200.0),
        _shuttle_observation(1, 106.0),
        _shuttle_observation(2, 92.0, pose_x=210.0),
        _shuttle_observation(3, 80.0),
        _shuttle_observation(4, 91.0),
        _shuttle_observation(5, 104.0),
        _shuttle_observation(6, 118.0),
    ]
    return observations, {
        "visual_observations": "synthetic_test",
        "shuttle_observations": len(observations),
        "shuttle_visible_count": len(observations),
        "tracknet_skipped_tail_frames": 0,
        "tracknet_device": None,
        "pose_observations": 2,
        "pose_instances": 2,
        "pose_device": None,
    }


def _shuttle_observation(frame_index: int, y: float, *, pose_x: float | None = None) -> FrameObservation:
    features = {}
    if pose_x is not None:
        features["pose_coco17"] = {
            "schema": "coco17",
            "image_shape": [720, 1280],
            "instances": [
                {
                    "role": "top",
                    "bbox": [pose_x, pose_x + 1.0, pose_x + 10.0, pose_x + 20.0],
                    "bbox_score": 0.9,
                    "keypoints": [[pose_x, pose_x + 1.0]] * 17,
                    "scores": [0.9] * 17,
                    "confidence": 0.9,
                }
            ],
            "provenance": PROVENANCE.model_dump(mode="json"),
        }
    return FrameObservation(
        frame_index=frame_index,
        timestamp_s=frame_index / 25,
        confidence=0.9,
        provenance=PROVENANCE,
        shuttle={"xy": [100.0, y], "visible": True, "confidence": 0.9},
        features=features,
    )


def _outside_court_landing_observations(_config: dict) -> tuple[list[FrameObservation], dict]:
    observations = [
        _shuttle_observation(70, 25.0),
        _shuttle_observation(71, 25.0),
        _shuttle_observation(72, 25.0),
    ]
    return observations, {
        "visual_observations": "synthetic_test",
        "shuttle_observations": len(observations),
        "shuttle_visible_count": len(observations),
        "tracknet_skipped_tail_frames": 0,
        "tracknet_device": None,
        "pose_observations": 0,
        "pose_instances": 0,
        "pose_device": None,
    }


class _FakeCourtDetector:
    def get_court_info(self, _frame: "_Frame") -> tuple[list[list[float]], bool]:
        return (
            [
                [100.0, 100.0],
                [1180.0, 100.0],
                [160.0, 360.0],
                [1120.0, 360.0],
                [220.0, 680.0],
                [1060.0, 680.0],
            ],
            True,
        )


class _FakeNetDetector:
    def get_net_info(self, _frame: "_Frame") -> tuple[list[list[float]], bool]:
        return (
            [
                [140.0, 340.0],
                [150.0, 360.0],
                [1130.0, 360.0],
                [1140.0, 340.0],
            ],
            True,
        )


class _EmptyCourtDetector:
    def get_court_info(self, _frame: "_Frame") -> tuple[None, bool]:
        return None, False


class _EmptyNetDetector:
    def get_net_info(self, _frame: "_Frame") -> tuple[None, bool]:
        return None, False


class _Frame:
    shape = (720, 1280, 3)

    def __init__(self, frame_index: int) -> None:
        self.frame_index = frame_index

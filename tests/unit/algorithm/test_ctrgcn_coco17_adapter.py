from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from badminton_platform.adapters import ctrgcn_coco17
from badminton_platform.adapters.ctrgcn_coco17 import run_ctrgcn_coco17
from badminton_platform.contracts import FrameObservation, Provenance, ShotRecord


def test_ctrgcn_action_adapter_runs_model_on_hitter_role_pose(tmp_path, monkeypatch):
    label_map = tmp_path / "labels.txt"
    label_map.write_text("clear 0\nsmash 1\ndrop 2\n", encoding="utf-8")
    config_path = tmp_path / "ctrgcn.py"
    checkpoint = tmp_path / "model.pth"
    config_path.write_text("# config\n", encoding="utf-8")
    checkpoint.write_bytes(b"checkpoint")
    calls: dict[str, object] = {}
    _install_fake_ctrgcn_runtime(monkeypatch, np.asarray([0.1, 0.7, 0.2], dtype=np.float32), calls)

    shot = _shot("shot_0001", 10, 12, "An")
    observations = [_pose_observation(frame, "top") for frame in range(10, 13)]

    result = run_ctrgcn_coco17(
        {
            "pipeline": {
                "action_recognizer": "ctrgcn_coco17_v1",
                "player_role_map": {"An": "top"},
                "ctrgcn_coco17": {
                    "config": str(config_path),
                    "checkpoint": str(checkpoint),
                    "label_map": str(label_map),
                    "device": "cpu",
                    "top_k": 2,
                },
            }
        },
        observations,
        [shot],
    )

    assert calls["init"] == (str(config_path), str(checkpoint), "cpu")
    assert calls["pose_shape"] == (3, (720, 1280), "test_pipeline")
    assert calls["first_keypoint"] == pytest.approx([1.0 / 1280.0, 2.0 / 720.0])
    assert calls["first_keypoint_score"] == pytest.approx(0.8)
    assert result.failed_count == 0
    assert result.actions[0].top_k[0].label == "smash"
    assert result.actions[0].metadata["eval"]["gold_minor"] == "gold_minor"
    diagnostics = result.actions[0].metadata["diagnostics"]
    assert diagnostics["coordinate_mode"] == "normalized"
    assert diagnostics["valid_pose_frames"] == 3
    assert diagnostics["effective_pose_frames"] == 3
    assert diagnostics["total_pose_frames"] == 3
    assert diagnostics["effective_pose_ratio"] == 1.0
    assert diagnostics["window_length_frames"] == 3
    assert diagnostics["top_k_requested"] == 2
    assert diagnostics["top_k_returned"] == 2
    assert diagnostics["top1_top2_margin"] == pytest.approx(0.5)
    assert diagnostics["entropy"] == pytest.approx(0.80181855)


def test_ctrgcn_action_adapter_does_not_rescale_normalized_keypoints(tmp_path, monkeypatch):
    label_map = tmp_path / "labels.txt"
    label_map.write_text("clear 0\nsmash 1\n", encoding="utf-8")
    config_path = tmp_path / "ctrgcn.py"
    checkpoint = tmp_path / "model.pth"
    config_path.write_text("# config\n", encoding="utf-8")
    checkpoint.write_bytes(b"checkpoint")
    calls: dict[str, object] = {}
    _install_fake_ctrgcn_runtime(monkeypatch, np.asarray([0.8, 0.2], dtype=np.float32), calls)

    run_ctrgcn_coco17(
        {
            "pipeline": {
                "player_role_map": {"An": "top"},
                "ctrgcn_coco17": {
                    "config": str(config_path),
                    "checkpoint": str(checkpoint),
                    "label_map": str(label_map),
                    "device": "cpu",
                },
            }
        },
        [_pose_observation(10, "top", keypoint=[0.25, 0.5])],
        [_shot("shot_0001", 10, 10, "An")],
    )

    assert calls["first_keypoint"] == pytest.approx([0.25, 0.5])


def test_ctrgcn_action_adapter_reads_selected_pose_not_display_smoothed_pose(tmp_path, monkeypatch):
    label_map = tmp_path / "labels.txt"
    label_map.write_text("clear 0\nsmash 1\n", encoding="utf-8")
    config_path = tmp_path / "ctrgcn.py"
    checkpoint = tmp_path / "model.pth"
    config_path.write_text("# config\n", encoding="utf-8")
    checkpoint.write_bytes(b"checkpoint")
    calls: dict[str, object] = {}
    _install_fake_ctrgcn_runtime(monkeypatch, np.asarray([0.8, 0.2], dtype=np.float32), calls)
    observation = _pose_observation(10, "top", keypoint=[10.0, 20.0])
    observation.features["pose_coco17_smoothed"] = {
        "schema": "coco17",
        "image_shape": [720, 1280],
        "instances": [
            {
                "role": "top",
                "bbox": [0.0, 0.0, 10.0, 10.0],
                "bbox_score": 0.9,
                "keypoints": [[100.0, 200.0]] * 17,
                "scores": [0.8] * 17,
            }
        ],
    }

    run_ctrgcn_coco17(
        {
            "pipeline": {
                "player_role_map": {"An": "top"},
                "ctrgcn_coco17": {
                    "config": str(config_path),
                    "checkpoint": str(checkpoint),
                    "label_map": str(label_map),
                    "device": "cpu",
                },
            }
        },
        [observation],
        [_shot("shot_0001", 10, 10, "An")],
    )

    assert calls["first_keypoint"] == pytest.approx([10.0 / 1280.0, 20.0 / 720.0])


def test_ctrgcn_action_adapter_supports_raw_pixel_coordinate_mode(tmp_path, monkeypatch):
    label_map = tmp_path / "labels.txt"
    label_map.write_text("clear 0\nsmash 1\n", encoding="utf-8")
    config_path = tmp_path / "ctrgcn.py"
    checkpoint = tmp_path / "model.pth"
    config_path.write_text("# config\n", encoding="utf-8")
    checkpoint.write_bytes(b"checkpoint")
    calls: dict[str, object] = {}
    _install_fake_ctrgcn_runtime(monkeypatch, np.asarray([0.4, 0.6], dtype=np.float32), calls)

    result = run_ctrgcn_coco17(
        {
            "pipeline": {
                "player_role_map": {"An": "top"},
                "ctrgcn_coco17": {
                    "config": str(config_path),
                    "checkpoint": str(checkpoint),
                    "label_map": str(label_map),
                    "device": "cpu",
                    "coordinate_mode": "raw_pixel",
                },
            }
        },
        [_pose_observation(10, "top", keypoint=[12.0, 24.0])],
        [_shot("shot_0001", 10, 10, "An")],
    )

    assert calls["first_keypoint"] == pytest.approx([12.0, 24.0])
    assert result.actions[0].metadata["diagnostics"]["coordinate_mode"] == "raw_pixel"


def test_ctrgcn_action_adapter_returns_failed_action_without_pose(tmp_path):
    label_map = tmp_path / "labels.txt"
    label_map.write_text("clear 0\n", encoding="utf-8")

    result = run_ctrgcn_coco17(
        {
            "pipeline": {
                "player_role_map": {"An": "top"},
                "ctrgcn_coco17": {
                    "config": str(tmp_path / "ctrgcn.py"),
                    "checkpoint": str(tmp_path / "model.pth"),
                    "label_map": str(label_map),
                    "device": "cpu",
                },
            }
        },
        [],
        [_shot("shot_0001", 10, 12, "An")],
    )

    assert result.device is None
    assert result.failed_count == 1
    assert result.actions[0].status == "failed"
    assert result.actions[0].top_k == []
    assert result.actions[0].metadata["diagnostics"] == {
        "coordinate_mode": "normalized",
        "valid_pose_frames": 0,
        "effective_pose_frames": 0,
        "total_pose_frames": 3,
        "effective_pose_ratio": 0.0,
        "window_length_frames": 3,
        "top_k_requested": 5,
        "top_k_returned": 0,
        "entropy": None,
        "top1_top2_margin": None,
    }
    assert result.summary["action_top1_count"] == 0
    assert result.summary["action_top1_collapse_warning"] is False


def test_ctrgcn_action_adapter_rejects_unknown_coordinate_mode(tmp_path):
    label_map = tmp_path / "labels.txt"
    label_map.write_text("clear 0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="coordinate_mode"):
        run_ctrgcn_coco17(
            {
                "pipeline": {
                    "player_role_map": {"An": "top"},
                    "ctrgcn_coco17": {
                        "config": str(tmp_path / "ctrgcn.py"),
                        "checkpoint": str(tmp_path / "model.pth"),
                        "label_map": str(label_map),
                        "device": "cpu",
                        "coordinate_mode": "court",
                    },
                }
            },
            [],
            [],
        )


def test_ctrgcn_action_adapter_rejects_missing_mmaction2_path_before_importing_mmaction(tmp_path):
    label_map = tmp_path / "labels.txt"
    label_map.write_text("clear 0\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="mmaction2_path does not exist"):
        run_ctrgcn_coco17(
            {
                "pipeline": {
                    "player_role_map": {"An": "top"},
                    "ctrgcn_coco17": {
                        "mmaction2_path": str(tmp_path / "missing_mmaction2"),
                        "config": str(tmp_path / "ctrgcn.py"),
                        "checkpoint": str(tmp_path / "model.pth"),
                        "label_map": str(label_map),
                        "device": "cpu",
                    },
                }
            },
            [_pose_observation(10, "top")],
            [_shot("shot_0001", 10, 10, "An")],
        )


def test_ctrgcn_top_candidates_rejects_score_label_mismatch():
    with pytest.raises(ValueError, match="score dimension 3 does not match label map size 2"):
        ctrgcn_coco17._top_candidates(np.asarray([0.1, 0.2, 0.7], dtype=np.float32), ["clear", "smash"], 2)


def test_ctrgcn_top_candidates_rejects_multi_vector_scores():
    with pytest.raises(ValueError, match="pred_score must be one score vector"):
        ctrgcn_coco17._top_candidates(np.asarray([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32), ["a", "b"], 2)


def test_ctrgcn_label_map_rejects_non_contiguous_indices(tmp_path):
    label_map = tmp_path / "labels.txt"
    label_map.write_text("clear 0\ndrop 2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="indices must be contiguous"):
        ctrgcn_coco17._load_label_map(label_map)


def test_ctrgcn_action_adapter_reports_prediction_collapse(tmp_path, monkeypatch):
    label_map = tmp_path / "labels.txt"
    label_map.write_text("clear 0\nsmash 1\n", encoding="utf-8")
    config_path = tmp_path / "ctrgcn.py"
    checkpoint = tmp_path / "model.pth"
    config_path.write_text("# config\n", encoding="utf-8")
    checkpoint.write_bytes(b"checkpoint")
    _install_fake_ctrgcn_runtime(monkeypatch, np.asarray([0.99, 0.01], dtype=np.float32), {})
    shots = [_shot(f"shot_{index:04d}", index, index, "An") for index in range(1, 11)]
    observations = [_pose_observation(index, "top") for index in range(1, 11)]

    result = run_ctrgcn_coco17(
        {
            "pipeline": {
                "player_role_map": {"An": "top"},
                "ctrgcn_coco17": {
                    "config": str(config_path),
                    "checkpoint": str(checkpoint),
                    "label_map": str(label_map),
                    "device": "cpu",
                },
            }
        },
        observations,
        shots,
    )

    assert result.summary["action_top1_count"] == 10
    assert result.summary["action_top1_dominant_label"] == "clear"
    assert result.summary["action_top1_collapse_ratio"] == 1.0
    assert result.summary["action_top1_mean_confidence"] == pytest.approx(0.99)
    assert result.summary["action_top1_collapse_warning"] is True
    assert "action_warning" in result.summary


def test_ctrgcn_action_adapter_can_apply_trajectory_fusion_rerank(tmp_path, monkeypatch):
    label_map = tmp_path / "labels.txt"
    label_map.write_text("正手搓放网前球 0\n正手推挑球 1\n", encoding="utf-8")
    config_path = tmp_path / "ctrgcn.py"
    checkpoint = tmp_path / "model.pth"
    config_path.write_text("# config\n", encoding="utf-8")
    checkpoint.write_bytes(b"checkpoint")
    _install_fake_ctrgcn_runtime(monkeypatch, np.asarray([0.55, 0.45], dtype=np.float32), {})
    shot = _shot("shot_0001", 10, 12, "An")
    shot.summary["landing_proxy"] = {
        "status": "ok",
        "confidence": 0.8,
        "court": {"x": 0.5, "y": 0.1},
        "zone": {"depth": "back", "lane": "center", "half": "top", "zone_label": "top_back"},
    }
    observations = [_pose_observation(frame, "top") for frame in range(10, 13)]
    for index, observation in enumerate(observations):
        observation.shuttle = {
            "visible": True,
            "xy": [120.0 + index * 20.0, 130.0 + index * 20.0],
            "confidence": 0.9,
            "image_shape": [720, 1280],
        }

    result = run_ctrgcn_coco17(
        {
            "pipeline": {
                "player_role_map": {"An": "top"},
                "ctrgcn_coco17": {
                    "config": str(config_path),
                    "checkpoint": str(checkpoint),
                    "label_map": str(label_map),
                    "device": "cpu",
                    "trajectory_fusion": {"enabled": True, "allow_style_top1_change": True},
                },
            }
        },
        observations,
        [shot],
    )

    action = result.actions[0]
    assert action.top_k[0].label == "正手推挑球"
    assert action.metadata["trajectory_fusion"]["changed_top1"] is True
    assert action.provenance.config["trajectory_fusion"]["enabled"] is True


def _install_fake_ctrgcn_runtime(monkeypatch, scores: np.ndarray, calls: dict[str, object]) -> None:
    class FakeCuda:
        @staticmethod
        def is_available():
            return False

    class FakeTorch:
        cuda = FakeCuda()

    class FakeScore:
        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return scores

    class FakeResult:
        pred_score = FakeScore()

    class FakeMMApis:
        @staticmethod
        def init_recognizer(config, checkpoint, device):
            calls["init"] = (config, checkpoint, device)
            return object()

        @staticmethod
        def inference_skeleton(model, pose_results, image_shape, test_pipeline=None):
            calls["pose_shape"] = (len(pose_results), image_shape, test_pipeline)
            calls["first_keypoint"] = pose_results[0]["keypoints"][0, 0].tolist()
            calls["first_keypoint_score"] = float(pose_results[0]["keypoint_scores"][0, 0])
            return FakeResult()

    original_import = ctrgcn_coco17.importlib.import_module

    def fake_import(name):
        if name == "torch":
            return FakeTorch
        if name == "mmaction.apis":
            return FakeMMApis
        return original_import(name)

    monkeypatch.setattr(ctrgcn_coco17.importlib, "import_module", fake_import)
    monkeypatch.setattr(ctrgcn_coco17, "_build_test_pipeline", lambda path: "test_pipeline")


def _shot(shot_id: str, start_frame: int, end_frame: int, player: str) -> ShotRecord:
    return ShotRecord(
        shot_id=shot_id,
        rally_id="rally_0001",
        start_frame=start_frame,
        hit_frame=start_frame,
        end_frame=end_frame,
        start_time_s=start_frame / 30.0,
        hit_time_s=start_frame / 30.0,
        end_time_s=end_frame / 30.0,
        confidence=1.0,
        provenance=Provenance(producer="test"),
        hitter={"player_name": player},
        summary={"major": "gold_major", "minor": "gold_minor", "hand": "right"},
    )


def _pose_observation(frame_index: int, role: str, *, keypoint: list[float] | None = None) -> FrameObservation:
    keypoint = keypoint or [1.0, 2.0]
    return FrameObservation(
        frame_index=frame_index,
        timestamp_s=frame_index / 30.0,
        confidence=1.0,
        provenance=Provenance(producer="test_pose"),
        features={
            "pose_coco17": {
                "schema": "coco17",
                "image_shape": [720, 1280],
                "instances": [
                    {
                        "role": role,
                        "bbox": [0.0, 0.0, 10.0, 10.0],
                        "bbox_score": 0.9,
                        "keypoints": [keypoint] * 17,
                        "scores": [0.8] * 17,
                    }
                ],
            }
        },
    )

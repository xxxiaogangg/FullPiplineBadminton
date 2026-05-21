from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from badminton_platform.adapters import action_24class
from badminton_platform.adapters.action_24class import run_action_24class
from badminton_platform.contracts import FrameObservation, Provenance, ShotRecord


def test_action_24class_adapter_loads_local_pose_trajectory_checkpoint(tmp_path, monkeypatch):
    label_map = tmp_path / "labels.txt"
    label_map.write_text("clear 0\nsmash 1\ndrop 2\n", encoding="utf-8")
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"checkpoint")
    calls: dict[str, object] = {}
    _install_fake_runtime(monkeypatch, calls)

    observations = [_pose_observation(frame, "top") for frame in range(9, 13)]
    shot = _shot("shot_0001", 8, 12, "An", hit_frame=10)

    result = run_action_24class(
        {
            "pipeline": {
                "action_recognizer": "action_24class_v1",
                "player_role_map": {"An": "top"},
                "action_24class": {
                    "checkpoint": str(checkpoint),
                    "label_map": str(label_map),
                    "device": "cpu",
                    "top_k": 2,
                    "clip_len": 4,
                    "hit_index": 1,
                },
            }
        },
        observations,
        [shot],
    )

    assert calls["checkpoint"] == str(checkpoint)
    assert calls["model_candidate"] == "stgcnpp_traj_fusion"
    assert calls["trajectory_dim"] == 101
    assert calls["pose_shape"] == (1, 4, 17, 3)
    assert calls["trajectory_shape"] == (1, 101)
    assert result.failed_count == 0
    assert result.device == "cpu"
    action = result.actions[0]
    assert action.provenance.producer == "action_24class_adapter"
    assert action.provenance.method_id == "action_24class_v1"
    assert action.provenance.source == str(checkpoint)
    assert action.top_k[0].label == "smash"
    assert action.top_k[1].label == "drop"
    diagnostics = action.metadata["diagnostics"]
    assert diagnostics["clip_len"] == 4
    assert diagnostics["hit_index"] == 1
    assert diagnostics["valid_pose_frames"] == 4
    assert diagnostics["trajectory_feature_mask"]["mode"] == "shuttle_dynamics"


def test_action_24class_adapter_rejects_mismatched_checkpoint_classes(tmp_path, monkeypatch):
    label_map = tmp_path / "labels.txt"
    label_map.write_text("clear 0\nsmash 1\ndrop 2\n", encoding="utf-8")
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"checkpoint")
    calls: dict[str, object] = {}
    _install_fake_runtime(monkeypatch, calls, class_names=["clear", "drop", "smash"])

    with pytest.raises(ValueError, match="class_names do not match"):
        run_action_24class(
            {
                "pipeline": {
                    "player_role_map": {"An": "top"},
                    "action_24class": {
                        "checkpoint": str(checkpoint),
                        "label_map": str(label_map),
                        "device": "cpu",
                    },
                }
            },
            [_pose_observation(10, "top")],
            [_shot("shot_0001", 10, 10, "An", hit_frame=10)],
        )


def _install_fake_runtime(monkeypatch, calls: dict[str, object], *, class_names: list[str] | None = None) -> None:
    class FakeTensor:
        def __init__(self, array):
            self.array = np.asarray(array, dtype=np.float32)

        def to(self, device):
            return self

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.array

    class FakeNoGrad:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc, tb):
            return False

    class FakeCuda:
        @staticmethod
        def is_available():
            return False

    class FakeTorch:
        cuda = FakeCuda()

        @staticmethod
        def load(path, map_location=None):
            calls["checkpoint"] = path
            return {
                "model_state_dict": {"ok": True},
                "class_names": class_names or ["clear", "smash", "drop"],
                "config": {
                    "model_candidate": "stgcnpp_traj_fusion",
                    "clip_len": 4,
                    "hidden_dim": 96,
                    "trajectory_feature_mask": {"mode": "shuttle_dynamics"},
                },
                "epoch": 14,
                "metrics": {"top1": 0.68},
            }

        @staticmethod
        def from_numpy(array):
            return FakeTensor(array)

        @staticmethod
        def softmax(tensor, dim=1):
            values = tensor.array
            exp_values = np.exp(values - values.max(axis=dim, keepdims=True))
            return FakeTensor(exp_values / exp_values.sum(axis=dim, keepdims=True))

        @staticmethod
        def no_grad():
            return FakeNoGrad()

    class FakeModel:
        def to(self, device):
            calls["model_device"] = device
            return self

        def load_state_dict(self, state_dict):
            calls["state_dict"] = state_dict

        def eval(self):
            calls["eval"] = True

        def __call__(self, batch):
            calls["pose_shape"] = tuple(batch["pose"].array.shape)
            calls["trajectory_shape"] = tuple(batch["trajectory"].array.shape)
            return FakeTensor([[0.1, 3.0, 1.0]])

    original_import = action_24class.importlib.import_module

    def fake_import(name):
        if name == "torch":
            return FakeTorch
        return original_import(name)

    def fake_build_action_model(candidate, **kwargs):
        calls["model_candidate"] = candidate
        calls["trajectory_dim"] = kwargs["trajectory_dim"]
        return FakeModel()

    monkeypatch.setattr(action_24class.importlib, "import_module", fake_import)
    monkeypatch.setattr(action_24class, "build_action_model", fake_build_action_model)


def _shot(shot_id: str, start_frame: int, end_frame: int, player: str, *, hit_frame: int) -> ShotRecord:
    return ShotRecord(
        shot_id=shot_id,
        rally_id="rally_0001",
        start_frame=start_frame,
        hit_frame=hit_frame,
        end_frame=end_frame,
        start_time_s=start_frame / 30.0,
        hit_time_s=hit_frame / 30.0,
        end_time_s=end_frame / 30.0,
        confidence=1.0,
        provenance=Provenance(producer="test"),
        hitter={"player_name": player},
        summary={"major": "gold_major", "minor": "gold_minor", "hand": "right"},
    )


def _pose_observation(frame_index: int, role: str) -> FrameObservation:
    return FrameObservation(
        frame_index=frame_index,
        timestamp_s=frame_index / 30.0,
        confidence=1.0,
        provenance=Provenance(producer="test_pose"),
        shuttle={
            "visible": True,
            "xy": [120.0 + frame_index, 130.0 + frame_index],
            "confidence": 0.9,
            "image_shape": [720, 1280],
        },
        features={
            "pose_coco17": {
                "schema": "coco17",
                "image_shape": [720, 1280],
                "instances": [
                    {
                        "role": role,
                        "bbox": [0.0, 0.0, 10.0, 10.0],
                        "bbox_score": 0.9,
                        "keypoints": [[1.0 + frame_index, 2.0 + frame_index]] * 17,
                        "scores": [0.8] * 17,
                    }
                ],
            }
        },
    )

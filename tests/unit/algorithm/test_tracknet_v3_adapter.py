from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from badminton_platform.adapters.tracknet_v2 import TrackNetClip
from badminton_platform.adapters.tracknet_v3 import (
    TrackNetV3RuntimeConfig,
    _load_models,
    _runtime_config,
    _run_clip,
    _window_starts,
)
from badminton_platform.contracts import Provenance


def test_tracknet_v3_missing_checkpoint_reports_primary_and_fallback(tmp_path, monkeypatch):
    fake_torch = _FakeTorch()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    with pytest.raises(FileNotFoundError, match="TrackNetV3 checkpoint does not exist") as excinfo:
        _runtime_config(
            {
                "checkpoint": str(tmp_path / "missing-primary.pt"),
                "fallback_checkpoint": str(tmp_path / "missing-fallback.pt"),
            },
            {"rally_limit": 1},
        )

    message = str(excinfo.value)
    assert "missing-primary.pt" in message
    assert "fallback checkpoint does not exist" in message
    assert "missing-fallback.pt" in message


def test_tracknet_v3_runtime_config_uses_existing_fallback_checkpoint(tmp_path, monkeypatch):
    fallback = tmp_path / "fallback.pt"
    fallback.write_bytes(b"checkpoint")
    fake_torch = _FakeTorch()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    runtime_config, torch = _runtime_config(
        {
            "checkpoint": str(tmp_path / "missing-primary.pt"),
            "fallback_checkpoint": str(fallback),
            "device": "auto",
            "seq_len": 8,
            "bg_mode": "",
            "eval_mode": "weight",
            "input_size": [512, 288],
            "batch_size": 4,
        },
        {"rally_limit": 2},
    )

    assert torch is fake_torch
    assert runtime_config.checkpoint == fallback
    assert runtime_config.root is None
    assert runtime_config.model_source == "internal"
    assert runtime_config.device == "cpu"
    assert runtime_config.seq_len == 8
    assert runtime_config.bg_mode == ""
    assert runtime_config.eval_mode == "weight"
    assert runtime_config.median_strategy == "window"
    assert runtime_config.clip_limit == 2


def test_tracknet_v3_loads_external_model_py_and_optional_inpaintnet(tmp_path):
    root = tmp_path / "TrackNetV3"
    root.mkdir()
    (root / "model.py").write_text(
        "\n".join(
            [
                "class TrackNet:",
                "    def __init__(self, in_dim, out_dim):",
                "        self.in_dim = in_dim",
                "        self.out_dim = out_dim",
                "    def to(self, device):",
                "        self.device = device",
                "        return self",
                "    def load_state_dict(self, state):",
                "        self.state = state",
                "    def eval(self):",
                "        self.evaluated = True",
                "class InpaintNet:",
                "    def to(self, device):",
                "        self.device = device",
                "        return self",
                "    def load_state_dict(self, state):",
                "        self.state = state",
            "    def eval(self):",
                "        self.evaluated = True",
            ]
        ),
        encoding="utf-8",
    )
    tracknet_ckpt = tmp_path / "tracknet.pt"
    inpaintnet_ckpt = tmp_path / "inpaintnet.pt"
    tracknet_ckpt.write_bytes(b"tracknet")
    inpaintnet_ckpt.write_bytes(b"inpaintnet")
    torch = _FakeTorch(
        loads={
            str(tracknet_ckpt): {"param_dict": {"seq_len": 8, "bg_mode": "subtract"}, "model": {"module.weight": 1}},
            str(inpaintnet_ckpt): {"param_dict": {"seq_len": 16, "model_name": "InpaintNet"}, "model": {"bias": 2}},
        }
    )
    config = TrackNetV3RuntimeConfig(
        root=root,
        checkpoint=tracknet_ckpt,
        inpaintnet_checkpoint=inpaintnet_ckpt,
        device="cpu",
        threshold=0.4,
        input_size=(512, 288),
        seq_len=8,
        bg_mode="subtract",
        eval_mode="weight",
        batch_size=16,
        clip_limit=1,
        model_source="legacy",
    )

    models = _load_models(torch, config)

    assert models["tracknet"].in_dim == 8
    assert models["tracknet"].out_dim == 8
    assert models["tracknet"].state == {"weight": 1}
    assert models["tracknet"].evaluated is True
    assert models["inpaintnet"].state == {"bias": 2}
    assert models["inpaintnet"].evaluated is True
    assert config.inpaintnet_seq_len == 16


def test_tracknet_v3_run_clip_emits_v2_compatible_observations(tmp_path):
    clip = TrackNetClip(file=tmp_path / "clip.mp4", start_frame=10, end_frame=12, fps=25.0, metadata={})
    config = TrackNetV3RuntimeConfig(
        root=Path("TrackNetV3"),
        checkpoint=Path("tracknet.pt"),
        inpaintnet_checkpoint=None,
        device="cpu",
        threshold=0.4,
        input_size=(4, 2),
        seq_len=2,
        bg_mode="",
        eval_mode="nonoverlap",
        batch_size=1,
        clip_limit=1,
    )
    cv2 = _FakeCV2(_FakeCapture(frame_count=3))
    torch = _FakeTorch()

    observations, skipped_tail = _run_clip(
        torch=torch,
        cv2=cv2,
        tracknet=_FakeTrackNetModel(),
        inpaintnet=None,
        clip=clip,
        config=config,
        provenance=Provenance(producer="test", method_id="tracknet_v3"),
    )

    assert skipped_tail == 0
    assert [observation.frame_index for observation in observations] == [10, 11, 12]
    assert observations[0].timestamp_s == 10 / 25.0
    assert observations[0].provenance.method_id == "tracknet_v3"
    assert observations[0].player_boxes == []
    assert observations[0].court is None
    assert observations[0].shuttle == {
        "visible": True,
        "confidence": pytest.approx(0.9),
        "image_shape": [20, 40],
        "xy": [15.0, 15.0],
    }
    assert observations[1].shuttle["xy"] == [15.0, 15.0]
    assert observations[2].shuttle["xy"] == [25.0, 5.0]
    assert cv2.cap.released is True


def test_tracknet_v3_window_starts_cover_tail():
    assert _window_starts(1, 8, "weight") == [0]
    assert _window_starts(9, 8, "nonoverlap") == [0, 1]
    assert _window_starts(10, 8, "average") == [0, 1, 2]


class _FakeCuda:
    def is_available(self):
        return False


class _FakeNoGrad:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, traceback):
        return False


class _FakeTorch:
    cuda = _FakeCuda()

    def __init__(self, loads: dict[str, object] | None = None):
        self.loads = loads or {}

    def load(self, path, map_location=None):
        return self.loads[str(path)]

    def from_numpy(self, array):
        return _FakeTensor(array)

    def no_grad(self):
        return _FakeNoGrad()


class _FakeTensor:
    def __init__(self, array):
        self.array = array

    def to(self, device):
        self.device = device
        return self


class _FakeOutput:
    def __init__(self, array):
        self.array = array

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.array


class _FakeTrackNetModel:
    def __call__(self, tensor):
        batch_size = tensor.array.shape[0]
        output = np.zeros((batch_size, 2, 2, 4), dtype=np.float32)
        output[:, 0, 1, 1] = 0.9
        output[:, 1, 0, 2] = 0.8
        return _FakeOutput(output)


class _FakeCapture:
    def __init__(self, frame_count: int):
        self.frame_count = frame_count
        self.read_count = 0
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        if self.read_count >= self.frame_count:
            return False, None
        self.read_count += 1
        return True, np.zeros((20, 40, 3), dtype=np.uint8)

    def release(self):
        self.released = True


class _FakeCV2:
    COLOR_BGR2RGB = 1

    def __init__(self, cap: _FakeCapture):
        self.cap = cap

    def VideoCapture(self, path):
        return self.cap

    def resize(self, frame, input_size):
        width, height = input_size
        return np.zeros((height, width, 3), dtype=np.uint8)

    def cvtColor(self, frame, code):
        return frame

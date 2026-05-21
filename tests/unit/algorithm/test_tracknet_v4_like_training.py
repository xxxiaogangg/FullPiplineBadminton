from __future__ import annotations

import math
import importlib.util
from pathlib import Path

import numpy as np
import pytest

try:
    import torch
except ModuleNotFoundError:
    torch = None

from badminton_platform.models.tracknet_v4_like import TrackNetFrameLabel, TrackNetWindow
from badminton_platform.training.tracknet_data import (
    evaluate_heatmap_metrics,
    parse_input_size,
    split_train_eval_windows,
)
from badminton_platform.training.tracknet_v4_train import (
    motion_auxiliary_loss,
    soft_argmax_2d,
    trajectory_dynamics_loss,
)


_SCRIPT_PATH = Path(__file__).resolve().parents[3] / "scripts" / "train_tracknet_v4_like.py"
_SCRIPT_SPEC = importlib.util.spec_from_file_location("_train_tracknet_v4_like_test", _SCRIPT_PATH)
assert _SCRIPT_SPEC is not None and _SCRIPT_SPEC.loader is not None
_SCRIPT_MODULE = importlib.util.module_from_spec(_SCRIPT_SPEC)
_SCRIPT_SPEC.loader.exec_module(_SCRIPT_MODULE)


def test_parse_input_size_accepts_cli_forms():
    assert parse_input_size("640x360") == (640, 360)
    assert parse_input_size("320,176") == (320, 176)
    assert parse_input_size([128, 96]) == (128, 96)


def test_split_train_eval_windows_prefers_test_split(tmp_path):
    labels = (
        TrackNetFrameLabel(0, True, 1.0, 2.0),
        TrackNetFrameLabel(1, True, 2.0, 3.0),
        TrackNetFrameLabel(2, True, 3.0, 4.0),
    )
    train = TrackNetWindow("Professional", None, tmp_path / "train.csv", (0, 1, 2), labels)
    test = TrackNetWindow("Test", None, tmp_path / "test.csv", (0, 1, 2), labels)

    train_windows, eval_windows = split_train_eval_windows([train, test])

    assert train_windows == [train]
    assert eval_windows == [test]


def test_evaluate_heatmap_metrics_reports_detection_and_distance():
    predictions = np.zeros((1, 3, 8, 8), dtype=np.float32)
    targets = np.zeros((1, 3, 8, 8), dtype=np.float32)
    predictions[0, 0, 2, 3] = 0.9
    predictions[0, 1, 6, 6] = 0.9
    targets[0, 0, 2, 3] = 1.0
    targets[0, 1, 1, 1] = 1.0
    targets[0, 2, 4, 4] = 1.0

    metrics = evaluate_heatmap_metrics(predictions, targets, threshold=0.5, distance_tolerance=2.0)

    assert metrics["tp"] == 1.0
    assert metrics["fp"] == 1.0
    assert metrics["fn"] == 2.0
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 1 / 3
    assert metrics["f1"] == 0.4
    assert metrics["mae"] == pytest.approx(math.sqrt(50) / 2)
    assert metrics["rmse"] == pytest.approx(math.sqrt(25))


def test_state_dict_accepts_common_checkpoint_wrappers():
    wrapped = {"model_state_dict": {"module.conv.weight": object()}}

    state_dict = _SCRIPT_MODULE._state_dict(wrapped)

    assert list(state_dict) == ["conv.weight"]


def test_filter_excluded_videos_removes_matching_video_windows(tmp_path):
    labels = (
        TrackNetFrameLabel(0, True, 1.0, 2.0),
        TrackNetFrameLabel(1, True, 2.0, 3.0),
        TrackNetFrameLabel(2, True, 3.0, 4.0),
    )
    bad_video = tmp_path / "Test" / "match2" / "video" / "2_08_12.mp4"
    good_video = tmp_path / "Test" / "match2" / "video" / "2_09_12.mp4"
    windows = [
        TrackNetWindow("Test", bad_video, tmp_path / "bad.csv", (0, 1, 2), labels),
        TrackNetWindow("Test", good_video, tmp_path / "good.csv", (0, 1, 2), labels),
        {"video_path": str(bad_video), "image_dir": tmp_path / "frames"},
    ]

    kept, removed = _SCRIPT_MODULE._filter_excluded_videos(windows, [bad_video])

    assert removed == 2
    assert kept == [windows[1]]


def test_final_test_limit_defaults_to_full_when_gate_limit_is_set():
    assert _SCRIPT_MODULE._limit_or_none(0) is None
    assert _SCRIPT_MODULE._limit_or_none(None) is None
    assert _SCRIPT_MODULE._limit_or_none(32) == 32


@pytest.mark.skipif(torch is None, reason="requires PyTorch")
def test_build_optimizer_uses_configured_param_group_lrs():
    from badminton_platform.models.tracknet_v4_like import TrackNetV4Like

    model = TrackNetV4Like()
    optimizer = _SCRIPT_MODULE._build_optimizer(
        torch,
        model,
        lr=1e-4,
        base_lr=1e-6,
        motion_lr=5e-6,
        fusion_lr=1e-5,
    )

    assert sorted(group["lr"] for group in optimizer.param_groups) == [1e-6, 5e-6, 1e-5]


@pytest.mark.skipif(torch is None, reason="requires PyTorch")
def test_clamp_residual_gate_limits_gate_parameter():
    from badminton_platform.models.tracknet_v4_like import TrackNetV4Like

    model = TrackNetV4Like()
    model.residual_gate.data.fill_(0.25)

    _SCRIPT_MODULE._clamp_residual_gate(model, 0.01)

    assert float(model.residual_gate.item()) == pytest.approx(0.01)


@pytest.mark.skipif(torch is None, reason="requires PyTorch")
def test_motion_auxiliary_loss_uses_logits_domain_when_available():
    targets = torch.zeros(1, 3, 4, 4)
    targets[:, :, 1, 1] = 1.0
    logits = torch.zeros_like(targets, requires_grad=True)
    aux = {"motion_attention_logits": logits, "motion_attention": torch.sigmoid(logits)}

    loss = motion_auxiliary_loss(aux, targets)
    loss.backward()

    assert loss.item() == pytest.approx(torch.nn.functional.binary_cross_entropy_with_logits(logits.detach(), targets).item())
    assert logits.grad is not None


@pytest.mark.skipif(torch is None, reason="requires PyTorch")
def test_dynamics_loss_uses_normalized_coordinate_scale():
    heatmaps = torch.zeros(1, 3, 16, 32)
    targets = torch.zeros_like(heatmaps)
    for channel, x in enumerate((4, 8, 12)):
        heatmaps[0, channel, 8, x] = 10.0
        targets[0, channel, 8, x] = 1.0

    coords = soft_argmax_2d(heatmaps, temperature=0.05, normalized=True)
    loss = trajectory_dynamics_loss(torch.sigmoid(heatmaps), targets, temperature=0.05)

    assert float(coords.max()) <= 1.0
    assert float(coords.min()) >= 0.0
    assert loss.item() < 0.1

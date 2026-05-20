from __future__ import annotations

import numpy as np
import pytest

from badminton_platform.models.tracknet_v3 import TrackNet, InpaintNet, tracknet_input_channels
from badminton_platform.training.tracknet_v3_data import TrackNetV3FrameLabel, window_to_arrays
from badminton_platform.training.tracknet_v3_train import heatmap_loss
from badminton_platform.training.tracknet_v3_train import ensemble_heatmap_metrics

torch = pytest.importorskip("torch")


@pytest.mark.parametrize(
    ("bg_mode", "channels"),
    [
        ("", 24),
        ("subtract", 8),
        ("subtract_concat", 32),
        ("concat", 27),
    ],
)
def test_tracknet_v3_input_channels(bg_mode: str, channels: int):
    assert tracknet_input_channels(seq_len=8, bg_mode=bg_mode) == channels


def test_tracknet_v3_forward_shapes():
    model = TrackNet(seq_len=2, bg_mode="")
    model.eval()
    x = torch.zeros((1, 6, 16, 16), dtype=torch.float32)

    with torch.no_grad():
        y = model(x)

    assert tuple(y.shape) == (1, 2, 16, 16)
    assert float(y.min()) >= 0.0
    assert float(y.max()) <= 1.0


def test_inpaintnet_forward_shape():
    model = InpaintNet()
    model.eval()
    coords = torch.zeros((1, 8, 2), dtype=torch.float32)
    mask = torch.zeros((1, 8, 1), dtype=torch.float32)

    with torch.no_grad():
        y = model(coords, mask)

    assert tuple(y.shape) == (1, 8, 2)


def test_tracknet_window_arrays_supports_v3_bg_modes():
    frames = np.zeros((2, 8, 8, 3), dtype=np.uint8)
    frames[1, :, :, :] = 255
    labels = (
        TrackNetV3FrameLabel(frame_index=0, visible=True, x=3.0, y=2.0),
        TrackNetV3FrameLabel(frame_index=1, visible=False, x=None, y=None),
    )

    kwargs = {"input_size": (8, 8), "source_size": (8, 8), "sigma": 1.0}
    plain_x, y, _ = window_to_arrays(frames, labels, bg_mode="", **kwargs)
    subtract_x, _, _ = window_to_arrays(frames, labels, bg_mode="subtract", **kwargs)
    subtract_concat_x, _, _ = window_to_arrays(frames, labels, bg_mode="subtract_concat", **kwargs)
    concat_x, _, _ = window_to_arrays(frames, labels, bg_mode="concat", **kwargs)

    assert plain_x.shape == (6, 8, 8)
    assert subtract_x.shape == (2, 8, 8)
    assert subtract_concat_x.shape == (8, 8, 8)
    assert concat_x.shape == (9, 8, 8)
    assert y.shape == (2, 8, 8)
    assert y[0].max() > 0
    assert y[1].max() == 0


def test_soft_heatmap_loss_accepts_gaussian_shoulders():
    logits = torch.zeros((1, 1, 8, 8), dtype=torch.float32, requires_grad=True)
    target = torch.zeros((1, 1, 8, 8), dtype=torch.float32)
    target[0, 0, 4, 4] = 1.0
    target[0, 0, 4, 5] = 0.6

    loss = heatmap_loss(logits, target, loss_type="soft_bce", positive_weight=10.0)
    loss.backward()

    assert torch.isfinite(loss)
    assert logits.grad is not None
    assert logits.grad[0, 0, 4, 5] < 0


def test_eval_ensemble_weight_mode_aggregates_overlapping_windows():
    target = torch.zeros((1, 2, 16, 16), dtype=torch.float32)
    target[0, 0, 1, 1] = 1.0
    target[0, 1, 8, 8] = 1.0
    first = torch.zeros((1, 2, 16, 16), dtype=torch.float32)
    first[0, 0, 1, 1] = 0.9
    first[0, 1, 8, 8] = 0.8
    second = torch.zeros((1, 2, 16, 16), dtype=torch.float32)
    second[0, 0, 8, 8] = 0.7
    second[0, 1, 15, 15] = 0.9

    metrics = ensemble_heatmap_metrics(
        [
            {"prob": first, "target": target, "meta": [{"video_path": "v.mp4", "frame_indices": [0, 1]}]},
            {"prob": second, "target": target, "meta": [{"video_path": "v.mp4", "frame_indices": [1, 2]}]},
        ],
        eval_mode="weight",
        threshold=0.5,
    )

    assert metrics["tp"] == 2.0
    assert metrics["f1"] > 0

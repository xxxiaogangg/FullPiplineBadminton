from __future__ import annotations

import numpy as np
import pytest

try:
    import torch
except ModuleNotFoundError:
    torch = None

from badminton_platform.models.tracknet_v4_like import (  # noqa: E402
    TrackNetV4Like,
    gaussian_heatmap,
    scan_tracknet_v2_dataset,
    window_heatmaps,
)


pytestmark_model = pytest.mark.skipif(torch is None, reason="model tests require PyTorch")


@pytestmark_model
def test_tracknet_v4_like_forward_shape():
    model = TrackNetV4Like(motion_channels=4).eval()
    x = torch.rand(2, 9, 32, 32)

    with torch.no_grad():
        y = model(x)

    assert tuple(y.shape) == (2, 3, 32, 32)
    assert torch.all(y >= 0)
    assert torch.all(y <= 1)


@pytestmark_model
def test_identity_fusion_matches_base_logits_and_output():
    torch.manual_seed(7)
    model = TrackNetV4Like(motion_channels=4).eval()
    x = torch.rand(1, 9, 32, 32)

    with torch.no_grad():
        aux = model(x, return_aux=True)
        base_logits = model.base(x)

    assert torch.allclose(aux["logits"], base_logits, atol=1e-6)
    assert torch.allclose(aux["output"], torch.sigmoid(base_logits), atol=1e-6)
    assert aux["residual_gate"].item() == pytest.approx(0.0)
    assert torch.count_nonzero(aux["residual"]) == 0


@pytestmark_model
def test_prior_channels_are_optional_and_identity_safe():
    torch.manual_seed(11)
    model = TrackNetV4Like(motion_channels=4, prior_channels=3).eval()
    x = torch.rand(1, 9, 32, 32)
    prior = torch.rand(1, 3, 32, 32)

    with torch.no_grad():
        without_prior = model(x, return_aux=True)
        with_prior = model(x, prior_map=prior, return_aux=True)

    assert torch.allclose(without_prior["logits"], with_prior["logits"], atol=1e-6)
    assert tuple(with_prior["prior_map"].shape) == (1, 3, 32, 32)
    assert tuple(without_prior["prior_map"].shape) == (1, 3, 32, 32)
    assert torch.count_nonzero(without_prior["prior_map"]) == 0


@pytestmark_model
def test_freeze_base_keeps_bn_eval_and_params_frozen():
    model = TrackNetV4Like(motion_channels=4)

    model.freeze_base(frozen=True)
    model.train()

    assert all(not parameter.requires_grad for parameter in model.base.parameters())
    assert model.base.training is False


@pytestmark_model
def test_unimplemented_fusion_types_are_rejected():
    with pytest.raises(ValueError, match="reserved placeholders"):
        TrackNetV4Like(motion_channels=4, fusion_type="type_a")


@pytestmark_model
def test_load_v2_state_dict_loads_base_keys_leniently():
    source = TrackNetV4Like(motion_channels=4).base.state_dict()
    state_dict = {f"module.{key}": value.clone() for key, value in source.items()}
    model = TrackNetV4Like(motion_channels=4)

    result = model.load_v2_state_dict(state_dict, strict=True)

    assert result.missing_keys == []
    assert result.unexpected_keys == []
    for key, value in source.items():
        assert torch.equal(model.base.state_dict()[key], value)


def test_gaussian_heatmap_and_window_stack():
    heatmap = gaussian_heatmap(9, 11, 5.0, 4.0, sigma=1.5)

    assert heatmap.shape == (9, 11)
    assert heatmap.dtype == np.float32
    assert heatmap[4, 5] == pytest.approx(1.0)

    labels = [
        type("Label", (), {"visible": True, "x": 5.0, "y": 4.0})(),
        type("Label", (), {"visible": False, "x": None, "y": None})(),
        type("Label", (), {"visible": True, "x": 2.0, "y": 3.0})(),
    ]
    stacked = window_heatmaps(labels, height=9, width=11, sigma=1.5)

    assert stacked.shape == (3, 9, 11)
    assert stacked[1].max() == 0.0


def test_scan_tracknet_v2_dataset_indexes_splits_and_csv_schema(tmp_path):
    csv_dir = tmp_path / "Professional" / "match_01"
    csv_dir.mkdir(parents=True)
    (csv_dir / "match_01.mp4").write_bytes(b"fake")
    (csv_dir / "Label.csv").write_text(
        "Frame,Visibility,X,Y\n"
        "0,1,10,20\n"
        "1,1,11,21\n"
        "2,0,-1,-1\n"
        "3,1,13,23\n",
        encoding="utf-8",
    )
    amateur = tmp_path / "Amateur"
    amateur.mkdir()
    (amateur / "plain.csv").write_text("10,1,1,2\n11,1,2,3\n12,1,3,4\n", encoding="utf-8")

    windows = scan_tracknet_v2_dataset(tmp_path)

    assert len(windows) == 2
    assert windows[0].split == "Professional"
    assert windows[0].video_path == csv_dir / "match_01.mp4"
    assert windows[0].frame_indices == (0, 1, 2)
    assert windows[0].labels[2].visible is False
    assert windows[1].split == "Amateur"
    assert windows[1].frame_indices == (10, 11, 12)

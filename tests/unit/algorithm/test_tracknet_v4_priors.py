from __future__ import annotations

import json

import numpy as np
import pytest

from badminton_platform.training.tracknet_priors import batch_prior_maps, load_prior_sidecar


def test_prior_sidecar_loads_jsonl_and_builds_maps(tmp_path):
    sidecar_path = tmp_path / "priors.jsonl"
    sidecar_path.write_text(
        json.dumps(
            {
                "video_path": "match.mp4",
                "frame_index": 7,
                "hand_xy": [0.5, 0.5],
                "action_confidence": 0.8,
                "pose_confidence": 0.6,
                "source": "pose_adapter",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    sidecar = load_prior_sidecar(sidecar_path)

    maps = batch_prior_maps(
        [{"video_path": "match.mp4", "frame_indices": [7, 8, 9]}],
        sidecar,
        input_size=(16, 8),
        channels=3,
        sigma=1.5,
    )

    assert maps.shape == (1, 3, 8, 16)
    assert maps.dtype == np.float32
    assert maps[0, 0].max() > 0
    assert maps[0, 1].mean() == pytest.approx(0.8 / 3)
    assert maps[0, 2].mean() == pytest.approx(0.6 / 3)


def test_missing_prior_sidecar_degrades_to_zero_maps():
    sidecar = load_prior_sidecar(None)

    maps = batch_prior_maps(
        [{"video_path": "missing.mp4", "frame_indices": [1, 2, 3]}],
        sidecar,
        input_size=(10, 6),
        channels=2,
        sigma=2.0,
    )

    assert maps.shape == (1, 2, 6, 10)
    assert float(maps.max()) == 0.0


def test_prior_sidecar_rejects_ball_label_fields(tmp_path):
    sidecar_path = tmp_path / "leaky.jsonl"
    sidecar_path.write_text(
        json.dumps({"frame_index": 1, "xy": [4, 5], "source": "labels"}) + "\n",
        encoding="utf-8",
    )
    sidecar = load_prior_sidecar(sidecar_path)

    with pytest.raises(ValueError, match="forbidden ball-label fields"):
        batch_prior_maps(
            [{"video_path": "", "frame_indices": [1]}],
            sidecar,
            input_size=(10, 6),
            channels=1,
            sigma=2.0,
        )


def test_prior_sidecar_requires_provenance_or_source(tmp_path):
    sidecar_path = tmp_path / "unprovenanced.jsonl"
    sidecar_path.write_text(json.dumps({"frame_index": 1, "hand_xy": [4, 5]}) + "\n", encoding="utf-8")
    sidecar = load_prior_sidecar(sidecar_path)

    with pytest.raises(ValueError, match="provenance or source"):
        batch_prior_maps(
            [{"video_path": "", "frame_indices": [1]}],
            sidecar,
            input_size=(10, 6),
            channels=1,
            sigma=2.0,
        )

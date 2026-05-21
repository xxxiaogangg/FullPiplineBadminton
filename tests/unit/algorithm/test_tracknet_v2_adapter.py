from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from badminton_platform.adapters import tracknet_v2
from badminton_platform.adapters.tracknet_v2 import (
    TrackNetClip,
    TrackNetDetection,
    _run_clip,
    clip_local_frame_count,
    decode_heatmap,
    load_clip_manifest,
    _load_tracknet_module,
    make_frame_observation,
    run_tracknet_probe,
)
from badminton_platform.contracts import Provenance


def test_decode_heatmap_maps_input_coordinates_to_frame_size():
    heatmap = np.zeros((4, 8), dtype=np.float32)
    heatmap[1, 3] = 0.75

    detection = decode_heatmap(heatmap, frame_size=(800, 400), input_size=(8, 4), threshold=0.5)

    assert detection.visible is True
    assert detection.confidence == pytest.approx(0.75)
    assert detection.x == 350.0
    assert detection.y == 150.0


def test_decode_heatmap_below_threshold_is_not_visible():
    heatmap = np.zeros((2, 2), dtype=np.float32)
    heatmap[0, 1] = 0.49

    detection = decode_heatmap(heatmap, frame_size=(200, 100), input_size=(2, 2), threshold=0.5)

    assert detection.visible is False
    assert detection.x is None
    assert detection.y is None
    assert detection.confidence == pytest.approx(0.49)


def test_decode_heatmap_exports_top_k_candidates_with_nms_and_statistics():
    heatmap = np.zeros((5, 5), dtype=np.float32)
    heatmap[1, 1] = 0.9
    heatmap[1, 2] = 0.85
    heatmap[3, 4] = 0.7
    heatmap[4, 0] = 0.6

    detection = decode_heatmap(
        heatmap,
        frame_size=(500, 250),
        input_size=(5, 5),
        threshold=0.5,
        top_k=3,
        nms_radius=1,
    )

    assert detection.visible is True
    assert detection.confidence == pytest.approx(0.9)
    assert detection.peak == pytest.approx(0.9)
    assert detection.second_peak == pytest.approx(0.85)
    assert detection.entropy is not None
    assert detection.candidates is not None
    assert [candidate["heatmap_xy"] for candidate in detection.candidates] == [[1, 1], [4, 3], [0, 4]]
    assert detection.candidates[0]["xy"] == [150.0, 75.0]


def test_frame_observation_preserves_tracknet_candidate_payload(tmp_path):
    clip = TrackNetClip(file=tmp_path / "clip.mp4", start_frame=10, end_frame=10, fps=25.0, metadata={})
    detection = TrackNetDetection(
        visible=True,
        x=12.0,
        y=34.0,
        confidence=0.8,
        candidates=[{"rank": 1, "xy": [12.0, 34.0], "x": 12.0, "y": 34.0, "confidence": 0.8}],
        peak=0.8,
        second_peak=0.4,
        entropy=1.2,
    )

    observation = make_frame_observation(
        clip=clip,
        local_frame=0,
        detection=detection,
        provenance=Provenance(producer="test"),
    )

    assert observation.shuttle["xy"] == [12.0, 34.0]
    assert observation.shuttle["candidates"][0]["rank"] == 1
    assert observation.shuttle["peak"] == 0.8
    assert observation.shuttle["second_peak"] == 0.4
    assert observation.shuttle["entropy"] == 1.2


def test_clip_manifest_loader_and_observation_use_global_frame_index(tmp_path):
    manifest = tmp_path / "metadata.json"
    manifest.write_text(
        json.dumps(
            {
                "fps": 30.0,
                "clips": [
                    {
                        "file": "rally_01.mp4",
                        "start_frame": 120,
                        "end_frame": 150,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    clip = load_clip_manifest(manifest)[0]
    observation = make_frame_observation(
        clip=clip,
        local_frame=5,
        detection=TrackNetDetection(visible=True, x=10.0, y=20.0, confidence=0.8),
        provenance=Provenance(producer="test"),
    )

    assert clip.file == tmp_path / "rally_01.mp4"
    assert observation.frame_index == 125
    assert observation.timestamp_s == 125 / 30.0
    assert observation.shuttle == {"visible": True, "confidence": 0.8, "xy": [10.0, 20.0]}
    assert observation.player_boxes == []
    assert observation.court is None


def test_clip_local_frame_count_uses_manifest_global_bounds(tmp_path):
    bounded = TrackNetClip(file=tmp_path / "clip.mp4", start_frame=120, end_frame=150, fps=30.0, metadata={})
    unbounded = TrackNetClip(file=tmp_path / "clip.mp4", start_frame=120, end_frame=None, fps=30.0, metadata={})

    assert clip_local_frame_count(bounded) == 31
    assert clip_local_frame_count(unbounded) is None


def test_tracknet_run_clip_stops_at_manifest_end_frame_without_global_seek(tmp_path, monkeypatch):
    cap = _FakeCapture(frame_count=10)
    clip = TrackNetClip(file=tmp_path / "clip.mp4", start_frame=50, end_frame=53, fps=25.0, metadata={})

    monkeypatch.setattr(tracknet_v2, "_frames_to_tensor", lambda *args, **kwargs: object())

    observations, skipped_tail = _run_clip(
        torch=object(),
        cv2=_FakeCV2(cap),
        model=_FakeTrackNetModel(),
        clip=clip,
        input_size=(2, 2),
        threshold=0.5,
        device="cpu",
        provenance=Provenance(producer="test"),
    )

    assert cap.read_count == 4
    assert cap.seek_calls == []
    assert [observation.frame_index for observation in observations] == [50, 51, 52]
    assert all(observation.shuttle["image_shape"] == [4, 4] for observation in observations)
    assert skipped_tail == 1
    assert cap.released is True


def test_tracknet_module_loader_does_not_claim_top_level_models_package(tmp_path):
    module_path = tmp_path / "models" / "tracknetv2.py"
    module_path.parent.mkdir()
    module_path.write_text(
        "class TrackNetV2:\n"
        "    pass\n",
        encoding="utf-8",
    )
    sys.modules.pop("models", None)

    module = _load_tracknet_module(module_path)

    assert module.TrackNetV2.__name__ == "TrackNetV2"
    assert "models" not in sys.modules


def test_run_tracknet_probe_limits_manifest_clips_by_rally_limit(tmp_path, monkeypatch):
    manifest = tmp_path / "metadata.json"
    clip_rows = []
    for index, start_frame in enumerate([100, 200, 300, 400], start=1):
        clip = tmp_path / f"rally_{index:02d}.mp4"
        if index <= 2:
            clip.write_bytes(b"fake clip")
        clip_rows.append({"file": str(clip), "start_frame": start_frame})
    manifest.write_text(json.dumps({"fps": 30.0, "clips": clip_rows}), encoding="utf-8")

    root = tmp_path / "TrackNetV2"
    root.mkdir()
    checkpoint = tmp_path / "best_model.pth"
    checkpoint.write_bytes(b"fake checkpoint")

    class FakeNoGrad:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc, traceback):
            return False

    class FakeTorch:
        def no_grad(self):
            return FakeNoGrad()

    def fake_run_clip(**kwargs):
        clip = kwargs["clip"]
        return [
            make_frame_observation(
                clip=clip,
                local_frame=0,
                detection=TrackNetDetection(visible=True, x=1.0, y=2.0, confidence=0.9),
                provenance=kwargs["provenance"],
            )
        ], 0

    monkeypatch.setattr("badminton_platform.adapters.tracknet_v2._import_runtime", lambda: (FakeTorch(), object()))
    monkeypatch.setattr("badminton_platform.adapters.tracknet_v2._load_model", lambda *args: object())
    monkeypatch.setattr("badminton_platform.adapters.tracknet_v2._run_clip", fake_run_clip)

    result = run_tracknet_probe(
        {
            "pipeline": {
                "rally_limit": 2,
                "clip_manifest": str(manifest),
                "tracknet_v2": {
                    "root": str(root),
                    "checkpoint": str(checkpoint),
                    "device": "cpu",
                    "threshold": 0.5,
                    "input_size": [512, 288],
                },
            }
        }
    )

    assert [observation.frame_index for observation in result.observations] == [100, 200]


class _FakeFrame:
    shape = (4, 4, 3)


class _FakeCapture:
    def __init__(self, frame_count: int):
        self.frame_count = frame_count
        self.read_count = 0
        self.seek_calls: list[tuple] = []
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        if self.read_count >= self.frame_count:
            return False, None
        self.read_count += 1
        return True, _FakeFrame()

    def set(self, *args):
        self.seek_calls.append(args)
        return True

    def release(self):
        self.released = True


class _FakeCV2:
    def __init__(self, cap: _FakeCapture):
        self.cap = cap

    def VideoCapture(self, path):
        return self.cap


class _FakeTrackNetOutput:
    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.zeros((1, 3, 2, 2), dtype=np.float32)


class _FakeTrackNetModel:
    def __call__(self, tensor):
        return _FakeTrackNetOutput()

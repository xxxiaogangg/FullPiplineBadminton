from __future__ import annotations

import pytest

from badminton_platform.adapters import rtmpose_coco17
from badminton_platform.adapters.rtmpose_coco17 import _assign_top_bottom_roles, _run_clip, make_pose_frame_observation
from badminton_platform.adapters.tracknet_v2 import TrackNetClip
from badminton_platform.contracts import Provenance


def test_assign_top_bottom_roles_uses_bbox_vertical_order():
    instances = [
        {"bbox": [10.0, 600.0, 80.0, 700.0], "bbox_score": 0.8, "confidence": 0.7},
        {"bbox": [20.0, 100.0, 90.0, 200.0], "bbox_score": 0.9, "confidence": 0.6},
    ]

    assigned = _assign_top_bottom_roles(instances, (720, 1280))

    assert [item["role"] for item in assigned] == ["top", "bottom"]
    assert assigned[0]["bbox"] == [20.0, 100.0, 90.0, 200.0]


def test_pose_frame_observation_stores_coco17_feature_payload(tmp_path):
    clip = TrackNetClip(file=tmp_path / "clip.mp4", start_frame=120, end_frame=150, fps=30.0, metadata={})
    instance = {
        "role": "top",
        "bbox": [1.0, 2.0, 3.0, 4.0],
        "bbox_score": 0.75,
        "keypoints": [[1.0, 2.0]] * 17,
        "scores": [0.5] * 17,
        "confidence": 0.5,
    }

    observation = make_pose_frame_observation(
        clip=clip,
        local_frame=5,
        instances=[instance],
        image_shape=(720, 1280),
        provenance=Provenance(producer="test_pose", method_id="rtmpose_coco17_v1"),
    )

    assert observation.frame_index == 125
    assert observation.player_boxes == [{"role": "top", "bbox": [1.0, 2.0, 3.0, 4.0], "confidence": 0.75}]
    assert observation.features["pose_coco17"]["schema"] == "coco17"
    assert observation.features["pose_coco17"]["image_shape"] == [720, 1280]
    assert observation.features["pose_coco17"]["instances"][0]["keypoints"] == [[1.0, 2.0]] * 17
    assert observation.confidence == pytest.approx(0.5)


def test_rtmpose_run_clip_stops_at_manifest_end_frame_without_global_seek(tmp_path, monkeypatch):
    cap = _FakeCapture(frame_count=10)
    clip = TrackNetClip(file=tmp_path / "clip.mp4", start_frame=80, end_frame=82, fps=30.0, metadata={})
    monkeypatch.setattr(rtmpose_coco17, "_detect_person_boxes", lambda **kwargs: [])

    observations = _run_clip(
        cv2=_FakeCV2(cap),
        np=object(),
        det_inferencer=object(),
        pose_model=object(),
        inference_topdown=object(),
        clip=clip,
        bbox_thr=0.3,
        max_instances=2,
        provenance=Provenance(producer="test_pose", method_id="rtmpose_coco17_v1"),
    )

    assert cap.read_count == 3
    assert cap.seek_calls == []
    assert [observation.frame_index for observation in observations] == [80, 81, 82]
    assert cap.released is True


class _FakeFrame:
    shape = (720, 1280, 3)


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

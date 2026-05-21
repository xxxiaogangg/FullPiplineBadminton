from __future__ import annotations

import pytest

from badminton_platform.adapters.bwf_annotations import AnnotatedRally, AnnotatedShot
from badminton_platform.annotation_pipeline import _make_action_predictions, _make_actions
from badminton_platform.contracts import Provenance, ShotRecord


def _make_shot_record(shot_id: str, source_event_id: str) -> ShotRecord:
    return ShotRecord(
        shot_id=shot_id,
        rally_id="rally_0001",
        start_frame=100,
        hit_frame=110,
        end_frame=120,
        start_time_s=1.0,
        hit_time_s=1.1,
        end_time_s=1.2,
        confidence=1.0,
        provenance=Provenance(
            producer="bwf_annotation_shot_builder",
            method_id="bwf_annotation_gold_v1",
            source=source_event_id,
        ),
        event_ids=[source_event_id],
    )


def _make_annotated_rally(source_event_ids: list[str]) -> list[AnnotatedRally]:
    shots = [
        AnnotatedShot(
            index=i,
            source_event_id=event_id,
            frame=100 + i * 10,
            timestamp_s=(100 + i * 10) / 25.0,
            player="An",
            major="shot",
            minor=f"minor_{i}",
            hand="right",
            is_serve=False,
            source_details={},
        )
        for i, event_id in enumerate(source_event_ids, start=1)
    ]
    return [
        AnnotatedRally(
            index=1,
            rally_id="rally_0001",
            start_event_id="evt_start_1",
            end_event_id="evt_end_1",
            start_frame=90,
            end_frame=150,
            start_time_s=3.6,
            end_time_s=6.0,
            duration_s=2.4,
            fps=25.0,
            shots=shots,
            metadata={},
        )
    ]


def test_make_actions_pairs_annotations_and_shots():
    rallies = _make_annotated_rally(["evt_shot_1", "evt_shot_2"])
    shots = [
        _make_shot_record("shot_0001", "evt_shot_1"),
        _make_shot_record("shot_0002", "evt_shot_2"),
    ]

    actions = _make_actions(rallies, shots)

    assert len(actions) == 2
    assert actions[0].shot_id == "shot_0001"
    assert actions[0].metadata["source_event_id"] == "evt_shot_1"
    assert actions[1].top_k[0].label == "minor_2"


def test_make_actions_rejects_length_mismatch():
    rallies = _make_annotated_rally(["evt_shot_1", "evt_shot_2"])
    shots = [_make_shot_record("shot_0001", "evt_shot_1")]

    with pytest.raises(ValueError, match="annotation and shot counts must match"):
        _make_actions(rallies, shots)


def test_make_action_predictions_exposes_ctrgcn_summary(monkeypatch):
    from badminton_platform.adapters import ctrgcn_coco17

    class FakeResult:
        actions = []
        failed_count = 0
        device = "cpu"
        summary = {
            "action_top1_collapse_warning": True,
            "action_top1_dominant_label": "正手推挑球",
        }

    monkeypatch.setattr(ctrgcn_coco17, "run_ctrgcn_coco17", lambda config, observations, shots: FakeResult())

    actions, summary = _make_action_predictions(
        {"pipeline": {"action_recognizer": "ctrgcn_coco17_v1"}},
        [],
        [],
        [],
    )

    assert actions == []
    assert summary["action_recognizer"] == "ctrgcn_coco17_v1"
    assert summary["action_top1_collapse_warning"] is True
    assert summary["action_top1_dominant_label"] == "正手推挑球"


def test_make_action_predictions_exposes_action_24class_summary(monkeypatch):
    from badminton_platform.adapters import action_24class

    class FakeResult:
        actions = []
        failed_count = 0
        device = "cpu"
        summary = {
            "action_top1_count": 3,
            "action_top1_dominant_label": "正手杀球",
        }

    monkeypatch.setattr(action_24class, "run_action_24class", lambda config, observations, shots: FakeResult())

    actions, summary = _make_action_predictions(
        {"pipeline": {"action_recognizer": "action_24class_v1"}},
        [],
        [],
        [],
    )

    assert actions == []
    assert summary["action_recognizer"] == "action_24class_v1"
    assert summary["action_top1_count"] == 3
    assert summary["action_top1_dominant_label"] == "正手杀球"

import json
from pathlib import Path

import pytest

from badminton_platform.adapters.bwf_annotations import load_annotated_rallies, load_rally_segments


ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "tests" / "fixtures" / "annotations" / "synthetic_bwf_annotation.json"
SHOT_FIXTURE = ROOT / "tests" / "fixtures" / "annotations" / "synthetic_bwf_shots.json"


def _write_annotation(tmp_path, data):
    annotation = tmp_path / "annotation.json"
    annotation.write_text(json.dumps(data), encoding="utf-8")
    return annotation


def test_load_rally_segments_pairs_start_with_nearest_end():
    segments = load_rally_segments(FIXTURE)

    assert len(segments) == 2
    assert segments[0].index == 1
    assert segments[0].start_event_id == "evt_start_1"
    assert segments[0].end_event_id == "evt_end_1"
    assert segments[0].start_frame == 50
    assert segments[0].end_frame == 125
    assert segments[0].start_time_s == 2.0
    assert segments[0].end_time_s == 5.0
    assert segments[0].duration_s == 3.0
    assert segments[0].fps == 25.0


def test_load_rally_segments_allows_valid_shot_inside_rally():
    segments = load_rally_segments(FIXTURE)

    assert len(segments) == 2
    assert segments[0].start_event_id == "evt_start_1"
    assert segments[0].end_event_id == "evt_end_1"


def test_load_rally_segments_uses_explicit_fps_and_limit():
    segments = load_rally_segments(FIXTURE, fps=50.0, limit=1)

    assert len(segments) == 1
    assert segments[0].fps == 50.0
    assert segments[0].start_time_s == 1.0
    assert segments[0].end_time_s == 2.5
    assert segments[0].duration_s == 1.5


def test_load_rally_segments_allows_zero_limit():
    assert load_rally_segments(FIXTURE, limit=0) == []


def test_load_rally_segments_requires_fps(tmp_path):
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    data.pop("video_info")
    annotation = tmp_path / "missing_fps.json"
    annotation.write_text(json.dumps(data), encoding="utf-8")

    try:
        load_rally_segments(annotation)
    except ValueError as exc:
        assert "fps is required" in str(exc)
    else:
        raise AssertionError("missing fps should raise ValueError")


def test_load_rally_segments_requires_events(tmp_path):
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    data.pop("events")
    annotation = tmp_path / "missing_events.json"
    annotation.write_text(json.dumps(data), encoding="utf-8")

    try:
        load_rally_segments(annotation)
    except ValueError as exc:
        assert "events list" in str(exc)
    else:
        raise AssertionError("missing events should raise ValueError")


def test_load_rally_segments_rejects_invalid_boundary_frame(tmp_path):
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    data["events"][1]["frame"] = "50"
    annotation = tmp_path / "invalid_frame.json"
    annotation.write_text(json.dumps(data), encoding="utf-8")

    try:
        load_rally_segments(annotation)
    except ValueError as exc:
        assert "invalid frame" in str(exc)
    else:
        raise AssertionError("invalid frame should raise ValueError")


def test_load_rally_segments_rejects_non_object_event(tmp_path):
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    data["events"].insert(1, "bad")

    with pytest.raises(ValueError, match="events must be objects"):
        load_rally_segments(_write_annotation(tmp_path, data))


def test_load_rally_segments_rejects_missing_rally_end(tmp_path):
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    data["events"] = data["events"][:3]

    with pytest.raises(ValueError, match="missing RALLY_END"):
        load_rally_segments(_write_annotation(tmp_path, data))


def test_load_rally_segments_rejects_shot_outside_rally(tmp_path):
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    data["events"] = [data["events"][2]]

    with pytest.raises(ValueError, match="SHOT encountered outside rally"):
        load_rally_segments(_write_annotation(tmp_path, data))


def test_load_annotated_rallies_includes_serve_shots_and_winner_metadata():
    rallies = load_annotated_rallies(SHOT_FIXTURE, limit=1)

    assert len(rallies) == 1
    rally = rallies[0]
    assert rally.rally_id == "rally_0001"
    assert rally.metadata["winner"] == {"winner": "An", "reason": "winner"}
    assert [shot.minor for shot in rally.shots] == ["short_serve", "net_shot", "smash"]
    assert rally.shots[0].is_serve is True
    assert rally.shots[0].player == "An"
    assert rally.shots[1].player == "Han"
    assert rally.shots[2].hand == "left"


def test_load_annotated_rallies_honors_limit_default_three():
    rallies = load_annotated_rallies(SHOT_FIXTURE)

    assert len(rallies) == 3
    assert [rally.rally_id for rally in rallies] == ["rally_0001", "rally_0002", "rally_0003"]


def test_load_annotated_rallies_can_exclude_serves():
    rallies = load_annotated_rallies(SHOT_FIXTURE, limit=1, include_serves=False)

    assert [shot.source_event_id for shot in rallies[0].shots] == ["evt_shot_1", "evt_shot_2"]
    assert all(not shot.is_serve for shot in rallies[0].shots)


def test_load_annotated_rallies_requires_fps(tmp_path):
    data = json.loads(SHOT_FIXTURE.read_text(encoding="utf-8"))
    data["video_info"].pop("fps")
    annotation = tmp_path / "missing_fps.json"
    annotation.write_text(json.dumps(data), encoding="utf-8")

    try:
        load_annotated_rallies(annotation)
    except ValueError as exc:
        assert "fps is required" in str(exc)
    else:
        raise AssertionError("missing fps should raise ValueError")


def test_load_annotated_rallies_rejects_invalid_shot_frame(tmp_path):
    data = json.loads(SHOT_FIXTURE.read_text(encoding="utf-8"))
    data["events"][1]["frame"] = "75"
    annotation = tmp_path / "invalid_shot_frame.json"
    annotation.write_text(json.dumps(data), encoding="utf-8")

    try:
        load_annotated_rallies(annotation)
    except ValueError as exc:
        assert "invalid frame" in str(exc)
    else:
        raise AssertionError("invalid frame should raise ValueError")


def test_load_annotated_rallies_rejects_missing_rally_end(tmp_path):
    data = json.loads(SHOT_FIXTURE.read_text(encoding="utf-8"))
    data["events"] = data["events"][:3]

    with pytest.raises(ValueError, match="missing RALLY_END"):
        load_annotated_rallies(_write_annotation(tmp_path, data))


def test_load_annotated_rallies_rejects_shot_outside_rally(tmp_path):
    data = json.loads(SHOT_FIXTURE.read_text(encoding="utf-8"))
    data["events"] = [data["events"][1]]

    with pytest.raises(ValueError, match="SHOT encountered outside rally"):
        load_annotated_rallies(_write_annotation(tmp_path, data))


def test_load_annotated_rallies_rejects_rally_end_outside_rally(tmp_path):
    data = json.loads(SHOT_FIXTURE.read_text(encoding="utf-8"))
    data["events"] = [data["events"][3]]

    with pytest.raises(ValueError, match="RALLY_END encountered outside rally"):
        load_annotated_rallies(_write_annotation(tmp_path, data))


def test_load_annotated_rallies_rejects_unknown_event_type(tmp_path):
    data = json.loads(SHOT_FIXTURE.read_text(encoding="utf-8"))
    data["events"].insert(1, {"type": "MATCH_START", "frame": 1, "event_id": "bad", "details": {}})

    with pytest.raises(ValueError, match="unknown annotation event type"):
        load_annotated_rallies(_write_annotation(tmp_path, data))


def test_load_annotated_rallies_rejects_non_object_event(tmp_path):
    data = json.loads(SHOT_FIXTURE.read_text(encoding="utf-8"))
    data["events"].insert(1, "bad")

    with pytest.raises(ValueError, match="events must be objects"):
        load_annotated_rallies(_write_annotation(tmp_path, data))

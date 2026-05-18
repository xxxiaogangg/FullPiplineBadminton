from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _load_script_module():
    root = Path(__file__).resolve().parents[3]
    script = root / "scripts" / "evaluate_hit_alignment.py"
    spec = importlib.util.spec_from_file_location("evaluate_hit_alignment", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_evaluate_hit_alignment_matches_run_events_to_annotation_json(tmp_path):
    module = _load_script_module()
    annotation = tmp_path / "video.mp4.json"
    annotation.write_text(
        json.dumps(
            {
                "events": [
                    {
                        "event_id": "evt_start",
                        "type": "RALLY_START",
                        "frame": 100,
                        "details": {"serving_player": "An", "major": "serve", "minor": "short serve"},
                    },
                    {
                        "event_id": "evt_shot",
                        "type": "SHOT",
                        "frame": 130,
                        "details": {"player": "Han", "major": "clear", "minor": "forehand clear"},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    run_dir = tmp_path / "run"
    (run_dir / "events").mkdir(parents=True)
    (run_dir / "video_manifest.json").write_text(
        json.dumps({"fps": 30.0, "provenance": {"source": str(annotation)}}),
        encoding="utf-8",
    )
    rows = [
        _event("shot_annotation_evt_start", "shot_annotation", 100, {"source_event_id": "evt_start", "is_serve": True}),
        _event("shot_annotation_evt_shot", "shot_annotation", 130, {"source_event_id": "evt_shot"}),
        _event("hit_1", "hit_candidate", 102, {"trajectory_segment_id": 1}),
        _event("hit_2", "hit_candidate", 138, {"trajectory_segment_id": 1}),
    ]
    (run_dir / "events" / "event_proposals.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )

    report = module.evaluate_hit_alignment(run_dir, max_error_frames=6)

    assert report["gold_count"] == 2
    assert report["hit_candidate_count"] == 2
    assert report["matched_count"] == 1
    assert report["mean_abs_error_frames"] == 2.0
    assert report["unmatched_gold"][0]["source_event_id"] == "evt_shot"
    assert report["unmatched_gold"][0]["nearest_error_frames"] == 8
    assert report["unmatched_hit_count"] == 1


def _event(event_id: str, event_type: str, frame: int, metadata: dict) -> dict:
    return {
        "event_id": event_id,
        "event_type": event_type,
        "frame_index": frame,
        "timestamp_s": frame / 30,
        "confidence": 1.0,
        "provenance": {"producer": "test", "method_id": "test"},
        "metadata": metadata,
    }

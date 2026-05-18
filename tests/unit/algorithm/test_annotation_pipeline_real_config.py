from __future__ import annotations

import json
from pathlib import Path

from badminton_platform.annotation_pipeline import _load_pipeline_rallies


def test_load_pipeline_rallies_selects_clip_manifest_pairs(tmp_path):
    annotation = tmp_path / "annotation.json"
    annotation.write_text(
        json.dumps(
            {
                "video_info": {"fps": 30.0, "frame_count": 200, "resolution": [1280, 720]},
                "events": [
                    _start("evt_a_start", 10, "Player A"),
                    _shot("evt_a_shot", 20, "Player B"),
                    _end("evt_a_end", 30),
                    _start("evt_b_start", 100, "Player B"),
                    _shot("evt_b_shot", 110, "Player A"),
                    _end("evt_b_end", 130),
                ],
            }
        ),
        encoding="utf-8",
    )
    manifest = tmp_path / "metadata.json"
    manifest.write_text(
        json.dumps(
            {
                "fps": 30.0,
                "clips": [
                    {
                        "file": "clip.mp4",
                        "start_frame": 100,
                        "rally_id_start": "evt_b_start",
                        "rally_id_end": "evt_b_end",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    rallies = _load_pipeline_rallies(
        annotation,
        30.0,
        {
            "rally_limit": 1,
            "include_serves": True,
            "annotation_rally_selector": "clip_manifest",
            "clip_manifest": str(manifest),
        },
    )

    assert len(rallies) == 1
    assert rallies[0].rally_id == "rally_0001"
    assert rallies[0].start_event_id == "evt_b_start"
    assert [shot.source_event_id for shot in rallies[0].shots] == ["evt_b_start", "evt_b_shot"]


def _start(event_id: str, frame: int, player: str) -> dict:
    return {
        "event_id": event_id,
        "type": "RALLY_START",
        "frame": frame,
        "details": {"serving_player": player, "major": "serve", "minor": "serve", "hand": "right"},
    }


def _shot(event_id: str, frame: int, player: str) -> dict:
    return {
        "event_id": event_id,
        "type": "SHOT",
        "frame": frame,
        "details": {"player": player, "major": "shot", "minor": "clear", "hand": "right"},
    }


def _end(event_id: str, frame: int) -> dict:
    return {
        "event_id": event_id,
        "type": "RALLY_END",
        "frame": frame,
        "details": {"winner": "Player A"},
    }

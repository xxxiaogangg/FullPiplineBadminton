from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from badminton_platform.ui.services import run_reader as run_reader_module
from badminton_platform.ui.services.run_reader import RunReader, resolve_video_path


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) + "\n")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _pose_instance(role: str) -> dict:
    return {
        "role": role,
        "bbox": [10.0, 20.0, 110.0, 220.0],
        "keypoints": [[float(index), float(index + 1)] for index in range(17)],
        "scores": [0.9] * 17,
        "confidence": 0.85,
    }


def _adapter_style_court() -> dict:
    return {
        "schema": "solo_reference_v0",
        "source": "solo_reference_v0",
        "court_info": [
            [100.0, 100.0],
            [1180.0, 100.0],
            [160.0, 360.0],
            [1120.0, 360.0],
            [220.0, 680.0],
            [1060.0, 680.0],
        ],
        "net_info": [
            [140.0, 340.0],
            [1140.0, 340.0],
            [150.0, 360.0],
            [1130.0, 360.0],
        ],
        "grid_points": [[100.0 + column * 24.0, 100.0 + row * 32.0] for row in range(7) for column in range(5)],
        "image_shape": [720, 1280],
    }


def _full_frame_court(width: float, height: float, source: str = "solo_adapter") -> dict:
    return {
        "source": source,
        "court_info": [
            [0.0, 0.0],
            [width, 0.0],
            [0.0, height / 2],
            [width, height / 2],
            [0.0, height],
            [width, height],
        ],
        "corners": [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]],
        "net": [[0.0, height / 2], [width, height / 2]],
    }


def test_run_reader_lists_runs_and_joins_actions(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "run_a"
    _write_json(
        run_dir / "run_manifest.json",
        {
            "run_id": "run_a",
            "status": "ok",
            "ui": {
                "session_id": "SESSION-2026-0516-A",
                "venue": "1号训练场",
                "shuttle_observation_tolerance_frames": 2,
                "players": {
                    "top": {
                        "name": "Solo",
                        "number": "A01",
                        "hand": "右手",
                        "event_type": "男单",
                    },
                    "bottom": {
                        "name": "Haoge",
                        "number": "B02",
                        "hand": "左手",
                        "event_type": "男单",
                    },
                },
                "match_score": {"p1": 11, "p2": 8, "games": "第 1 局"},
            },
            "stages": {"shot_builder": {"status": "ok", "duration_ms": 12}},
        },
    )
    video_path = tmp_path / "match.mp4"
    video_path.write_bytes(b"fake mp4")
    _write_json(
        run_dir / "video_manifest.json",
        {"video_id": "v1", "path": str(video_path), "fps": 25.0, "width": 1280, "height": 720},
    )
    _write_json(run_dir / "cache_index.json", {"entries": []})
    _write_json(
        run_dir / "qa" / "quality_report.json",
        {"status": "ok", "metrics": {"shot_count": 1}},
    )
    _write_jsonl(
        run_dir / "observations" / "frame_observations.jsonl",
        [
            {
                "frame_index": 42,
                "timestamp_s": 1.68,
                "status": "ok",
                "shuttle": {"xy": [640, 320], "visible": True, "confidence": 0.8},
                "shuttle_denoised": {"xy": [640, 320], "visible": True, "confidence": 0.86},
                "court": _full_frame_court(1280, 720),
                "features": {
                    "pose_coco17_smoothed": {
                        "schema": "coco17",
                        "image_shape": [720, 1280],
                        "instances": [_pose_instance("top")],
                    }
                },
            }
        ],
    )
    _write_jsonl(
        run_dir / "events" / "event_proposals.jsonl",
        [
            {
                "event_id": "hit_0001",
                "event_type": "hit_candidate",
                "frame_index": 42,
                "confidence": 0.77,
                "xy": [640, 320],
            }
        ],
    )
    _write_jsonl(
        run_dir / "shots" / "shot_records.jsonl",
        [
            {
                "shot_id": "shot_001",
                "rally_id": "r1",
                "hit_frame": 42,
                "hitter": {"role": "top"},
                "status": "selected",
            }
        ],
    )
    _write_jsonl(
        run_dir / "shots" / "action_predictions.jsonl",
        [
            {
                "shot_id": "shot_001",
                "status": "ok",
                "metadata": {"hitter_role": "bottom"},
                "topk": [{"label": "clear", "score": 0.7}],
                "eval": {"gold_major": "net", "gold_minor": "net_shot"},
            }
        ],
    )

    reader = RunReader(tmp_path / "runs")

    assert [run.run_id for run in reader.list_runs()] == ["run_a"]
    detail = reader.read_run("run_a")
    assert detail.stages[0]["name"] == "shot_builder"
    assert detail.video["has_video"] is True
    assert detail.shots[0]["seek_time_s"] == 42 / 25.0
    assert detail.shots[0]["action_hitter_role"] == "bottom"
    assert detail.shots[0]["hitter_role"] == "bottom"
    assert detail.shots[0]["topk"][0]["label"] == "clear"
    assert detail.shots[0]["gold_major"] == "net"
    assert detail.shots[0]["gold_minor"] == "net_shot"
    assert detail.shuttle_observations == [
        {
            "frame_index": 42,
            "timestamp_s": 1.68,
            "x": 640.0,
            "y": 320.0,
            "visible": True,
            "confidence": 0.86,
            "signal": "denoised",
        }
    ]
    assert detail.pose_observations == [
        {
            "frame_index": 42,
            "image_shape": [720, 1280],
            "instances": [
                {
                    "role": "top",
                    "bbox": [10.0, 20.0, 110.0, 220.0],
                    "keypoints": [[float(index), float(index + 1)] for index in range(17)],
                    "scores": [0.9] * 17,
                    "confidence": 0.85,
                }
            ],
            "confidence": 0.85,
            "signal": "smoothed",
        }
    ]
    assert detail.shuttle_observation_tolerance_frames == 2
    assert detail.quality_summary["metrics"]["shot_count"] == 1
    assert detail.artifacts["frame_observations"].status == "ok"
    assert detail.artifacts["event_proposals"].status == "ok"
    assert detail.status_payload()["status"] == "ok"
    assert detail.presentation["session_id"] == "SESSION-2026-0516-A"
    assert detail.presentation["venue"] == "1号训练场"
    assert detail.presentation["player_cards"][0]["name"] == "Solo"
    assert detail.presentation["player_cards"][0]["color"] == "#f2c94c"
    assert detail.presentation["player_cards"][1]["name"] == "Haoge"
    assert detail.presentation["player_cards"][1]["color"] == "#e85d7a"
    assert detail.presentation["match_score"]["p1"] == 11
    assert detail.presentation["match_score"]["p2"] == 8
    assert [layer["id"] for layer in detail.presentation["layers"]] == [
        "court",
        "lines",
        "skeleton",
        "trail",
        "hit",
        "landing",
    ]
    assert detail.presentation["layers"][0]["enabled"] is True
    assert detail.presentation["layers"][0]["disabled"] is False
    assert detail.presentation["stability"]["court_source"] == "solo_adapter"
    assert detail.presentation["stability"]["court_status"] == "已标定"
    assert detail.presentation["stability"]["shuttle_signal"] == "denoised"
    assert detail.presentation["stability"]["pose_signal"] == "smoothed"
    assert detail.presentation["stability"]["hit_candidate_count"] == 1
    assert detail.presentation["hit_candidate_markers"][0]["frame"] == 42
    assert detail.presentation["tech_distribution"][1]["label"] == "高远"
    assert detail.presentation["tech_distribution"][1]["count"] == 1
    assert detail.presentation["shot_feed"][0]["technique"] == "高远"
    assert detail.presentation["shot_feed"][0]["algorithm_technique"] == "高远"
    assert detail.presentation["shot_feed"][0]["gold_action"] == "net_shot / net"
    assert detail.presentation["shot_feed"][0]["player_id"] == "P2"
    assert detail.presentation["action_warning"]["active"] is False
    assert detail.presentation["timeline_markers"][0]["timecode"] == "00:01"
    assert detail.presentation["video_meta"]["playback_segment_count"] == 1
    assert detail.presentation["video_meta"]["playback_segments"][0]["start_frame"] == 42
    assert detail.presentation["video_meta"]["playback_segments"][0]["end_frame"] == 42
    assert detail.presentation["heatmap"]["total_hits"] == 1
    assert detail.presentation["heatmap"]["plotted_hits"] == 1
    assert detail.presentation["heatmap"]["missing_hits"] == 0
    assert detail.presentation["heatmap"]["rendered_hits"] == 1
    assert detail.presentation["heatmap"]["source_label"] == "轨迹估算/击球后可见点 + 场地映射"
    assert detail.presentation["heatmap"]["points"][0]["time_s"] == 42 / 25.0
    assert detail.presentation["heatmap"]["points"][0]["x"] == 50.0
    assert detail.presentation["heatmap"]["points"][0]["y"] == 44.444
    assert detail.presentation["player_heatmap"]["has_points"] is True
    assert detail.presentation["player_heatmap"]["players"][0]["timeline"] == [
        {"frame": 42, "time_s": 1.68, "x": 4.688, "y": 30.556}
    ]
    assert detail.presentation["player_heatmap"]["players"][1]["timeline"] == []
    assert [card["label"] for card in detail.presentation["kpi_cards"]] == [
        "回合时长",
        "P1 跑动距离",
        "峰值速度",
    ]


def test_run_reader_reports_missing_artifacts_without_raising(tmp_path: Path) -> None:
    (tmp_path / "runs" / "partial").mkdir(parents=True)

    detail = RunReader(tmp_path / "runs").read_run("partial")

    assert detail.shots == []
    assert detail.presentation["session_id"] == "SESSION-PARTIAL"
    assert detail.presentation["stability"]["court_status"] == "未标定"
    assert detail.presentation["layers"][0]["id"] == "court"
    assert detail.presentation["layers"][0]["enabled"] is False
    assert detail.presentation["layers"][0]["disabled"] is True
    assert detail.presentation["layers"][4]["id"] == "hit"
    assert detail.presentation["layers"][4]["enabled"] is False
    assert detail.presentation["player_heatmap"]["has_points"] is False
    assert any("run_manifest missing" in warning for warning in detail.warnings)
    assert detail.status_payload()["ui_artifacts"]["run_manifest"]["status"] == "missing"


def test_presentation_does_not_create_placeholder_shot_feed(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "run_a"
    video_path = tmp_path / "match.mp4"
    video_path.write_bytes(b"fake mp4")
    _write_json(
        run_dir / "run_manifest.json",
        {
            "run_id": "run_a",
            "status": "ok",
            "ui": {
                "shot_feed": [{"shot_id": "fake"}],
                "current_shot": {"shot_id": "fake"},
            },
        },
    )
    _write_json(
        run_dir / "video_manifest.json",
        {"path": str(video_path), "fps": 25.0, "width": 640, "height": 360},
    )
    _write_jsonl(run_dir / "events" / "event_proposals.jsonl", [])
    _write_jsonl(run_dir / "shots" / "shot_records.jsonl", [])
    _write_jsonl(
        run_dir / "shots" / "action_predictions.jsonl",
        [{"shot_id": "fake", "topk": [{"label": "smash", "score": 0.9}]}],
    )

    detail = RunReader(tmp_path / "runs").read_run("run_a")

    assert detail.shots == []
    assert detail.presentation["shot_feed"] == []
    assert detail.presentation["current_shot"] is None
    assert detail.presentation["timeline_markers"] == []
    assert detail.presentation["heatmap"]["total_hits"] == 0


def test_reader_normalizes_adapter_court_event_metadata_and_denoised_signal(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "run_a"
    video_path = tmp_path / "match.mp4"
    video_path.write_bytes(b"fake mp4")
    _write_json(run_dir / "run_manifest.json", {"run_id": "run_a", "status": "ok"})
    _write_json(run_dir / "video_manifest.json", {"path": str(video_path), "fps": 25.0})
    _write_jsonl(
        run_dir / "observations" / "frame_observations.jsonl",
        [
            {
                "frame_index": 7,
                "timestamp_s": 0.28,
                "shuttle": {"xy": [321, 181], "visible": True, "confidence": 0.91},
                "court": _adapter_style_court(),
                "features": {
                    "shuttle_raw": {"xy": [320, 180], "visible": True, "confidence": 0.82},
                    "pose_coco17": {
                        "schema": "coco17",
                        "image_shape": [720, 1280],
                        "instances": [_pose_instance("top")],
                    },
                    "pose_coco17_raw": {
                        "schema": "coco17",
                        "image_shape": [720, 1280],
                        "instances": [_pose_instance("top")],
                    },
                },
            }
        ],
    )
    _write_jsonl(
        run_dir / "events" / "event_proposals.jsonl",
        [
            {
                "event_id": "hit_0001",
                "event_type": "hit_candidate",
                "frame_index": 7,
                "metadata": {"x": 321, "y": 181, "confidence": 0.66},
            }
        ],
    )

    reader = RunReader(tmp_path / "runs")
    detail = reader.read_run("run_a")
    overlay = reader.read_overlay_window("run_a", 0, 10)

    assert detail.shuttle_observations[0]["signal"] == "denoised"
    assert detail.pose_observations[0]["signal"] == "smoothed"
    assert detail.presentation["stability"]["shuttle_signal"] == "denoised"
    assert detail.presentation["stability"]["pose_signal"] == "smoothed"
    assert detail.presentation["stability"]["court_source"] == "solo_reference_v0"
    assert detail.presentation["stability"]["court_status"] == "已标定"
    assert overlay["pose_observations"][0]["signal"] == "smoothed"
    assert overlay["court"]["source"] == "solo_reference_v0"
    assert len(overlay["court"]["corners"]) == 4
    assert overlay["court"]["corners"][2] == [1060.0, 680.0]
    assert len(overlay["court"]["net"]) == 2
    assert overlay["court"]["net"][0] == [145.0, 350.0]
    assert len(overlay["court"]["grid_points"]) == 35
    assert len(overlay["court"]["grid_lines"]) == 12
    assert overlay["event_proposals"][0]["x"] == 321.0
    assert overlay["event_proposals"][0]["y"] == 181.0
    assert overlay["event_proposals"][0]["confidence"] == 0.66


def test_reader_prefers_analysis_court_reference_over_observation_court(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "run_a"
    video_path = tmp_path / "match.mp4"
    video_path.write_bytes(b"fake mp4")
    _write_json(run_dir / "run_manifest.json", {"run_id": "run_a", "status": "ok"})
    _write_json(run_dir / "video_manifest.json", {"path": str(video_path), "fps": 25.0})
    _write_json(run_dir / "analysis" / "court_reference.json", _full_frame_court(200, 100, source="analysis_ref"))
    _write_jsonl(
        run_dir / "observations" / "frame_observations.jsonl",
        [
            {
                "frame_index": 25,
                "timestamp_s": 1.0,
                "court": _full_frame_court(100, 50, source="observation_ref"),
            }
        ],
    )

    reader = RunReader(tmp_path / "runs")
    detail = reader.read_run("run_a")
    overlay = reader.read_overlay_window("run_a", 20, 30)

    assert detail.presentation["stability"]["court_source"] == "analysis_ref"
    assert detail.presentation["stability"]["court_status"] == "已标定"
    assert overlay["court"]["source"] == "analysis_ref"
    assert overlay["court"]["corners"][2] == [200.0, 100.0]
    assert overlay["court_observations"] == []


def test_reader_preserves_shuttle_segment_filter_and_offscreen_metadata(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "run_a"
    _write_json(run_dir / "video_manifest.json", {"path": str(tmp_path / "match.mp4"), "fps": 25.0})
    _write_jsonl(
        run_dir / "observations" / "frame_observations.jsonl",
        [
            {
                "frame_index": 7,
                "timestamp_s": 0.28,
                "shuttle_denoised": {"xy": [320, 180], "visible": True, "confidence": 0.9},
                "features": {
                    "solo_trajectory_event": {
                        "trajectory_segment_id": 3,
                        "filter_reason": "speed_gate",
                        "segment_break_reason": "edge_offscreen_gap",
                        "near_boundary": True,
                        "offscreen_gap": True,
                    }
                },
            }
        ],
    )

    reader = RunReader(tmp_path / "runs")
    detail = reader.read_run("run_a")
    overlay = reader.read_overlay_window("run_a", 0, 10)

    row = detail.shuttle_observations[0]
    assert row["trajectory_segment_id"] == 3
    assert row["filter_reason"] == "speed_gate"
    assert row["segment_break_reason"] == "edge_offscreen_gap"
    assert row["near_boundary"] is True
    assert row["offscreen_gap"] is True
    assert overlay["shuttle_observations"][0]["filter_reason"] == "speed_gate"


def test_pose_observations_prefer_top_level_coco17_smoothed_signal() -> None:
    raw = _pose_instance("top")
    smoothed = _pose_instance("bottom")
    rows = [
        {
            "frame_index": 1,
            "pose_coco17": {"image_shape": [720, 1280], "instances": [raw]},
            "pose_coco17_smoothed": {"image_shape": [720, 1280], "instances": [smoothed]},
        }
    ]

    observations = run_reader_module._compress_pose_observations(rows)

    assert observations[0]["signal"] == "smoothed"
    assert observations[0]["instances"][0]["role"] == "bottom"


def test_presentation_landing_prefers_haoge_zone_when_court_is_available(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "run_a"
    video_path = tmp_path / "match.mp4"
    video_path.write_bytes(b"fake mp4")
    _write_json(run_dir / "run_manifest.json", {"run_id": "run_a", "status": "ok"})
    _write_json(
        run_dir / "video_manifest.json",
        {"path": str(video_path), "fps": 25.0, "width": 100, "height": 100},
    )
    _write_jsonl(
        run_dir / "observations" / "frame_observations.jsonl",
        [
            {
                "frame_index": 10,
                "timestamp_s": 0.4,
                "shuttle": {"xy": [50, 45], "visible": True, "confidence": 0.9},
                "court": {
                    "source": "solo_reference_v0",
                    "court_info": [
                        [0, 0],
                        [100, 0],
                        [0, 50],
                        [100, 50],
                        [0, 100],
                        [100, 100],
                    ],
                },
            }
        ],
    )
    _write_jsonl(run_dir / "events" / "event_proposals.jsonl", [])
    _write_jsonl(
        run_dir / "shots" / "shot_records.jsonl",
        [{"shot_id": "shot_001", "rally_id": "r1", "hit_frame": 10, "hitter": {"role": "top"}}],
    )
    _write_jsonl(run_dir / "shots" / "action_predictions.jsonl", [])

    detail = RunReader(tmp_path / "runs").read_run("run_a")
    current = detail.presentation["current_shot"]
    heat_point = detail.presentation["heatmap"]["points"][0]

    assert current["landing"] == "top_center_front"
    assert current["landing_zone"]["tactical_zone_label"] == "top_center_front"
    assert current["landing_zone"]["zone_label"] == "service_corridor"
    assert heat_point["x"] == 50.0
    assert heat_point["y"] == 45.0
    assert heat_point["tactical_zone_label"] == "top_center_front"
    assert heat_point["title"] == "shot_001 · top_center_front"


def test_presentation_landing_prefers_shot_summary_landing_proxy(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "run_a"
    video_path = tmp_path / "match.mp4"
    video_path.write_bytes(b"fake mp4")
    _write_json(run_dir / "run_manifest.json", {"run_id": "run_a", "status": "ok"})
    _write_json(
        run_dir / "video_manifest.json",
        {"path": str(video_path), "fps": 25.0, "width": 100, "height": 100},
    )
    _write_json(run_dir / "analysis" / "court_reference.json", _full_frame_court(100, 100, source="analysis_ref"))
    _write_jsonl(
        run_dir / "observations" / "frame_observations.jsonl",
        [
            {
                "frame_index": 10,
                "timestamp_s": 0.4,
                "shuttle": {"xy": [10, 90], "visible": True, "confidence": 0.9},
            }
        ],
    )
    _write_jsonl(run_dir / "events" / "event_proposals.jsonl", [])
    _write_jsonl(
        run_dir / "shots" / "shot_records.jsonl",
        [
            {
                "shot_id": "shot_001",
                "rally_id": "r1",
                "hit_frame": 10,
                "hitter": {"role": "top"},
                "summary": {
                    "landing_proxy": {
                        "schema": "landing_proxy_v0",
                        "status": "ok",
                        "frame_index": 18,
                        "pixel": {"x": 75.0, "y": 25.0},
                        "court": {"x": 0.75, "y": 0.25, "unit": "normalized"},
                        "zone": {
                            "zone_id": "z1",
                            "zone_label": "service_corridor",
                            "tactical_zone_id": "proxy_zone",
                            "tactical_zone_label": "proxy_zone",
                        },
                    }
                },
            }
        ],
    )
    _write_jsonl(run_dir / "shots" / "action_predictions.jsonl", [])

    reader = RunReader(tmp_path / "runs")
    detail = reader.read_run("run_a")
    overlay = reader.read_overlay_window("run_a", 0, 20)
    current = detail.presentation["current_shot"]
    heat_point = detail.presentation["heatmap"]["points"][0]

    assert current["landing"] == "proxy_zone"
    assert current["landing_zone"]["tactical_zone_label"] == "proxy_zone"
    assert detail.presentation["heatmap"]["source_label"] == "落点估算 + 场地映射"
    assert heat_point["x"] == 75.0
    assert heat_point["y"] == 25.0
    assert heat_point["tactical_zone_label"] == "proxy_zone"
    assert heat_point["title"] == "shot_001 · proxy_zone"
    assert overlay["landing_events"] == [
        {
            "event_type": "landing",
            "source": "landing_proxy",
            "shot_id": "shot_001",
            "frame_index": 10,
            "hit_frame": 10,
            "landing_frame_index": 18,
            "x": 75.0,
            "y": 25.0,
            "confidence": None,
            "court": {"x": 0.75, "y": 0.25, "unit": "normalized"},
            "zone": {
                "zone_id": "z1",
                "zone_label": "service_corridor",
                "tactical_zone_id": "proxy_zone",
                "tactical_zone_label": "proxy_zone",
            },
        }
    ]


def test_overlay_landing_event_falls_back_to_shuttle_for_legacy_runs(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "run_a"
    video_path = tmp_path / "match.mp4"
    video_path.write_bytes(b"fake mp4")
    _write_json(run_dir / "run_manifest.json", {"run_id": "run_a", "status": "ok"})
    _write_json(run_dir / "video_manifest.json", {"path": str(video_path), "fps": 25.0})
    _write_jsonl(
        run_dir / "observations" / "frame_observations.jsonl",
        [
            {
                "frame_index": 10,
                "timestamp_s": 0.4,
                "shuttle": {"xy": [30, 40], "visible": True, "confidence": 0.9},
            }
        ],
    )
    _write_jsonl(
        run_dir / "shots" / "shot_records.jsonl",
        [{"shot_id": "shot_001", "rally_id": "r1", "hit_frame": 10, "hitter": {"role": "top"}}],
    )

    overlay = RunReader(tmp_path / "runs").read_overlay_window("run_a", 0, 20)

    assert overlay["landing_events"] == [
        {
            "event_type": "landing",
            "source": "shuttle_fallback",
            "shot_id": "shot_001",
            "frame_index": 10,
            "hit_frame": 10,
            "landing_frame_index": 10,
            "x": 30.0,
            "y": 40.0,
            "confidence": 0.9,
        }
    ]


def test_homography_only_court_reference_maps_landing_heatmap(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "run_a"
    video_path = tmp_path / "match.mp4"
    video_path.write_bytes(b"fake mp4")
    _write_json(run_dir / "run_manifest.json", {"run_id": "run_a", "status": "ok"})
    _write_json(run_dir / "video_manifest.json", {"path": str(video_path), "fps": 25.0})
    _write_json(
        run_dir / "analysis" / "court_reference.json",
        {
            "source": "homography_ref",
            "homography": [[0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 1.0]],
        },
    )
    _write_jsonl(run_dir / "observations" / "frame_observations.jsonl", [])
    _write_jsonl(
        run_dir / "shots" / "shot_records.jsonl",
        [
            {
                "shot_id": "shot_001",
                "rally_id": "r1",
                "hit_frame": 10,
                "hitter": {"role": "top"},
                "summary": {
                    "landing_proxy": {
                        "schema": "landing_proxy_v0",
                        "status": "ok",
                        "frame_index": 18,
                        "pixel": {"x": 25.0, "y": 75.0},
                    }
                },
            }
        ],
    )

    detail = RunReader(tmp_path / "runs").read_run("run_a")

    assert detail.presentation["stability"]["court_source"] == "homography_ref"
    assert detail.presentation["heatmap"]["plotted_hits"] == 1
    assert detail.presentation["heatmap"]["points"][0]["x"] == 25.0
    assert detail.presentation["heatmap"]["points"][0]["y"] == 75.0


def test_presentation_landing_keeps_raw_coordinate_without_court(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "run_a"
    video_path = tmp_path / "match.mp4"
    video_path.write_bytes(b"fake mp4")
    _write_json(run_dir / "run_manifest.json", {"run_id": "run_a", "status": "ok"})
    _write_json(
        run_dir / "video_manifest.json",
        {"path": str(video_path), "fps": 25.0, "width": 100, "height": 100},
    )
    _write_jsonl(
        run_dir / "observations" / "frame_observations.jsonl",
        [
            {
                "frame_index": 10,
                "timestamp_s": 0.4,
                "shuttle": {"xy": [50, 45], "visible": True, "confidence": 0.9},
            }
        ],
    )
    _write_jsonl(run_dir / "events" / "event_proposals.jsonl", [])
    _write_jsonl(
        run_dir / "shots" / "shot_records.jsonl",
        [{"shot_id": "shot_001", "rally_id": "r1", "hit_frame": 10, "hitter": {"role": "top"}}],
    )
    _write_jsonl(run_dir / "shots" / "action_predictions.jsonl", [])

    detail = RunReader(tmp_path / "runs").read_run("run_a")
    current = detail.presentation["current_shot"]

    assert current["landing"] == "画面 50, 45"
    assert current["landing_zone"] == {}
    assert detail.presentation["heatmap"]["total_hits"] == 1
    assert detail.presentation["heatmap"]["plotted_hits"] == 0
    assert detail.presentation["heatmap"]["missing_hits"] == 1
    assert detail.presentation["heatmap"]["points"] == []


def test_presentation_flags_collapsed_action_distribution(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "run_a"
    video_path = tmp_path / "match.mp4"
    video_path.write_bytes(b"fake mp4")
    _write_json(run_dir / "run_manifest.json", {"run_id": "run_a", "status": "ok"})
    _write_json(run_dir / "video_manifest.json", {"path": str(video_path), "fps": 25.0})
    _write_jsonl(run_dir / "observations" / "frame_observations.jsonl", [])
    _write_jsonl(run_dir / "events" / "event_proposals.jsonl", [])
    _write_jsonl(
        run_dir / "shots" / "shot_records.jsonl",
        [
            {"shot_id": f"shot_{index:03d}", "hit_frame": index, "hitter": {"role": "top"}}
            for index in range(10)
        ],
    )
    _write_jsonl(
        run_dir / "shots" / "action_predictions.jsonl",
        [
            {"shot_id": f"shot_{index:03d}", "topk": [{"label": "lift", "score": 0.92}]}
            for index in range(10)
        ],
    )

    detail = RunReader(tmp_path / "runs").read_run("run_a")

    warning = detail.presentation["action_warning"]
    assert warning["active"] is True
    assert warning["label"] == "模型异常/需复查"
    assert warning["source"] == "ui_check"
    assert "100%" in warning["detail"]
    distribution = {row["id"]: row for row in detail.presentation["tech_distribution"]}
    assert distribution["lift"]["label"] == "推挑球"
    assert distribution["lift"]["count"] == 10
    assert detail.presentation["heatmap"]["total_hits"] == 10
    assert detail.presentation["heatmap"]["missing_hits"] == 10


def test_presentation_uses_qa_action_warning_metrics(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "run_a"
    video_path = tmp_path / "match.mp4"
    video_path.write_bytes(b"fake mp4")
    _write_json(run_dir / "run_manifest.json", {"run_id": "run_a", "status": "ok"})
    _write_json(run_dir / "video_manifest.json", {"path": str(video_path), "fps": 25.0})
    _write_json(
        run_dir / "qa" / "quality_report.json",
        {
            "status": "warning",
            "metrics": {
                "action_top1_collapse_warning": "QA: top1 单类占比过高，动作模型需复查",
            },
        },
    )
    _write_jsonl(run_dir / "observations" / "frame_observations.jsonl", [])
    _write_jsonl(run_dir / "events" / "event_proposals.jsonl", [])
    _write_jsonl(
        run_dir / "shots" / "shot_records.jsonl",
        [
            {"shot_id": "shot_001", "hit_frame": 1, "hitter": {"role": "top"}},
            {"shot_id": "shot_002", "hit_frame": 2, "hitter": {"role": "bottom"}},
        ],
    )
    _write_jsonl(
        run_dir / "shots" / "action_predictions.jsonl",
        [
            {"shot_id": "shot_001", "topk": [{"label": "正手杀球", "score": 0.9}]},
            {"shot_id": "shot_002", "topk": [{"label": "头顶击高球", "score": 0.8}]},
        ],
    )

    warning = RunReader(tmp_path / "runs").read_run("run_a").presentation["action_warning"]

    assert warning["active"] is True
    assert warning["source"] == "qa_metric"
    assert warning["detail"] == "QA: top1 单类占比过高，动作模型需复查"


def test_presentation_maps_group24_chinese_action_labels(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "run_a"
    video_path = tmp_path / "match.mp4"
    video_path.write_bytes(b"fake mp4")
    _write_json(run_dir / "run_manifest.json", {"run_id": "run_a", "status": "ok"})
    _write_json(run_dir / "video_manifest.json", {"path": str(video_path), "fps": 25.0})
    _write_jsonl(run_dir / "observations" / "frame_observations.jsonl", [])
    _write_jsonl(run_dir / "events" / "event_proposals.jsonl", [])
    labels = {
        "shot_smash": "正手杀球",
        "shot_clear": "头顶击高球",
        "shot_net": "正手搓放网前球",
        "shot_unknown": "正手未知动作",
    }
    _write_jsonl(
        run_dir / "shots" / "shot_records.jsonl",
        [
            {"shot_id": shot_id, "hit_frame": index, "hitter": {"role": "top"}}
            for index, shot_id in enumerate(labels, start=1)
        ],
    )
    _write_jsonl(
        run_dir / "shots" / "action_predictions.jsonl",
        [
            {"shot_id": shot_id, "topk": [{"label": label, "score": 0.8}]}
            for shot_id, label in labels.items()
        ],
    )

    detail = RunReader(tmp_path / "runs").read_run("run_a")
    feed = {shot["shot_id"]: shot for shot in detail.presentation["shot_feed"]}
    distribution = {row["id"]: row for row in detail.presentation["tech_distribution"]}

    assert feed["shot_smash"]["technique"] == "杀球"
    assert feed["shot_clear"]["technique"] == "高远"
    assert feed["shot_net"]["technique"] == "网前搓"
    assert feed["shot_unknown"]["technique"] == "正手未知动作"
    assert feed["shot_unknown"]["technique"] != "吊球"
    assert distribution["smash"]["count"] == 1
    assert distribution["clear"]["count"] == 1
    assert distribution["net"]["count"] == 1
    assert distribution["drop"]["count"] == 0
    assert distribution["unknown"]["label"] == "其他"
    assert distribution["unknown"]["count"] == 1


def test_shot_feed_exposes_raw_topk_and_action_diagnostics(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "run_a"
    video_path = tmp_path / "match.mp4"
    video_path.write_bytes(b"fake mp4")
    _write_json(run_dir / "run_manifest.json", {"run_id": "run_a", "status": "ok"})
    _write_json(run_dir / "video_manifest.json", {"path": str(video_path), "fps": 25.0})
    _write_jsonl(run_dir / "observations" / "frame_observations.jsonl", [])
    _write_jsonl(run_dir / "events" / "event_proposals.jsonl", [])
    _write_jsonl(
        run_dir / "shots" / "shot_records.jsonl",
        [{"shot_id": "shot_001", "hit_frame": 10, "hitter": {"role": "top"}}],
    )
    _write_jsonl(
        run_dir / "shots" / "action_predictions.jsonl",
        [
            {
                "shot_id": "shot_001",
                "top_k": [
                    {"label": "正手推球", "confidence": 0.81},
                    {"label": "反手推球", "confidence": 0.12},
                    {"label": "正手杀球", "confidence": 0.04},
                ],
                "metadata": {
                    "eval": {"gold_major": "挑球", "gold_minor": "正手挑球"},
                    "diagnostics": {
                        "valid_pose_frames": 7,
                        "total_pose_frames": 9,
                        "effective_pose_ratio": 0.75,
                        "top1_top2_margin": 0.69,
                        "entropy": 0.88,
                        "coordinate_mode": "raw_pixel",
                    }
                },
            }
        ],
    )

    detail = RunReader(tmp_path / "runs").read_run("run_a")
    shot = detail.presentation["shot_feed"][0]
    distribution = {row["id"]: row for row in detail.presentation["tech_distribution"]}

    assert shot["technique"] == "推挑球"
    assert shot["algorithm_label"] == "正手推球"
    assert shot["gold_action"] == "正手挑球 / 挑球"
    assert shot["gold_action_24"] == "正手推挑球"
    assert shot["topk_summary"] == "正手推球 81% / 反手推球 12% / 正手杀球 4%"
    assert shot["diagnostics_summary"] == "帧 7/9 · pose 75% · margin 0.69 · entropy 0.88 · raw_pixel"
    assert distribution["lift"]["count"] == 1


def test_presentation_does_not_truncate_landing_heatmap_to_eighteen_points(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "run_a"
    video_path = tmp_path / "match.mp4"
    video_path.write_bytes(b"fake mp4")
    frames = list(range(25))
    _write_json(run_dir / "run_manifest.json", {"run_id": "run_a", "status": "ok"})
    _write_json(
        run_dir / "video_manifest.json",
        {"path": str(video_path), "fps": 25.0, "width": 100, "height": 100},
    )
    _write_jsonl(
        run_dir / "observations" / "frame_observations.jsonl",
        [
            {
                "frame_index": frame,
                "timestamp_s": frame / 25.0,
                "shuttle": {"xy": [50, 45], "visible": True, "confidence": 0.9},
                "court": {
                    "source": "solo_reference_v0",
                    "court_info": [
                        [0, 0],
                        [100, 0],
                        [0, 50],
                        [100, 50],
                        [0, 100],
                        [100, 100],
                    ],
                },
            }
            for frame in frames
        ],
    )
    _write_jsonl(run_dir / "events" / "event_proposals.jsonl", [])
    _write_jsonl(
        run_dir / "shots" / "shot_records.jsonl",
        [
            {"shot_id": f"shot_{frame:03d}", "hit_frame": frame, "hitter": {"role": "top"}}
            for frame in frames
        ],
    )
    _write_jsonl(run_dir / "shots" / "action_predictions.jsonl", [])

    detail = RunReader(tmp_path / "runs").read_run("run_a")

    assert detail.presentation["heatmap"]["total_hits"] == 25
    assert detail.presentation["heatmap"]["plotted_hits"] == 25
    assert detail.presentation["heatmap"]["rendered_hits"] == 25
    assert detail.presentation["heatmap"]["missing_hits"] == 0
    assert len(detail.presentation["heatmap"]["points"]) == 25


def test_run_reader_splits_playback_segments_on_frame_gaps(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "run_a"
    video_path = tmp_path / "match.mp4"
    video_path.write_bytes(b"fake mp4")
    _write_json(run_dir / "run_manifest.json", {"run_id": "run_a", "status": "ok"})
    _write_json(
        run_dir / "video_manifest.json",
        {"path": str(video_path), "fps": 10.0, "duration_s": 30.0},
    )
    _write_json(run_dir / "cache_index.json", {"entries": []})
    _write_json(run_dir / "qa" / "quality_report.json", {"status": "ok"})
    _write_jsonl(
        run_dir / "observations" / "frame_observations.jsonl",
        [
            {"frame_index": 10, "timestamp_s": 1.0},
            {"frame_index": 11, "timestamp_s": 1.1},
            {"frame_index": 12, "timestamp_s": 1.2},
            {"frame_index": 60, "timestamp_s": 6.0},
            {"frame_index": 61, "timestamp_s": 6.1},
        ],
    )
    _write_jsonl(run_dir / "events" / "event_proposals.jsonl", [])
    _write_jsonl(run_dir / "shots" / "shot_records.jsonl", [])
    _write_jsonl(run_dir / "shots" / "action_predictions.jsonl", [])

    detail = RunReader(tmp_path / "runs").read_run("run_a")

    assert detail.presentation["video_meta"]["playback_segments"] == [
        {
            "index": 1,
            "start_frame": 10,
            "end_frame": 12,
            "start_s": 1.0,
            "end_s": 1.3,
            "label": "Rally 1",
        },
        {
            "index": 2,
            "start_frame": 60,
            "end_frame": 61,
            "start_s": 6.0,
            "end_s": 6.2,
            "label": "Rally 2",
        },
    ]


def test_run_reader_uses_replay_manifest_and_disables_layers(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "run_a"
    video_path = tmp_path / "match.mp4"
    video_path.write_bytes(b"fake mp4")
    raw_replay = run_dir / "analysis" / "raw_replay.mp4"
    ai_replay = run_dir / "analysis" / "ai_replay.mp4"
    raw_replay.parent.mkdir(parents=True)
    raw_replay.write_bytes(b"raw replay")
    ai_replay.write_bytes(b"ai replay")
    _write_json(run_dir / "run_manifest.json", {"run_id": "run_a", "status": "ok"})
    _write_json(
        run_dir / "video_manifest.json",
        {"path": str(video_path), "fps": 25.0, "width": 640, "height": 360},
    )
    _write_json(
        run_dir / "analysis" / "replay_manifest.json",
        {
            "schema": "badminton_ui_replay_v1",
            "raw_replay": {"path": "analysis/raw_replay.mp4"},
            "ai_replay": {"path": "analysis/ai_replay.mp4"},
            "fps": 25.0,
            "width": 640,
            "height": 360,
            "duration_s": 0.4,
            "frame_count": 10,
            "segments": [
                {
                    "index": 1,
                    "label": "Rally 1",
                    "global_start_frame": 100,
                    "global_end_frame": 109,
                    "local_start_frame": 0,
                    "local_end_frame": 9,
                    "local_start_s": 0.0,
                    "local_end_s": 0.4,
                }
            ],
        },
    )
    _write_jsonl(
        run_dir / "observations" / "frame_observations.jsonl",
        [
            {
                "frame_index": frame,
                "timestamp_s": frame / 25.0,
                "shuttle": {"xy": [320, 180], "visible": True, "confidence": 0.9},
                "court": _full_frame_court(640, 360, source="solo_reference_v0"),
                "features": {
                    "pose_coco17_smoothed": {
                        "schema": "coco17",
                        "image_shape": [360, 640],
                        "instances": [_pose_instance("top")],
                    }
                },
            }
            for frame in range(100, 110)
        ]
        + [
            {
                "frame_index": 205,
                "timestamp_s": 8.2,
                "shuttle": {"xy": [120, 90], "visible": True, "confidence": 0.8},
                "court": _full_frame_court(640, 360, source="solo_reference_v0"),
                "features": {
                    "pose_coco17_smoothed": {
                        "schema": "coco17",
                        "image_shape": [360, 640],
                        "instances": [_pose_instance("bottom")],
                    }
                },
            }
        ],
    )
    _write_jsonl(
        run_dir / "events" / "event_proposals.jsonl",
        [
            {"event_id": "hit_0001", "event_type": "hit_candidate", "frame_index": 105},
            {"event_id": "hit_0002", "event_type": "hit_candidate", "frame_index": 205},
        ],
    )
    _write_jsonl(
        run_dir / "shots" / "shot_records.jsonl",
        [
            {"shot_id": "shot_001", "hit_frame": 105, "hitter": {"role": "top"}},
            {"shot_id": "shot_002", "hit_frame": 205, "hitter": {"role": "bottom"}},
        ],
    )
    _write_jsonl(
        run_dir / "shots" / "action_predictions.jsonl",
        [
            {"shot_id": "shot_001", "topk": [{"label": "smash", "score": 0.8}]},
            {"shot_id": "shot_002", "topk": [{"label": "drop", "score": 0.7}]},
        ],
    )

    reader = RunReader(tmp_path / "runs")
    detail = reader.read_run("run_a")

    assert detail.video["replay"]["available"] is True
    assert detail.presentation["replay"]["enabled"] is True
    assert detail.presentation["video_meta"]["duration_s"] == 0.4
    assert detail.presentation["video_meta"]["playback_segments"][0]["start_s"] == 0.0
    assert [shot["shot_id"] for shot in detail.shots] == ["shot_001", "shot_002"]
    assert [shot["shot_id"] for shot in detail.presentation["shot_feed"]] == ["shot_001"]
    assert detail.presentation["timeline_markers"][0]["time_s"] == 0.2
    assert [marker["shot_id"] for marker in detail.presentation["timeline_markers"]] == ["shot_001"]
    assert detail.presentation["hit_candidate_markers"][0]["time_s"] == 0.2
    assert [marker["event_id"] for marker in detail.presentation["hit_candidate_markers"]] == ["hit_0001"]
    assert detail.presentation["stability"]["hit_candidate_count"] == 1
    assert detail.presentation["heatmap"]["total_hits"] == 1
    assert detail.presentation["heatmap"]["points"][0]["shot_id"] == "shot_001"
    assert detail.presentation["heatmap"]["points"][0]["time_s"] == 0.2
    assert detail.presentation["heatmap"]["points"][0]["x"] == 50.0
    assert detail.presentation["heatmap"]["points"][0]["y"] == 50.0
    assert detail.presentation["player_heatmap"]["has_points"] is True
    assert detail.presentation["player_heatmap"]["players"][0]["timeline"][0]["time_s"] == 0.0
    assert detail.presentation["player_heatmap"]["players"][0]["timeline"][-1]["time_s"] == 0.36
    assert detail.presentation["player_heatmap"]["players"][0]["timeline"][0]["x"] == 9.375
    assert detail.presentation["player_heatmap"]["players"][0]["timeline"][0]["y"] == 61.111
    assert detail.presentation["player_heatmap"]["players"][1]["timeline"] == []
    assert all(layer["disabled"] and not layer["enabled"] for layer in detail.presentation["layers"])
    assert resolve_video_path(tmp_path / "runs", "run_a", variant="raw_replay") == raw_replay.resolve()
    assert resolve_video_path(tmp_path / "runs", "run_a", variant="ai_replay") == ai_replay.resolve()


def test_overlay_window_uses_process_cache(tmp_path: Path, monkeypatch) -> None:
    run_dir = tmp_path / "runs" / "run_a"
    _write_json(run_dir / "video_manifest.json", {"path": str(tmp_path / "match.mp4"), "fps": 25.0})
    _write_jsonl(
        run_dir / "observations" / "frame_observations.jsonl",
        [
            {
                "frame_index": 7,
                "timestamp_s": 0.28,
                "shuttle_denoised": {"xy": [320, 180], "visible": True, "confidence": 0.9},
                "court": {
                    "source": "solo_adapter",
                    "corners": [[0, 0], [640, 0], [640, 360], [0, 360]],
                    "net": [[320, 0], [320, 360]],
                },
                "features": {
                    "pose_coco17_smoothed": {
                        "image_shape": [360, 640],
                        "instances": [_pose_instance("top")],
                    }
                },
            },
            {
                "frame_index": 80,
                "timestamp_s": 3.2,
                "shuttle": {"xy": [100, 120], "visible": True, "confidence": 0.7},
                "features": {
                    "pose_coco17_interpolated": {
                        "image_shape": [360, 640],
                        "instances": [_pose_instance("bottom")],
                    }
                },
            },
        ],
    )
    _write_jsonl(
        run_dir / "events" / "event_proposals.jsonl",
        [
            {"event_id": "hit_0001", "event_type": "hit_candidate", "frame_index": 7, "xy": [320, 180]},
            {"event_id": "hit_0002", "event_type": "hit_candidate", "frame_index": 80, "xy": [100, 120]},
            {"event_id": "ignore_0001", "event_type": "rally_boundary", "frame_index": 8},
        ],
    )
    run_reader_module._OVERLAY_CACHE.clear()
    original_read_jsonl_rows = run_reader_module._read_jsonl_rows
    read_counts = {"frame": 0, "event": 0}

    def counted_read_jsonl_rows(path: Path) -> list[dict]:
        if path.name == "frame_observations.jsonl":
            read_counts["frame"] += 1
        if path.name == "event_proposals.jsonl":
            read_counts["event"] += 1
        return original_read_jsonl_rows(path)

    monkeypatch.setattr(run_reader_module, "_read_jsonl_rows", counted_read_jsonl_rows)
    reader = RunReader(tmp_path / "runs")

    first = reader.read_overlay_window("run_a", 0, 10)
    second = reader.read_overlay_window("run_a", 70, 90)

    assert read_counts == {"frame": 1, "event": 1}
    assert [row["frame_index"] for row in first["shuttle_observations"]] == [7]
    assert [row["frame_index"] for row in first["pose_observations"]] == [7]
    assert [row["frame_index"] for row in first["court_observations"]] == [7]
    assert [row["frame_index"] for row in first["event_proposals"]] == [7]
    assert first["court"]["source"] == "solo_adapter"
    assert [row["frame_index"] for row in second["shuttle_observations"]] == [80]
    assert [row["frame_index"] for row in second["pose_observations"]] == [80]
    assert second["court_observations"] == []
    assert [row["frame_index"] for row in second["event_proposals"]] == [80]


def test_overlay_cache_evicts_oldest_entry_when_limit_is_exceeded(tmp_path: Path) -> None:
    run_reader_module._OVERLAY_CACHE.clear()
    reader = RunReader(tmp_path / "runs")
    run_ids = [
        f"run_{index}"
        for index in range(run_reader_module.MAX_OVERLAY_CACHE_ENTRIES + 1)
    ]

    for index, run_id in enumerate(run_ids):
        run_dir = tmp_path / "runs" / run_id
        _write_json(run_dir / "video_manifest.json", {"path": str(tmp_path / f"{run_id}.mp4"), "fps": 25.0})
        _write_jsonl(
            run_dir / "observations" / "frame_observations.jsonl",
            [
                {
                    "frame_index": index,
                    "timestamp_s": index / 25.0,
                    "shuttle": {"xy": [10 + index, 20 + index], "visible": True},
                }
            ],
        )
        reader.read_overlay_window(run_id, 0, 100)

    cache_paths = [Path(key[0]) for key in run_reader_module._OVERLAY_CACHE]

    assert len(run_reader_module._OVERLAY_CACHE) == run_reader_module.MAX_OVERLAY_CACHE_ENTRIES
    assert not any("run_0" in path.parts for path in cache_paths)
    assert any(run_ids[-1] in path.parts for path in cache_paths)


def test_overlay_cache_has_lock_and_supports_concurrent_reads(tmp_path: Path) -> None:
    run_reader_module._OVERLAY_CACHE.clear()
    assert hasattr(run_reader_module, "_OVERLAY_CACHE_LOCK")

    run_dir = tmp_path / "runs" / "run_a"
    _write_json(run_dir / "video_manifest.json", {"path": str(tmp_path / "match.mp4"), "fps": 25.0})
    _write_jsonl(
        run_dir / "observations" / "frame_observations.jsonl",
        [
            {
                "frame_index": index,
                "timestamp_s": index / 25.0,
                "shuttle": {"xy": [10 + index, 20 + index], "visible": True},
            }
            for index in range(12)
        ],
    )
    reader = RunReader(tmp_path / "runs")
    results: list[list[int]] = []

    def read_window(start_frame: int) -> None:
        payload = reader.read_overlay_window("run_a", start_frame, start_frame + 2)
        results.append([row["frame_index"] for row in payload["shuttle_observations"]])

    threads = [threading.Thread(target=read_window, args=(index,)) for index in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(results) == 4
    assert len(run_reader_module._OVERLAY_CACHE) <= run_reader_module.MAX_OVERLAY_CACHE_ENTRIES


def test_resolve_video_path_rejects_non_video_path(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "bad_run"
    text_path = run_dir / "notes.txt"
    text_path.parent.mkdir(parents=True, exist_ok=True)
    text_path.write_text("not video", encoding="utf-8")
    _write_json(run_dir / "video_manifest.json", {"path": str(text_path)})

    with pytest.raises(FileNotFoundError, match="unsupported video extension"):
        resolve_video_path(tmp_path / "runs", "bad_run", allowed_media_roots=[tmp_path / "runs"])


def test_resolve_video_path_rejects_video_outside_allowed_roots(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "bad_run"
    outside_video = tmp_path / "outside.mp4"
    outside_video.write_bytes(b"fake mp4")
    _write_json(run_dir / "video_manifest.json", {"path": str(outside_video)})

    with pytest.raises(FileNotFoundError, match="outside allowed media roots"):
        resolve_video_path(tmp_path / "runs", "bad_run", allowed_media_roots=[tmp_path / "runs"])

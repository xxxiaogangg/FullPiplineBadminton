from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from fastapi.testclient import TestClient

from badminton_platform.ui.app import create_app
from badminton_platform.ui.services.run_reader import RunReader


def _pose_instance(role: str) -> dict:
    return {
        "role": role,
        "bbox": [100.0, 40.0, 200.0, 280.0],
        "keypoints": [[100.0 + index, 40.0 + index] for index in range(17)],
        "scores": [0.8] * 17,
        "confidence": 0.8,
    }


def _adapter_court() -> dict:
    court_info = [
        [100.0, 100.0],
        [540.0, 100.0],
        [130.0, 180.0],
        [510.0, 180.0],
        [160.0, 320.0],
        [480.0, 320.0],
    ]
    return {
        "schema": "solo_reference_v0",
        "source": "solo_reference_v0",
        "court_info": court_info,
        "net_info": [
            [140.0, 170.0],
            [500.0, 170.0],
            [145.0, 190.0],
            [495.0, 190.0],
        ],
        "grid_points": _court_grid_points(court_info),
        "image_shape": [360, 640],
    }


def _court_grid_points(court_info: list[list[float]]) -> list[list[float]]:
    top_left, top_right, mid_left, mid_right, bottom_left, bottom_right = court_info
    rows = [
        (top_left, top_right),
        (_lerp_point(top_left, mid_left, 1 / 3), _lerp_point(top_right, mid_right, 1 / 3)),
        (_lerp_point(top_left, mid_left, 2 / 3), _lerp_point(top_right, mid_right, 2 / 3)),
        (mid_left, mid_right),
        (_lerp_point(mid_left, bottom_left, 1 / 3), _lerp_point(mid_right, bottom_right, 1 / 3)),
        (_lerp_point(mid_left, bottom_left, 2 / 3), _lerp_point(mid_right, bottom_right, 2 / 3)),
        (bottom_left, bottom_right),
    ]
    return [_lerp_point(left, right, ratio) for left, right in rows for ratio in (0.0, 0.25, 0.5, 0.75, 1.0)]


def _lerp_point(left: list[float], right: list[float], ratio: float) -> list[float]:
    return [left[0] + (right[0] - left[0]) * ratio, left[1] + (right[1] - left[1]) * ratio]


def _seed_run(runs_dir: Path, *, include_court: bool = True, include_replay: bool = False) -> None:
    run_dir = runs_dir / "sample_run"
    video_path = runs_dir / "sample.mp4"
    video_path.parent.mkdir(parents=True, exist_ok=True)
    video_path.write_bytes(b"fake mp4")
    (run_dir / "shots").mkdir(parents=True)
    (run_dir / "qa").mkdir()
    (run_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "run_id": "sample_run",
                "status": "ok",
                "ui": {
                    "session_id": "SESSION-2026-0516-A",
                    "venue": "中心场地",
                    "players": {
                        "top": {"name": "Solo", "number": "A01", "hand": "右手", "event_type": "男单"},
                        "bottom": {"name": "Haoge", "number": "B02", "hand": "左手", "event_type": "男单"},
                    },
                    "match_score": {"p1": 11, "p2": 8, "games": "第 1 局"},
                },
                "stages": [{"name": "video_adapter", "status": "ok"}],
            }
        )
        + "\n"
    )
    (run_dir / "video_manifest.json").write_text(
        json.dumps(
            {"video_id": "v1", "path": str(video_path), "fps": 25.0, "width": 640, "height": 360}
        )
        + "\n"
    )
    (run_dir / "cache_index.json").write_text(json.dumps({"entries": []}) + "\n")
    (run_dir / "observations").mkdir()
    (run_dir / "observations" / "frame_observations.jsonl").write_text(
        "".join(
            json.dumps(row) + "\n"
            for row in [
                {
                    "frame_index": 7,
                    "timestamp_s": 0.28,
                    "status": "ok",
                    "shuttle": {"xy": [320, 180], "visible": True, "confidence": 0.9},
                    "shuttle_denoised": {"xy": [321, 181], "visible": True, "confidence": 0.91},
                    **(
                        {
                            "court": _adapter_court()
                        }
                        if include_court
                        else {}
                    ),
                    "features": {
                        "pose_coco17_smoothed": {
                            "schema": "coco17",
                            "image_shape": [360, 640],
                            "instances": [_pose_instance("top"), _pose_instance("bottom")],
                        }
                    },
                },
                {
                    "frame_index": 80,
                    "timestamp_s": 3.2,
                    "status": "ok",
                    "shuttle": {"xy": [100, 120], "visible": True, "confidence": 0.7},
                    "features": {
                        "pose_coco17_interpolated": {
                            "schema": "coco17",
                            "image_shape": [360, 640],
                            "instances": [_pose_instance("bottom")],
                        }
                    },
                },
            ]
        )
    )
    (run_dir / "events").mkdir()
    (run_dir / "events" / "event_proposals.jsonl").write_text(
        "".join(
            json.dumps(row) + "\n"
            for row in [
                {
                    "event_id": "hit_0001",
                    "event_type": "hit_candidate",
                    "frame_index": 7,
                    "confidence": 0.82,
                    "xy": [321, 181],
                },
                {
                    "event_id": "hit_0002",
                    "event_type": "hit_candidate",
                    "frame_index": 80,
                    "confidence": 0.74,
                    "metadata": {"xy": [100, 120]},
                },
                {"event_id": "ignore_0001", "event_type": "rally_boundary", "frame_index": 8},
            ]
        )
    )
    (run_dir / "qa" / "quality_report.json").write_text(
        json.dumps({"status": "ok", "metrics": {"shot_count": 1}}) + "\n"
    )
    (run_dir / "shots" / "shot_records.jsonl").write_text(
        json.dumps(
            {
                "shot_id": "shot_001",
                "hit_frame": 7,
                "hitter": {"role": "bottom", "confidence": 0.9},
                "status": "selected",
            }
        )
        + "\n"
    )
    (run_dir / "shots" / "action_predictions.jsonl").write_text(
        json.dumps(
            {
                "shot_id": "shot_001",
                "status": "ok",
                "metadata": {"hitter_role": "top"},
                "topk": [{"label": "drop", "score": 0.6}],
                "eval": {"gold_major": "clear", "gold_minor": "overhead_clear"},
            }
        )
        + "\n"
    )
    if include_replay:
        analysis_dir = run_dir / "analysis"
        analysis_dir.mkdir()
        (analysis_dir / "raw_replay.mp4").write_bytes(b"raw replay")
        (analysis_dir / "ai_replay.mp4").write_bytes(b"ai replay")
        (analysis_dir / "replay_manifest.json").write_text(
            json.dumps(
                {
                    "schema": "badminton_ui_replay_v1",
                    "raw_replay": {"path": "analysis/raw_replay.mp4"},
                    "ai_replay": {"path": "analysis/ai_replay.mp4"},
                    "fps": 25.0,
                    "width": 640,
                    "height": 360,
                    "duration_s": 0.16,
                    "frame_count": 4,
                    "segments": [
                        {
                            "index": 1,
                            "label": "Rally 1",
                            "global_start_frame": 7,
                            "global_end_frame": 10,
                            "local_start_frame": 0,
                            "local_end_frame": 3,
                            "local_start_s": 0.0,
                            "local_end_s": 0.16,
                        }
                    ],
                }
            )
            + "\n"
        )


def test_runs_pages_and_status(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    _seed_run(runs_dir)
    client = TestClient(create_app(default_runs_dir=runs_dir))

    list_response = client.get("/runs")
    assert list_response.status_code == 200
    assert "sample_run" in list_response.text

    detail_response = client.get("/runs/sample_run")
    assert detail_response.status_code == 200
    assert "shot_001" in detail_response.text
    assert "技战术系统" in detail_response.text
    assert "SESSION-2026-0516-A" in detail_response.text
    assert "中心场地" in detail_response.text
    assert "Solo" in detail_response.text
    assert "Haoge" in detail_response.text
    assert "击球流" in detail_response.text
    assert "落点热区" in detail_response.text
    assert "运动员热力" in detail_response.text
    assert "技术分布" in detail_response.text
    assert "回合时间轴" in detail_response.text
    assert "吊球" in detail_response.text
    assert "聚合 吊球" in detail_response.text
    assert "24类 drop" in detail_response.text
    assert "识别详情" in detail_response.text
    assert "drop 60%" in detail_response.text
    assert "<dt>标注</dt><dd>overhead_clear / clear</dd>" in detail_response.text
    assert 'id="settings-toggle"' in detail_response.text
    assert 'id="settings-popover"' in detail_response.text
    assert 'class="settings-status-grid"' in detail_response.text
    assert 'class="settings-layer-grid"' in detail_response.text
    assert 'class="stability-strip"' not in detail_response.text
    assert 'class="layer-panel"' not in detail_response.text
    assert "solo_reference_v0" in detail_response.text
    assert "已标定" in detail_response.text
    assert "denoised" in detail_response.text
    assert "smoothed" in detail_response.text
    assert "击球候选" in detail_response.text
    assert 'id="ai-video"' in detail_response.text
    assert 'id="raw-video"' in detail_response.text
    assert 'data-video-mode="raw"' in detail_response.text
    assert 'data-video-mode="overlay"' in detail_response.text
    assert 'data-video-mode="compare"' in detail_response.text
    assert 'data-hit-frame="7"' in detail_response.text
    assert 'data-seek-time="0.28"' in detail_response.text
    assert 'data-hitter-role="top"' in detail_response.text
    assert 'data-shot-empty' in detail_response.text
    assert 'class="shot-card shot-row is-current"' not in detail_response.text
    assert 'id="metric-speed">--</span>' in detail_response.text
    shot_article_start = detail_response.text.index('class="shot-card shot-row"')
    shot_article_start = detail_response.text.rfind("<article", 0, shot_article_start)
    shot_article_open = detail_response.text[
        shot_article_start : detail_response.text.index(">", shot_article_start)
    ]
    assert "hidden" in shot_article_open
    assert 'aria-hidden="true"' in shot_article_open
    assert 'data-shot-speed=' in shot_article_open
    assert 'data-shot-confidence=' in shot_article_open
    assert 'data-landing-point' in detail_response.text
    assert "轨迹估算/击球后可见点 + 场地映射" in detail_response.text
    assert "未映射 0" in detail_response.text
    assert 'data-player-center="top"' in detail_response.text
    assert 'data-player-center="bottom"' in detail_response.text
    assert 'data-shuttle-observation-tolerance-frames="1"' in detail_response.text
    assert "data-playback-segments=" in detail_response.text
    assert "overlay-data?runs_dir=" in detail_response.text
    assert 'data-overlay-window-before-frames="60"' in detail_response.text
    assert 'data-overlay-window-after-frames="60"' in detail_response.text
    assert 'data-shuttle-trail-window-frames="18"' in detail_response.text
    assert 'data-layer-toggle="court"' in detail_response.text
    assert 'data-layer-toggle="lines"' in detail_response.text
    assert 'data-layer-toggle="skeleton"' in detail_response.text
    assert 'data-layer-toggle="trail"' in detail_response.text
    assert 'data-layer-toggle="hit"' in detail_response.text
    assert 'data-layer-toggle="landing"' in detail_response.text
    assert 'id="shuttle-observations"' not in detail_response.text
    assert 'id="pose-observations"' not in detail_response.text
    assert 'data-overlay-toggle="shuttle"' not in detail_response.text

    status_response = client.get("/runs/sample_run/status")
    assert status_response.status_code == 200
    assert status_response.json()["run_id"] == "sample_run"

    overlay_response = client.get("/runs/sample_run/overlay-data?start_frame=0&end_frame=10")
    assert overlay_response.status_code == 200
    overlay_payload = overlay_response.json()
    assert [row["frame_index"] for row in overlay_payload["shuttle_observations"]] == [7]
    assert [row["frame_index"] for row in overlay_payload["pose_observations"]] == [7]
    assert [row["frame_index"] for row in overlay_payload["court_observations"]] == [7]
    assert [row["frame_index"] for row in overlay_payload["event_proposals"]] == [7]
    assert overlay_payload["court"]["source"] == "solo_reference_v0"
    assert len(overlay_payload["court"]["corners"]) == 4
    assert len(overlay_payload["court"]["net"]) == 2
    assert len(overlay_payload["court"]["grid_points"]) == 35
    assert len(overlay_payload["court"]["grid_lines"]) == 12
    assert overlay_payload["event_proposals"][0]["event_type"] == "hit_candidate"
    assert overlay_payload["pose_observations"][0]["instances"][0]["role"] == "top"
    assert overlay_payload["landing_events"][0]["source"] == "shuttle_fallback"
    assert overlay_payload["landing_events"][0]["shot_id"] == "shot_001"
    assert overlay_payload["landing_events"][0]["x"] == 321.0
    assert overlay_payload["landing_events"][0]["y"] == 181.0

    later_overlay_response = client.get("/runs/sample_run/overlay-data?start_frame=70&end_frame=90")
    assert later_overlay_response.status_code == 200
    later_overlay_payload = later_overlay_response.json()
    assert [row["frame_index"] for row in later_overlay_payload["shuttle_observations"]] == [80]
    assert [row["frame_index"] for row in later_overlay_payload["pose_observations"]] == [80]
    assert later_overlay_payload["court_observations"] == []
    assert [row["frame_index"] for row in later_overlay_payload["event_proposals"]] == [80]
    assert later_overlay_payload["event_proposals"][0]["x"] == 100.0
    assert later_overlay_payload["event_proposals"][0]["y"] == 120.0
    assert later_overlay_payload["landing_events"] == []


def test_run_detail_marks_missing_court_as_uncalibrated(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    _seed_run(runs_dir, include_court=False)
    client = TestClient(create_app(default_runs_dir=runs_dir))

    response = client.get("/runs/sample_run")

    assert response.status_code == 200
    assert "未标定" in response.text
    court_button_start = response.text.index('data-layer-toggle="court"')
    court_button = response.text[court_button_start : court_button_start + 260]
    assert 'aria-pressed="false"' in court_button
    assert "disabled" in court_button


def test_run_detail_uses_replay_manifest_and_disables_runtime_layers(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    _seed_run(runs_dir, include_replay=True)
    run_dir = runs_dir / "sample_run"
    with (run_dir / "shots" / "shot_records.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "shot_id": "shot_002",
                    "hit_frame": 80,
                    "hitter": {"role": "bottom", "confidence": 0.8},
                    "status": "selected",
                }
            )
            + "\n"
        )
    with (run_dir / "shots" / "action_predictions.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "shot_id": "shot_002",
                    "status": "ok",
                    "metadata": {"hitter_role": "bottom"},
                    "topk": [{"label": "smash", "score": 0.7}],
                }
            )
            + "\n"
        )
    client = TestClient(create_app(default_runs_dir=runs_dir))

    response = client.get("/runs/sample_run")

    assert response.status_code == 200
    assert 'data-replay-mode="true"' in response.text
    assert 'data-overlay-endpoint=""' in response.text
    assert "/overlay-data" not in response.text
    assert "variant=raw_replay" in response.text
    assert "variant=ai_replay" in response.text
    assert "shot_001" in response.text
    assert "shot_002" not in response.text
    assert "hit_0002" not in response.text
    assert 'data-seek-time="3.2"' not in response.text
    assert 'data-seek-time="0.0"' in response.text
    court_button_start = response.text.index('data-layer-toggle="court"')
    court_button = response.text[court_button_start : court_button_start + 260]
    assert 'aria-pressed="false"' in court_button
    assert "disabled" in court_button

    raw_response = client.get("/runs/sample_run/video?variant=raw_replay")
    assert raw_response.status_code == 200
    assert raw_response.content == b"raw replay"

    ai_response = client.get("/runs/sample_run/video?variant=ai_replay")
    assert ai_response.status_code == 200
    assert ai_response.content == b"ai replay"


def test_replay_video_route_rejects_unsafe_manifest_path(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    _seed_run(runs_dir, include_replay=True)
    manifest_path = runs_dir / "sample_run" / "analysis" / "replay_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["raw_replay"]["path"] = "../escape.mp4"
    manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    client = TestClient(create_app(default_runs_dir=runs_dir))

    response = client.get("/runs/sample_run/video?variant=raw_replay")

    assert response.status_code == 404
    assert "outside run dir" in response.json()["detail"]


def test_overlay_data_endpoint_uses_lightweight_reader(tmp_path: Path, monkeypatch) -> None:
    runs_dir = tmp_path / "runs"
    _seed_run(runs_dir)

    def fail_read_run(self, run_id: str):
        raise AssertionError("overlay endpoint should not build full RunDetail")

    monkeypatch.setattr(RunReader, "read_run", fail_read_run)
    client = TestClient(create_app(default_runs_dir=runs_dir))

    response = client.get("/runs/sample_run/overlay-data?start_frame=70&end_frame=90")

    assert response.status_code == 200
    payload = response.json()
    assert [row["frame_index"] for row in payload["shuttle_observations"]] == [80]
    assert [row["frame_index"] for row in payload["pose_observations"]] == [80]
    assert [row["frame_index"] for row in payload["event_proposals"]] == [80]


def test_run_video_route_serves_file_and_reports_missing(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    _seed_run(runs_dir)
    client = TestClient(create_app(default_runs_dir=runs_dir))

    response = client.get("/runs/sample_run/video")

    assert response.status_code == 200
    assert response.content == b"fake mp4"

    (runs_dir / "sample.mp4").unlink()
    missing_response = client.get("/runs/sample_run/video")

    assert missing_response.status_code == 404
    assert "video file not found" in missing_response.json()["detail"]


def test_run_video_route_rejects_non_video_local_file(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    _seed_run(runs_dir)
    run_dir = runs_dir / "sample_run"
    (run_dir / "video_manifest.json").write_text(
        json.dumps({"video_id": "v1", "path": "/etc/passwd", "fps": 25.0, "width": 640, "height": 360})
        + "\n"
    )
    client = TestClient(create_app(default_runs_dir=runs_dir))

    response = client.get("/runs/sample_run/video")

    assert response.status_code == 404
    assert "unsupported video extension" in response.json()["detail"]


def test_create_run_uses_task_launcher(tmp_path: Path) -> None:
    client = TestClient(create_app(default_runs_dir=tmp_path / "unused"))
    runs_dir = tmp_path / "runs"
    video_path = tmp_path / "match.mp4"
    video_path.write_bytes(b"fake mp4")

    response = client.post(
        "/runs",
        data={"video_path": str(video_path), "config_path": "", "runs_dir": str(runs_dir)},
        follow_redirects=False,
    )

    assert response.status_code == 303
    run_dirs = list(runs_dir.iterdir())
    assert run_dirs
    manifest = json.loads((run_dirs[0] / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "ok"
    assert manifest["artifacts"]["frame_observations"]["path"] == "observations/frame_observations.jsonl"

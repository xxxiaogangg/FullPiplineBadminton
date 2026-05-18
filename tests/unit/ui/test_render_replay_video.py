from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _load_script_module():
    root = Path(__file__).resolve().parents[3]
    script = root / "scripts" / "render_replay_video.py"
    spec = importlib.util.spec_from_file_location("render_replay_video", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_replay_manifest_records_local_and_global_mapping() -> None:
    module = _load_script_module()
    segment = module._manifest_segment(
        {
            "index": 1,
            "label": "Rally 1",
            "start_frame": 100,
            "end_frame": 109,
            "start_s": 4.0,
            "end_s": 4.4,
        },
        local_start_frame=0,
        local_end_frame=9,
        fps=25.0,
    )

    manifest = module.build_replay_manifest(
        fps=25.0,
        width=640,
        height=360,
        frame_count=10,
        segments=[segment],
    )

    assert manifest["raw_replay"]["path"] == "analysis/raw_replay.mp4"
    assert manifest["ai_replay"]["path"] == "analysis/ai_replay.mp4"
    assert manifest["duration_s"] == 0.4
    assert manifest["segments"][0]["global_start_frame"] == 100
    assert manifest["segments"][0]["local_end_s"] == 0.4


def test_clip_for_frame_maps_global_frames_to_manifest_clip() -> None:
    module = _load_script_module()
    clips = [
        module.TrackNetClip(Path("clip_a.mp4"), start_frame=100, end_frame=109, fps=25.0, metadata={}),
        module.TrackNetClip(Path("clip_b.mp4"), start_frame=200, end_frame=209, fps=25.0, metadata={}),
    ]

    assert module._clip_for_frame(clips, 99) is None
    assert module._clip_for_frame(clips, 100).file == Path("clip_a.mp4")
    assert module._clip_for_frame(clips, 205).file == Path("clip_b.mp4")
    assert module._clip_for_frame(clips, 210) is None


def test_config_clip_manifest_does_not_override_full_video_manifest_path(tmp_path: Path) -> None:
    module = _load_script_module()
    run_dir = tmp_path / "runs" / "run_full_video"
    run_dir.mkdir(parents=True)
    config_path = tmp_path / "demo.yaml"
    clip_manifest = tmp_path / "metadata.json"
    full_video = tmp_path / "match.mp4"
    clip_file = tmp_path / "clip_01.mp4"
    full_video.write_bytes(b"full video")
    clip_file.write_bytes(b"clip video")
    clip_manifest.write_text(
        json.dumps({"fps": 25.0, "clips": [{"file": str(clip_file), "start_frame": 100, "end_frame": 109}]}),
        encoding="utf-8",
    )
    config_path.write_text(
        f"pipeline:\n  clip_manifest: {clip_manifest}\n",
        encoding="utf-8",
    )
    (run_dir / "run_manifest.json").write_text(
        json.dumps({"config_path": str(config_path)}),
        encoding="utf-8",
    )
    (run_dir / "video_manifest.json").write_text(
        json.dumps({"path": str(full_video)}),
        encoding="utf-8",
    )

    video_manifest = json.loads((run_dir / "video_manifest.json").read_text(encoding="utf-8"))
    clips = module._load_run_clip_manifest(run_dir)
    assert clips
    assert module._clip_sources_for_video(full_video, clips) == []
    assert module._clip_sources_for_video(Path(video_manifest["path"]), clips) == []


def test_draw_shuttle_trail_does_not_connect_different_segments() -> None:
    module = _load_script_module()
    cv2 = _FakeCv2()
    shuttle_by_frame = {
        10: {"frame_index": 10, "x": 10, "y": 10, "visible": True, "trajectory_segment_id": 1},
        11: {"frame_index": 11, "x": 20, "y": 20, "visible": True, "trajectory_segment_id": 1},
        12: {"frame_index": 12, "x": 70, "y": 70, "visible": True, "trajectory_segment_id": 2},
        13: {"frame_index": 13, "x": 80, "y": 80, "visible": True, "trajectory_segment_id": 2},
    }

    module._draw_shuttle(cv2, object(), 13, 100, 100, shuttle_by_frame)

    assert cv2.lines == [
        ((10, 10), (20, 20), (76, 201, 242), 2),
        ((70, 70), (80, 80), (76, 201, 242), 2),
    ]


def test_shuttle_trajectory_metadata_is_preserved_for_replay_rows() -> None:
    module = _load_script_module()
    shuttle_rows = [
        {"frame_index": 1, "x": 10, "y": 10, "visible": True},
        {"frame_index": 2, "x": 20, "y": 20, "visible": True},
    ]
    frame_rows = [
        {
            "frame_index": 1,
            "shuttle": {"trajectory_segment_id": 7, "near_boundary": True, "offscreen_gap": False},
        },
        {
            "frame_index": 2,
            "features": {
                "solo_trajectory_event": {
                    "trajectory_segment_id": 8,
                    "segment_break_reason": "edge_offscreen_gap",
                }
            },
        },
    ]

    updated = module._with_shuttle_trajectory_metadata(shuttle_rows, frame_rows)

    assert updated[0]["trajectory_segment_id"] == 7
    assert updated[0]["near_boundary"] is True
    assert updated[1]["trajectory_segment_id"] == 8
    assert updated[1]["segment_break_reason"] == "edge_offscreen_gap"


class _FakeCv2:
    def __init__(self) -> None:
        self.lines = []
        self.circles = []

    def line(self, _frame, start, end, color, thickness) -> None:
        self.lines.append((start, end, color, thickness))

    def circle(self, _frame, center, radius, color, thickness) -> None:
        self.circles.append((center, radius, color, thickness))

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from badminton_platform.adapters.tracknet_v2 import TrackNetClip, load_clip_manifest
from badminton_platform.ui.services.artifact_reader import ArtifactReader
from badminton_platform.ui.services.run_reader import (
    _compress_pose_observations,
    _compress_shuttle_observations,
    _court_observations,
    _court_reference_payload,
    _landing_events,
    _normalize_hit_candidates,
    _playback_segments,
    _to_float,
    _to_int,
    resolve_video_path,
)

COCO17_LINKS = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)
HIT_MARKER_WINDOW_FRAMES = 4
LANDING_MARKER_WINDOW_FRAMES = 60


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render short raw/AI replay videos for the UI.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--runs-dir", required=True)
    parser.add_argument("--max-segments", type=int, default=10)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        manifest_path = render_replay(args.run_id, args.runs_dir, max_segments=args.max_segments)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(manifest_path)
    return 0


def render_replay(run_id: str, runs_dir: str | Path, *, max_segments: int = 10) -> Path:
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("opencv-python is required to render replay videos") from exc

    runs_dir_path = Path(runs_dir).expanduser()
    run_dir = runs_dir_path / run_id
    reader = ArtifactReader(run_dir)
    video_manifest = reader.read_json("video_manifest.json")
    if video_manifest.status != "ok" or not isinstance(video_manifest.data, dict):
        raise ValueError(f"video_manifest missing or invalid for run {run_id}")

    fps = _to_float(video_manifest.data.get("fps")) or 25.0
    frame_rows = _artifact_rows(reader.read_jsonl("observations/frame_observations.jsonl").data)
    event_rows = _artifact_rows(reader.read_jsonl("events/event_proposals.jsonl").data)
    shot_rows = _artifact_rows(reader.read_jsonl("shots/shot_records.jsonl").data)
    segments = _playback_segments(frame_rows, fps)[:max(1, max_segments)]
    if not segments:
        raise ValueError("no playback segments found in frame observations")

    video_path = resolve_video_path(runs_dir_path, run_id)
    frame_source = _ReplayFrameSource(
        cv2,
        video_path,
        _clip_sources_for_video(video_path, _load_run_clip_manifest(run_dir)),
    )
    width, height = frame_source.frame_size(video_manifest.data)
    if width <= 0 or height <= 0:
        raise ValueError("video width/height unavailable")

    analysis_dir = run_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    raw_path = analysis_dir / "raw_replay.mp4"
    ai_path = analysis_dir / "ai_replay.mp4"
    raw_work_path = analysis_dir / "raw_replay.work.mp4"
    ai_work_path = analysis_dir / "ai_replay.work.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    raw_writer = cv2.VideoWriter(str(raw_work_path), fourcc, fps, (width, height))
    ai_writer = cv2.VideoWriter(str(ai_work_path), fourcc, fps, (width, height))
    if not raw_writer.isOpened() or not ai_writer.isOpened():
        raise ValueError("failed to open replay video writers")

    shuttle_rows = _with_shuttle_trajectory_metadata(
        _compress_shuttle_observations(frame_rows, fps=fps),
        frame_rows,
    )
    pose_rows = _compress_pose_observations(frame_rows)
    court_reference_artifact = reader.read_json("analysis/court_reference.json")
    court_reference_payload = (
        _court_reference_payload(court_reference_artifact.data)
        if court_reference_artifact.status == "ok"
        else {}
    )
    court_rows = _court_observations(
        frame_rows,
        fps=fps,
        court_reference=court_reference_payload,
    )
    event_rows = _normalize_hit_candidates(event_rows, fps=fps)
    landing_events = _landing_events(shot_rows, shuttle_rows)
    shuttle_by_frame = _by_frame(shuttle_rows)
    pose_by_frame = _by_frame(pose_rows)
    court_by_frame = _by_frame(court_rows)
    event_by_frame = _events_by_frame(event_rows)
    court_reference = court_rows[0] if court_rows else {}

    local_frame = 0
    manifest_segments = []
    try:
        for segment in segments:
            start = int(segment["start_frame"])
            end = int(segment["end_frame"])
            local_start = local_frame
            for global_frame in range(start, end + 1):
                frame = frame_source.read(global_frame)
                raw_writer.write(frame)
                ai_frame = frame.copy()
                _draw_ai_layers(
                    cv2,
                    ai_frame,
                    global_frame,
                    width,
                    height,
                    shuttle_by_frame,
                    pose_by_frame,
                    court_by_frame,
                    court_reference,
                    event_by_frame,
                    landing_events,
                )
                ai_writer.write(ai_frame)
                local_frame += 1
            manifest_segments.append(
                _manifest_segment(
                    segment,
                    local_start_frame=local_start,
                    local_end_frame=local_frame - 1,
                    fps=fps,
                )
            )
    finally:
        frame_source.release()
        raw_writer.release()
        ai_writer.release()

    _transcode_browser_mp4(raw_work_path, raw_path)
    _transcode_browser_mp4(ai_work_path, ai_path)
    raw_work_path.unlink(missing_ok=True)
    ai_work_path.unlink(missing_ok=True)

    manifest = build_replay_manifest(
        fps=fps,
        width=width,
        height=height,
        frame_count=local_frame,
        segments=manifest_segments,
    )
    manifest_path = analysis_dir / "replay_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest_path


class _ReplayFrameSource:
    def __init__(self, cv2: Any, fallback_video_path: Path, clips: list[TrackNetClip]) -> None:
        self._cv2 = cv2
        self._fallback_video_path = fallback_video_path
        self._clips = clips
        self._fallback_capture: Any | None = None
        self._active_clip: TrackNetClip | None = None
        self._active_capture: Any | None = None
        if not self._clips:
            self._fallback_capture = self._open_capture(fallback_video_path)

    def frame_size(self, video_manifest: dict[str, Any]) -> tuple[int, int]:
        capture = self._capture_for_clip(self._clips[0]) if self._clips else self._fallback_capture
        width = int(capture.get(self._cv2.CAP_PROP_FRAME_WIDTH)) if capture is not None else 0
        height = int(capture.get(self._cv2.CAP_PROP_FRAME_HEIGHT)) if capture is not None else 0
        width = width or _to_int(video_manifest.get("width")) or 0
        height = height or _to_int(video_manifest.get("height")) or 0
        return width, height

    def read(self, global_frame: int) -> Any:
        if self._clips:
            clip = _clip_for_frame(self._clips, global_frame)
            if clip is None:
                raise ValueError(f"global frame {global_frame} is outside configured replay clips")
            capture = self._capture_for_clip(clip)
            capture.set(self._cv2.CAP_PROP_POS_FRAMES, global_frame - clip.start_frame)
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"failed to read clip frame {global_frame} from {clip.file}")
            return frame

        assert self._fallback_capture is not None
        self._fallback_capture.set(self._cv2.CAP_PROP_POS_FRAMES, global_frame)
        ok, frame = self._fallback_capture.read()
        if not ok:
            raise ValueError(f"failed to read video frame {global_frame}")
        return frame

    def release(self) -> None:
        if self._fallback_capture is not None:
            self._fallback_capture.release()
            self._fallback_capture = None
        if self._active_capture is not None:
            self._active_capture.release()
            self._active_capture = None
            self._active_clip = None

    def _capture_for_clip(self, clip: TrackNetClip) -> Any:
        if self._active_capture is not None and self._active_clip == clip:
            return self._active_capture
        if self._active_capture is not None:
            self._active_capture.release()
        self._active_clip = clip
        self._active_capture = self._open_capture(clip.file)
        return self._active_capture

    def _open_capture(self, path: Path) -> Any:
        capture = self._cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise ValueError(f"failed to open video: {path}")
        return capture


def _load_run_clip_manifest(run_dir: Path) -> list[TrackNetClip]:
    run_manifest_path = run_dir / "run_manifest.json"
    if not run_manifest_path.exists():
        return []
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    if not isinstance(run_manifest, dict):
        return []
    config_value = run_manifest.get("config_path")
    if not isinstance(config_value, str) or not config_value:
        return []
    config_path = _resolve_existing_path(config_value, base_paths=[Path.cwd(), ROOT, run_dir])
    if config_path is None:
        return []
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    pipeline = config.get("pipeline", config) if isinstance(config, dict) else {}
    if not isinstance(pipeline, dict):
        return []
    manifest_value = pipeline.get("clip_manifest")
    if not isinstance(manifest_value, str) or not manifest_value:
        return []
    manifest_path = _resolve_existing_path(manifest_value, base_paths=[config_path.parent, ROOT, Path.cwd()])
    return load_clip_manifest(manifest_path) if manifest_path is not None else []


def _clip_sources_for_video(video_path: Path, clips: list[TrackNetClip]) -> list[TrackNetClip]:
    if not clips or not any(_same_resolved_path(video_path, clip.file) for clip in clips):
        return []
    missing = [str(clip.file) for clip in clips if not clip.file.is_file()]
    if missing:
        raise FileNotFoundError(f"clip_manifest replay clips are missing: {', '.join(missing[:3])}")
    return clips


def _same_resolved_path(left: Path, right: Path) -> bool:
    return left.expanduser().resolve(strict=False) == right.expanduser().resolve(strict=False)


def _resolve_existing_path(value: str, *, base_paths: list[Path]) -> Path | None:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path if path.exists() else None
    for base_path in base_paths:
        candidate = (base_path / path).resolve(strict=False)
        if candidate.exists():
            return candidate
    return None


def _clip_for_frame(clips: list[TrackNetClip], global_frame: int) -> TrackNetClip | None:
    for clip in clips:
        end_frame = clip.end_frame if clip.end_frame is not None else global_frame
        if clip.start_frame <= global_frame <= end_frame:
            return clip
    return None


def build_replay_manifest(
    *,
    fps: float,
    width: int,
    height: int,
    frame_count: int,
    segments: list[dict[str, Any]],
) -> dict[str, Any]:
    duration_s = frame_count / fps if fps > 0 else 0.0
    return {
        "schema": "badminton_ui_replay_v1",
        "raw_replay": {"path": "analysis/raw_replay.mp4"},
        "ai_replay": {"path": "analysis/ai_replay.mp4"},
        "fps": fps,
        "width": width,
        "height": height,
        "duration_s": duration_s,
        "frame_count": frame_count,
        "segments": segments,
    }


def _manifest_segment(
    segment: dict[str, Any],
    *,
    local_start_frame: int,
    local_end_frame: int,
    fps: float,
) -> dict[str, Any]:
    return {
        "index": segment["index"],
        "label": segment.get("label", f"Rally {segment['index']}"),
        "global_start_frame": segment["start_frame"],
        "global_end_frame": segment["end_frame"],
        "global_start_s": segment["start_s"],
        "global_end_s": segment["end_s"],
        "local_start_frame": local_start_frame,
        "local_end_frame": local_end_frame,
        "local_start_s": local_start_frame / fps,
        "local_end_s": (local_end_frame + 1) / fps,
    }


def _artifact_rows(value: Any) -> list[dict[str, Any]]:
    return value if isinstance(value, list) else []


def _by_frame(rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    return {int(row["frame_index"]): row for row in rows if _to_int(row.get("frame_index")) is not None}


def _events_by_frame(rows: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    events: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        frame = _to_int(row.get("frame_index"))
        if frame is None:
            continue
        events.setdefault(frame, []).append(row)
    return events


def _draw_ai_layers(
    cv2: Any,
    frame: Any,
    global_frame: int,
    width: int,
    height: int,
    shuttle_by_frame: dict[int, dict[str, Any]],
    pose_by_frame: dict[int, dict[str, Any]],
    court_by_frame: dict[int, dict[str, Any]],
    court_reference: dict[str, Any],
    event_by_frame: dict[int, list[dict[str, Any]]],
    landing_events: list[dict[str, Any]],
) -> None:
    court = court_by_frame.get(global_frame) or court_reference
    _draw_court(cv2, frame, court, width, height)
    _draw_shuttle(cv2, frame, global_frame, width, height, shuttle_by_frame)
    _draw_pose(cv2, frame, global_frame, width, height, pose_by_frame)
    _draw_events(cv2, frame, global_frame, width, height, event_by_frame)
    _draw_landing(cv2, frame, global_frame, width, height, landing_events)


def _draw_court(cv2: Any, frame: Any, court: dict[str, Any], width: int, height: int) -> None:
    if not court:
        return
    for line in court.get("grid_lines", []):
        _draw_polyline(cv2, frame, line, width, height, (225, 208, 77), 1)
    corners = court.get("corners", [])
    if len(corners) >= 4:
        _draw_polyline(cv2, frame, [*corners[:4], corners[0]], width, height, (255, 255, 255), 2)
    net = court.get("net", [])
    if len(net) >= 2:
        _draw_polyline(cv2, frame, net[:2], width, height, (225, 208, 77), 2)


def _draw_shuttle(
    cv2: Any,
    frame: Any,
    global_frame: int,
    width: int,
    height: int,
    shuttle_by_frame: dict[int, dict[str, Any]],
) -> None:
    trail_points = []
    for frame_index in range(global_frame - 18, global_frame + 1):
        row = shuttle_by_frame.get(frame_index)
        point = _observation_point(row, width, height)
        if point:
            trail_points.append((point, _trajectory_segment_id(row)))
    for (start, start_segment), (end, end_segment) in zip(trail_points, trail_points[1:]):
        if start_segment is not None and end_segment is not None and start_segment != end_segment:
            continue
        cv2.line(frame, start, end, (76, 201, 242), 2)
    if trail_points:
        current_point = trail_points[-1][0]
        cv2.circle(frame, current_point, 5, (76, 201, 242), -1)
        cv2.circle(frame, current_point, 7, (20, 24, 31), 1)


def _draw_pose(
    cv2: Any,
    frame: Any,
    global_frame: int,
    width: int,
    height: int,
    pose_by_frame: dict[int, dict[str, Any]],
) -> None:
    pose = pose_by_frame.get(global_frame)
    if not pose:
        return
    shape = pose.get("image_shape") if isinstance(pose.get("image_shape"), list) else [height, width]
    source_size = (float(shape[1]), float(shape[0])) if len(shape) >= 2 else (float(width), float(height))
    for instance in pose.get("instances", []):
        color = (76, 201, 242) if instance.get("role") == "top" else (122, 93, 232)
        points = [_point(point, width, height, source_size=source_size) for point in instance.get("keypoints", [])]
        for start, end in COCO17_LINKS:
            if start < len(points) and end < len(points) and points[start] and points[end]:
                cv2.line(frame, points[start], points[end], color, 2)
        for point in points:
            if point:
                cv2.circle(frame, point, 3, color, -1)


def _draw_events(
    cv2: Any,
    frame: Any,
    global_frame: int,
    width: int,
    height: int,
    event_by_frame: dict[int, list[dict[str, Any]]],
) -> None:
    for frame_index in range(global_frame - HIT_MARKER_WINDOW_FRAMES, global_frame + HIT_MARKER_WINDOW_FRAMES + 1):
        age = abs(global_frame - frame_index)
        radius = max(7, 13 - age)
        thickness = 3 if age == 0 else 2
        for event in event_by_frame.get(frame_index, []):
            point = _point([event.get("x"), event.get("y")], width, height)
            if not point:
                continue
            x, y = point
            diamond = [(x, y - radius), (x + radius, y), (x, y + radius), (x - radius, y)]
            _draw_polyline(
                cv2,
                frame,
                [*diamond, diamond[0]],
                width,
                height,
                (225, 208, 77),
                thickness,
                already_pixels=True,
            )


def _draw_landing(
    cv2: Any,
    frame: Any,
    global_frame: int,
    width: int,
    height: int,
    landing_events: list[dict[str, Any]],
) -> None:
    event = _landing_event_for_frame(landing_events, global_frame)
    if event is None:
        return
    point = _pixel_point([event.get("x"), event.get("y")])
    if point is None:
        return
    cv2.circle(frame, point, 20, (225, 208, 77), 2)
    cv2.circle(frame, point, 28, (225, 208, 77), 1)


def _landing_event_for_frame(
    landing_events: list[dict[str, Any]],
    global_frame: int,
) -> dict[str, Any] | None:
    selected = None
    selected_frame = -1
    for event in landing_events:
        frame_index = _to_int(event.get("frame_index", event.get("hit_frame")))
        if frame_index is None or frame_index > global_frame:
            continue
        if global_frame - frame_index > LANDING_MARKER_WINDOW_FRAMES:
            continue
        if frame_index >= selected_frame:
            selected = event
            selected_frame = frame_index
    return selected


def _draw_polyline(
    cv2: Any,
    frame: Any,
    points: list[Any],
    width: int,
    height: int,
    color: tuple[int, int, int],
    thickness: int,
    *,
    already_pixels: bool = False,
) -> None:
    mapped = points if already_pixels else [_point(point, width, height) for point in points]
    mapped = [point for point in mapped if point]
    for start, end in zip(mapped, mapped[1:]):
        cv2.line(frame, start, end, color, thickness)


def _observation_point(row: dict[str, Any] | None, width: int, height: int) -> tuple[int, int] | None:
    if not row or not row.get("visible"):
        return None
    return _point([row.get("x"), row.get("y")], width, height)


def _pixel_point(value: Any) -> tuple[int, int] | None:
    if isinstance(value, dict):
        value = value.get("xy") or [value.get("x"), value.get("y")]
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    x = _to_float(value[0])
    y = _to_float(value[1])
    if x is None or y is None:
        return None
    return int(round(x)), int(round(y))


def _with_shuttle_trajectory_metadata(
    shuttle_rows: list[dict[str, Any]],
    frame_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    metadata_by_frame = {
        frame_index: metadata
        for frame_index, metadata in (
            (_to_int(row.get("frame_index")), _shuttle_trajectory_metadata(row)) for row in frame_rows
        )
        if frame_index is not None and metadata
    }
    updated = []
    for row in shuttle_rows:
        metadata = metadata_by_frame.get(row["frame_index"])
        updated.append({**row, **metadata} if metadata else row)
    return updated


def _shuttle_trajectory_metadata(row: dict[str, Any]) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    features = row.get("features") if isinstance(row.get("features"), dict) else {}
    for source in (row.get("shuttle"), features.get("solo_trajectory_event")):
        if not isinstance(source, dict):
            continue
        for key in (
            "trajectory_segment_id",
            "near_boundary",
            "offscreen_gap",
            "segment_break_reason",
            "filter_reason",
        ):
            if key in source:
                metadata[key] = source[key]
    return metadata


def _trajectory_segment_id(row: dict[str, Any] | None) -> int | None:
    if not row:
        return None
    return _to_int(row.get("trajectory_segment_id"))


def _point(
    value: Any,
    width: int,
    height: int,
    *,
    source_size: tuple[float, float] | None = None,
) -> tuple[int, int] | None:
    if isinstance(value, dict):
        value = value.get("xy") or [value.get("x"), value.get("y")]
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    x = _to_float(value[0])
    y = _to_float(value[1])
    if x is None or y is None:
        return None
    if abs(x) <= 1.5 and abs(y) <= 1.5:
        return int(round(x * width)), int(round(y * height))
    source_width, source_height = source_size or (float(width), float(height))
    if source_width <= 0 or source_height <= 0:
        return None
    return int(round((x / source_width) * width)), int(round((y / source_height) * height))


def _transcode_browser_mp4(source: Path, target: Path) -> None:
    target.unlink(missing_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(target),
    ]
    try:
        subprocess.run(command, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("ffmpeg with libx264 is required to write browser-compatible replay mp4") from exc


if __name__ == "__main__":
    raise SystemExit(main())

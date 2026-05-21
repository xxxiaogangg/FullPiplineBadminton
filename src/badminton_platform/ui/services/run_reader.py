from __future__ import annotations

import json
import math
import threading
from bisect import bisect_left, bisect_right
from collections import Counter, OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from badminton_platform.adapters.haoge_court_zones import (
    locate_court_payload_point,
    normalize_court_payload_point,
)
from badminton_platform.ui.services.artifact_reader import ArtifactReader, ArtifactReadResult


ARTIFACTS = {
    "run_manifest": "run_manifest.json",
    "video_manifest": "video_manifest.json",
    "cache_index": "cache_index.json",
    "frame_observations": "observations/frame_observations.jsonl",
    "court_reference": "analysis/court_reference.json",
    "event_proposals": "events/event_proposals.jsonl",
    "shot_records": "shots/shot_records.jsonl",
    "action_predictions": "shots/action_predictions.jsonl",
    "quality_report": "qa/quality_report.json",
    "replay_manifest": "analysis/replay_manifest.json",
}

ALLOWED_VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv"}
REPO_ROOT = Path(__file__).resolve().parents[4]
GROUP24_LABEL_REMAP_PATH = REPO_ROOT / "configs" / "action" / "ctrgcn_coco17" / "minor_label_remap_group24.json"
DEFAULT_MEDIA_ROOTS = (
    REPO_ROOT,
    Path("/home/gang/gang_study/Data/Badminton_data"),
    Path("/tmp"),
)
ROLE_PRESENTATION = {
    "top": {
        "player_id": "P1",
        "label": "己方",
        "default_name": "己方球员",
        "color": "#f2c94c",
    },
    "bottom": {
        "player_id": "P2",
        "label": "对手",
        "default_name": "对手球员",
        "color": "#e85d7a",
    },
    "middle": {
        "player_id": "PX",
        "label": "未分配",
        "default_name": "未分配",
        "color": "#94a3b8",
    },
    "unknown": {
        "player_id": "--",
        "label": "未知",
        "default_name": "未知球员",
        "color": "#cbd5e1",
    },
}
TECH_CATEGORIES = [
    ("smash", "杀球", ("smash", "kill", "扣杀", "杀球")),
    ("clear", "高远", ("clear", "lob", "高远", "击高球", "高球")),
    ("drive", "抽球", ("drive", "flat", "平抽", "抽球")),
    ("hook", "勾球", ("hook", "勾球")),
    ("serve", "发球", ("serve", "service", "发球", "发高远球", "发网前球")),
    ("pounce", "扑球", ("pounce", "扑球")),
    ("block", "封网", ("block", "封网")),
    ("net", "网前搓", ("net_shot", "net-shot", "搓放网前球", "搓球", "放网")),
    ("lift", "推挑球", ("lift", "挑球", "推挑球", "推球")),
    ("drop", "吊球", ("drop", "吊球")),
    ("unknown", "其他", ()),
]
LAYER_BUTTONS = [
    {"id": "court", "icon": "CT", "label": "场地", "enabled": True},
    {"id": "lines", "icon": "LN", "label": "边线", "enabled": True},
    {"id": "skeleton", "icon": "SK", "label": "骨架", "enabled": True},
    {"id": "trail", "icon": "TR", "label": "球轨", "enabled": True},
    {"id": "hit", "icon": "HT", "label": "击球", "enabled": True},
    {"id": "landing", "icon": "LD", "label": "落点", "enabled": False},
]
OverlayCacheKey = tuple[
    str,
    int,
    int,
    str,
    int,
    int,
    str,
    int,
    int,
    str,
    int,
    int,
    Optional[float],
]
MAX_OVERLAY_CACHE_ENTRIES = 4
MAX_LANDING_HEAT_POINTS = 240
MAX_PLAYER_TIMELINE_POINTS = 240
MAX_PLAYER_HEAT_POINTS = 90
OPTIONAL_MISSING_ARTIFACTS = {"court_reference"}
_OVERLAY_CACHE: OrderedDict[OverlayCacheKey, "OverlayObservationCache"] = OrderedDict()
_OVERLAY_CACHE_LOCK = threading.Lock()


@dataclass(frozen=True)
class RunSummary:
    run_id: str
    path: Path
    has_manifest: bool
    status: str


@dataclass(frozen=True)
class OverlayObservationCache:
    shuttle_observations: list[dict[str, Any]]
    shuttle_frames: list[int]
    pose_observations: list[dict[str, Any]]
    pose_frames: list[int]
    court_observations: list[dict[str, Any]]
    court_frames: list[int]
    court_reference: dict[str, Any]
    event_proposals: list[dict[str, Any]]
    event_frames: list[int]
    landing_events: list[dict[str, Any]]
    landing_frames: list[int]


@dataclass
class RunDetail:
    run_id: str
    run_dir: Path
    artifacts: dict[str, ArtifactReadResult]
    stages: list[dict[str, Any]]
    artifact_rows: list[dict[str, str]]
    video: dict[str, Any]
    shots: list[dict[str, Any]]
    shuttle_observations: list[dict[str, Any]]
    pose_observations: list[dict[str, Any]]
    shuttle_observation_tolerance_frames: int
    quality_summary: dict[str, Any]
    json_summary: dict[str, Any]
    presentation: dict[str, Any]
    warnings: list[str]

    def status_payload(self) -> dict[str, Any]:
        manifest = self.artifacts["run_manifest"]
        if manifest.status == "ok" and isinstance(manifest.data, dict):
            payload = dict(manifest.data)
        else:
            payload = {
                "run_id": self.run_id,
                "status": manifest.status,
                "run_dir": str(self.run_dir),
            }
        payload.setdefault("run_id", self.run_id)
        payload.setdefault("run_dir", str(self.run_dir))
        payload["ui_artifacts"] = {
            name: {"path": str(result.path), "status": result.status, "error": result.error}
            for name, result in self.artifacts.items()
        }
        payload["ui_warnings"] = self.warnings
        return payload


class RunReader:
    def __init__(self, runs_dir: str | Path):
        self.runs_dir = Path(runs_dir).expanduser()

    def list_runs(self) -> list[RunSummary]:
        if not self.runs_dir.exists():
            return []

        runs: list[RunSummary] = []
        for path in sorted(self.runs_dir.iterdir(), reverse=True):
            if not path.is_dir():
                continue
            manifest_path = path / ARTIFACTS["run_manifest"]
            status = "missing_manifest"
            if manifest_path.exists():
                manifest = ArtifactReader(path).read_json(ARTIFACTS["run_manifest"])
                status = _manifest_status(manifest.data) if manifest.status == "ok" else manifest.status
            runs.append(
                RunSummary(
                    run_id=path.name,
                    path=path,
                    has_manifest=manifest_path.exists(),
                    status=status,
                )
            )
        return runs

    def read_run(self, run_id: str) -> RunDetail:
        run_dir = self.runs_dir / run_id
        reader = ArtifactReader(run_dir)
        artifacts = {
            name: (
                reader.read_jsonl(relative_path)
                if relative_path.endswith(".jsonl")
                else reader.read_json(relative_path)
            )
            for name, relative_path in ARTIFACTS.items()
        }
        warnings = _artifact_warnings(artifacts)
        video = _video_summary(artifacts["video_manifest"].data, run_dir)
        video["replay"] = _replay_summary(artifacts["replay_manifest"].data, run_dir)
        if video["replay"].get("available"):
            video["has_video"] = True
            video["error"] = ""
            for key in ("fps", "width", "height", "frame_count", "duration_s"):
                if video.get(key) is None and video["replay"].get(key) is not None:
                    video[key] = video["replay"][key]
        fps = video.get("fps") if video.get("has_video") else None
        shots = _join_shots(
            artifacts["shot_records"].data if artifacts["shot_records"].status == "ok" else [],
            artifacts["action_predictions"].data
            if artifacts["action_predictions"].status == "ok"
            else [],
            fps=fps,
        )
        frame_rows = (
            artifacts["frame_observations"].data
            if artifacts["frame_observations"].status == "ok"
            else []
        )
        court_reference = (
            _court_reference_payload(artifacts["court_reference"].data)
            if artifacts["court_reference"].status == "ok"
            else {}
        )
        shuttle_observations = _compress_shuttle_observations(
            frame_rows,
            fps=fps,
        )
        pose_observations = _compress_pose_observations(frame_rows)
        event_rows = (
            artifacts["event_proposals"].data
            if artifacts["event_proposals"].status == "ok"
            else []
        )
        quality_summary = _quality_summary(artifacts["quality_report"].data)
        presentation = _build_presentation(
            run_id=run_id,
            manifest=artifacts["run_manifest"].data,
            video_manifest=artifacts["video_manifest"].data,
            video=video,
            shots=shots,
            frame_rows=frame_rows,
            event_rows=event_rows,
            court_reference=court_reference,
            shuttle_observations=shuttle_observations,
            pose_observations=pose_observations,
            quality_summary=quality_summary,
        )
        return RunDetail(
            run_id=run_id,
            run_dir=run_dir,
            artifacts=artifacts,
            stages=_extract_stages(artifacts["run_manifest"].data),
            artifact_rows=_artifact_rows(artifacts),
            video=video,
            shots=shots,
            shuttle_observations=shuttle_observations,
            pose_observations=pose_observations,
            shuttle_observation_tolerance_frames=_shuttle_observation_tolerance_frames(
                artifacts["run_manifest"].data
            ),
            quality_summary=quality_summary,
            json_summary=_json_summary(artifacts),
            presentation=presentation,
            warnings=warnings,
        )

    def read_overlay_window(
        self,
        run_id: str,
        start_frame: int,
        end_frame: int,
    ) -> dict[str, Any]:
        run_dir = self.runs_dir / run_id
        reader = ArtifactReader(run_dir)
        video_manifest = reader.read_json(ARTIFACTS["video_manifest"])
        fps = None
        if video_manifest.status == "ok" and isinstance(video_manifest.data, dict):
            fps = _to_float(video_manifest.data.get("fps"))

        cache = _overlay_cache(run_dir, fps)
        return {
            "shuttle_observations": _observations_window(
                cache.shuttle_observations,
                cache.shuttle_frames,
                start_frame,
                end_frame,
            ),
            "pose_observations": _observations_window(
                cache.pose_observations,
                cache.pose_frames,
                start_frame,
                end_frame,
            ),
            "court": cache.court_reference,
            "court_observations": _observations_window(
                cache.court_observations,
                cache.court_frames,
                start_frame,
                end_frame,
            ),
            "event_proposals": _observations_window(
                cache.event_proposals,
                cache.event_frames,
                start_frame,
                end_frame,
            ),
            "landing_events": _observations_window(
                cache.landing_events,
                cache.landing_frames,
                start_frame,
                end_frame,
            ),
        }


def _manifest_status(manifest: Any) -> str:
    if isinstance(manifest, dict):
        return str(manifest.get("status") or manifest.get("state") or "unknown")
    return "invalid"


def _extract_stages(manifest: Any) -> list[dict[str, Any]]:
    if not isinstance(manifest, dict):
        return []
    stages = manifest.get("stages", [])
    if isinstance(stages, dict):
        return [
            {"name": name, **value} if isinstance(value, dict) else {"name": name, "status": value}
            for name, value in stages.items()
        ]
    if isinstance(stages, list):
        return [stage for stage in stages if isinstance(stage, dict)]
    return []


def _artifact_rows(artifacts: dict[str, ArtifactReadResult]) -> list[dict[str, str]]:
    return [
        {
            "name": name,
            "path": str(result.path),
            "status": result.status,
            "error": result.error or "",
        }
        for name, result in artifacts.items()
    ]


def _artifact_warnings(artifacts: dict[str, ArtifactReadResult]) -> list[str]:
    warnings: list[str] = []
    for name, result in artifacts.items():
        if result.status == "missing":
            if name in OPTIONAL_MISSING_ARTIFACTS:
                continue
            warnings.append(f"{name} missing: {result.path}")
        elif result.status == "invalid":
            warnings.append(f"{name} invalid: {result.error}")
    return warnings


def _overlay_cache(run_dir: Path, fps: float | None) -> OverlayObservationCache:
    frame_path = run_dir / ARTIFACTS["frame_observations"]
    event_path = run_dir / ARTIFACTS["event_proposals"]
    shot_path = run_dir / ARTIFACTS["shot_records"]
    court_reference_path = run_dir / ARTIFACTS["court_reference"]
    key = _overlay_cache_key(frame_path, event_path, shot_path, court_reference_path, fps)
    if key is None:
        return OverlayObservationCache([], [], [], [], [], [], {}, [], [], [], [])

    with _OVERLAY_CACHE_LOCK:
        cached = _OVERLAY_CACHE.get(key)
        if cached is not None:
            _OVERLAY_CACHE.move_to_end(key)
            return cached

    rows = _read_frame_rows(frame_path)
    event_rows = _read_jsonl_rows(event_path)
    shot_rows = _read_jsonl_rows(shot_path)
    court_reference = _read_court_reference(court_reference_path)
    shuttle_observations, shuttle_frames = _sort_observations_by_frame(
        _compress_shuttle_observations(rows, fps=fps)
    )
    pose_observations, pose_frames = _sort_observations_by_frame(
        _compress_pose_observations(rows)
    )
    court_observations, court_frames = _sort_observations_by_frame(
        _court_observations(rows, fps=fps, court_reference=court_reference)
    )
    event_proposals, event_frames = _sort_observations_by_frame(
        _normalize_hit_candidates(event_rows, fps=fps)
    )
    landing_events, landing_frames = _sort_observations_by_frame(
        _landing_events(shot_rows, shuttle_observations)
    )
    cached = OverlayObservationCache(
        shuttle_observations=shuttle_observations,
        shuttle_frames=shuttle_frames,
        pose_observations=pose_observations,
        pose_frames=pose_frames,
        court_observations=court_observations,
        court_frames=court_frames,
        court_reference=_court_reference(court_observations),
        event_proposals=event_proposals,
        event_frames=event_frames,
        landing_events=landing_events,
        landing_frames=landing_frames,
    )
    with _OVERLAY_CACHE_LOCK:
        existing = _OVERLAY_CACHE.get(key)
        if existing is not None:
            _OVERLAY_CACHE.move_to_end(key)
            return existing
        _prune_overlay_cache_unlocked(frame_path)
        _OVERLAY_CACHE[key] = cached
        _enforce_overlay_cache_limit_unlocked()
        return cached


def _overlay_cache_key(
    frame_path: Path,
    event_path: Path,
    shot_path: Path,
    court_reference_path: Path,
    fps: float | None,
) -> OverlayCacheKey | None:
    try:
        frame_stat = frame_path.stat()
    except OSError:
        return None
    try:
        event_stat = event_path.stat()
        event_mtime_ns = event_stat.st_mtime_ns
        event_size = event_stat.st_size
    except OSError:
        event_mtime_ns = 0
        event_size = 0
    try:
        shot_stat = shot_path.stat()
        shot_mtime_ns = shot_stat.st_mtime_ns
        shot_size = shot_stat.st_size
    except OSError:
        shot_mtime_ns = 0
        shot_size = 0
    try:
        court_stat = court_reference_path.stat()
        court_mtime_ns = court_stat.st_mtime_ns
        court_size = court_stat.st_size
    except OSError:
        court_mtime_ns = 0
        court_size = 0
    return (
        str(frame_path.resolve(strict=False)),
        frame_stat.st_mtime_ns,
        frame_stat.st_size,
        str(event_path.resolve(strict=False)),
        event_mtime_ns,
        event_size,
        str(shot_path.resolve(strict=False)),
        shot_mtime_ns,
        shot_size,
        str(court_reference_path.resolve(strict=False)),
        court_mtime_ns,
        court_size,
        fps,
    )


def _prune_overlay_cache_unlocked(path: Path) -> None:
    path_key = str(path.resolve(strict=False))
    for key in list(_OVERLAY_CACHE):
        if key[0] == path_key:
            _OVERLAY_CACHE.pop(key, None)


def _enforce_overlay_cache_limit_unlocked() -> None:
    while len(_OVERLAY_CACHE) > MAX_OVERLAY_CACHE_ENTRIES:
        _OVERLAY_CACHE.popitem(last=False)


def _read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                if not isinstance(row, dict):
                    continue
                rows.append(row)
    except (json.JSONDecodeError, OSError):
        return []
    return rows


def _read_frame_rows(path: Path) -> list[dict[str, Any]]:
    return _read_jsonl_rows(path)


def _read_court_reference(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return _court_reference_payload(data)


def _sort_observations_by_frame(
    observations: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[int]]:
    sorted_rows = sorted(
        (
            (frame_index, row)
            for row in observations
            if (frame_index := _to_int(row.get("frame_index"))) is not None
        ),
        key=lambda item: item[0],
    )
    return [row for _, row in sorted_rows], [frame_index for frame_index, _ in sorted_rows]


def _court_observations(
    rows: Any,
    *,
    fps: float | None = None,
    court_reference: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    if court_reference:
        return [_court_reference_observation(court_reference, fps=fps)]
    return _compress_court_observations(rows, fps=fps)


def _court_reference_observation(
    court_reference: dict[str, Any],
    *,
    fps: float | None = None,
) -> dict[str, Any]:
    frame_index = _to_int(court_reference.get("frame_index"))
    if frame_index is None:
        frame_index = _to_int(court_reference.get("frame")) or 0
    timestamp_s = _to_float(court_reference.get("timestamp_s"))
    if timestamp_s is None:
        timestamp_s = _frame_to_seconds(frame_index, fps) or 0.0
    row = dict(court_reference)
    row["frame_index"] = frame_index
    row["timestamp_s"] = timestamp_s
    return row


def _compress_court_observations(rows: Any, fps: float | None = None) -> list[dict[str, Any]]:
    observations = rows if isinstance(rows, list) else []
    compressed: list[dict[str, Any]] = []
    for row in observations:
        if not isinstance(row, dict):
            continue
        frame_index = _to_int(row.get("frame_index"))
        if frame_index is None:
            continue
        court = _court_payload(row)
        if not court:
            continue
        compressed.append(
            {
                "frame_index": frame_index,
                "timestamp_s": _to_float(row.get("timestamp_s"))
                or _frame_to_seconds(frame_index, fps)
                or 0.0,
                **court,
            }
        )
    return compressed


def _court_reference_payload(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {}
    for candidate in (data, data.get("court"), data.get("court_reference")):
        if not isinstance(candidate, dict):
            continue
        normalized = _normalize_court_payload(candidate)
        if _has_court_geometry(normalized):
            return normalized
    return {}


def _court_payload(row: dict[str, Any]) -> dict[str, Any]:
    features = _dict_or_empty(row.get("features"))
    court = row.get("court")
    if not isinstance(court, dict):
        court = features.get("court")
    if not isinstance(court, dict):
        court = features.get("court_reference")
    if not isinstance(court, dict):
        return {}
    return _normalize_court_payload(court)


def _has_court_geometry(court: dict[str, Any]) -> bool:
    return bool(
        court.get("court_info")
        or court.get("corners")
        or court.get("grid_points")
        or court.get("homography")
    )


def _normalize_court_payload(court: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(court)

    court_info = _normalize_points(court.get("court_info"))
    if court_info:
        normalized["court_info"] = court_info
        if len(court_info) >= 6:
            normalized.setdefault(
                "corners",
                [court_info[0], court_info[1], court_info[5], court_info[4]],
            )

    corners = _normalize_points(normalized.get("corners"))
    if corners:
        normalized["corners"] = corners
        if "court_info" not in normalized and len(corners) >= 4:
            normalized["court_info"] = _court_info_from_corners(corners)

    net_info = _normalize_points(court.get("net_info"))
    if net_info:
        normalized["net_info"] = net_info
        normalized.setdefault("net", _net_line_from_info(net_info))

    net = _normalize_line(normalized.get("net"))
    if net:
        normalized["net"] = net

    grid_points = _normalize_points(court.get("grid_points"))
    if grid_points:
        normalized["grid_points"] = grid_points
        normalized.setdefault("grid_lines", _grid_lines_from_points(grid_points))

    image_shape = _normalize_image_shape(court.get("image_shape"))
    if image_shape:
        normalized["image_shape"] = image_shape

    return normalized


def _court_info_from_corners(corners: list[list[float]]) -> list[list[float]]:
    top_left, top_right, bottom_right, bottom_left = corners[:4]
    mid_left = _average_point(top_left, bottom_left)
    mid_right = _average_point(top_right, bottom_right)
    return [top_left, top_right, mid_left, mid_right, bottom_left, bottom_right]


def _normalize_points(value: Any) -> list[list[float]]:
    points = value if isinstance(value, (list, tuple)) else []
    normalized: list[list[float]] = []
    for point in points:
        normalized_point = _normalize_point(point)
        if normalized_point is not None:
            normalized.append(normalized_point)
    return normalized


def _normalize_point(value: Any) -> list[float] | None:
    if isinstance(value, dict):
        x = _to_float(value.get("x"))
        y = _to_float(value.get("y"))
    elif isinstance(value, (list, tuple)) and len(value) >= 2:
        x = _to_float(value[0])
        y = _to_float(value[1])
    else:
        return None
    if x is None or y is None:
        return None
    return [x, y]


def _normalize_line(value: Any) -> list[list[float]]:
    if isinstance(value, (list, tuple)):
        if len(value) >= 4 and all(_to_float(item) is not None for item in value[:4]):
            return [[float(value[0]), float(value[1])], [float(value[2]), float(value[3])]]
        points = _normalize_points(value)
        if len(points) >= 2:
            return points[:2]
    if isinstance(value, dict):
        points = _normalize_points(value.get("points"))
        if len(points) >= 2:
            return points[:2]
        start = _normalize_point(value.get("start") or value.get("from") or value.get("p1"))
        end = _normalize_point(value.get("end") or value.get("to") or value.get("p2"))
        if start and end:
            return [start, end]
        x1 = _to_float(value.get("x1"))
        y1 = _to_float(value.get("y1"))
        x2 = _to_float(value.get("x2"))
        y2 = _to_float(value.get("y2"))
        if None not in {x1, y1, x2, y2}:
            return [[x1, y1], [x2, y2]]  # type: ignore[list-item]
    return []


def _net_line_from_info(net_info: list[list[float]]) -> list[list[float]]:
    if len(net_info) >= 4:
        return [
            _average_point(net_info[0], net_info[2]),
            _average_point(net_info[1], net_info[3]),
        ]
    if len(net_info) >= 2:
        return [net_info[0], net_info[1]]
    return []


def _average_point(left: list[float], right: list[float]) -> list[float]:
    return [(left[0] + right[0]) / 2, (left[1] + right[1]) / 2]


def _grid_lines_from_points(points: list[list[float]]) -> list[list[list[float]]]:
    if len(points) != 35:
        return []
    rows = [points[index : index + 5] for index in range(0, 35, 5)]
    columns = [[points[row * 5 + column] for row in range(7)] for column in range(5)]
    return rows + columns


def _court_reference(court_observations: list[dict[str, Any]]) -> dict[str, Any]:
    return dict(court_observations[0]) if court_observations else {}


def _normalize_hit_candidates(rows: Any, fps: float | None = None) -> list[dict[str, Any]]:
    proposals = rows if isinstance(rows, list) else []
    normalized: list[dict[str, Any]] = []
    for index, row in enumerate(proposals, start=1):
        if not isinstance(row, dict):
            continue
        event_type = str(row.get("event_type") or row.get("type") or "").lower()
        if event_type != "hit_candidate":
            continue
        frame_index = _to_int(row.get("frame_index"))
        if frame_index is None:
            continue
        metadata = _dict_or_empty(row.get("metadata"))
        normalized.append(
            {
                "event_id": _first_text(row.get("event_id"), row.get("id"), f"hit_candidate_{index:04d}"),
                "event_type": "hit_candidate",
                "frame_index": frame_index,
                "timestamp_s": _to_float(row.get("timestamp_s"))
                or _frame_to_seconds(frame_index, fps)
                or 0.0,
                "confidence": _to_float(row.get("confidence")) or _to_float(metadata.get("confidence")),
                "x": _event_coordinate(row, "x"),
                "y": _event_coordinate(row, "y"),
            }
        )
    return normalized


def _event_coordinate(row: dict[str, Any], axis: str) -> float | None:
    value = _to_float(row.get(axis))
    if value is not None:
        return value
    metadata = _dict_or_empty(row.get("metadata"))
    value = _to_float(metadata.get(axis))
    if value is not None:
        return value
    xy = (
        row.get("xy")
        or row.get("position")
        or row.get("point")
        or row.get("shuttle_xy")
        or metadata.get("xy")
        or metadata.get("position")
        or metadata.get("point")
        or metadata.get("shuttle_xy")
    )
    if isinstance(xy, (list, tuple)) and len(xy) >= 2:
        return _to_float(xy[0 if axis == "x" else 1])
    return None


def _observations_window(
    observations: list[dict[str, Any]],
    frames: list[int],
    start_frame: int,
    end_frame: int,
) -> list[dict[str, Any]]:
    if start_frame > end_frame:
        return []
    start = bisect_left(frames, start_frame)
    end = bisect_right(frames, end_frame)
    return observations[start:end]


def _video_summary(video_manifest: Any, run_dir: Path) -> dict[str, Any]:
    if not isinstance(video_manifest, dict):
        return {"has_video": False, "error": "video_manifest missing or invalid"}

    path = video_manifest.get("path")
    if not path:
        return {"has_video": False, "error": "video_manifest.path missing"}

    video_path = Path(str(path)).expanduser()
    if not video_path.is_absolute():
        video_path = run_dir / video_path
    if video_path.suffix.lower() not in ALLOWED_VIDEO_SUFFIXES:
        return {"has_video": False, "error": f"unsupported video extension: {video_path}"}
    exists = video_path.is_file()
    return {
        "has_video": exists,
        "path": str(video_path),
        "fps": _to_float(video_manifest.get("fps")),
        "width": _to_int(video_manifest.get("width")),
        "height": _to_int(video_manifest.get("height")),
        "frame_count": _to_int(video_manifest.get("frame_count")),
        "duration_s": _video_duration_seconds(video_manifest),
        "error": "" if exists else f"video file missing: {video_path}",
    }


def _replay_summary(replay_manifest: Any, run_dir: Path) -> dict[str, Any]:
    if not isinstance(replay_manifest, dict):
        return {"available": False, "reason": "replay_manifest missing"}
    raw = _replay_video_entry(replay_manifest, "raw_replay", run_dir)
    ai = _replay_video_entry(replay_manifest, "ai_replay", run_dir)
    available = bool(raw.get("exists") and ai.get("exists"))
    cache_token = _replay_cache_token(raw, ai)
    fps = _to_float(replay_manifest.get("fps"))
    frame_count = _to_int(replay_manifest.get("frame_count"))
    duration_s = _to_float(replay_manifest.get("duration_s"))
    if duration_s is None and fps and frame_count is not None:
        duration_s = frame_count / fps
    segments = _replay_segments(replay_manifest.get("segments"), fps)
    return {
        "available": available,
        "raw_replay": raw,
        "ai_replay": ai,
        "fps": fps,
        "width": _to_int(replay_manifest.get("width")),
        "height": _to_int(replay_manifest.get("height")),
        "duration_s": duration_s,
        "frame_count": frame_count,
        "segments": segments,
        "manifest": replay_manifest,
        "cache_token": cache_token,
        "reason": "" if available else "replay videos missing",
    }


def _replay_video_entry(manifest: dict[str, Any], variant: str, run_dir: Path) -> dict[str, Any]:
    raw = manifest.get(variant)
    if not isinstance(raw, dict):
        videos = _dict_or_empty(manifest.get("videos"))
        raw = _dict_or_empty(videos.get(variant))
    relative_path = _first_text(raw.get("path"), raw.get("relative_path"))
    if not relative_path:
        return {"path": "", "exists": False, "error": f"{variant}.path missing"}
    try:
        path = _run_artifact_path(run_dir, relative_path)
    except FileNotFoundError as exc:
        return {"path": relative_path, "exists": False, "error": str(exc)}
    return {
        "path": relative_path,
        "abs_path": str(path),
        "exists": path.is_file(),
        "error": "" if path.is_file() else f"video file missing: {path}",
    }


def _run_artifact_path(run_dir: Path, relative_path: str) -> Path:
    path = Path(str(relative_path))
    if path.is_absolute():
        raise FileNotFoundError(f"replay path must be relative: {relative_path}")
    if path.suffix.lower() not in ALLOWED_VIDEO_SUFFIXES:
        raise FileNotFoundError(f"unsupported video extension: {relative_path}")
    resolved = (run_dir / path).resolve(strict=False)
    run_root = run_dir.resolve(strict=False)
    if not _is_relative_to(resolved, run_root):
        raise FileNotFoundError(f"replay path is outside run dir: {relative_path}")
    return resolved


def _replay_cache_token(*entries: dict[str, Any]) -> str:
    tokens = []
    for entry in entries:
        path_text = entry.get("abs_path")
        if not path_text:
            continue
        try:
            stat = Path(str(path_text)).stat()
        except OSError:
            continue
        tokens.append(f"{stat.st_mtime_ns:x}{stat.st_size:x}")
    return "-".join(tokens)


def _replay_segments(value: Any, fps: float | None) -> list[dict[str, Any]]:
    rows = value if isinstance(value, list) else []
    segments = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            continue
        local_start_frame = _to_int(row.get("local_start_frame"))
        local_end_frame = _to_int(row.get("local_end_frame"))
        local_start_s = _to_float(row.get("local_start_s"))
        local_end_s = _to_float(row.get("local_end_s"))
        if local_start_s is None and local_start_frame is not None and fps:
            local_start_s = local_start_frame / fps
        if local_end_s is None and local_end_frame is not None and fps:
            local_end_s = (local_end_frame + 1) / fps
        segments.append(
            {
                "index": _to_int(row.get("index")) or index,
                "start_frame": _to_int(row.get("global_start_frame")),
                "end_frame": _to_int(row.get("global_end_frame")),
                "start_s": local_start_s or 0.0,
                "end_s": local_end_s or 0.0,
                "local_start_frame": local_start_frame,
                "local_end_frame": local_end_frame,
                "global_start_frame": _to_int(row.get("global_start_frame")),
                "global_end_frame": _to_int(row.get("global_end_frame")),
                "label": _first_text(row.get("label"), f"Rally {index}"),
            }
        )
    return [segment for segment in segments if segment["end_s"] > segment["start_s"]]


def resolve_video_path(
    runs_dir: str | Path,
    run_id: str,
    allowed_media_roots: list[str | Path] | tuple[str | Path, ...] | None = None,
    variant: str | None = None,
) -> Path:
    runs_dir_path = Path(runs_dir).expanduser()
    run_dir = runs_dir_path / run_id
    if variant in {"raw_replay", "ai_replay"}:
        replay = ArtifactReader(run_dir).read_json(ARTIFACTS["replay_manifest"])
        if replay.status != "ok" or not isinstance(replay.data, dict):
            raise FileNotFoundError(f"replay_manifest missing or invalid for run {run_id}")
        entry = _replay_video_entry(replay.data, variant, run_dir)
        if not entry.get("exists"):
            raise FileNotFoundError(str(entry.get("error") or f"{variant} missing"))
        return Path(str(entry["abs_path"]))
    if variant:
        raise FileNotFoundError(f"unsupported video variant: {variant}")

    manifest = ArtifactReader(run_dir).read_json(ARTIFACTS["video_manifest"])
    if manifest.status != "ok" or not isinstance(manifest.data, dict):
        raise FileNotFoundError(f"video_manifest missing or invalid for run {run_id}")

    raw_path = manifest.data.get("path")
    if not raw_path:
        raise FileNotFoundError(f"video_manifest.path missing for run {run_id}")

    video_path = Path(str(raw_path)).expanduser()
    if not video_path.is_absolute():
        video_path = run_dir / video_path
    if video_path.suffix.lower() not in ALLOWED_VIDEO_SUFFIXES:
        raise FileNotFoundError(f"unsupported video extension: {video_path}")

    resolved_path = video_path.resolve(strict=False)
    roots = _allowed_media_roots(runs_dir_path, allowed_media_roots)
    if not any(_is_relative_to(resolved_path, root) for root in roots):
        raise FileNotFoundError(f"video path is outside allowed media roots: {video_path}")
    if not resolved_path.is_file():
        raise FileNotFoundError(f"video file not found: {video_path}")
    return resolved_path


def _allowed_media_roots(
    runs_dir: Path,
    allowed_media_roots: list[str | Path] | tuple[str | Path, ...] | None,
) -> list[Path]:
    roots = allowed_media_roots if allowed_media_roots is not None else (runs_dir, *DEFAULT_MEDIA_ROOTS)
    return [Path(root).expanduser().resolve(strict=False) for root in roots]


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _join_shots(shots: Any, predictions: Any, fps: float | None = None) -> list[dict[str, Any]]:
    shot_rows = shots if isinstance(shots, list) else []
    prediction_rows = predictions if isinstance(predictions, list) else []
    predictions_by_shot = {
        str(row.get("shot_id")): row for row in prediction_rows if isinstance(row, dict)
    }

    joined: list[dict[str, Any]] = []
    for index, shot in enumerate(shot_rows, start=1):
        if not isinstance(shot, dict):
            continue
        shot_id = str(shot.get("shot_id") or f"shot_{index:04d}")
        action = predictions_by_shot.get(shot_id, {})
        action_hitter_role = _action_hitter_role(action)
        gold_action = _gold_action_labels(action, shot)
        hit_frame = shot.get("hit_frame", "")
        seek_time_s = _frame_to_seconds(hit_frame, fps)
        joined.append(
            {
                "index": index,
                "shot_id": shot_id,
                "rally_id": shot.get("rally_id", ""),
                "hit_frame": hit_frame,
                "seek_time_s": seek_time_s,
                "window": shot.get("window", {}),
                "hitter": shot.get("hitter", {}),
                "hitter_role": action_hitter_role or _shot_hitter_role(shot),
                "action_hitter_role": action_hitter_role,
                "status": shot.get("status", ""),
                "confidence": shot.get("confidence", ""),
                "action_status": action.get("status", "missing"),
                "topk": _normalize_topk(action),
                "action_diagnostics": _action_diagnostics(action),
                "landing_proxy": _shot_landing_proxy(shot),
                "gold_major": gold_action["gold_major"],
                "gold_minor": gold_action["gold_minor"],
            }
        )
    return joined


def _compress_shuttle_observations(rows: Any, fps: float | None = None) -> list[dict[str, Any]]:
    observations = rows if isinstance(rows, list) else []
    compressed: list[dict[str, Any]] = []
    for row in observations:
        if not isinstance(row, dict):
            continue
        frame_index = _to_int(row.get("frame_index"))
        if frame_index is None:
            continue

        shuttle, signal = _shuttle_payload(row)
        if isinstance(shuttle, dict):
            xy = shuttle.get("xy")
            if isinstance(xy, (list, tuple)) and len(xy) >= 2:
                x = _to_float(xy[0])
                y = _to_float(xy[1])
            else:
                x = _to_float(shuttle.get("x"))
                y = _to_float(shuttle.get("y"))
            visible = bool(shuttle.get("visible", x is not None and y is not None))
            confidence = _to_float(shuttle.get("confidence", row.get("confidence")))
        else:
            x = _to_float(row.get("x"))
            y = _to_float(row.get("y"))
            visible = bool(row.get("visible", x is not None and y is not None))
            confidence = _to_float(row.get("confidence"))

        compressed_row = {
            "frame_index": frame_index,
            "timestamp_s": _to_float(row.get("timestamp_s"))
            or _frame_to_seconds(frame_index, fps)
            or 0.0,
            "x": x,
            "y": y,
            "visible": visible and x is not None and y is not None,
            "confidence": confidence,
            "signal": signal,
        }
        compressed_row.update(_shuttle_metadata(row, shuttle if isinstance(shuttle, dict) else {}))
        compressed.append(compressed_row)
    return compressed


def _compress_pose_observations(rows: Any) -> list[dict[str, Any]]:
    observations = rows if isinstance(rows, list) else []
    compressed: list[dict[str, Any]] = []
    for row in observations:
        if not isinstance(row, dict):
            continue
        frame_index = _to_int(row.get("frame_index"))
        if frame_index is None:
            continue
        pose, signal = _pose_payload(row)
        if not isinstance(pose, dict):
            continue

        image_shape = _normalize_image_shape(pose.get("image_shape"))
        instances = pose.get("instances")
        if image_shape is None or not isinstance(instances, list):
            continue

        normalized_instances = [_normalize_pose_instance(instance) for instance in instances]
        normalized_instances = [instance for instance in normalized_instances if instance is not None]
        if not normalized_instances:
            continue

        compressed.append(
            {
                "frame_index": frame_index,
                "image_shape": image_shape,
                "instances": normalized_instances,
                "confidence": max(instance["confidence"] for instance in normalized_instances),
                "signal": signal,
            }
        )
    return compressed


def _shuttle_payload(row: dict[str, Any]) -> tuple[Any, str]:
    features = _dict_or_empty(row.get("features"))
    for key, signal in (
        ("shuttle_denoised", "denoised"),
        ("denoised_shuttle", "denoised"),
        ("shuttle_smoothed", "denoised"),
        ("smoothed_shuttle", "denoised"),
    ):
        value = row.get(key)
        if isinstance(value, dict):
            return value, signal
        value = features.get(key)
        if isinstance(value, dict):
            return value, signal
    if isinstance(features.get("shuttle_raw"), dict):
        return row.get("shuttle"), "denoised"
    return row.get("shuttle"), "raw"


def _shuttle_metadata(row: dict[str, Any], shuttle: dict[str, Any]) -> dict[str, Any]:
    features = _dict_or_empty(row.get("features"))
    metadata: dict[str, Any] = {}
    for source in (
        row.get("shuttle"),
        shuttle,
        row.get("solo_trajectory_event"),
        features.get("solo_trajectory_event"),
    ):
        if not isinstance(source, dict):
            continue
        for key in (
            "trajectory_segment_id",
            "filter_reason",
            "segment_break_reason",
            "near_boundary",
            "offscreen_gap",
        ):
            if key in source:
                metadata[key] = source[key]
    return metadata


def _pose_payload(row: dict[str, Any]) -> tuple[Any, str]:
    features = _dict_or_empty(row.get("features"))
    for key, signal in (
        ("pose_coco17_smoothed", "smoothed"),
        ("smoothed_pose_coco17", "smoothed"),
        ("pose_coco17_interpolated", "interpolated"),
        ("interpolated_pose_coco17", "interpolated"),
    ):
        value = row.get(key)
        if isinstance(value, dict):
            return value, signal
        value = features.get(key)
        if isinstance(value, dict):
            return value, signal
    if isinstance(row.get("pose_coco17"), dict) and isinstance(row.get("pose_coco17_raw"), dict):
        return row.get("pose_coco17"), "smoothed"
    if isinstance(features.get("pose_coco17"), dict) and isinstance(features.get("pose_coco17_raw"), dict):
        return features.get("pose_coco17"), "smoothed"
    if isinstance(row.get("pose_coco17"), dict):
        return row.get("pose_coco17"), "raw"
    return features.get("pose_coco17"), "raw"


def _normalize_pose_instance(instance: Any) -> dict[str, Any] | None:
    if not isinstance(instance, dict):
        return None

    role = instance.get("role")
    bbox = _normalize_float_sequence(instance.get("bbox"), 4)
    keypoints = _normalize_keypoints(instance.get("keypoints"))
    scores = _normalize_float_sequence(instance.get("scores"), 17)
    confidence = _to_float(instance.get("confidence"))
    if confidence is None:
        confidence = _to_float(instance.get("bbox_score"))
    if (
        not isinstance(role, str)
        or role == ""
        or bbox is None
        or keypoints is None
        or scores is None
        or confidence is None
    ):
        return None

    return {
        "role": role,
        "bbox": bbox,
        "keypoints": keypoints,
        "scores": scores,
        "confidence": confidence,
    }


def _normalize_image_shape(value: Any) -> list[int] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    height = _to_int(value[0])
    width = _to_int(value[1])
    if height is None or width is None:
        return None
    return [height, width]


def _normalize_keypoints(value: Any) -> list[list[float]] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 17:
        return None
    keypoints: list[list[float]] = []
    for point in value:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            return None
        x = _to_float(point[0])
        y = _to_float(point[1])
        if x is None or y is None:
            return None
        keypoints.append([x, y])
    return keypoints


def _normalize_float_sequence(value: Any, length: int) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < length:
        return None
    numbers: list[float] = []
    for item in value[:length]:
        number = _to_float(item)
        if number is None:
            return None
        numbers.append(number)
    return numbers


def _shuttle_observation_tolerance_frames(manifest: Any) -> int:
    value = None
    if isinstance(manifest, dict):
        value = manifest.get("shuttle_observation_tolerance_frames")
        ui_config = manifest.get("ui")
        if value is None and isinstance(ui_config, dict):
            value = ui_config.get("shuttle_observation_tolerance_frames")

    tolerance = _to_int(value)
    if tolerance is None or tolerance < 0:
        return 1
    return tolerance


def _quality_summary(report: Any) -> dict[str, Any]:
    if not isinstance(report, dict):
        return {"status": "missing", "metrics": {}, "warnings": []}
    return {
        "status": report.get("status", "unknown"),
        "metrics": report.get("metrics", report.get("summary", {})),
        "warnings": report.get("warnings", report.get("risks", report.get("errors", []))),
    }


def _build_presentation(
    *,
    run_id: str,
    manifest: Any,
    video_manifest: Any,
    video: dict[str, Any],
    shots: list[dict[str, Any]],
    frame_rows: list[dict[str, Any]],
    event_rows: list[dict[str, Any]],
    court_reference: dict[str, Any],
    shuttle_observations: list[dict[str, Any]],
    pose_observations: list[dict[str, Any]],
    quality_summary: dict[str, Any],
) -> dict[str, Any]:
    manifest_data = manifest if isinstance(manifest, dict) else {}
    video_data = video_manifest if isinstance(video_manifest, dict) else {}
    ui_config = _dict_or_empty(manifest_data.get("ui"))
    match_config = _dict_or_empty(manifest_data.get("match"))
    players = _player_cards(ui_config, match_config)
    role_colors = {role: config["color"] for role, config in ROLE_PRESENTATION.items()}
    replay = _dict_or_empty(video.get("replay"))
    replay_enabled = bool(replay.get("available"))
    playback_segments = (
        replay.get("segments")
        if replay_enabled and isinstance(replay.get("segments"), list)
        else _playback_segments(frame_rows, fps=video.get("fps"))
    )
    duration_s = (
        _to_float(replay.get("duration_s"))
        if replay_enabled
        else _presentation_duration_seconds(video_data, video, shots)
    )
    if duration_s is None:
        duration_s = 0.0
    court_observations = _court_observations(
        frame_rows,
        fps=video.get("fps"),
        court_reference=court_reference,
    )
    hit_candidates = _normalize_hit_candidates(event_rows, fps=video.get("fps"))
    display_shots = _shots_with_replay_seek_times(shots, replay, video.get("fps"))
    display_hit_candidates = _events_with_replay_times(hit_candidates, replay, video.get("fps"))
    mapped_heatmap_points = _heatmap_points(
        display_shots,
        shuttle_observations,
        court_observations,
        video,
    )
    heatmap_points = mapped_heatmap_points[:MAX_LANDING_HEAT_POINTS]
    action_warning = _action_model_warning(display_shots, quality_summary, manifest_data)
    has_court = bool(court_observations)
    shot_feed = _shot_feed(display_shots, shuttle_observations, court_observations, players)
    current_shot = shot_feed[0] if shot_feed else None
    timeline_markers = _timeline_markers(display_shots, duration_s, players)
    hit_candidate_markers = _hit_candidate_markers(display_hit_candidates, duration_s)
    kpi_cards = _kpi_cards(
        shots=display_shots,
        shuttle_observations=shuttle_observations,
        pose_observations=pose_observations,
        role_colors=role_colors,
    )
    player_heatmap = _player_heatmap(
        pose_observations=pose_observations,
        court_observations=court_observations,
        players=players,
        replay=replay,
        fps=video.get("fps"),
    )
    return {
        "session_id": _session_id(run_id, manifest_data, ui_config, match_config),
        "venue": _venue(ui_config, match_config),
        "product": {
            "name": "技战术系统",
            "subtitle": "教练复盘 / 分析界面",
        },
        "runtime": {
            "live_label": "LIVE",
            "clock_label": "--:--:--",
            "game_label": _game_score_label(ui_config, match_config, manifest_data),
        },
        "player_cards": players,
        "role_colors": role_colors,
        "match_score": _match_score(ui_config, match_config, manifest_data),
        "video_meta": {
            "camera": _camera_label(video_data),
            "resolution": _resolution_label(video),
            "duration_label": _format_timecode(duration_s),
            "duration_s": duration_s,
            "playback_segments": playback_segments,
            "playback_segment_count": len(playback_segments),
        },
        "modes": [
            {"id": "raw", "label": "原始视频"},
            {"id": "overlay", "label": "算法叠加"},
            {"id": "compare", "label": "并排对比", "active": True},
        ],
        "layers": _layer_buttons(
            len(display_shots),
            bool(heatmap_points),
            has_court,
            disabled=replay_enabled,
        ),
        "layer_count": len(LAYER_BUTTONS),
        "replay": {
            "enabled": replay_enabled,
            "raw_variant": "raw_replay",
            "ai_variant": "ai_replay",
            "cache_token": replay.get("cache_token", ""),
            "reason": replay.get("reason", ""),
        },
        "stability": _stability_summary(
            frame_rows=frame_rows,
            court_observations=court_observations,
            hit_candidates=display_hit_candidates,
        ),
        "action_warning": action_warning,
        "tech_distribution": _tech_distribution(display_shots, players),
        "timeline_markers": timeline_markers,
        "hit_candidate_markers": hit_candidate_markers,
        "heatmap": {
            "points": heatmap_points,
            "total_hits": len(display_shots),
            "plotted_hits": len(mapped_heatmap_points),
            "rendered_hits": len(heatmap_points),
            "missing_hits": max(0, len(display_shots) - len(mapped_heatmap_points)),
            "source_label": _heatmap_source_label(display_shots),
            "legend": [
                {"label": players[0]["player_id"], "color": players[0]["color"]},
                {"label": players[1]["player_id"], "color": players[1]["color"]},
            ],
        },
        "player_heatmap": player_heatmap,
        "kpi_cards": kpi_cards,
        "current_shot": current_shot,
        "shot_feed": shot_feed,
        "quality_status": quality_summary.get("status", "unknown"),
    }


def _stability_summary(
    *,
    frame_rows: list[dict[str, Any]],
    court_observations: list[dict[str, Any]],
    hit_candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    court_reference = _court_reference(court_observations)
    return {
        "court_status": "已标定" if court_reference else "未标定",
        "court_source": _court_source_label(court_reference),
        "shuttle_signal": _signal_state(
            frame_rows,
            (
                "shuttle_denoised",
                "denoised_shuttle",
                "shuttle_smoothed",
                "smoothed_shuttle",
                "shuttle_raw",
            ),
            "denoised",
            "raw",
        ),
        "pose_signal": _pose_signal_state(frame_rows),
        "hit_candidate_count": len(hit_candidates),
    }


def _action_model_warning(
    shots: list[dict[str, Any]],
    quality_summary: dict[str, Any],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    metric_warning = _action_metric_warning(quality_summary)
    if metric_warning:
        return metric_warning

    for warning in _action_warning_texts(quality_summary, manifest):
        if _looks_like_model_collapse_warning(warning):
            return {
                "active": True,
                "label": "模型异常/需复查",
                "detail": warning,
                "source": "qa",
            }

    labels = [
        label
        for label in (_primary_action_label(shot) for shot in shots)
        if label and label != "unknown"
    ]
    if len(labels) >= 10:
        top_label, top_count = Counter(labels).most_common(1)[0]
        ratio = top_count / len(labels)
        if ratio > 0.9:
            return {
                "active": True,
                "label": "模型异常/需复查",
                "detail": (
                    f"动作 top1 “{_tech_label(top_label)}” "
                    f"占比 {ratio:.0%} ({top_count}/{len(labels)})"
                ),
                "source": "ui_check",
            }

    return {"active": False, "label": "", "detail": "", "source": ""}


def _action_metric_warning(quality_summary: dict[str, Any]) -> dict[str, Any] | None:
    metrics = _dict_or_empty(quality_summary.get("metrics"))
    for key in ("action_top1_collapse_warning", "action_warning"):
        if key not in metrics:
            continue
        detail = _warning_metric_detail(metrics.get(key))
        if detail:
            return {
                "active": True,
                "label": "模型异常/需复查",
                "detail": detail,
                "source": "qa_metric",
            }
    return None


def _warning_metric_detail(value: Any) -> str:
    if isinstance(value, bool):
        return "QA 指标提示动作 top1 单类占比过高" if value else ""
    if isinstance(value, dict):
        if value.get("active") is False or value.get("warning") is False:
            return ""
        return _first_text(
            value.get("message"),
            value.get("detail"),
            value.get("warning"),
            value.get("label"),
            "QA 指标提示动作分类异常",
        )
    if isinstance(value, list):
        return "；".join(str(item).strip() for item in value if str(item).strip())
    text = str(value or "").strip()
    return "" if text.lower() in {"", "false", "0", "none", "null", "ok"} else text


def _action_warning_texts(quality_summary: dict[str, Any], manifest: dict[str, Any]) -> list[str]:
    texts: list[str] = []
    for container in (quality_summary, manifest, _dict_or_empty(manifest.get("summary"))):
        for key in ("warnings", "risks", "errors", "ui_warnings"):
            value = container.get(key)
            if isinstance(value, list):
                texts.extend(str(item) for item in value if str(item).strip())
            elif value:
                texts.append(str(value))
    return texts


def _looks_like_model_collapse_warning(text: str) -> bool:
    normalized = text.lower()
    return any(
        token in normalized
        for token in (
            "collapse",
            "collapsed",
            "single class",
            "top1",
            "top-1",
            "class ratio",
            "塌缩",
            "单类",
            "占比过高",
        )
    )


def _court_source_label(court_reference: dict[str, Any]) -> str:
    if not court_reference:
        return "未标定"
    provenance = _dict_or_empty(court_reference.get("provenance"))
    return _first_text(
        court_reference.get("source"),
        court_reference.get("method"),
        provenance.get("producer"),
        "court",
    )


def _signal_state(
    frame_rows: list[dict[str, Any]],
    keys: tuple[str, ...],
    enabled_label: str,
    fallback_label: str,
) -> str:
    for row in frame_rows:
        if not isinstance(row, dict):
            continue
        features = _dict_or_empty(row.get("features"))
        if any(isinstance(row.get(key), dict) or isinstance(features.get(key), dict) for key in keys):
            return enabled_label
    return fallback_label


def _pose_signal_state(frame_rows: list[dict[str, Any]]) -> str:
    smoothed = _signal_state(
        frame_rows,
        ("pose_coco17_smoothed", "smoothed_pose_coco17", "pose_coco17_raw"),
        "smoothed",
        "",
    )
    if smoothed:
        return smoothed
    return _signal_state(
        frame_rows,
        ("pose_coco17_interpolated", "interpolated_pose_coco17"),
        "interpolated",
        "raw",
    )


def _player_cards(ui_config: dict[str, Any], match_config: dict[str, Any]) -> list[dict[str, Any]]:
    players_config = _dict_or_empty(ui_config.get("players")) or _dict_or_empty(
        match_config.get("players")
    )
    return [
        _player_card("top", "left", players_config, ("top", "p1", "home", "self")),
        _player_card("bottom", "right", players_config, ("bottom", "p2", "away", "opponent")),
    ]


def _player_card(
    role: str,
    side: str,
    players_config: dict[str, Any],
    keys: tuple[str, ...],
) -> dict[str, Any]:
    config = {}
    for key in keys:
        config = _dict_or_empty(players_config.get(key))
        if config:
            break
    role_config = ROLE_PRESENTATION[role]
    return {
        "role": role,
        "side": side,
        "player_id": _first_text(config.get("player_id"), config.get("id"), role_config["player_id"]),
        "label": role_config["label"],
        "name": _first_text(config.get("name"), role_config["default_name"]),
        "number": _first_text(config.get("number"), config.get("bib"), role_config["player_id"]),
        "hand": _first_text(config.get("hand"), "右手"),
        "event_type": _first_text(config.get("event_type"), config.get("discipline"), "单打"),
        "color": _first_text(config.get("color"), role_config["color"]),
    }


def _session_id(
    run_id: str,
    manifest: dict[str, Any],
    ui_config: dict[str, Any],
    match_config: dict[str, Any],
) -> str:
    explicit = _first_text(
        ui_config.get("session_id"),
        match_config.get("session_id"),
        manifest.get("session_id"),
    )
    if explicit:
        return explicit
    normalized = "".join(char if char.isalnum() else "-" for char in run_id.upper()).strip("-")
    if normalized.startswith("SESSION-"):
        return normalized
    return f"SESSION-{normalized or 'UNKNOWN'}"


def _venue(ui_config: dict[str, Any], match_config: dict[str, Any]) -> str:
    return _first_text(
        ui_config.get("venue"),
        match_config.get("venue"),
        ui_config.get("court"),
        match_config.get("court"),
        "训练场 A",
    )


def _match_score(
    ui_config: dict[str, Any],
    match_config: dict[str, Any],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    raw = _dict_or_empty(ui_config.get("match_score"))
    if not raw:
        raw = _dict_or_empty(match_config.get("score"))
    if not raw:
        raw = _dict_or_empty(manifest.get("score"))
    p1 = _score_value(raw, ("p1", "top", "left", "home"))
    p2 = _score_value(raw, ("p2", "bottom", "right", "away"))
    return {
        "p1": p1,
        "p2": p2,
        "current": _first_text(raw.get("current"), raw.get("current_game"), f"{p1}-{p2}"),
        "games": _first_text(raw.get("games"), raw.get("game_score"), "当前局"),
    }


def _game_score_label(
    ui_config: dict[str, Any],
    match_config: dict[str, Any],
    manifest: dict[str, Any],
) -> str:
    score = _match_score(ui_config, match_config, manifest)
    return _first_text(score.get("games"), "当前局") + f" {score['p1']}-{score['p2']}"


def _score_value(raw: dict[str, Any], keys: tuple[str, ...]) -> int:
    for key in keys:
        value = _to_int(raw.get(key))
        if value is not None:
            return value
    return 0


def _camera_label(video_manifest: dict[str, Any]) -> str:
    return _first_text(
        video_manifest.get("camera"),
        video_manifest.get("camera_id"),
        video_manifest.get("video_id"),
        "CAM-01",
    )


def _resolution_label(video: dict[str, Any]) -> str:
    width = _to_int(video.get("width"))
    height = _to_int(video.get("height"))
    if width and height:
        return f"{width}x{height}"
    return "未知分辨率"


def _layer_buttons(
    shots_count: int,
    has_landings: bool,
    has_court: bool,
    *,
    disabled: bool = False,
) -> list[dict[str, Any]]:
    layers = []
    for layer in LAYER_BUTTONS:
        row = dict(layer)
        row["disabled"] = False
        if disabled:
            row["enabled"] = False
            row["disabled"] = True
            row["state"] = "OFF"
            layers.append(row)
            continue
        if row["id"] in {"court", "lines"} and not has_court:
            row["enabled"] = False
            row["disabled"] = True
        if row["id"] == "hit" and shots_count == 0:
            row["enabled"] = False
        if row["id"] == "landing" and has_landings:
            row["enabled"] = True
        row["state"] = "ON" if row["enabled"] else "OFF"
        layers.append(row)
    return layers


def _tech_distribution(
    shots: list[dict[str, Any]],
    players: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    totals = {
        category_id: {"count": 0, "top": 0, "bottom": 0}
        for category_id, _, _ in TECH_CATEGORIES
    }
    for shot in shots:
        category_id = _tech_category_id(_primary_action_label(shot))
        role = _normalize_role(shot.get("hitter_role")) or "unknown"
        totals[category_id]["count"] += 1
        if role in {"top", "bottom"}:
            totals[category_id][role] += 1

    total_shots = max(1, len(shots))
    rows = []
    player_colors = {player["role"]: player["color"] for player in players}
    for index, (category_id, label, _) in enumerate(TECH_CATEGORIES):
        row = totals[category_id]
        dominant_role = "top" if row["top"] >= row["bottom"] else "bottom"
        count = row["count"]
        percent = round((count / total_shots) * 100)
        rows.append(
            {
                "id": category_id,
                "label": label,
                "count": count,
                "percent": percent if shots else 0,
                "width": percent if shots else 0,
                "color": player_colors.get(dominant_role, ROLE_PRESENTATION["unknown"]["color"]),
                "opacity": max(0.38, 1.0 - index * 0.08),
                "p1_count": row["top"],
                "p2_count": row["bottom"],
            }
        )
    return rows


def _timeline_markers(
    shots: list[dict[str, Any]],
    duration_s: float,
    players: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    role_to_player = {player["role"]: player for player in players}
    markers = []
    for shot in shots:
        seek_time = _to_float(shot.get("seek_time_s"))
        if seek_time is None:
            continue
        role = _normalize_role(shot.get("hitter_role")) or "unknown"
        player = role_to_player.get(role, ROLE_PRESENTATION["unknown"])
        markers.append(
            {
                "shot_id": shot.get("shot_id", ""),
                "frame": _to_int(shot.get("hit_frame")),
                "time_s": seek_time,
                "timecode": _format_timecode(seek_time),
                "position": _timeline_position(seek_time, duration_s),
                "role": role,
                "player_id": player.get("player_id", "--"),
                "color": player.get("color", ROLE_PRESENTATION["unknown"]["color"]),
                "label": _tech_label(_primary_action_label(shot)),
            }
        )
    return markers


def _shots_with_replay_seek_times(
    shots: list[dict[str, Any]],
    replay: dict[str, Any],
    source_fps: float | None,
) -> list[dict[str, Any]]:
    if not replay.get("available"):
        return shots
    mapped = []
    for shot in shots:
        row = dict(shot)
        local_time = _global_frame_to_replay_time(row.get("hit_frame"), replay, source_fps)
        if local_time is None:
            continue
        row["seek_time_s"] = local_time
        mapped.append(row)
    return mapped


def _events_with_replay_times(
    events: list[dict[str, Any]],
    replay: dict[str, Any],
    source_fps: float | None,
) -> list[dict[str, Any]]:
    if not replay.get("available"):
        return events
    mapped = []
    for event in events:
        row = dict(event)
        local_time = _global_frame_to_replay_time(row.get("frame_index"), replay, source_fps)
        if local_time is None:
            continue
        row["timestamp_s"] = local_time
        mapped.append(row)
    return mapped


def _global_frame_to_replay_time(
    frame: Any,
    replay: dict[str, Any],
    source_fps: float | None,
) -> float | None:
    frame_index = _to_int(frame)
    fps = _to_float(replay.get("fps")) or source_fps
    if frame_index is None or fps is None or fps <= 0:
        return None
    for segment in replay.get("segments", []):
        if not isinstance(segment, dict):
            continue
        start = _to_int(segment.get("global_start_frame"))
        end = _to_int(segment.get("global_end_frame"))
        local_start_s = _to_float(segment.get("start_s"))
        if local_start_s is None:
            local_start_s = _to_float(segment.get("local_start_s"))
        if start is None or end is None or local_start_s is None:
            continue
        if start <= frame_index <= end:
            return local_start_s + (frame_index - start) / fps
    return None


def _hit_candidate_markers(
    hit_candidates: list[dict[str, Any]],
    duration_s: float,
) -> list[dict[str, Any]]:
    markers = []
    for event in hit_candidates:
        time_s = _to_float(event.get("timestamp_s"))
        if time_s is None:
            continue
        markers.append(
            {
                "event_id": event.get("event_id", ""),
                "frame": _to_int(event.get("frame_index")),
                "time_s": time_s,
                "timecode": _format_timecode(time_s),
                "position": _timeline_position(time_s, duration_s),
                "confidence": event.get("confidence"),
                "color": "#4dd0e1",
            }
        )
    return markers


def _shot_feed(
    shots: list[dict[str, Any]],
    shuttle_observations: list[dict[str, Any]],
    court_observations: list[dict[str, Any]],
    players: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    role_to_player = {player["role"]: player for player in players}
    ordered = sorted(
        shots,
        key=lambda shot: (
            _to_int(shot.get("hit_frame"))
            if _to_int(shot.get("hit_frame")) is not None
            else -1
        ),
        reverse=True,
    )
    feed = []
    for index, shot in enumerate(ordered):
        role = _normalize_role(shot.get("hitter_role")) or "unknown"
        player = role_to_player.get(role, ROLE_PRESENTATION["unknown"])
        hit_frame = _to_int(shot.get("hit_frame"))
        motion = _motion_near_frame(shuttle_observations, hit_frame)
        landing_proxy = _landing_proxy_payload(shot)
        landing = None if landing_proxy else _landing_observation(shuttle_observations, hit_frame)
        landing_frame = _landing_proxy_frame(landing_proxy) if landing_proxy else _observation_frame(landing)
        landing_court = _court_for_frame(court_observations, landing_frame or hit_frame)
        landing_zone = (
            _landing_proxy_zone(landing_proxy)
            if landing_proxy
            else _landing_zone(landing, landing_court)
        )
        action_label = _primary_action_label(shot)
        raw_action_label = _primary_raw_action_label(shot)
        feed.append(
            {
                "shot_id": shot.get("shot_id", ""),
                "rally_id": shot.get("rally_id", ""),
                "role": role,
                "player_id": player.get("player_id", "--"),
                "player_name": player.get("name", "未知球员"),
                "color": player.get("color", ROLE_PRESENTATION["unknown"]["color"]),
                "technique": _tech_label(action_label),
                "algorithm_technique": _tech_label(action_label),
                "algorithm_label": raw_action_label,
                "topk_summary": _topk_summary(shot.get("topk")),
                "diagnostics_summary": _diagnostics_summary(shot.get("action_diagnostics")),
                "gold_major": _first_text(shot.get("gold_major")),
                "gold_minor": _first_text(shot.get("gold_minor")),
                "gold_action": _gold_action_summary(shot),
                "gold_action_24": _gold_action_group24_summary(shot),
                "timecode": _format_timecode(_to_float(shot.get("seek_time_s"))),
                "hit_frame": hit_frame,
                "speed": motion["speed_label"],
                "angle": motion["angle_label"],
                "height": "待标定",
                "landing": _landing_proxy_label(landing_proxy, landing_zone)
                if landing_proxy
                else _landing_label(landing, landing_zone),
                "landing_zone": landing_zone or {},
                "result": _result_label(shot),
                "confidence": _confidence_label(shot),
                "opacity": max(0.36, 1.0 - index * 0.12),
                "is_current": index == 0,
                "seek_time_s": shot.get("seek_time_s"),
            }
        )
    return feed


def _gold_action_summary(shot: dict[str, Any]) -> str:
    minor = _first_text(shot.get("gold_minor"))
    major = _first_text(shot.get("gold_major"))
    if minor and major and minor != major:
        return f"{minor} / {major}"
    return minor or major


def _gold_action_group24_summary(shot: dict[str, Any]) -> str:
    minor = _first_text(shot.get("gold_minor"))
    if not minor:
        return ""
    mapped = _group24_label_remap().get(minor, minor)
    return mapped if mapped != minor else ""


@lru_cache(maxsize=1)
def _group24_label_remap() -> dict[str, str]:
    try:
        payload = json.loads(GROUP24_LABEL_REMAP_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return {str(key): str(value) for key, value in payload.items()} if isinstance(payload, dict) else {}


def _heatmap_points(
    shots: list[dict[str, Any]],
    shuttle_observations: list[dict[str, Any]],
    court_observations: list[dict[str, Any]],
    video: dict[str, Any],
) -> list[dict[str, Any]]:
    points = []
    for shot in shots:
        hit_frame = _to_int(shot.get("hit_frame"))
        landing_proxy = _landing_proxy_payload(shot)
        landing_zone = None
        if landing_proxy:
            if not _landing_proxy_is_ok(landing_proxy):
                continue
            landing_court = _court_for_frame(
                court_observations,
                _landing_proxy_frame(landing_proxy) or hit_frame,
            )
            normalized = _landing_proxy_court_point(landing_proxy, landing_court)
            landing_zone = _landing_proxy_zone(landing_proxy)
        else:
            observation = _landing_observation(shuttle_observations, hit_frame)
            if not observation:
                continue
            x = _to_float(observation.get("x"))
            y = _to_float(observation.get("y"))
            if x is None or y is None:
                continue
            landing_court = _court_for_frame(court_observations, _observation_frame(observation) or hit_frame)
            normalized = _normalize_spatial_court_point([x, y], landing_court)
            landing_zone = _landing_zone(observation, landing_court)
        if normalized is None:
            continue
        role = _normalize_role(shot.get("hitter_role")) or "unknown"
        color = ROLE_PRESENTATION.get(role, ROLE_PRESENTATION["unknown"])["color"]
        point = {
            "x": normalized["x"],
            "y": normalized["y"],
            "size": 22,
            "color": color,
            "shot_id": shot.get("shot_id", ""),
            "frame": hit_frame,
            "time_s": _to_float(shot.get("seek_time_s")),
            "title": _heatmap_point_title(shot.get("shot_id", ""), landing_zone),
        }
        if landing_zone:
            point["zone_id"] = landing_zone["zone_id"]
            point["zone_label"] = landing_zone["zone_label"]
            point["tactical_zone_id"] = landing_zone["tactical_zone_id"]
            point["tactical_zone_label"] = landing_zone["tactical_zone_label"]
        points.append(point)
    return points


def _heatmap_source_label(shots: list[dict[str, Any]]) -> str:
    if any(_landing_proxy_payload(shot) for shot in shots):
        return "落点估算 + 场地映射"
    return "轨迹估算/击球后可见点 + 场地映射"


def _landing_events(
    shots: Any,
    shuttle_observations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    shot_rows = shots if isinstance(shots, list) else []
    events = []
    for shot in shot_rows:
        if not isinstance(shot, dict):
            continue
        hit_frame = _to_int(shot.get("hit_frame"))
        if hit_frame is None:
            continue
        proxy = _shot_landing_proxy(shot)
        event = (
            _landing_event_from_proxy(shot, proxy, hit_frame)
            if proxy
            else _landing_event_from_shuttle(shot, shuttle_observations, hit_frame)
        )
        if event:
            events.append(event)
    return events


def _landing_event_from_proxy(
    shot: dict[str, Any],
    proxy: dict[str, Any],
    hit_frame: int,
) -> dict[str, Any] | None:
    if not _landing_proxy_is_ok(proxy):
        return None
    pixel = _landing_proxy_pixel(proxy)
    if pixel is None:
        return None
    event = {
        "event_type": "landing",
        "source": "landing_proxy",
        "shot_id": _first_text(shot.get("shot_id")),
        "frame_index": hit_frame,
        "hit_frame": hit_frame,
        "landing_frame_index": _landing_proxy_frame(proxy) or hit_frame,
        "x": pixel[0],
        "y": pixel[1],
        "confidence": _to_float(proxy.get("confidence")),
    }
    court = _dict_or_empty(proxy.get("court"))
    if court:
        event["court"] = court
    zone = _landing_proxy_zone(proxy)
    if zone:
        event["zone"] = zone
    return event


def _landing_event_from_shuttle(
    shot: dict[str, Any],
    shuttle_observations: list[dict[str, Any]],
    hit_frame: int,
) -> dict[str, Any] | None:
    observation = _landing_observation(shuttle_observations, hit_frame)
    if not observation:
        return None
    x = _to_float(observation.get("x"))
    y = _to_float(observation.get("y"))
    if x is None or y is None:
        return None
    return {
        "event_type": "landing",
        "source": "shuttle_fallback",
        "shot_id": _first_text(shot.get("shot_id")),
        "frame_index": hit_frame,
        "hit_frame": hit_frame,
        "landing_frame_index": _observation_frame(observation) or hit_frame,
        "x": x,
        "y": y,
        "confidence": _to_float(observation.get("confidence")),
    }


def _player_heatmap(
    *,
    pose_observations: list[dict[str, Any]],
    court_observations: list[dict[str, Any]],
    players: list[dict[str, Any]],
    replay: dict[str, Any],
    fps: float | None,
) -> dict[str, Any]:
    rows = []
    for player in players:
        role = _normalize_role(player.get("role")) or "unknown"
        timeline = _player_center_timeline(
            pose_observations=pose_observations,
            court_observations=court_observations,
            role=role,
            replay=replay,
            fps=fps,
        )
        heat_points = _player_heat_points(timeline)
        rows.append(
            {
                "role": role,
                "player_id": player.get("player_id", "--"),
                "label": player.get("label", ""),
                "color": player.get("color", ROLE_PRESENTATION["unknown"]["color"]),
                "points": heat_points,
                "timeline": timeline,
            }
        )
    return {
        "players": rows,
        "has_points": any(row["timeline"] for row in rows),
    }


def _player_center_timeline(
    *,
    pose_observations: list[dict[str, Any]],
    court_observations: list[dict[str, Any]],
    role: str,
    replay: dict[str, Any],
    fps: float | None,
) -> list[dict[str, Any]]:
    timeline = []
    replay_enabled = bool(replay.get("available"))
    for observation in pose_observations:
        frame_index = _to_int(observation.get("frame_index"))
        if frame_index is None:
            continue
        time_s = (
            _global_frame_to_replay_time(frame_index, replay, fps)
            if replay_enabled
            else _frame_to_seconds(frame_index, fps)
        )
        if time_s is None:
            continue
        court = _court_for_frame(court_observations, frame_index)
        center = _player_court_point_from_observation(observation, role, court)
        if center is None:
            continue
        timeline.append(
            {
                "frame": frame_index,
                "time_s": round(time_s, 4),
                "x": round(center["x"], 3),
                "y": round(center["y"], 3),
            }
        )
    return _sample_timeline_points(sorted(timeline, key=lambda row: row["time_s"]))


def _player_court_point_from_observation(
    observation: dict[str, Any],
    role: str,
    court: dict[str, Any],
) -> dict[str, float] | None:
    instances = observation.get("instances")
    if not isinstance(instances, list):
        return None
    for instance in instances:
        if not isinstance(instance, dict) or _normalize_role(instance.get("role")) != role:
            continue
        bbox = instance.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
            continue
        left, top, right, bottom = (_to_float(value) for value in bbox[:4])
        if None in {left, top, right, bottom}:
            continue
        foot_point = [(left + right) / 2, bottom]
        return _normalize_spatial_court_point(foot_point, court)
    return None


def _normalize_spatial_court_point(point: Any, court: dict[str, Any]) -> dict[str, float] | None:
    if not court:
        return None
    normalized = normalize_court_payload_point(point, court)
    if normalized is None:
        return None
    x = _to_float(normalized.get("x"))
    y = _to_float(normalized.get("y"))
    if x is None or y is None:
        return None
    return {
        "x": round(_clamp(x * 100, 0, 100), 3),
        "y": round(_clamp(y * 100, 0, 100), 3),
    }


def _sample_timeline_points(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(points) <= MAX_PLAYER_TIMELINE_POINTS:
        return points
    step = math.ceil(len(points) / MAX_PLAYER_TIMELINE_POINTS)
    sampled = points[::step]
    if sampled[-1] != points[-1]:
        sampled.append(points[-1])
    return sampled


def _player_heat_points(timeline: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not timeline:
        return []
    if len(timeline) <= MAX_PLAYER_HEAT_POINTS:
        sampled = timeline
    else:
        step = math.ceil(len(timeline) / MAX_PLAYER_HEAT_POINTS)
        sampled = timeline[::step]
        if sampled[-1] != timeline[-1]:
            sampled.append(timeline[-1])
    return [
        {
            "x": row["x"],
            "y": row["y"],
            "size": 34,
            "opacity": 0.18,
        }
        for row in sampled
    ]


def _kpi_cards(
    *,
    shots: list[dict[str, Any]],
    shuttle_observations: list[dict[str, Any]],
    pose_observations: list[dict[str, Any]],
    role_colors: dict[str, str],
) -> list[dict[str, str]]:
    return [
        {
            "label": "回合时长",
            "value": _rally_duration_label(shots),
            "note": "按击球帧估算",
            "color": "#e2e8f0",
        },
        {
            "label": "P1 跑动距离",
            "value": _role_distance_label(pose_observations, "top"),
            "note": "像素轨迹",
            "color": role_colors["top"],
        },
        {
            "label": "峰值速度",
            "value": _peak_shuttle_speed_label(shuttle_observations),
            "note": "2D 估算",
            "color": role_colors["bottom"],
        },
    ]


def _primary_action_label(shot: dict[str, Any]) -> str:
    topk = shot.get("topk")
    if isinstance(topk, list) and topk:
        first = topk[0]
        if isinstance(first, dict):
            return str(first.get("label") or "unknown")
    return "unknown"


def _primary_raw_action_label(shot: dict[str, Any]) -> str:
    topk = shot.get("topk")
    if isinstance(topk, list) and topk:
        first = topk[0]
        if isinstance(first, dict):
            return str(first.get("raw_label") or first.get("label") or "unknown")
    return "unknown"


def _topk_summary(topk: Any) -> str:
    if not isinstance(topk, list) or not topk:
        return "--"
    parts = []
    for candidate in topk[:3]:
        if not isinstance(candidate, dict):
            continue
        label = _first_text(candidate.get("raw_label"), candidate.get("label"), "unknown")
        score = _to_float(candidate.get("score"))
        parts.append(f"{label} {score * 100:.0f}%" if score is not None else label)
    return " / ".join(parts) if parts else "--"


def _diagnostics_summary(diagnostics: Any) -> str:
    if not isinstance(diagnostics, dict) or not diagnostics:
        return "--"
    parts = []
    valid = _to_int(diagnostics.get("valid_pose_frames"))
    total = _to_int(diagnostics.get("total_pose_frames"))
    if valid is not None and total is not None:
        parts.append(f"帧 {valid}/{total}")
    ratio = _to_float(diagnostics.get("effective_pose_ratio"))
    if ratio is not None:
        parts.append(f"pose {ratio * 100:.0f}%")
    margin = _to_float(diagnostics.get("top1_top2_margin"))
    if margin is not None:
        parts.append(f"margin {margin:.2f}")
    entropy = _to_float(diagnostics.get("entropy"))
    if entropy is not None:
        parts.append(f"entropy {entropy:.2f}")
    coordinate_mode = _first_text(diagnostics.get("coordinate_mode"))
    if coordinate_mode:
        parts.append(coordinate_mode)
    return " · ".join(parts) if parts else "--"


def _tech_category_id(label: str) -> str:
    normalized = str(label or "").lower().replace(" ", "_").replace("-", "_")
    if not normalized or normalized == "unknown":
        return "unknown"
    if any(token in normalized for token in ("发球", "发高远球", "发网前球")):
        return "serve"
    for category_id, _, aliases in TECH_CATEGORIES:
        if any(alias in normalized for alias in aliases):
            return category_id
    return "unknown"


def _tech_label(label: str) -> str:
    category_id = _tech_category_id(label)
    for current_id, current_label, _ in TECH_CATEGORIES:
        if current_id == category_id and current_id != "unknown":
            return current_label
    raw_label = _first_text(label)
    return raw_label if raw_label and raw_label.lower() != "unknown" else "未识别"


def _motion_near_frame(
    shuttle_observations: list[dict[str, Any]],
    frame_index: int | None,
) -> dict[str, str]:
    if frame_index is None:
        return {"speed_label": "--", "angle_label": "--"}
    previous = None
    next_row = None
    for row in shuttle_observations:
        row_frame = _to_int(row.get("frame_index"))
        if row_frame is None or not row.get("visible"):
            continue
        if row_frame <= frame_index:
            previous = row
        elif next_row is None:
            next_row = row
            break
    if previous is None or next_row is None:
        return {"speed_label": "--", "angle_label": "--"}
    motion = _motion_between(previous, next_row)
    if motion is None:
        return {"speed_label": "--", "angle_label": "--"}
    return {
        "speed_label": f"{motion['speed']:.0f} px/s",
        "angle_label": f"{motion['angle']:.0f}°",
    }


def _motion_between(left: dict[str, Any], right: dict[str, Any]) -> dict[str, float] | None:
    left_x = _to_float(left.get("x"))
    left_y = _to_float(left.get("y"))
    right_x = _to_float(right.get("x"))
    right_y = _to_float(right.get("y"))
    left_t = _to_float(left.get("timestamp_s"))
    right_t = _to_float(right.get("timestamp_s"))
    if None in {left_x, left_y, right_x, right_y, left_t, right_t}:
        return None
    dt = right_t - left_t
    if dt <= 0:
        return None
    dx = right_x - left_x
    dy = right_y - left_y
    return {
        "speed": math.hypot(dx, dy) / dt,
        "angle": math.degrees(math.atan2(-dy, dx)),
    }


def _landing_observation(
    shuttle_observations: list[dict[str, Any]],
    frame_index: int | None,
) -> dict[str, Any] | None:
    visible_rows = [row for row in shuttle_observations if row.get("visible")]
    if not visible_rows:
        return None
    if frame_index is None:
        return visible_rows[-1]
    for row in visible_rows:
        row_frame = _to_int(row.get("frame_index"))
        if row_frame is not None and row_frame >= frame_index:
            return row
    return visible_rows[-1]


def _court_for_frame(
    court_observations: list[dict[str, Any]],
    frame_index: int | None,
) -> dict[str, Any]:
    if not court_observations:
        return {}
    if frame_index is None:
        return dict(court_observations[0])
    selected: dict[str, Any] | None = None
    selected_frame: int | None = None
    first: dict[str, Any] | None = None
    for row in court_observations:
        if not isinstance(row, dict):
            continue
        if first is None:
            first = row
        row_frame = _to_int(row.get("frame_index"))
        if row_frame is None or row_frame > frame_index:
            continue
        if selected_frame is None or row_frame >= selected_frame:
            selected = row
            selected_frame = row_frame
    return dict(selected or first or {})


def _landing_zone(
    observation: dict[str, Any] | None,
    court: dict[str, Any],
) -> dict[str, Any] | None:
    if observation is None or not court:
        return None
    x = _to_float(observation.get("x"))
    y = _to_float(observation.get("y"))
    if x is None or y is None:
        return None
    return locate_court_payload_point([x, y], court)


def _landing_proxy_payload(shot: dict[str, Any]) -> dict[str, Any]:
    proxy = shot.get("landing_proxy")
    return proxy if isinstance(proxy, dict) else {}


def _landing_proxy_is_ok(proxy: dict[str, Any]) -> bool:
    return str(proxy.get("status") or "").lower() == "ok"


def _landing_proxy_frame(proxy: dict[str, Any]) -> int | None:
    return _to_int(proxy.get("frame_index"))


def _landing_proxy_zone(proxy: dict[str, Any]) -> dict[str, Any] | None:
    zone = proxy.get("zone")
    return zone if isinstance(zone, dict) else None


def _landing_proxy_label(proxy: dict[str, Any], zone: dict[str, Any] | None) -> str:
    if not _landing_proxy_is_ok(proxy):
        return "待接入"
    if zone:
        label = _first_text(zone.get("tactical_zone_label"), zone.get("zone_label"))
        if label:
            return label
    pixel = _landing_proxy_pixel(proxy)
    if pixel is None:
        return "待接入"
    return f"画面 {pixel[0]:.0f}, {pixel[1]:.0f}"


def _landing_proxy_court_point(
    proxy: dict[str, Any],
    court: dict[str, Any],
) -> dict[str, float] | None:
    court_point = _dict_or_empty(proxy.get("court"))
    x = _to_float(court_point.get("x"))
    y = _to_float(court_point.get("y"))
    if x is not None and y is not None:
        return {
            "x": round(_clamp(x * 100, 0, 100), 3),
            "y": round(_clamp(y * 100, 0, 100), 3),
        }
    pixel = _landing_proxy_pixel(proxy)
    if pixel is None:
        return None
    return _normalize_spatial_court_point(pixel, court)


def _landing_proxy_pixel(proxy: dict[str, Any]) -> list[float] | None:
    pixel = proxy.get("pixel")
    if isinstance(pixel, dict):
        x = _to_float(pixel.get("x"))
        y = _to_float(pixel.get("y"))
    elif isinstance(pixel, (list, tuple)) and len(pixel) >= 2:
        x = _to_float(pixel[0])
        y = _to_float(pixel[1])
    else:
        return None
    if x is None or y is None:
        return None
    return [x, y]


def _landing_label(observation: dict[str, Any] | None, zone: dict[str, Any] | None = None) -> str:
    if zone:
        label = _first_text(zone.get("tactical_zone_label"), zone.get("zone_label"))
        if label:
            return label
    if observation is None:
        return "待接入"
    x = _to_float(observation.get("x"))
    y = _to_float(observation.get("y"))
    if x is None or y is None:
        return "待接入"
    return f"画面 {x:.0f}, {y:.0f}"


def _heatmap_point_title(shot_id: Any, zone: dict[str, Any] | None) -> str:
    shot_label = _first_text(shot_id, "")
    if not zone:
        return shot_label
    zone_label = _first_text(zone.get("tactical_zone_label"), zone.get("zone_label"))
    if not zone_label:
        return shot_label
    if not shot_label:
        return zone_label
    return f"{shot_label} · {zone_label}"


def _observation_frame(observation: dict[str, Any] | None) -> int | None:
    if not observation:
        return None
    return _to_int(observation.get("frame_index"))


def _result_label(shot: dict[str, Any]) -> str:
    result = _first_text(
        shot.get("result"),
        shot.get("outcome"),
        shot.get("point_result"),
        shot.get("status"),
    )
    return result or "待判定"


def _confidence_label(shot: dict[str, Any]) -> str:
    value = _to_float(shot.get("confidence"))
    if value is None:
        topk = shot.get("topk")
        if isinstance(topk, list) and topk and isinstance(topk[0], dict):
            value = _to_float(topk[0].get("score"))
    if value is None:
        return "--"
    return f"{value * 100:.0f}%"


def _rally_duration_label(shots: list[dict[str, Any]]) -> str:
    times = [_to_float(shot.get("seek_time_s")) for shot in shots]
    times = [time for time in times if time is not None]
    if not times:
        return "--"
    duration = max(times) - min(times)
    if duration <= 0:
        return "0.0 s"
    return f"{duration:.1f} s"


def _role_distance_label(pose_observations: list[dict[str, Any]], role: str) -> str:
    points = []
    for observation in pose_observations:
        instances = observation.get("instances")
        if not isinstance(instances, list):
            continue
        for instance in instances:
            if not isinstance(instance, dict) or _normalize_role(instance.get("role")) != role:
                continue
            bbox = instance.get("bbox")
            if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
                continue
            left, top, right, bottom = (_to_float(value) for value in bbox[:4])
            if None in {left, top, right, bottom}:
                continue
            points.append(((left + right) / 2, (top + bottom) / 2))
            break
    if len(points) < 2:
        return "待接入"
    distance = 0.0
    for index in range(1, len(points)):
        distance += math.hypot(points[index][0] - points[index - 1][0], points[index][1] - points[index - 1][1])
    return f"{distance:.0f} px"


def _peak_shuttle_speed_label(shuttle_observations: list[dict[str, Any]]) -> str:
    peak = 0.0
    previous = None
    for row in shuttle_observations:
        if not row.get("visible"):
            continue
        if previous is not None:
            motion = _motion_between(previous, row)
            if motion is not None:
                peak = max(peak, motion["speed"])
        previous = row
    if peak <= 0:
        return "待接入"
    return f"{peak:.0f} px/s"


def _presentation_duration_seconds(
    video_manifest: dict[str, Any],
    video: dict[str, Any],
    shots: list[dict[str, Any]],
) -> float:
    duration = _to_float(video.get("duration_s")) or _video_duration_seconds(video_manifest)
    if duration is not None and duration > 0:
        return duration
    shot_times = [_to_float(shot.get("seek_time_s")) for shot in shots]
    shot_times = [time for time in shot_times if time is not None]
    if shot_times:
        return max(shot_times) + 5.0
    return 0.0


def _playback_segments(frame_rows: list[dict[str, Any]], fps: float | None) -> list[dict[str, Any]]:
    if fps is None or fps <= 0:
        return []
    frames = sorted(
        {
            frame
            for row in frame_rows
            if isinstance(row, dict) and (frame := _to_int(row.get("frame_index"))) is not None
        }
    )
    if not frames:
        return []

    gap_threshold = max(3, int(round(fps)))
    raw_segments: list[tuple[int, int]] = []
    start = frames[0]
    previous = frames[0]
    for frame in frames[1:]:
        if frame - previous > gap_threshold:
            raw_segments.append((start, previous))
            start = frame
        previous = frame
    raw_segments.append((start, previous))

    return [
        {
            "index": index,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "start_s": start_frame / fps,
            "end_s": (end_frame + 1) / fps,
            "label": f"Rally {index}",
        }
        for index, (start_frame, end_frame) in enumerate(raw_segments, start=1)
    ]


def _video_duration_seconds(video_manifest: Any) -> float | None:
    if not isinstance(video_manifest, dict):
        return None
    duration = _to_float(video_manifest.get("duration_s"))
    if duration is not None:
        return duration
    frame_count = _to_int(video_manifest.get("frame_count"))
    fps = _to_float(video_manifest.get("fps"))
    if frame_count is None or fps is None or fps <= 0:
        return None
    return frame_count / fps


def _timeline_position(time_s: float, duration_s: float) -> float:
    if duration_s <= 0:
        return 0.0
    return _clamp((time_s / duration_s) * 100, 0, 100)


def _format_timecode(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "00:00"
    total_seconds = int(seconds)
    minutes = total_seconds // 60
    second = total_seconds % 60
    return f"{minutes:02d}:{second:02d}"


def _dict_or_empty(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _first_text(*values: Any) -> str:
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return ""


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def _normalize_topk(action: dict[str, Any]) -> list[dict[str, Any]]:
    rows = action.get("topk", action.get("top_k", []))
    normalized: list[dict[str, Any]] = []
    if not isinstance(rows, list):
        return normalized
    for row in rows:
        if not isinstance(row, dict):
            continue
        candidate = {
            "label": row.get("label", "unknown"),
            "score": row.get("score", row.get("confidence", 0.0)),
        }
        if row.get("raw_label"):
            candidate["raw_label"] = row.get("raw_label")
        normalized.append(candidate)
    return normalized


def _action_diagnostics(action: dict[str, Any]) -> dict[str, Any]:
    metadata = _dict_or_empty(action.get("metadata"))
    diagnostics = metadata.get("diagnostics")
    if not isinstance(diagnostics, dict):
        diagnostics = action.get("diagnostics")
    return diagnostics if isinstance(diagnostics, dict) else {}


def _shot_landing_proxy(shot: dict[str, Any]) -> dict[str, Any]:
    summary = _dict_or_empty(shot.get("summary"))
    proxy = summary.get("landing_proxy")
    return proxy if isinstance(proxy, dict) else {}


def _gold_action_labels(action: dict[str, Any], shot: dict[str, Any]) -> dict[str, str]:
    sources = []
    for container in (
        action,
        _dict_or_empty(action.get("metadata")),
        shot,
        _dict_or_empty(shot.get("metadata")),
    ):
        eval_data = _dict_or_empty(container.get("eval"))
        if eval_data:
            sources.append(eval_data)
    return {
        "gold_major": _first_text(*(source.get("gold_major") for source in sources)),
        "gold_minor": _first_text(*(source.get("gold_minor") for source in sources)),
    }


def _action_hitter_role(action: dict[str, Any]) -> str:
    metadata = action.get("metadata")
    if not isinstance(metadata, dict):
        return ""
    return _normalize_role(metadata.get("hitter_role"))


def _shot_hitter_role(shot: dict[str, Any]) -> str:
    hitter = shot.get("hitter")
    if not isinstance(hitter, dict):
        return ""
    return _normalize_role(hitter.get("role")) or _normalize_role(hitter.get("role_hint"))


def _normalize_role(value: Any) -> str:
    role = str(value or "").lower()
    return role if role in {"top", "bottom", "middle"} else ""


def _json_summary(artifacts: dict[str, ArtifactReadResult]) -> dict[str, Any]:
    return {
        "run_manifest": _compact(artifacts["run_manifest"].data),
        "video_manifest": _compact(artifacts["video_manifest"].data),
        "cache_index": _compact(artifacts["cache_index"].data),
        "quality_report": _compact(artifacts["quality_report"].data),
    }


def _compact(value: Any) -> Any:
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        return {"count": len(value)}
    return {}


def _frame_to_seconds(frame: Any, fps: float | None) -> float | None:
    frame_index = _to_int(frame)
    if frame_index is None or fps is None or fps <= 0:
        return None
    return frame_index / fps


def _to_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value: Any) -> int | None:
    try:
        if value is None or value == "":
            return None
        return int(value)
    except (TypeError, ValueError):
        return None

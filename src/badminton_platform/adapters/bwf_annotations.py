from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


IGNORED_EVENT_TYPES = {"SET_START", "SET_END"}
KNOWN_EVENT_TYPES = IGNORED_EVENT_TYPES | {"RALLY_START", "SHOT", "RALLY_END"}


@dataclass(frozen=True)
class RallySegment:
    index: int
    start_event_id: str
    end_event_id: str
    start_frame: int
    end_frame: int
    start_time_s: float
    end_time_s: float
    duration_s: float
    fps: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnnotatedShot:
    index: int
    source_event_id: str
    frame: int
    timestamp_s: float
    player: str
    major: str
    minor: str
    hand: str | None
    is_serve: bool
    source_details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnnotatedRally:
    index: int
    rally_id: str
    start_event_id: str
    end_event_id: str
    start_frame: int
    end_frame: int
    start_time_s: float
    end_time_s: float
    duration_s: float
    fps: float
    shots: list[AnnotatedShot]
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_rally_segments(annotation_path: str | Path, fps: float | None = None, limit: int | None = None) -> list[RallySegment]:
    data = json.loads(Path(annotation_path).read_text(encoding="utf-8"))
    events = data.get("events")
    if not isinstance(events, list):
        raise ValueError("annotation JSON must contain an events list")
    if limit is not None and limit <= 0:
        return []

    resolved_fps = _resolve_fps(data, fps)
    segments: list[RallySegment] = []
    pending_start: dict[str, Any] | None = None
    reached_limit = False

    for event in events:
        if not isinstance(event, dict):
            raise ValueError("annotation events must be objects")
        event_type = event.get("type")
        _validate_event_type(event_type)
        if event_type == "RALLY_START":
            if pending_start is not None:
                raise ValueError("RALLY_START encountered before previous RALLY_END")
            pending_start = event
        elif event_type == "SHOT":
            if pending_start is None:
                raise ValueError("SHOT encountered outside rally")
            _event_frame(event, "SHOT")
            _event_details(event, "SHOT")
        elif event_type == "RALLY_END" and pending_start is not None:
            segments.append(_make_segment(len(segments) + 1, pending_start, event, resolved_fps))
            pending_start = None
            if limit is not None and len(segments) >= limit:
                reached_limit = True
                break
        elif event_type == "RALLY_END":
            raise ValueError("RALLY_END encountered outside rally")

    if pending_start is not None and not reached_limit:
        raise ValueError("missing RALLY_END for RALLY_START")

    return segments


def load_annotated_rallies(
    annotation_path: str | Path,
    fps: float | None = None,
    limit: int | None = 3,
    include_serves: bool = True,
) -> list[AnnotatedRally]:
    data = json.loads(Path(annotation_path).read_text(encoding="utf-8"))
    events = data.get("events")
    if not isinstance(events, list):
        raise ValueError("annotation JSON must contain an events list")
    if limit is not None and limit <= 0:
        return []

    resolved_fps = _resolve_fps(data, fps)
    rallies: list[AnnotatedRally] = []
    pending_start: dict[str, Any] | None = None
    pending_shots: list[dict[str, Any]] = []
    reached_limit = False

    for event in events:
        if not isinstance(event, dict):
            raise ValueError("annotation events must be objects")
        event_type = event.get("type")
        _validate_event_type(event_type)
        if event_type in IGNORED_EVENT_TYPES:
            continue
        _event_frame(event, str(event_type))
        _event_details(event, str(event_type))

        if event_type == "RALLY_START":
            if pending_start is not None:
                raise ValueError("RALLY_START encountered before previous RALLY_END")
            pending_start = event
            pending_shots = []
        elif event_type == "SHOT":
            if pending_start is None:
                raise ValueError("SHOT encountered outside rally")
            pending_shots.append(event)
        elif event_type == "RALLY_END" and pending_start is not None:
            rallies.append(
                _make_annotated_rally(
                    len(rallies) + 1,
                    pending_start,
                    pending_shots,
                    event,
                    resolved_fps,
                    include_serves,
                )
            )
            pending_start = None
            pending_shots = []
            if limit is not None and len(rallies) >= limit:
                reached_limit = True
                break
        elif event_type == "RALLY_END":
            raise ValueError("RALLY_END encountered outside rally")

    if pending_start is not None and not reached_limit:
        raise ValueError("missing RALLY_END for RALLY_START")

    return rallies


def _resolve_fps(data: dict[str, Any], explicit_fps: float | None) -> float:
    fps = explicit_fps
    if fps is None:
        video_info = data.get("video_info")
        if isinstance(video_info, dict):
            fps = video_info.get("fps")
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or fps <= 0:
        raise ValueError("fps is required; pass fps or include video_info.fps")
    return float(fps)


def _make_segment(index: int, start: dict[str, Any], end: dict[str, Any], fps: float) -> RallySegment:
    start_frame = _event_frame(start, "RALLY_START")
    end_frame = _event_frame(end, "RALLY_END")
    if end_frame < start_frame:
        raise ValueError(f"RALLY_END frame {end_frame} is before RALLY_START frame {start_frame}")

    start_time_s = round(start_frame / fps, 6)
    end_time_s = round(end_frame / fps, 6)
    return RallySegment(
        index=index,
        start_event_id=str(start.get("event_id", "")),
        end_event_id=str(end.get("event_id", "")),
        start_frame=start_frame,
        end_frame=end_frame,
        start_time_s=start_time_s,
        end_time_s=end_time_s,
        duration_s=round((end_frame - start_frame) / fps, 6),
        fps=fps,
    )


def _make_annotated_rally(
    index: int,
    start: dict[str, Any],
    shot_events: list[dict[str, Any]],
    end: dict[str, Any],
    fps: float,
    include_serves: bool,
) -> AnnotatedRally:
    start_frame = _event_frame(start, "RALLY_START")
    end_frame = _event_frame(end, "RALLY_END")
    if end_frame < start_frame:
        raise ValueError(f"RALLY_END frame {end_frame} is before RALLY_START frame {start_frame}")

    source_events = [start, *shot_events, end]
    for event in source_events:
        frame = _event_frame(event, str(event.get("type")))
        if frame < start_frame or frame > end_frame:
            raise ValueError(f"{event.get('type')} frame {frame} is outside rally bounds")

    shots: list[AnnotatedShot] = []
    if include_serves:
        shots.append(_make_annotated_shot(len(shots) + 1, start, fps, is_serve=True))
    for event in shot_events:
        shots.append(_make_annotated_shot(len(shots) + 1, event, fps, is_serve=False))

    start_time_s = round(start_frame / fps, 6)
    end_time_s = round(end_frame / fps, 6)
    return AnnotatedRally(
        index=index,
        rally_id=f"rally_{index:04d}",
        start_event_id=str(start.get("event_id", "")),
        end_event_id=str(end.get("event_id", "")),
        start_frame=start_frame,
        end_frame=end_frame,
        start_time_s=start_time_s,
        end_time_s=end_time_s,
        duration_s=round((end_frame - start_frame) / fps, 6),
        fps=fps,
        shots=shots,
        metadata={"winner": _event_details(end, "RALLY_END")},
    )


def _make_annotated_shot(index: int, event: dict[str, Any], fps: float, *, is_serve: bool) -> AnnotatedShot:
    event_type = "RALLY_START" if is_serve else "SHOT"
    details = _event_details(event, event_type)
    player_key = "serving_player" if is_serve else "player"
    player = _required_str(details, player_key, event_type)
    major = _required_str(details, "major", event_type)
    minor = _required_str(details, "minor", event_type)
    hand = details.get("hand")
    if hand is not None and (isinstance(hand, bool) or not isinstance(hand, str) or not hand):
        raise ValueError(f"{event_type}.details.hand must be a non-empty string")
    frame = _event_frame(event, event_type)
    return AnnotatedShot(
        index=index,
        source_event_id=str(event.get("event_id", "")),
        frame=frame,
        timestamp_s=round(frame / fps, 6),
        player=player,
        major=major,
        minor=minor,
        hand=hand,
        is_serve=is_serve,
        source_details=dict(details),
    )


def _event_frame(event: dict[str, Any], event_type: str) -> int:
    frame = event.get("frame")
    if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0:
        raise ValueError(f"{event_type} event has invalid frame: {frame!r}")
    return frame


def _validate_event_type(event_type: Any) -> None:
    if isinstance(event_type, bool) or not isinstance(event_type, str) or not event_type:
        raise ValueError(f"annotation event has invalid type: {event_type!r}")
    if event_type not in KNOWN_EVENT_TYPES:
        raise ValueError(f"unknown annotation event type: {event_type}")


def _event_details(event: dict[str, Any], event_type: str) -> dict[str, Any]:
    details = event.get("details")
    if not isinstance(details, dict):
        raise ValueError(f"{event_type} event details must be an object")
    return details


def _required_str(details: dict[str, Any], key: str, event_type: str) -> str:
    value = details.get(key)
    if isinstance(value, bool) or not isinstance(value, str) or not value:
        raise ValueError(f"{event_type}.details.{key} must be a non-empty string")
    return value

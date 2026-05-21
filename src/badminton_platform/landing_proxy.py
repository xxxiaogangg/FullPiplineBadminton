from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from statistics import median
from typing import Any

from badminton_platform.adapters.haoge_court_zones import build_court_geometry_from_payload


SCHEMA = "landing_proxy_v0"
DEFAULT_SAMPLE_COUNT = 3


def build_landing_proxies(
    shots: Sequence[Any],
    frame_observations: Sequence[Any],
    *,
    rally_end_frames: Mapping[str, Any] | int | None = None,
    court_payload: Mapping[str, Any] | None = None,
    sample_count: int = DEFAULT_SAMPLE_COUNT,
) -> dict[str, dict[str, Any]]:
    """Build one landing proxy per shot.

    The proxy uses only visible shuttle observations before the next hit, or before
    rally end for the final shot in a rally. It deliberately does not fall back to
    the first visible shuttle point after hit.
    """
    observations = _sorted_observations(frame_observations)
    grouped = _shots_by_rally(shots)
    proxies: dict[str, dict[str, Any]] = {}
    for rally_id, rally_shots in grouped.items():
        ordered = sorted(
            rally_shots,
            key=lambda shot: (
                _to_int(_field(shot, "hit_frame"))
                if _to_int(_field(shot, "hit_frame")) is not None
                else math.inf
            ),
        )
        for index, shot in enumerate(ordered):
            shot_id = str(_field(shot, "shot_id") or f"shot_{len(proxies) + 1:04d}")
            next_shot = ordered[index + 1] if index + 1 < len(ordered) else None
            proxy = estimate_landing_proxy(
                shot,
                observations,
                next_shot=next_shot,
                rally_end_frame=_rally_end_frame(rally_id, rally_end_frames),
                court_payload=court_payload,
                sample_count=sample_count,
            )
            proxies[shot_id] = proxy
    return proxies


def estimate_landing_proxy(
    shot: Any,
    frame_observations: Sequence[Any],
    *,
    next_shot: Any | None = None,
    rally_end_frame: int | None = None,
    court_payload: Mapping[str, Any] | None = None,
    sample_count: int = DEFAULT_SAMPLE_COUNT,
) -> dict[str, Any]:
    hit_frame = _to_int(_field(shot, "hit_frame"))
    if hit_frame is None:
        return _missing_proxy("missing_hit_frame", source="missing_tracknet_window")

    boundary_frame: int | None
    boundary_kind: str
    source: str
    if next_shot is not None:
        boundary_frame = _to_int(_field(next_shot, "hit_frame"))
        boundary_kind = "next_hit_frame"
        source = "tracknet_pre_next_hit"
    else:
        boundary_frame = _to_int(rally_end_frame)
        boundary_kind = "rally_end_frame"
        source = "tracknet_rally_end"

    if boundary_frame is None or boundary_frame <= hit_frame:
        return _missing_proxy(
            "missing_window_boundary",
            source="missing_tracknet_window",
            window={"start_frame": hit_frame + 1, boundary_kind: boundary_frame},
        )

    observations = _sorted_observations(frame_observations)
    samples = _candidate_samples(
        observations,
        start_frame=hit_frame,
        boundary_frame=boundary_frame,
        include_boundary=False,
        sample_count=sample_count,
    )
    window = {
        "start_frame": hit_frame + 1,
        "end_frame": boundary_frame - 1,
        boundary_kind: boundary_frame,
    }
    if not samples:
        return _missing_proxy("no_visible_tracknet_samples", source="missing_tracknet_window", window=window)

    proxy = _proxy_from_samples(samples, source=source, window=window)
    court = court_payload or _court_for_frame(observations, proxy["frame_index"])
    if isinstance(court, Mapping):
        _attach_court_mapping(proxy, court)
    return proxy


def _proxy_from_samples(samples: list[dict[str, Any]], *, source: str, window: dict[str, Any]) -> dict[str, Any]:
    xs = [sample["x"] for sample in samples]
    ys = [sample["y"] for sample in samples]
    confidences = [
        confidence
        for sample in samples
        if (confidence := _to_float(sample.get("confidence"))) is not None
    ]
    last_sample = samples[-1]
    proxy: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "ok",
        "source": source,
        "confidence": round(sum(confidences) / len(confidences), 3) if confidences else 0.0,
        "frame_index": last_sample["frame_index"],
        "pixel": {
            "x": round(float(median(xs)), 3),
            "y": round(float(median(ys)), 3),
        },
        "samples": len(samples),
        "sample_frame_indices": [sample["frame_index"] for sample in samples],
        "aggregation": "median",
        "window": window,
    }
    timestamp = _to_float(last_sample.get("timestamp_s"))
    if timestamp is not None:
        proxy["timestamp_s"] = round(timestamp, 4)
    return proxy


def _attach_court_mapping(proxy: dict[str, Any], court: Mapping[str, Any]) -> None:
    pixel = proxy.get("pixel")
    if not isinstance(pixel, Mapping):
        return
    point = [pixel.get("x"), pixel.get("y")]
    geometry = build_court_geometry_from_payload(court)
    if geometry is None:
        proxy["court_status"] = "missing_court_mapping"
        return
    normalized = geometry.normalize(point)
    if normalized is None:
        proxy["court_status"] = "outside_court_geometry"
        return
    proxy["court"] = {
        "x": round(float(normalized["x"]), 6),
        "y": round(float(normalized["y"]), 6),
        "unit": "normalized",
    }
    zone = geometry.locate(point)
    if zone is not None:
        proxy["zone"] = zone


def _candidate_samples(
    observations: Sequence[Any],
    *,
    start_frame: int,
    boundary_frame: int,
    include_boundary: bool,
    sample_count: int,
) -> list[dict[str, Any]]:
    candidates = []
    for observation in observations:
        frame_index = _to_int(_field(observation, "frame_index"))
        if frame_index is None or frame_index <= start_frame:
            continue
        if include_boundary:
            if frame_index > boundary_frame:
                continue
        elif frame_index >= boundary_frame:
            continue
        sample = _shuttle_sample(observation, frame_index)
        if sample is not None:
            candidates.append(sample)
    count = max(1, int(sample_count))
    return candidates[-count:]


def _shuttle_sample(observation: Any, frame_index: int) -> dict[str, Any] | None:
    shuttle = _field(observation, "shuttle")
    if not isinstance(shuttle, Mapping):
        shuttle = observation if isinstance(observation, Mapping) else None
    if not isinstance(shuttle, Mapping):
        return None

    x, y = _xy(shuttle)
    visible = bool(shuttle.get("visible", x is not None and y is not None))
    if not visible or x is None or y is None:
        return None
    sample = {
        "frame_index": frame_index,
        "x": x,
        "y": y,
        "confidence": _to_float(shuttle.get("confidence", _field(observation, "confidence"))),
    }
    timestamp = _to_float(_field(observation, "timestamp_s"))
    if timestamp is not None:
        sample["timestamp_s"] = timestamp
    return sample


def _sorted_observations(frame_observations: Sequence[Any]) -> list[Any]:
    return sorted(
        list(frame_observations),
        key=lambda observation: (
            _to_int(_field(observation, "frame_index"))
            if _to_int(_field(observation, "frame_index")) is not None
            else math.inf
        ),
    )


def _shots_by_rally(shots: Sequence[Any]) -> dict[str, list[Any]]:
    grouped: dict[str, list[Any]] = {}
    for shot in shots:
        rally_id = str(_field(shot, "rally_id") or "")
        grouped.setdefault(rally_id, []).append(shot)
    return grouped


def _rally_end_frame(rally_id: str, rally_end_frames: Mapping[str, Any] | int | None) -> int | None:
    if isinstance(rally_end_frames, Mapping):
        return _to_int(rally_end_frames.get(rally_id))
    return _to_int(rally_end_frames)


def _court_for_frame(observations: Sequence[Any], frame_index: int | None) -> Mapping[str, Any] | None:
    selected: Mapping[str, Any] | None = None
    selected_frame: int | None = None
    first: Mapping[str, Any] | None = None
    for observation in observations:
        court = _field(observation, "court")
        if not isinstance(court, Mapping):
            continue
        if first is None:
            first = court
        current_frame = _to_int(_field(observation, "frame_index"))
        if frame_index is None or current_frame is None or current_frame > frame_index:
            continue
        if selected_frame is None or current_frame >= selected_frame:
            selected = court
            selected_frame = current_frame
    return selected or first


def _missing_proxy(
    reason: str,
    *,
    source: str,
    window: dict[str, Any] | None = None,
) -> dict[str, Any]:
    proxy: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "missing",
        "source": source,
        "confidence": 0.0,
        "reason": reason,
    }
    if window is not None:
        proxy["window"] = window
    return proxy


def _field(value: Any, key: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(key)
    return getattr(value, key, None)


def _xy(value: Mapping[str, Any]) -> tuple[float | None, float | None]:
    xy = value.get("xy")
    if isinstance(xy, Sequence) and not isinstance(xy, (str, bytes)) and len(xy) >= 2:
        return _to_float(xy[0]), _to_float(xy[1])
    return _to_float(value.get("x")), _to_float(value.get("y"))


def _to_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number

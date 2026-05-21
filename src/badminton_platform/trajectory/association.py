from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from badminton_platform.contracts import FrameObservation, Provenance


METHOD_ID = "trajectory_association_v0"


@dataclass(frozen=True)
class AssociatedShuttle:
    frame_index: int
    visible: bool
    x: float | None
    y: float | None
    confidence: float
    candidate_rank: int | None
    cost: float
    reason: str


@dataclass(frozen=True)
class TrajectoryAssociationResult:
    observations: list[FrameObservation]
    associated: list[AssociatedShuttle]
    summary: dict[str, Any]


@dataclass(frozen=True)
class _Candidate:
    rank: int | None
    x: float | None
    y: float | None
    confidence: float
    visible: bool
    source: str
    payload: dict[str, Any]


def associate_shuttle_observations(
    observations: list[FrameObservation],
    config: dict[str, Any] | None = None,
) -> TrajectoryAssociationResult:
    """Select one shuttle candidate per frame with a second-order motion model.

    The input can be plain TrackNet observations or observations with
    ``shuttle.candidates``. A missing state is always available, so the path can
    reject isolated high-confidence spikes when they violate velocity or
    acceleration constraints.
    """

    cfg = _config(config)
    ordered = sorted(observations, key=lambda row: row.frame_index)
    candidate_rows = [_candidate_row(observation, cfg["max_candidates"]) for observation in ordered]
    if not ordered:
        return TrajectoryAssociationResult(
            observations=[],
            associated=[],
            summary=_summary([], cfg),
        )

    selected_indices, costs = _viterbi(candidate_rows, ordered, cfg)
    associated = [
        _associated_from_candidate(observation, candidate_rows[index][candidate_index], costs[index])
        for index, (observation, candidate_index) in enumerate(zip(ordered, selected_indices))
    ]
    updated = [
        _apply_associated_observation(observation, candidate_rows[index][selected_indices[index]], associated[index])
        for index, observation in enumerate(ordered)
    ]
    return TrajectoryAssociationResult(
        observations=updated,
        associated=associated,
        summary=_summary(associated, cfg),
    )


def associate_shuttle_candidates(
    observations: list[Any],
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Dictionary-returning compatibility entry point for candidate association."""
    rows = [_observation_from_any(row) for row in observations]
    result = associate_shuttle_observations(rows, config)
    selected = [
        {
            "frame_index": item.frame_index,
            "visible": item.visible,
            "confidence": item.confidence,
            "candidate_rank": item.candidate_rank,
            "cost": item.cost,
            **({"xy": [item.x, item.y]} if item.visible and item.x is not None and item.y is not None else {}),
        }
        for item in result.associated
    ]
    frame_count = result.summary["associated_frame_count"]
    missing_count = result.summary["associated_missing_count"]
    visible = [item for item in result.associated if item.visible]
    mean_confidence = sum(item.confidence for item in visible) / len(visible) if visible else 0.0
    missing_ratio = missing_count / max(1, frame_count)
    quality_score = max(0.0, min(1.0, mean_confidence * (1.0 - missing_ratio)))
    return {
        "selected": selected,
        "diagnostics": {
            "frame_count": frame_count,
            "selected_count": result.summary["associated_visible_count"],
            "missing_count": missing_count,
            "secondary_candidate_count": result.summary["secondary_candidate_count"],
        },
        "quality": {
            "score": quality_score,
            "status": "ok" if quality_score >= 0.5 else "warning",
            "mean_confidence": mean_confidence,
            "missing_ratio": missing_ratio,
        },
        "observations": result.observations,
        "summary": result.summary,
    }


def _config(config: dict[str, Any] | None) -> dict[str, Any]:
    config = dict(config or {})
    max_speed = _positive_float(config.get("max_speed_px_per_frame", 180.0), "max_speed_px_per_frame")
    max_acceleration = _positive_float(config.get("max_acceleration_px", 260.0), "max_acceleration_px")
    return {
        "max_candidates": _positive_int(config.get("max_candidates", 5), "max_candidates"),
        "confidence_weight": _non_negative_float(config.get("confidence_weight", 1.0), "confidence_weight"),
        "rank_weight": _non_negative_float(config.get("rank_weight", 0.12), "rank_weight"),
        "speed_weight": _non_negative_float(config.get("speed_weight", 1.5), "speed_weight"),
        "acceleration_weight": _non_negative_float(
            config.get("acceleration_weight", 1.0),
            "acceleration_weight",
        ),
        "jerk_weight": _non_negative_float(config.get("jerk_weight", 0.5), "jerk_weight"),
        "missing_penalty": _non_negative_float(config.get("missing_penalty", 1.8), "missing_penalty"),
        "missing_transition_penalty": _non_negative_float(
            config.get("missing_transition_penalty", 0.2),
            "missing_transition_penalty",
        ),
        "low_confidence_penalty": _non_negative_float(
            config.get("low_confidence_penalty", 0.4),
            "low_confidence_penalty",
        ),
        "boundary_weight": _non_negative_float(config.get("boundary_weight", 0.35), "boundary_weight"),
        "boundary_margin_px": _non_negative_float(config.get("boundary_margin_px", 16.0), "boundary_margin_px"),
        "pose_prior_weight": _non_negative_float(config.get("pose_prior_weight", 0.0), "pose_prior_weight"),
        "pose_prior_max_distance_px": _positive_float(
            config.get("pose_prior_max_distance_px", 260.0),
            "pose_prior_max_distance_px",
        ),
        "max_speed_px_per_frame": max_speed,
        "max_acceleration_px": max_acceleration,
        "max_jerk_px": _positive_float(config.get("max_jerk_px", max_acceleration * 1.5), "max_jerk_px"),
    }


def _candidate_row(observation: FrameObservation, max_candidates: int) -> list[_Candidate]:
    shuttle = observation.shuttle if isinstance(observation.shuttle, dict) else {}
    candidates: list[_Candidate] = []
    payloads = shuttle.get("candidates")
    if isinstance(payloads, list):
        for index, payload in enumerate(payloads[:max_candidates], start=1):
            if not isinstance(payload, dict):
                continue
            candidate = _candidate_from_payload(payload, default_rank=index, source="heatmap_candidate")
            if candidate is not None:
                candidates.append(candidate)

    if not candidates:
        candidate = _candidate_from_payload(shuttle, default_rank=1, source="tracknet_argmax")
        if candidate is not None:
            candidates.append(candidate)

    candidates = _deduplicate_candidates(candidates)[:max_candidates]
    candidates.append(
        _Candidate(
            rank=None,
            x=None,
            y=None,
            confidence=0.0,
            visible=False,
            source="missing_state",
            payload={"source": "missing_state"},
        )
    )
    return candidates


def _candidate_from_payload(payload: dict[str, Any], *, default_rank: int, source: str) -> _Candidate | None:
    x, y = _xy_from_payload(payload)
    confidence = _optional_float(payload.get("confidence"))
    if confidence is None:
        confidence = _optional_float(payload.get("peak"))
    if confidence is None:
        confidence = 0.0
    visible = bool(payload.get("visible", x is not None and y is not None))
    if x is None or y is None:
        return None
    rank = _optional_int(payload.get("rank")) or default_rank
    return _Candidate(
        rank=rank,
        x=x,
        y=y,
        confidence=_clamp01(confidence),
        visible=visible,
        source=source,
        payload=dict(payload),
    )


def _xy_from_payload(payload: dict[str, Any]) -> tuple[float | None, float | None]:
    xy = payload.get("xy")
    if isinstance(xy, (list, tuple)) and len(xy) >= 2:
        return _optional_float(xy[0]), _optional_float(xy[1])
    return _optional_float(payload.get("x")), _optional_float(payload.get("y"))


def _deduplicate_candidates(candidates: list[_Candidate]) -> list[_Candidate]:
    seen: set[tuple[int, int]] = set()
    unique: list[_Candidate] = []
    for candidate in sorted(candidates, key=lambda item: (item.rank or 9999, -item.confidence)):
        if candidate.x is None or candidate.y is None:
            continue
        key = (round(candidate.x * 10), round(candidate.y * 10))
        if key in seen:
            continue
        seen.add(key)
        unique.append(candidate)
    return unique


def _viterbi(
    candidate_rows: list[list[_Candidate]],
    observations: list[FrameObservation],
    config: dict[str, Any],
) -> tuple[list[int], list[float]]:
    states: dict[tuple[int | None, int | None, int], float] = {}
    paths: dict[tuple[int | None, int | None, int], list[int]] = {}
    costs: dict[tuple[int | None, int | None, int], list[float]] = {}
    for index, candidate in enumerate(candidate_rows[0]):
        state = (None, None, index)
        unary = _unary_cost(candidate, observations[0], config)
        states[state] = unary
        paths[state] = [index]
        costs[state] = [unary]

    for frame_index in range(1, len(candidate_rows)):
        new_states: dict[tuple[int | None, int | None, int], float] = {}
        new_paths: dict[tuple[int | None, int | None, int], list[int]] = {}
        new_costs: dict[tuple[int | None, int | None, int], list[float]] = {}
        for state, state_cost in states.items():
            older_index, previous_previous_index, previous_index = state
            older = (
                candidate_rows[frame_index - 3][older_index]
                if older_index is not None and frame_index >= 3
                else None
            )
            previous_previous = (
                candidate_rows[frame_index - 2][previous_previous_index]
                if previous_previous_index is not None and frame_index >= 2
                else None
            )
            previous = candidate_rows[frame_index - 1][previous_index]
            for current_index, current in enumerate(candidate_rows[frame_index]):
                incremental = _unary_cost(current, observations[frame_index], config) + _transition_cost(
                    older,
                    previous_previous,
                    previous,
                    current,
                    observations[frame_index - 3] if frame_index >= 3 else None,
                    observations[frame_index - 2] if frame_index >= 2 else None,
                    observations[frame_index - 1],
                    observations[frame_index],
                    config,
                )
                candidate_cost = state_cost + incremental
                new_state = (previous_previous_index, previous_index, current_index)
                if candidate_cost >= new_states.get(new_state, float("inf")):
                    continue
                new_states[new_state] = candidate_cost
                new_paths[new_state] = [*paths[state], current_index]
                new_costs[new_state] = [*costs[state], incremental]
        states = new_states
        paths = new_paths
        costs = new_costs

    best_state = min(states, key=states.get)
    return paths[best_state], costs[best_state]


def _unary_cost(candidate: _Candidate, observation: FrameObservation, config: dict[str, Any]) -> float:
    if not candidate.visible or candidate.x is None or candidate.y is None:
        return config["missing_penalty"]

    confidence = max(candidate.confidence, 1e-6)
    cost = -math.log(confidence) * config["confidence_weight"]
    if candidate.rank is not None and candidate.rank > 1:
        cost += (candidate.rank - 1) * config["rank_weight"]
    if candidate.confidence < 0.5:
        cost += (0.5 - candidate.confidence) * config["low_confidence_penalty"]
    cost += _boundary_cost(candidate, observation, config)
    cost += _pose_prior_cost(candidate, observation, config)
    return cost


def _transition_cost(
    older: _Candidate | None,
    previous_previous: _Candidate | None,
    previous: _Candidate,
    current: _Candidate,
    older_observation: FrameObservation | None,
    previous_previous_observation: FrameObservation | None,
    previous_observation: FrameObservation,
    current_observation: FrameObservation,
    config: dict[str, Any],
) -> float:
    if not (_has_xy(previous) and _has_xy(current)):
        return config["missing_transition_penalty"]

    gap = max(1, current_observation.frame_index - previous_observation.frame_index)
    distance = _distance(previous, current)
    speed = distance / gap
    max_speed = config["max_speed_px_per_frame"]
    soft_speed = speed / max_speed
    cost = config["speed_weight"] * soft_speed * soft_speed
    if speed > max_speed:
        cost += config["speed_weight"] * ((speed - max_speed) / max_speed) ** 2 * 8.0

    if previous_previous is not None and previous_previous_observation is not None and _has_xy(previous_previous):
        first_gap = max(1, previous_observation.frame_index - previous_previous_observation.frame_index)
        first_velocity = _velocity(previous_previous, previous, first_gap)
        second_velocity = _velocity(previous, current, gap)
        acceleration = math.dist(first_velocity, second_velocity)
        max_acceleration = config["max_acceleration_px"]
        soft_acceleration = acceleration / max_acceleration
        cost += config["acceleration_weight"] * soft_acceleration * soft_acceleration
        if acceleration > max_acceleration:
            cost += config["acceleration_weight"] * ((acceleration - max_acceleration) / max_acceleration) ** 2 * 8.0
        if older is not None and older_observation is not None and _has_xy(older):
            older_gap = max(1, previous_previous_observation.frame_index - older_observation.frame_index)
            older_velocity = _velocity(older, previous_previous, older_gap)
            previous_acceleration = math.dist(older_velocity, first_velocity)
            jerk = abs(acceleration - previous_acceleration)
            max_jerk = config["max_jerk_px"]
            soft_jerk = jerk / max_jerk
            cost += config["jerk_weight"] * soft_jerk * soft_jerk
            if jerk > max_jerk:
                cost += config["jerk_weight"] * ((jerk - max_jerk) / max_jerk) ** 2 * 8.0
    return cost


def _boundary_cost(candidate: _Candidate, observation: FrameObservation, config: dict[str, Any]) -> float:
    width, height = _image_size_from_observation(observation)
    if candidate.x is None or candidate.y is None or width is None or height is None:
        return 0.0
    margin = config["boundary_margin_px"]
    overflow = max(
        0.0,
        margin - candidate.x,
        margin - candidate.y,
        candidate.x - (width - margin),
        candidate.y - (height - margin),
    )
    if overflow <= 0:
        return 0.0
    return config["boundary_weight"] * (overflow / max(margin, 1.0))


def _pose_prior_cost(candidate: _Candidate, observation: FrameObservation, config: dict[str, Any]) -> float:
    weight = config["pose_prior_weight"]
    if weight <= 0 or candidate.x is None or candidate.y is None:
        return 0.0
    points = _pose_anchor_points(observation)
    if not points:
        return 0.0
    nearest = min(math.dist((candidate.x, candidate.y), point) for point in points)
    return weight * min(nearest / config["pose_prior_max_distance_px"], 1.0)


def _pose_anchor_points(observation: FrameObservation) -> list[tuple[float, float]]:
    pose = observation.features.get("pose_coco17")
    if not isinstance(pose, dict):
        return []
    instances = pose.get("instances")
    if not isinstance(instances, list):
        return []
    points: list[tuple[float, float]] = []
    for instance in instances:
        if not isinstance(instance, dict):
            continue
        keypoints = instance.get("keypoints")
        scores = instance.get("scores")
        if isinstance(keypoints, list):
            for keypoint_index in (9, 10):
                if keypoint_index >= len(keypoints):
                    continue
                if isinstance(scores, list) and keypoint_index < len(scores):
                    score = _optional_float(scores[keypoint_index])
                    if score is not None and score < 0.2:
                        continue
                point = keypoints[keypoint_index]
                if isinstance(point, (list, tuple)) and len(point) >= 2:
                    x = _optional_float(point[0])
                    y = _optional_float(point[1])
                    if x is not None and y is not None:
                        points.append((x, y))
        bbox = instance.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            x1, y1, x2, y2 = (_optional_float(value) for value in bbox[:4])
            if x1 is not None and y1 is not None and x2 is not None and y2 is not None:
                points.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0))
    return points


def _associated_from_candidate(
    observation: FrameObservation,
    candidate: _Candidate,
    cost: float,
) -> AssociatedShuttle:
    if _has_xy(candidate):
        return AssociatedShuttle(
            frame_index=observation.frame_index,
            visible=True,
            x=float(candidate.x),
            y=float(candidate.y),
            confidence=candidate.confidence,
            candidate_rank=candidate.rank,
            cost=float(cost),
            reason=candidate.source,
        )
    return AssociatedShuttle(
        frame_index=observation.frame_index,
        visible=False,
        x=None,
        y=None,
        confidence=0.0,
        candidate_rank=None,
        cost=float(cost),
        reason="missing_state",
    )


def _apply_associated_observation(
    observation: FrameObservation,
    candidate: _Candidate,
    associated: AssociatedShuttle,
) -> FrameObservation:
    features = dict(observation.features)
    if observation.shuttle is not None:
        features.setdefault("shuttle_raw_tracknet", observation.shuttle)
    metadata = {
        "schema": METHOD_ID,
        "selected_candidate_rank": associated.candidate_rank,
        "selected_source": associated.reason,
        "selected_cost": associated.cost,
        "raw_candidate_count": _candidate_count(observation.shuttle),
    }
    features["shuttle_association"] = metadata
    if observation.shuttle is None and not associated.visible:
        return observation.model_copy(update={"features": features})

    shuttle: dict[str, Any] = {
        "visible": associated.visible,
        "confidence": associated.confidence,
        "source": METHOD_ID,
        "association": dict(metadata),
    }
    image_shape = _image_shape_payload(observation)
    if image_shape is not None:
        shuttle["image_shape"] = image_shape
    if observation.shuttle is not None and isinstance(observation.shuttle, dict):
        candidates = observation.shuttle.get("candidates")
        if isinstance(candidates, list):
            shuttle["candidates"] = candidates
    if _has_xy(candidate):
        shuttle["xy"] = [float(candidate.x), float(candidate.y)]
    return observation.model_copy(
        update={
            "shuttle": shuttle,
            "features": features,
            "confidence": max(observation.confidence, associated.confidence),
        }
    )


def _summary(associated: list[AssociatedShuttle], config: dict[str, Any]) -> dict[str, Any]:
    visible = [item for item in associated if item.visible]
    missing = len(associated) - len(visible)
    rank_switches = sum(
        1
        for item in visible
        if item.candidate_rank is not None and item.candidate_rank > 1
    )
    return {
        "schema": METHOD_ID,
        "associated_frame_count": len(associated),
        "associated_visible_count": len(visible),
        "associated_missing_count": missing,
        "secondary_candidate_count": rank_switches,
        "config": dict(config),
    }


def _candidate_count(shuttle: Any) -> int:
    if not isinstance(shuttle, dict):
        return 0
    candidates = shuttle.get("candidates")
    if isinstance(candidates, list):
        return len(candidates)
    return 1 if _xy_from_payload(shuttle) != (None, None) else 0


def _observation_from_any(row: Any) -> FrameObservation:
    if isinstance(row, FrameObservation):
        return row
    if not isinstance(row, dict):
        raise TypeError("trajectory association observations must be FrameObservation or dict rows")
    return FrameObservation(
        frame_index=int(row.get("frame_index", 0)),
        timestamp_s=float(row.get("timestamp_s", 0.0)),
        confidence=_clamp01(_optional_float(row.get("confidence")) or _shuttle_confidence(row.get("shuttle")) or 0.0),
        provenance=row.get("provenance")
        if isinstance(row.get("provenance"), Provenance)
        else Provenance(producer=METHOD_ID, method_id=METHOD_ID),
        player_boxes=list(row.get("player_boxes", [])) if isinstance(row.get("player_boxes", []), list) else [],
        shuttle=row.get("shuttle") if isinstance(row.get("shuttle"), dict) else None,
        court=row.get("court") if isinstance(row.get("court"), dict) else None,
        features=row.get("features") if isinstance(row.get("features"), dict) else {},
    )


def _shuttle_confidence(shuttle: Any) -> float | None:
    if not isinstance(shuttle, dict):
        return None
    return _optional_float(shuttle.get("confidence"))


def _has_xy(candidate: _Candidate) -> bool:
    return candidate.visible and candidate.x is not None and candidate.y is not None


def _distance(left: _Candidate, right: _Candidate) -> float:
    if left.x is None or left.y is None or right.x is None or right.y is None:
        return 0.0
    return math.dist((left.x, left.y), (right.x, right.y))


def _velocity(left: _Candidate, right: _Candidate, gap: int) -> tuple[float, float]:
    if left.x is None or left.y is None or right.x is None or right.y is None:
        return 0.0, 0.0
    return (right.x - left.x) / max(1, gap), (right.y - left.y) / max(1, gap)


def _image_size_from_observation(observation: FrameObservation) -> tuple[float | None, float | None]:
    shape = _image_shape_payload(observation)
    if shape is not None:
        return _optional_float(shape[1]), _optional_float(shape[0])
    return None, None


def _image_shape_payload(observation: FrameObservation) -> list[Any] | None:
    for payload in (observation.shuttle, observation.court, observation.features.get("pose_coco17")):
        if not isinstance(payload, dict):
            continue
        shape = payload.get("image_shape")
        if isinstance(shape, list) and len(shape) >= 2:
            return shape
    return None


def _optional_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"trajectory_association.{name} must be a positive integer")
    return int(value)


def _positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"trajectory_association.{name} must be a positive number")
    return float(value)


def _non_negative_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ValueError(f"trajectory_association.{name} must be a non-negative number")
    return float(value)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from badminton_platform.adapters.haoge_court_zones import normalize_court_point
from badminton_platform.contracts import FrameObservation


METHOD_ID = "pose_temporal_ema_v0"
DEFAULT_ROLES = ("top", "bottom")
COURT_FILTER_OVERRIDE_SCORE_SCALE = 0.9
HALF_COURT_NET_MARGIN_RATIO = 0.08


@dataclass(frozen=True)
class PoseTemporalSmootherResult:
    observations: list[FrameObservation]
    summary: dict[str, Any]


@dataclass(frozen=True)
class TrackBuildResult:
    tracks: dict[str, dict[int, dict[str, Any]]]
    blocked_frames: dict[str, set[int]]
    suppressed_frames: dict[str, set[int]]
    low_role_confidence_skipped: int
    court_filtered_skipped: int


@dataclass(frozen=True)
class RoleSelection:
    instance: dict[str, Any] | None
    candidate_key: str | None = None
    score: float = 0.0
    low_role_confidence_skipped: int = 0
    court_filtered_skipped: int = 0
    block_frame: bool = False
    suppress_original: bool = False


@dataclass(frozen=True)
class CandidateScore:
    candidate_key: str
    instance: dict[str, Any]
    score: float
    role_confidence: float


@dataclass(frozen=True)
class SmoothingStats:
    rejected_track_links: int = 0
    segment_resets: int = 0


def run_pose_temporal_smoother(
    observations: list[FrameObservation],
    config: dict[str, Any] | None = None,
) -> PoseTemporalSmootherResult:
    cfg = _config(config)
    ordered = sorted(observations, key=lambda row: row.frame_index)
    if not ordered:
        return PoseTemporalSmootherResult(observations=observations, summary=_summary(0, 0, 0))

    states = {
        observation.frame_index: {
            "observation": observation,
            "features": dict(observation.features),
            "pose": deepcopy(_pose_feature(observation)),
        }
        for observation in ordered
    }
    templates = [state["pose"] for state in states.values() if isinstance(state["pose"], dict)]
    if not templates:
        return PoseTemporalSmootherResult(observations=observations, summary=_summary(0, 0, 0))

    for state in states.values():
        pose = state["pose"]
        if isinstance(pose, dict):
            state["features"].setdefault("pose_coco17_raw", deepcopy(pose))

    track_build = _role_instances(states, cfg)
    selected_role_instances = track_build.tracks
    display_role_instances = deepcopy(selected_role_instances)
    interpolated_count, interpolation_stats = _interpolate_short_gaps(
        display_role_instances,
        states,
        track_build.blocked_frames,
        cfg,
    )
    smoothed, smoothing_stats = _ema_tracks(display_role_instances, track_build.blocked_frames, cfg)
    updated_by_frame, selected_instances, selected_observations, smoothed_instances, smoothed_observations = _apply_pose_layers(
        states,
        selected_role_instances,
        smoothed,
        templates[0],
        cfg,
        track_build.suppressed_frames,
    )
    updated_observations = [updated_by_frame.get(observation.frame_index, observation) for observation in observations]
    return PoseTemporalSmootherResult(
        observations=updated_observations,
        summary=_summary(
            smoothed_observations,
            smoothed_instances,
            interpolated_count,
            rejected_track_links=interpolation_stats.rejected_track_links + smoothing_stats.rejected_track_links,
            segment_resets=interpolation_stats.segment_resets + smoothing_stats.segment_resets,
            low_role_confidence_skipped=track_build.low_role_confidence_skipped,
            court_filtered_skipped=track_build.court_filtered_skipped,
            selected_observations=selected_observations,
            selected_instances=selected_instances,
        ),
    )


def _config(config: dict[str, Any] | None) -> dict[str, Any]:
    config = dict(config or {})
    roles = config.get("roles", DEFAULT_ROLES)
    if not isinstance(roles, (list, tuple)) or not roles or not all(isinstance(role, str) for role in roles):
        raise ValueError("pose temporal smoother roles must be a non-empty string list")
    return {
        "alpha": _alpha(config.get("alpha", 0.55)),
        "max_gap_frames": _non_negative_int(config.get("max_gap_frames", 3), "max_gap_frames"),
        "max_center_jump_px": _positive_float(config.get("max_center_jump_px", 160.0), "max_center_jump_px"),
        "max_center_jump_bbox_height_ratio": _positive_float(
            config.get("max_center_jump_bbox_height_ratio", 2.5),
            "max_center_jump_bbox_height_ratio",
        ),
        "max_keypoint_mean_jump_px": _positive_float(
            config.get("max_keypoint_mean_jump_px", 180.0),
            "max_keypoint_mean_jump_px",
        ),
        "min_role_confidence": _probability(config.get("min_role_confidence", 0.25), "min_role_confidence"),
        "court_filter_enabled": _boolean(config.get("court_filter_enabled", True), "court_filter_enabled"),
        "court_margin_ratio": _non_negative_float(config.get("court_margin_ratio", 0.08), "court_margin_ratio"),
        "court_filter_continuity_override_score": _probability(
            config.get("court_filter_continuity_override_score", 0.75),
            "court_filter_continuity_override_score",
        ),
        "court_filter_continuity_override_margin_ratio": _non_negative_float(
            config.get("court_filter_continuity_override_margin_ratio", 0.08),
            "court_filter_continuity_override_margin_ratio",
        ),
        "half_court_margin_ratio": _non_negative_float(
            config.get("half_court_margin_ratio", HALF_COURT_NET_MARGIN_RATIO),
            "half_court_margin_ratio",
        ),
        "continuity_weight": _probability(config.get("continuity_weight", 0.65), "continuity_weight"),
        "roles": tuple(roles),
    }


def _pose_feature(observation: FrameObservation) -> dict[str, Any] | None:
    pose = observation.features.get("pose_coco17")
    return pose if isinstance(pose, dict) else None


def _role_instances(states: dict[int, dict[str, Any]], config: dict[str, Any]) -> TrackBuildResult:
    roles = config["roles"]
    tracks: dict[str, dict[int, dict[str, Any]]] = {role: {} for role in roles}
    blocked_frames: dict[str, set[int]] = {role: set() for role in roles}
    suppressed_frames: dict[str, set[int]] = {role: set() for role in roles}
    previous_by_role: dict[str, tuple[int, dict[str, Any]]] = {}
    low_role_confidence_skipped = 0
    court_filtered_skipped = 0
    for frame_index, state in states.items():
        pose = state["pose"]
        if not isinstance(pose, dict):
            continue
        instances = pose.get("instances", [])
        if not isinstance(instances, list):
            continue
        observation = state["observation"]
        selections = _select_role_instances(
            instances,
            roles,
            observation.court,
            previous_by_role,
            frame_index,
            config,
        )
        for role, selection in selections.items():
            low_role_confidence_skipped += selection.low_role_confidence_skipped
            court_filtered_skipped += selection.court_filtered_skipped
            if selection.block_frame:
                blocked_frames[role].add(frame_index)
            if selection.suppress_original:
                suppressed_frames[role].add(frame_index)
            if selection.instance is not None:
                tracks[role][frame_index] = deepcopy(selection.instance)
                previous_by_role[role] = (frame_index, deepcopy(selection.instance))
    return TrackBuildResult(
        tracks=tracks,
        blocked_frames=blocked_frames,
        suppressed_frames=suppressed_frames,
        low_role_confidence_skipped=low_role_confidence_skipped,
        court_filtered_skipped=court_filtered_skipped,
    )


def _select_role_instances(
    instances: list[Any],
    roles: tuple[str, ...],
    court: dict[str, Any] | None,
    previous_by_role: dict[str, tuple[int, dict[str, Any]]],
    frame_index: int,
    config: dict[str, Any],
) -> dict[str, RoleSelection]:
    selections: dict[str, RoleSelection] = {}
    scored_by_role: dict[str, list[CandidateScore]] = {}
    for role in roles:
        scored, low_skipped, court_skipped = _scored_role_candidates(
            instances,
            role,
            court,
            previous_by_role.get(role),
            frame_index,
            config,
        )
        scored_by_role[role] = scored
        selections[role] = RoleSelection(
            instance=None,
            low_role_confidence_skipped=low_skipped,
            court_filtered_skipped=court_skipped,
            block_frame=low_skipped > 0 and court_skipped == 0 and not scored,
            suppress_original=court_skipped > 0 and not scored,
        )

    if len(roles) == 2:
        left_role, right_role = roles
        best_pair: tuple[float, CandidateScore | None, CandidateScore | None] | None = None
        left_options: list[CandidateScore | None] = [None, *scored_by_role[left_role]]
        right_options: list[CandidateScore | None] = [None, *scored_by_role[right_role]]
        for left in left_options:
            for right in right_options:
                if left is None and right is None:
                    continue
                if left is not None and right is not None and left.candidate_key == right.candidate_key:
                    continue
                score = (left.score if left is not None else 0.0) + (right.score if right is not None else 0.0)
                tie_break = (
                    (left.role_confidence if left is not None else 0.0)
                    + (right.role_confidence if right is not None else 0.0)
                ) / 1000.0
                combined = score + tie_break
                if best_pair is None or combined > best_pair[0]:
                    best_pair = (combined, left, right)
        if best_pair is not None:
            _, left, right = best_pair
            if left is not None:
                selections[left_role] = _selection_from_candidate(left, selections[left_role])
            if right is not None:
                selections[right_role] = _selection_from_candidate(right, selections[right_role])
        return selections

    used_keys: set[str] = set()
    for role in roles:
        for candidate in scored_by_role[role]:
            if candidate.candidate_key in used_keys:
                continue
            used_keys.add(candidate.candidate_key)
            selections[role] = _selection_from_candidate(candidate, selections[role])
            break
    return selections


def _scored_role_candidates(
    instances: list[Any],
    role: str,
    court: dict[str, Any] | None,
    previous: tuple[int, dict[str, Any]] | None,
    frame_index: int,
    config: dict[str, Any],
) -> tuple[list[CandidateScore], int, int]:
    scored: list[CandidateScore] = []
    low_role_confidence_skipped = 0
    court_filtered_skipped = 0
    for index, candidate in enumerate(instances):
        if not isinstance(candidate, dict):
            continue
        if not _should_evaluate_candidate_for_role(candidate, role, court):
            continue
        candidate_key = str(candidate.get("candidate_id") or f"frame_candidate_{index}")
        court_filter = _court_filter(candidate, court, config)
        if _is_low_role_confidence(candidate, config["min_role_confidence"]):
            low_role_confidence_skipped += 1
            continue
        track_score, components = _candidate_track_score(candidate, role, court, previous, frame_index, config)
        if court_filter["reject"]:
            if not _can_override_court_filter(components, court_filter, config):
                court_filtered_skipped += 1
                continue
            court_filter = {**court_filter, "status": "outside_continuity_override"}
            track_score = _clamp01(track_score * COURT_FILTER_OVERRIDE_SCORE_SCALE)
            components = {**components, "court_filter_override": True}
        else:
            components = {**components, "court_filter_override": False}
        instance = deepcopy(candidate)
        instance["role"] = role
        instance.setdefault("candidate_id", candidate_key)
        if candidate.get("role") != role and candidate.get("role") is not None:
            instance["source_role"] = candidate.get("role")
        instance["court_filter_status"] = court_filter["status"]
        instance["track_score"] = track_score
        instance["track_score_components"] = components
        if court_filter.get("point_status") is not None:
            instance["court_filter_point_status"] = court_filter["point_status"]
        if court_filter.get("outside_distance_ratio") is not None:
            instance["court_filter_outside_distance_px"] = court_filter["outside_distance_px"]
            instance["court_filter_outside_distance_ratio"] = court_filter["outside_distance_ratio"]
        scored.append(
            CandidateScore(
                candidate_key=candidate_key,
                instance=instance,
                score=track_score,
                role_confidence=components["role_confidence"],
            )
        )
    scored.sort(key=lambda item: (item.score, item.role_confidence), reverse=True)
    return scored, low_role_confidence_skipped, court_filtered_skipped


def _should_evaluate_candidate_for_role(candidate: dict[str, Any], role: str, court: dict[str, Any] | None) -> bool:
    hint = candidate.get("role")
    if hint not in DEFAULT_ROLES or hint == role:
        return True
    if not isinstance(court, dict):
        return False
    return candidate.get("role_assignment") == "image_half_candidate"


def _selection_from_candidate(candidate: CandidateScore, base: RoleSelection) -> RoleSelection:
    return RoleSelection(
        instance=candidate.instance,
        candidate_key=candidate.candidate_key,
        score=candidate.score,
        low_role_confidence_skipped=base.low_role_confidence_skipped,
        court_filtered_skipped=base.court_filtered_skipped,
    )


def _candidate_track_score(
    instance: dict[str, Any],
    role: str,
    court: dict[str, Any] | None,
    previous: tuple[int, dict[str, Any]] | None,
    frame_index: int,
    config: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    quality_score = _candidate_quality_score(instance)
    half_court_score, half_court_status = _half_court_score(instance, role, court, config)
    role_hint_score = _role_hint_score(instance, role)
    role_confidence = _clamp01(0.55 * half_court_score + 0.25 * role_hint_score + 0.20 * _role_confidence_score(instance))
    selection_score = _clamp01(0.65 * quality_score + 0.35 * role_confidence)
    continuity = _continuity_components(instance, previous, frame_index, config)
    if continuity["status"] in {"no_previous", "stale_previous"}:
        score = selection_score
    else:
        weight = config["continuity_weight"]
        score = (1.0 - weight) * selection_score + weight * continuity["continuity_score"]
    score = _clamp01(score)
    components = {
        "quality_score": quality_score,
        "selection_score": selection_score,
        "role_confidence": role_confidence,
        "role_hint_score": role_hint_score,
        "half_court_score": half_court_score,
        "half_court_status": half_court_status,
        **continuity,
    }
    return score, components


def _candidate_quality_score(instance: dict[str, Any]) -> float:
    bbox_score = _clamp01(_number(instance.get("bbox_score"), default=0.0))
    confidence = _clamp01(_number(instance.get("confidence"), default=0.0))
    keypoint_score = _keypoint_mean_score(instance.get("scores"))
    if keypoint_score is None:
        keypoint_score = confidence
    return _clamp01(0.4 * bbox_score + 0.4 * confidence + 0.2 * keypoint_score)


def _keypoint_mean_score(scores: Any) -> float | None:
    if not isinstance(scores, Sequence) or isinstance(scores, (str, bytes)):
        return None
    values = [_number(value, default=math.nan) for value in scores]
    values = [value for value in values if math.isfinite(value)]
    if not values:
        return None
    return _clamp01(sum(values) / len(values))


def _half_court_score(
    instance: dict[str, Any],
    role: str,
    court: dict[str, Any] | None,
    config: dict[str, Any],
) -> tuple[float, str]:
    normalized = _normalized_reference_point(instance, court)
    if normalized is None:
        return _role_hint_score(instance, role), "missing_court_point"
    y = normalized["y"]
    margin = max(config["half_court_margin_ratio"], 1e-6)
    if role == "top":
        if y <= 0.5:
            return 1.0, "top_half"
        return _clamp01(1.0 - (y - 0.5) / margin) * 0.5, "bottom_half_near_net" if y <= 0.5 + margin else "bottom_half"
    if role == "bottom":
        if y >= 0.5:
            return 1.0, "bottom_half"
        return _clamp01(1.0 - (0.5 - y) / margin) * 0.5, "top_half_near_net" if y >= 0.5 - margin else "top_half"
    return 0.5, "unsupported_role"


def _normalized_reference_point(instance: dict[str, Any], court: dict[str, Any] | None) -> dict[str, float] | None:
    if not isinstance(court, dict):
        return None
    points = _instance_reference_points(instance)
    for name in ("foot_point", "bbox_center"):
        point = points.get(name)
        if point is None:
            continue
        normalized = normalize_court_point(
            point,
            court_info=court.get("court_info"),
            grid_points=court.get("grid_points"),
        )
        if normalized is not None:
            x = _number(normalized.get("x"), default=math.nan)
            y = _number(normalized.get("y"), default=math.nan)
            if math.isfinite(x) and math.isfinite(y):
                return {"x": _clamp01(x), "y": _clamp01(y)}
    return None


def _role_hint_score(instance: dict[str, Any], role: str) -> float:
    hint = instance.get("role")
    if hint == role:
        return 1.0
    if hint in {None, "", "candidate", "middle", "unknown"}:
        return 0.5
    return 0.1


def _continuity_components(
    instance: dict[str, Any],
    previous: tuple[int, dict[str, Any]] | None,
    frame_index: int,
    config: dict[str, Any],
) -> dict[str, Any]:
    if previous is None:
        return {
            "status": "no_previous",
            "continuity_score": 1.0,
            "center_distance_px": None,
            "center_stability": 1.0,
            "size_stability": 1.0,
        }
    previous_frame, previous_instance = previous
    frame_span = max(1, frame_index - previous_frame)
    if frame_span > config["max_gap_frames"] + 1:
        return {
            "status": "stale_previous",
            "continuity_score": 1.0,
            "center_distance_px": None,
            "center_stability": 1.0,
            "size_stability": 1.0,
            "frame_span": frame_span,
        }
    bbox = _validated_bbox(instance.get("bbox"))
    previous_bbox = _validated_bbox(previous_instance.get("bbox"))
    if bbox is None or previous_bbox is None:
        return {
            "status": "missing_bbox",
            "continuity_score": 0.5,
            "center_distance_px": None,
            "center_stability": 0.5,
            "size_stability": 0.5,
            "frame_span": frame_span,
        }
    center_distance = _bbox_center_distance(previous_bbox, bbox)
    center_limit = max(
        config["max_center_jump_px"],
        config["max_center_jump_bbox_height_ratio"] * max(_bbox_height(previous_bbox), _bbox_height(bbox), 1.0),
    )
    span_limit = center_limit * frame_span
    center_stability = _clamp01(1.0 - center_distance / max(span_limit, 1.0))
    size_stability = _bbox_size_stability(previous_bbox, bbox)
    continuity_score = _clamp01(0.7 * center_stability + 0.3 * size_stability)
    return {
        "status": "stable" if center_distance <= span_limit else "large_jump",
        "continuity_score": continuity_score,
        "center_distance_px": center_distance,
        "center_stability": center_stability,
        "size_stability": size_stability,
        "frame_span": frame_span,
    }


def _can_override_court_filter(
    components: dict[str, Any],
    court_filter: dict[str, Any],
    config: dict[str, Any],
) -> bool:
    return (
        components.get("status") == "stable"
        and _number(components.get("continuity_score"), default=0.0)
        >= config["court_filter_continuity_override_score"]
        and _number(court_filter.get("outside_distance_ratio"), default=1.0)
        <= config["court_filter_continuity_override_margin_ratio"]
    )


def _court_filter(instance: dict[str, Any], court: dict[str, Any] | None, config: dict[str, Any]) -> dict[str, Any]:
    if not config["court_filter_enabled"]:
        return {"status": "disabled", "reject": False}
    if not isinstance(court, dict):
        return {"status": "missing_court", "reject": False}
    polygon = _court_polygon(court)
    if polygon is None:
        return {"status": "invalid_court", "reject": False}
    points = _instance_reference_points(instance)
    if not points:
        return {"status": "missing_reference_point", "reject": False}
    expanded = _expand_polygon(polygon, config["court_margin_ratio"])
    point_status = {name: _point_in_polygon(point, expanded) for name, point in points.items()}
    inside = any(point_status.values())
    outside_distance_px = 0.0 if inside else min(_point_polygon_distance(point, expanded) for point in points.values())
    outside_distance_ratio = outside_distance_px / max(_polygon_diagonal(expanded), 1.0)
    return {
        "status": "inside" if inside else "outside",
        "reject": not inside,
        "point_status": point_status,
        "outside_distance_px": outside_distance_px,
        "outside_distance_ratio": outside_distance_ratio,
    }


def _court_polygon(court: dict[str, Any]) -> tuple[tuple[float, float], ...] | None:
    court_info = court.get("court_info")
    corners = _corners_from_court_info(court_info)
    if corners is not None:
        return corners
    return _corners_from_grid_points(court.get("grid_points"))


def _corners_from_court_info(court_info: Any) -> tuple[tuple[float, float], ...] | None:
    if not isinstance(court_info, Sequence) or isinstance(court_info, (str, bytes)) or len(court_info) < 6:
        return None
    top_left = _point(court_info[0])
    top_right = _point(court_info[1])
    bottom_left = _point(court_info[4])
    bottom_right = _point(court_info[5])
    if None in (top_left, top_right, bottom_left, bottom_right):
        return None
    return (top_left, top_right, bottom_right, bottom_left)


def _corners_from_grid_points(grid_points: Any) -> tuple[tuple[float, float], ...] | None:
    if not isinstance(grid_points, Sequence) or isinstance(grid_points, (str, bytes)):
        return None
    column_count = _grid_column_count(len(grid_points))
    if column_count is None:
        return None
    row_count = len(grid_points) // column_count
    top_left = _point(grid_points[0])
    top_right = _point(grid_points[column_count - 1])
    bottom_left = _point(grid_points[(row_count - 1) * column_count])
    bottom_right = _point(grid_points[row_count * column_count - 1])
    if None in (top_left, top_right, bottom_left, bottom_right):
        return None
    return (top_left, top_right, bottom_right, bottom_left)


def _grid_column_count(point_count: int) -> int | None:
    if point_count >= 10 and point_count % 5 == 0:
        return 5
    if point_count >= 8 and point_count % 4 == 0:
        return 4
    return None


def _instance_reference_points(instance: dict[str, Any]) -> dict[str, tuple[float, float]]:
    points: dict[str, tuple[float, float]] = {}
    bbox = _validated_bbox(instance.get("bbox"))
    if bbox is not None:
        points["bbox_center"] = _bbox_center(bbox)
        points["foot_point"] = ((bbox[0] + bbox[2]) / 2.0, max(bbox[1], bbox[3]))
    ankle_point = _ankle_foot_point(instance.get("keypoints"), instance.get("scores"))
    if ankle_point is not None:
        points["foot_point"] = ankle_point
    return points


def _ankle_foot_point(keypoints: Any, scores: Any) -> tuple[float, float] | None:
    if not isinstance(keypoints, Sequence) or isinstance(keypoints, (str, bytes)) or len(keypoints) <= 16:
        return None
    ankle_points: list[tuple[float, float]] = []
    for index in (15, 16):
        if _keypoint_score(scores, index) <= 0.05:
            continue
        point = _point(keypoints[index])
        if point is not None:
            ankle_points.append(point)
    if not ankle_points:
        return None
    return (
        sum(point[0] for point in ankle_points) / len(ankle_points),
        max(point[1] for point in ankle_points),
    )


def _keypoint_score(scores: Any, index: int) -> float:
    if isinstance(scores, Sequence) and not isinstance(scores, (str, bytes)) and len(scores) > index:
        return _number(scores[index], default=1.0)
    return 1.0


def _expand_polygon(
    polygon: tuple[tuple[float, float], ...],
    margin_ratio: float,
) -> tuple[tuple[float, float], ...]:
    if margin_ratio <= 0:
        return polygon
    center_x = sum(point[0] for point in polygon) / len(polygon)
    center_y = sum(point[1] for point in polygon) / len(polygon)
    scale = 1.0 + 2.0 * margin_ratio
    return tuple((center_x + (x - center_x) * scale, center_y + (y - center_y) * scale) for x, y in polygon)


def _point_in_polygon(point: tuple[float, float], polygon: tuple[tuple[float, float], ...]) -> bool:
    x, y = point
    inside = False
    previous = polygon[-1]
    for current in polygon:
        if _point_on_segment(point, previous, current):
            return True
        xi, yi = current
        xj, yj = previous
        intersects = (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi
        if intersects:
            inside = not inside
        previous = current
    return inside


def _point_polygon_distance(point: tuple[float, float], polygon: tuple[tuple[float, float], ...]) -> float:
    previous = polygon[-1]
    distances: list[float] = []
    for current in polygon:
        distances.append(_point_segment_distance(point, previous, current))
        previous = current
    return min(distances) if distances else math.inf


def _polygon_diagonal(polygon: tuple[tuple[float, float], ...]) -> float:
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    return ((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2) ** 0.5


def _point_segment_distance(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    px, py = point
    sx, sy = start
    ex, ey = end
    dx = ex - sx
    dy = ey - sy
    length_sq = dx * dx + dy * dy
    if length_sq <= 1e-12:
        return ((px - sx) ** 2 + (py - sy) ** 2) ** 0.5
    ratio = _clamp01(((px - sx) * dx + (py - sy) * dy) / length_sq)
    closest_x = sx + ratio * dx
    closest_y = sy + ratio * dy
    return ((px - closest_x) ** 2 + (py - closest_y) ** 2) ** 0.5


def _point_on_segment(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> bool:
    px, py = point
    sx, sy = start
    ex, ey = end
    cross = (px - sx) * (ey - sy) - (py - sy) * (ex - sx)
    if abs(cross) > 1e-6:
        return False
    dot = (px - sx) * (ex - sx) + (py - sy) * (ey - sy)
    if dot < -1e-6:
        return False
    length_sq = (ex - sx) ** 2 + (ey - sy) ** 2
    return dot <= length_sq + 1e-6


def _interpolate_short_gaps(
    role_instances: dict[str, dict[int, dict[str, Any]]],
    states: dict[int, dict[str, Any]],
    blocked_frames: dict[str, set[int]],
    config: dict[str, Any],
) -> tuple[int, SmoothingStats]:
    observation_frames = sorted(states)
    interpolated = 0
    rejected_links = 0
    for role, track in role_instances.items():
        known_frames = sorted(track)
        for left_frame, right_frame in zip(known_frames, known_frames[1:]):
            gap = right_frame - left_frame - 1
            if gap <= 0 or gap > config["max_gap_frames"]:
                continue
            if any(left_frame < frame < right_frame for frame in blocked_frames.get(role, set())):
                continue
            left = track[left_frame]
            right = track[right_frame]
            if not _can_link(left, right, right_frame - left_frame, config):
                rejected_links += 1
                continue
            for frame_index in observation_frames:
                if frame_index <= left_frame or frame_index >= right_frame or frame_index in track:
                    continue
                ratio = (frame_index - left_frame) / (right_frame - left_frame)
                track[frame_index] = _interpolate_instance(left, right, ratio, role, left_frame, right_frame)
                interpolated += 1
    return interpolated, SmoothingStats(rejected_track_links=rejected_links, segment_resets=rejected_links)


def _ema_tracks(
    role_instances: dict[str, dict[int, dict[str, Any]]],
    blocked_frames: dict[str, set[int]],
    config: dict[str, Any],
) -> tuple[dict[int, dict[str, dict[str, Any]]], SmoothingStats]:
    by_frame: dict[int, dict[str, dict[str, Any]]] = {}
    rejected_links = 0
    segment_resets = 0
    for role, track in role_instances.items():
        previous_frame: int | None = None
        previous_raw: dict[str, Any] | None = None
        previous_smoothed: dict[str, Any] | None = None
        for frame_index in sorted(track):
            current = deepcopy(track[frame_index])
            if (
                previous_smoothed is None
                or previous_raw is None
                or previous_frame is None
                or frame_index - previous_frame > config["max_gap_frames"] + 1
            ):
                smoothed = current
            elif any(previous_frame < frame < frame_index for frame in blocked_frames.get(role, set())):
                smoothed = current
                segment_resets += 1
            elif _can_link(previous_raw, current, frame_index - previous_frame, config):
                smoothed = _ema_instance(current, previous_smoothed, config["alpha"])
            else:
                smoothed = current
                rejected_links += 1
                segment_resets += 1
            smoothed["role"] = role
            smoothed["temporal_smoothing"] = {
                "source": METHOD_ID,
                "alpha": config["alpha"],
                "max_gap_frames": config["max_gap_frames"],
                "max_center_jump_px": config["max_center_jump_px"],
            }
            by_frame.setdefault(frame_index, {})[role] = smoothed
            previous_frame = frame_index
            previous_raw = current
            previous_smoothed = smoothed
    return by_frame, SmoothingStats(rejected_track_links=rejected_links, segment_resets=segment_resets)


def _apply_pose_layers(
    states: dict[int, dict[str, Any]],
    selected_tracks: dict[str, dict[int, dict[str, Any]]],
    smoothed: dict[int, dict[str, dict[str, Any]]],
    template: dict[str, Any],
    config: dict[str, Any],
    suppressed_frames: dict[str, set[int]],
) -> tuple[dict[int, FrameObservation], int, int, int, int]:
    updated: dict[int, FrameObservation] = {}
    selected_instances = 0
    selected_frames: set[int] = set()
    smoothed_instances = 0
    smoothed_frames: set[int] = set()
    suppressed_by_frame: dict[int, set[str]] = {}
    for role, frames in suppressed_frames.items():
        for frame_index in frames:
            suppressed_by_frame.setdefault(frame_index, set()).add(role)

    selected_by_frame: dict[int, dict[str, dict[str, Any]]] = {}
    for role, frames in selected_tracks.items():
        for frame_index, instance in frames.items():
            selected_by_frame.setdefault(frame_index, {})[role] = instance

    raw_pose_frames = {
        frame_index for frame_index, state in states.items() if isinstance(state.get("pose"), dict)
    }
    frames_to_update = raw_pose_frames | set(selected_by_frame) | set(smoothed) | set(suppressed_by_frame)
    for frame_index in sorted(frames_to_update):
        selected_rows = selected_by_frame.get(frame_index, {})
        smoothed_rows = smoothed.get(frame_index, {})
        state = states.get(frame_index)
        if state is None:
            continue
        selected_pose = _empty_pose(template)
        selected_instances_for_frame = [
            deepcopy(selected_rows[role]) for role in config["roles"] if role in selected_rows
        ]
        selected_pose["instances"] = selected_instances_for_frame
        selected_pose["selection"] = {
            "source": METHOD_ID,
            "roles": list(config["roles"]),
        }

        smoothed_pose = _empty_pose(template)
        smoothed_instances_for_frame = [
            deepcopy(smoothed_rows[role]) for role in config["roles"] if role in smoothed_rows
        ]
        smoothed_pose["instances"] = smoothed_instances_for_frame
        smoothed_pose["temporal_smoothing"] = {
            "source": METHOD_ID,
            "alpha": config["alpha"],
            "max_gap_frames": config["max_gap_frames"],
        }

        features = dict(state["features"])
        if isinstance(state["pose"], dict):
            features["pose_coco17_raw"] = deepcopy(state["pose"])
        features["pose_coco17"] = selected_pose
        features["pose_coco17_smoothed"] = smoothed_pose
        player_boxes = _player_boxes_from_instances(selected_instances_for_frame)
        updated[frame_index] = state["observation"].model_copy(update={"features": features, "player_boxes": player_boxes})
        selected_instances += len(selected_rows)
        smoothed_instances += len(smoothed_rows)
        if selected_rows:
            selected_frames.add(frame_index)
        if smoothed_rows:
            smoothed_frames.add(frame_index)
    for frame_index, state in states.items():
        if frame_index in updated:
            continue
        if state["features"] != state["observation"].features:
            updated[frame_index] = state["observation"].model_copy(update={"features": state["features"]})
    return updated, selected_instances, len(selected_frames), smoothed_instances, len(smoothed_frames)


def _player_boxes_from_instances(instances: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for instance in instances:
        bbox = instance.get("bbox")
        if not isinstance(bbox, list):
            continue
        rows.append(
            {
                "role": instance.get("role"),
                "bbox": deepcopy(bbox),
                "confidence": _number(instance.get("bbox_score"), default=_number(instance.get("confidence"), default=0.0)),
            }
        )
    return rows


def _empty_pose(template: dict[str, Any]) -> dict[str, Any]:
    pose = {
        "schema": template.get("schema", "coco17"),
        "instances": [],
    }
    if template.get("image_shape") is not None:
        pose["image_shape"] = deepcopy(template["image_shape"])
    if template.get("provenance") is not None:
        pose["provenance"] = deepcopy(template["provenance"])
    return pose


def _interpolate_instance(
    left: dict[str, Any],
    right: dict[str, Any],
    ratio: float,
    role: str,
    left_frame: int,
    right_frame: int,
) -> dict[str, Any]:
    instance = deepcopy(left)
    instance["role"] = role
    instance["bbox"] = _lerp_nested(left["bbox"], right["bbox"], ratio)
    instance["keypoints"] = _lerp_nested(left["keypoints"], right["keypoints"], ratio)
    if "scores" in left and "scores" in right and _same_shape(left["scores"], right["scores"]):
        instance["scores"] = _lerp_nested(left["scores"], right["scores"], ratio)
    instance["confidence"] = min(
        _number(left.get("confidence"), default=0.0),
        _number(right.get("confidence"), default=0.0),
        0.6,
    )
    if "bbox_score" in left and "bbox_score" in right:
        instance["bbox_score"] = min(
            _number(left.get("bbox_score"), default=0.0),
            _number(right.get("bbox_score"), default=0.0),
            0.6,
        )
    if "track_score" in left and "track_score" in right:
        instance["track_score"] = min(
            _number(left.get("track_score"), default=0.0),
            _number(right.get("track_score"), default=0.0),
            0.6,
        )
    instance["court_filter_status"] = "interpolated"
    instance["interpolated"] = True
    instance["interpolation_source"] = METHOD_ID
    instance["interpolation_window"] = {"left_frame": left_frame, "right_frame": right_frame}
    return instance


def _ema_instance(current: dict[str, Any], previous: dict[str, Any], alpha: float) -> dict[str, Any]:
    instance = deepcopy(current)
    instance["bbox"] = _ema_nested(current["bbox"], previous["bbox"], alpha)
    instance["keypoints"] = _ema_nested(current["keypoints"], previous["keypoints"], alpha)
    return instance


def _can_link(left: dict[str, Any], right: dict[str, Any], frame_span: int, config: dict[str, Any]) -> bool:
    if not _compatible(left, right):
        return False
    span = max(1, frame_span)
    center_distance = _bbox_center_distance(left["bbox"], right["bbox"])
    center_limit = max(
        config["max_center_jump_px"],
        config["max_center_jump_bbox_height_ratio"] * max(_bbox_height(left["bbox"]), _bbox_height(right["bbox"]), 1.0),
    )
    if center_distance > center_limit * span:
        return False
    keypoint_distance = _keypoint_mean_distance(left["keypoints"], right["keypoints"])
    if keypoint_distance is not None and keypoint_distance > config["max_keypoint_mean_jump_px"] * span:
        return False
    return True


def _bbox_center_distance(left_bbox: list[Any], right_bbox: list[Any]) -> float:
    left_center = _bbox_center(left_bbox)
    right_center = _bbox_center(right_bbox)
    return ((left_center[0] - right_center[0]) ** 2 + (left_center[1] - right_center[1]) ** 2) ** 0.5


def _bbox_center(bbox: list[Any]) -> tuple[float, float]:
    return ((float(bbox[0]) + float(bbox[2])) / 2.0, (float(bbox[1]) + float(bbox[3])) / 2.0)


def _bbox_height(bbox: list[Any]) -> float:
    return abs(float(bbox[3]) - float(bbox[1]))


def _bbox_width(bbox: list[Any]) -> float:
    return abs(float(bbox[2]) - float(bbox[0]))


def _bbox_size_stability(left_bbox: list[Any], right_bbox: list[Any]) -> float:
    left_width = _bbox_width(left_bbox)
    right_width = _bbox_width(right_bbox)
    left_height = _bbox_height(left_bbox)
    right_height = _bbox_height(right_bbox)
    width_score = _ratio_stability(left_width, right_width)
    height_score = _ratio_stability(left_height, right_height)
    return (width_score + height_score) / 2.0


def _ratio_stability(left: float, right: float) -> float:
    maximum = max(left, right)
    if maximum <= 0:
        return 0.0
    return _clamp01(min(left, right) / maximum)


def _validated_bbox(value: Any) -> list[float] | None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) < 4:
        return None
    bbox = [value[0], value[1], value[2], value[3]]
    if not all(_is_number(item) for item in bbox):
        return None
    return [float(item) for item in bbox]


def _keypoint_mean_distance(left_keypoints: list[Any], right_keypoints: list[Any]) -> float | None:
    distances: list[float] = []
    for left, right in zip(left_keypoints, right_keypoints):
        if not (
            isinstance(left, (list, tuple))
            and isinstance(right, (list, tuple))
            and len(left) >= 2
            and len(right) >= 2
            and _is_number(left[0])
            and _is_number(left[1])
            and _is_number(right[0])
            and _is_number(right[1])
        ):
            continue
        distances.append(((float(left[0]) - float(right[0])) ** 2 + (float(left[1]) - float(right[1])) ** 2) ** 0.5)
    return sum(distances) / len(distances) if distances else None


def _compatible(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return (
        _same_shape(left.get("bbox"), right.get("bbox"))
        and _same_shape(left.get("keypoints"), right.get("keypoints"))
        and _numeric_nested(left.get("bbox"))
        and _numeric_nested(right.get("bbox"))
        and _numeric_nested(left.get("keypoints"))
        and _numeric_nested(right.get("keypoints"))
    )


def _same_shape(left: Any, right: Any) -> bool:
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same_shape(a, b) for a, b in zip(left, right))
    return _is_number(left) and _is_number(right)


def _numeric_nested(value: Any) -> bool:
    if isinstance(value, list):
        return all(_numeric_nested(item) for item in value)
    return _is_number(value)


def _lerp_nested(left: Any, right: Any, ratio: float) -> Any:
    if isinstance(left, list) and isinstance(right, list):
        return [_lerp_nested(a, b, ratio) for a, b in zip(left, right)]
    return float(left) + (float(right) - float(left)) * ratio


def _ema_nested(current: Any, previous: Any, alpha: float) -> Any:
    if isinstance(current, list) and isinstance(previous, list):
        return [_ema_nested(a, b, alpha) for a, b in zip(current, previous)]
    return alpha * float(current) + (1.0 - alpha) * float(previous)


def _summary(
    smoothed_observations: int,
    smoothed_instances: int,
    interpolated_instances: int,
    *,
    rejected_track_links: int = 0,
    segment_resets: int = 0,
    low_role_confidence_skipped: int = 0,
    court_filtered_skipped: int = 0,
    selected_observations: int = 0,
    selected_instances: int = 0,
) -> dict[str, Any]:
    return {
        "pose_temporal_smoother": METHOD_ID,
        "pose_selected_observations": selected_observations,
        "pose_selected_instances": selected_instances,
        "pose_smoothed_observations": smoothed_observations,
        "pose_smoothed_instances": smoothed_instances,
        "pose_interpolated_instances": interpolated_instances,
        "pose_rejected_track_links": rejected_track_links,
        "pose_segment_resets": segment_resets,
        "pose_low_role_confidence_skipped": low_role_confidence_skipped,
        "pose_court_filtered_skipped": court_filtered_skipped,
    }


def _alpha(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < float(value) <= 1:
        raise ValueError("pose temporal smoother alpha must be in (0, 1]")
    return float(value)


def _non_negative_int(value: Any, key: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"pose temporal smoother {key} must be a non-negative integer")
    return value


def _positive_float(value: Any, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) <= 0:
        raise ValueError(f"pose temporal smoother {key} must be positive")
    return float(value)


def _non_negative_float(value: Any, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) < 0:
        raise ValueError(f"pose temporal smoother {key} must be non-negative")
    return float(value)


def _probability(value: Any, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= float(value) <= 1:
        raise ValueError(f"pose temporal smoother {key} must be in [0, 1]")
    return float(value)


def _boolean(value: Any, key: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"pose temporal smoother {key} must be a boolean")
    return value


def _is_low_role_confidence(instance: dict[str, Any], threshold: float) -> bool:
    value = instance.get("role_confidence")
    return value is not None and _number(value, default=0.0) < threshold


def _role_confidence_score(instance: dict[str, Any]) -> float:
    if instance.get("role_confidence") is not None:
        return _clamp01(_number(instance.get("role_confidence"), default=0.0))
    if instance.get("confidence") is not None:
        return _clamp01(_number(instance.get("confidence"), default=0.0))
    return _clamp01(_number(instance.get("bbox_score"), default=0.0))


def _point(value: Any) -> tuple[float, float] | None:
    if isinstance(value, Mapping):
        xy = value.get("xy")
        if isinstance(xy, Sequence) and not isinstance(xy, (str, bytes)) and len(xy) >= 2:
            return _xy(xy[0], xy[1])
        return _xy(value.get("x"), value.get("y"))
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) >= 2:
        return _xy(value[0], value[1])
    return None


def _xy(x: Any, y: Any) -> tuple[float, float] | None:
    if isinstance(x, bool) or isinstance(y, bool):
        return None
    try:
        point = (float(x), float(y))
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(point[0]) and math.isfinite(point[1])):
        return None
    return point


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _number(value: Any, *, default: float) -> float:
    return float(value) if _is_number(value) else default


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))

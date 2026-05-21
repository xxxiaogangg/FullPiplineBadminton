from __future__ import annotations

import copy
import math
from collections import Counter
from dataclasses import dataclass
from typing import Any


METHOD_ID = "trajectory_action_fusion_v1"


@dataclass(frozen=True)
class TrajectoryFusionConfig:
    enabled: bool = False
    top_k: int = 5
    trajectory_weight: float = 1.0
    serve_boost: float = 1.25
    landing_depth_boost: float = 0.75
    speed_boost: float = 0.45
    low_speed_boost: float = 0.2
    serve_override_max_top1_confidence: float = 0.5
    allow_style_top1_change: bool = False
    style_change_max_top1_confidence: float = 0.6
    style_change_max_top1_margin: float = 0.12
    style_change_min_boost_gap: float = 0.75

    @classmethod
    def from_dict(cls, value: dict[str, Any] | bool | None) -> "TrajectoryFusionConfig":
        if value is None:
            return cls()
        if isinstance(value, bool):
            return cls(enabled=value)
        if not isinstance(value, dict):
            raise ValueError("trajectory_fusion must be a boolean or object")
        return cls(
            enabled=bool(value.get("enabled", False)),
            top_k=_positive_int(value.get("top_k", 5), "trajectory_fusion.top_k"),
            trajectory_weight=_non_negative_float(
                value.get("trajectory_weight", 1.0),
                "trajectory_fusion.trajectory_weight",
            ),
            serve_boost=_non_negative_float(value.get("serve_boost", 1.25), "trajectory_fusion.serve_boost"),
            landing_depth_boost=_non_negative_float(
                value.get("landing_depth_boost", 0.75),
                "trajectory_fusion.landing_depth_boost",
            ),
            speed_boost=_non_negative_float(value.get("speed_boost", 0.45), "trajectory_fusion.speed_boost"),
            low_speed_boost=_non_negative_float(
                value.get("low_speed_boost", 0.2),
                "trajectory_fusion.low_speed_boost",
            ),
            serve_override_max_top1_confidence=_non_negative_float(
                value.get("serve_override_max_top1_confidence", 0.5),
                "trajectory_fusion.serve_override_max_top1_confidence",
            ),
            allow_style_top1_change=bool(value.get("allow_style_top1_change", False)),
            style_change_max_top1_confidence=_non_negative_float(
                value.get("style_change_max_top1_confidence", 0.6),
                "trajectory_fusion.style_change_max_top1_confidence",
            ),
            style_change_max_top1_margin=_non_negative_float(
                value.get("style_change_max_top1_margin", 0.12),
                "trajectory_fusion.style_change_max_top1_margin",
            ),
            style_change_min_boost_gap=_non_negative_float(
                value.get("style_change_min_boost_gap", 0.75),
                "trajectory_fusion.style_change_min_boost_gap",
            ),
        )


@dataclass(frozen=True)
class TrajectoryContext:
    rally_shot_index: int | None = None
    hitter_role: str | None = None


def fuse_action_rows(
    shots: list[dict[str, Any]],
    actions: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    config: TrajectoryFusionConfig | dict[str, Any] | bool | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cfg = config if isinstance(config, TrajectoryFusionConfig) else TrajectoryFusionConfig.from_dict(config)
    observations_by_frame = {
        int(_field(observation, "frame_index")): observation
        for observation in observations
        if _field(observation, "frame_index") is not None
    }
    shot_contexts = build_trajectory_contexts(shots)
    actions_by_shot = {str(_field(action, "shot_id")): action for action in actions if _field(action, "shot_id") is not None}

    fused_rows: list[dict[str, Any]] = []
    changed = 0
    usable = 0
    fallback = 0
    for shot in shots:
        shot_id = str(_field(shot, "shot_id", ""))
        action = actions_by_shot.get(shot_id)
        if action is None:
            continue
        context = shot_contexts.get(shot_id, TrajectoryContext())
        fused, diagnostics = fuse_action_row(action, shot, observations_by_frame, cfg, context=context)
        fused_rows.append(fused)
        if diagnostics["features"].get("usable"):
            usable += 1
        else:
            fallback += 1
        if diagnostics.get("changed_top1"):
            changed += 1

    return fused_rows, {
        "method_id": METHOD_ID,
        "enabled": cfg.enabled,
        "input_action_count": len(actions),
        "output_action_count": len(fused_rows),
        "usable_feature_count": usable,
        "fallback_feature_count": fallback,
        "changed_top1_count": changed,
    }


def build_trajectory_contexts(shots: list[Any]) -> dict[str, TrajectoryContext]:
    return _shot_contexts(shots)


def fuse_action_row(
    action: dict[str, Any],
    shot: dict[str, Any],
    observations_by_frame: dict[int, dict[str, Any]],
    config: TrajectoryFusionConfig,
    *,
    context: TrajectoryContext | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    candidates = _candidate_rows(action)
    features = extract_trajectory_features(shot, observations_by_frame, context=context)
    diagnostics = {
        "method_id": METHOD_ID,
        "enabled": config.enabled,
        "features": features,
        "original_top1": candidates[0]["label"] if candidates else None,
        "fused_top1": candidates[0]["label"] if candidates else None,
        "changed_top1": False,
        "candidate_adjustments": [],
    }
    if not config.enabled or not candidates:
        return copy.deepcopy(action), diagnostics

    reranked, adjustments = rerank_candidates(candidates, features, config)
    fused = copy.deepcopy(action)
    fused["top_k"] = reranked[: config.top_k]
    if reranked:
        fused["confidence"] = reranked[0]["confidence"]
    metadata = fused.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    diagnostics["fused_top1"] = reranked[0]["label"] if reranked else None
    diagnostics["changed_top1"] = diagnostics["original_top1"] != diagnostics["fused_top1"]
    diagnostics["candidate_adjustments"] = adjustments
    metadata["trajectory_fusion"] = diagnostics
    fused["metadata"] = metadata

    provenance = fused.get("provenance")
    if isinstance(provenance, dict):
        provenance = copy.deepcopy(provenance)
        provenance["method_id"] = f"{provenance.get('method_id', 'action')}+{METHOD_ID}"
        config_map = provenance.get("config") if isinstance(provenance.get("config"), dict) else {}
        config_map = dict(config_map)
        config_map["trajectory_fusion"] = {
            "enabled": config.enabled,
            "trajectory_weight": config.trajectory_weight,
            "top_k": config.top_k,
        }
        provenance["config"] = config_map
        fused["provenance"] = provenance
    return fused, diagnostics


def rerank_candidates(
    candidates: list[dict[str, Any]],
    features: dict[str, Any],
    config: TrajectoryFusionConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    quality = _feature_quality(features)
    raw_scores = []
    adjustments = []
    for index, candidate in enumerate(candidates):
        label = str(candidate.get("label", ""))
        base_confidence = _clamp01(_float_or_zero(candidate.get("confidence", candidate.get("score"))))
        boost, reasons = _label_boost(label, features, config)
        weighted_boost = boost * quality * config.trajectory_weight
        raw_score = math.log(max(base_confidence, 1e-6)) + weighted_boost
        raw_scores.append(raw_score)
        adjustments.append(
            {
                "label": label,
                "rank_before": index + 1,
                "base_confidence": base_confidence,
                "boost": weighted_boost,
                "reasons": reasons,
            }
        )

    forced_serve_index = _serve_override_index(candidates, features, config)
    if forced_serve_index is not None:
        forced_score = max(raw_scores) + 0.05
        delta = forced_score - raw_scores[forced_serve_index]
        raw_scores[forced_serve_index] = forced_score
        adjustments[forced_serve_index]["boost"] += delta
        adjustments[forced_serve_index]["reasons"].append("first_shot_low_confidence_serve_override")

    probabilities = _softmax(raw_scores)
    rows = []
    for candidate, probability, raw_score in zip(candidates, probabilities, raw_scores):
        row = copy.deepcopy(candidate)
        row["confidence"] = float(probability)
        row.setdefault("metadata", {})
        if isinstance(row["metadata"], dict):
            row["metadata"]["trajectory_fusion_score"] = raw_score
        rows.append(row)
    order = sorted(range(len(rows)), key=lambda item: (-rows[item]["confidence"], item))
    reranked = [rows[index] for index in order]
    if forced_serve_index is None and _top1_changed(candidates, reranked) and not _style_top1_change_allowed(
        candidates,
        adjustments,
        config,
    ):
        for rank, adjustment in enumerate(adjustments, start=1):
            adjustment["rank_after"] = rank
            adjustment["top1_change_blocked"] = True
        original_rows = [copy.deepcopy(candidate) for candidate in candidates]
        return original_rows, adjustments
    rank_after = {id(row): rank for rank, row in enumerate(reranked, start=1)}
    for index, row in enumerate(rows):
        adjustments[index]["rank_after"] = rank_after[id(row)]
    return reranked, adjustments


def _serve_override_index(
    candidates: list[dict[str, Any]],
    features: dict[str, Any],
    config: TrajectoryFusionConfig,
) -> int | None:
    if not features.get("is_first_rally_shot") or not candidates:
        return None
    top1_confidence = _float_or_zero(candidates[0].get("confidence"))
    if top1_confidence > config.serve_override_max_top1_confidence:
        return None
    serve_indices = [
        index
        for index, candidate in enumerate(candidates)
        if index > 0 and "发球" in str(candidate.get("label", ""))
    ]
    if not serve_indices:
        return None
    return max(serve_indices, key=lambda index: _float_or_zero(candidates[index].get("confidence")))


def _top1_changed(original: list[dict[str, Any]], reranked: list[dict[str, Any]]) -> bool:
    if not original or not reranked:
        return False
    return str(original[0].get("label")) != str(reranked[0].get("label"))


def _style_top1_change_allowed(
    candidates: list[dict[str, Any]],
    adjustments: list[dict[str, Any]],
    config: TrajectoryFusionConfig,
) -> bool:
    if not config.allow_style_top1_change or len(candidates) < 2:
        return False
    top1_confidence = _float_or_zero(candidates[0].get("confidence"))
    top2_confidence = max(_float_or_zero(candidate.get("confidence")) for candidate in candidates[1:])
    if top1_confidence > config.style_change_max_top1_confidence:
        return False
    if top1_confidence - top2_confidence > config.style_change_max_top1_margin:
        return False
    original_label = str(candidates[0].get("label", ""))
    original_adjustment = next((item for item in adjustments if item["label"] == original_label), None)
    best_adjustment = max(adjustments[1:], key=lambda item: float(item.get("boost", 0.0)))
    original_boost = float(original_adjustment.get("boost", 0.0)) if original_adjustment else 0.0
    return float(best_adjustment.get("boost", 0.0)) - original_boost >= config.style_change_min_boost_gap


def extract_trajectory_features(
    shot: dict[str, Any],
    observations_by_frame: dict[int, dict[str, Any]],
    *,
    context: TrajectoryContext | None = None,
) -> dict[str, Any]:
    context = context or TrajectoryContext()
    start_frame = _int_or_none(_field(shot, "start_frame"))
    end_frame = _int_or_none(_field(shot, "end_frame"))
    hit_frame = _int_or_none(_field(shot, "hit_frame"))
    if start_frame is None or end_frame is None:
        return _empty_features("missing shot frame window", context)
    if hit_frame is None:
        hit_frame = start_frame

    samples = []
    for frame_index in range(start_frame, end_frame + 1):
        observation = observations_by_frame.get(frame_index)
        sample = _shuttle_sample(observation)
        if sample is not None:
            samples.append(sample)

    frame_count = max(0, end_frame - start_frame + 1)
    landing = _landing_proxy(shot)
    if not samples:
        features = _empty_features("no visible shuttle samples", context)
        features.update(_landing_features(landing))
        features["frame_count"] = frame_count
        return features

    image_shape = _first_image_shape(samples)
    diag = math.hypot(float(image_shape[1]), float(image_shape[0])) if image_shape else 1.0
    hit_sample = _nearest_sample(samples, hit_frame)
    pre_velocity = _velocity_around(samples, hit_frame, before=True, diag=diag)
    post_velocity = _velocity_around(samples, hit_frame, before=False, diag=diag)
    hitter_pose = _role_pose(observations_by_frame.get(hit_sample["frame_index"]), context.hitter_role)
    opponent_pose = _role_pose(observations_by_frame.get(hit_sample["frame_index"]), _opponent_role(context.hitter_role))
    hitter_center = _pose_center(hitter_pose)
    opponent_center = _pose_center(opponent_pose)
    hit_xy = (hit_sample["x"], hit_sample["y"])

    features = {
        "schema": "trajectory_action_features_v1",
        "usable": True,
        "reason": "ok",
        "frame_count": frame_count,
        "visible_count": len(samples),
        "visibility_ratio": len(samples) / max(1, frame_count),
        "mean_shuttle_confidence": sum(sample["confidence"] for sample in samples) / len(samples),
        "hit_frame": hit_frame,
        "nearest_shuttle_frame": hit_sample["frame_index"],
        "hitter_role": context.hitter_role,
        "rally_shot_index": context.rally_shot_index,
        "is_first_rally_shot": context.rally_shot_index == 1,
        "hit_xy": [hit_sample["x"], hit_sample["y"]],
        "hit_xy_norm": _normalize_xy(hit_sample["x"], hit_sample["y"], image_shape),
        "pre_speed_norm": pre_velocity["speed"],
        "pre_dx_norm": pre_velocity["dx"],
        "pre_dy_norm": pre_velocity["dy"],
        "post_speed_norm": post_velocity["speed"],
        "post_dx_norm": post_velocity["dx"],
        "post_dy_norm": post_velocity["dy"],
        "hit_to_hitter_dist_norm": _normalized_distance(hit_xy, hitter_center, diag),
        "hit_to_opponent_dist_norm": _normalized_distance(hit_xy, opponent_center, diag),
        "hit_to_hitter_wrist_dist_norm": _nearest_keypoint_distance(hit_xy, hitter_pose, (9, 10), diag),
    }
    features.update(_landing_features(landing))
    court_xy = _court_xy(hit_sample)
    if court_xy is not None:
        features["hit_court_x"] = court_xy[0]
        features["hit_court_y"] = court_xy[1]
    return features


def _label_boost(label: str, features: dict[str, Any], config: TrajectoryFusionConfig) -> tuple[float, list[str]]:
    boost = 0.0
    reasons: list[str] = []
    if not features.get("usable") and features.get("landing_depth") is None:
        return 0.0, ["fallback_no_trajectory"]

    if features.get("is_first_rally_shot") is True:
        if "发球" in label:
            boost += config.serve_boost
            reasons.append("first_rally_shot_serve")
        else:
            boost -= config.serve_boost * 0.25
            reasons.append("first_rally_shot_non_serve_penalty")
    elif "发球" in label:
        boost -= config.serve_boost * 0.45
        reasons.append("non_first_shot_serve_penalty")

    depth = features.get("landing_depth")
    if depth == "back":
        if _is_clear_or_lift(label):
            boost += config.landing_depth_boost
            reasons.append("back_landing_lift_clear")
        if _is_net_shot(label):
            boost -= config.landing_depth_boost * 0.45
            reasons.append("back_landing_net_penalty")
    elif depth == "front":
        if _is_net_shot(label):
            boost += config.landing_depth_boost
            reasons.append("front_landing_net")
        if _is_drop(label):
            boost += config.landing_depth_boost * 0.35
            reasons.append("front_landing_drop")
        if _is_clear_or_lift(label):
            boost -= config.landing_depth_boost * 0.5
            reasons.append("front_landing_lift_penalty")
    elif depth == "mid":
        if _is_attack(label):
            boost += config.landing_depth_boost * 0.2
            reasons.append("mid_landing_attack")

    speed = _float_or_zero(features.get("post_speed_norm"))
    if speed >= 0.045 and _is_attack(label):
        boost += config.speed_boost * min(1.0, speed / 0.09)
        reasons.append("fast_post_hit_attack")
    if 0.0 < speed <= 0.018 and (_is_net_shot(label) or _is_drop(label)):
        boost += config.low_speed_boost
        reasons.append("slow_post_hit_soft_shot")
    return boost, reasons


def _feature_quality(features: dict[str, Any]) -> float:
    visibility = _clamp01(_float_or_zero(features.get("visibility_ratio")))
    confidence = _clamp01(_float_or_zero(features.get("mean_shuttle_confidence")))
    quality = max(0.25, visibility * max(0.35, confidence))
    hitter_dist = features.get("hit_to_hitter_dist_norm")
    opponent_dist = features.get("hit_to_opponent_dist_norm")
    if isinstance(hitter_dist, (float, int)) and isinstance(opponent_dist, (float, int)):
        if hitter_dist > opponent_dist * 1.2:
            quality *= 0.55
    return _clamp01(quality)


def _candidate_rows(action: dict[str, Any]) -> list[dict[str, Any]]:
    candidates = action.get("top_k", action.get("topk"))
    if not isinstance(candidates, list):
        return []
    rows = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            if hasattr(candidate, "model_dump"):
                candidate = candidate.model_dump()
            else:
                continue
        label = candidate.get("label")
        if not isinstance(label, str) or not label:
            continue
        rows.append(
            {
                **copy.deepcopy(candidate),
                "label": label,
                "confidence": _clamp01(_float_or_zero(candidate.get("confidence", candidate.get("score")))),
            }
        )
    return rows


def _shot_contexts(shots: list[dict[str, Any]]) -> dict[str, TrajectoryContext]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for shot in shots:
        rally_id = str(_field(shot, "rally_id", "rally_unknown"))
        grouped.setdefault(rally_id, []).append(shot)
    contexts = {}
    for group in grouped.values():
        ordered = sorted(group, key=lambda item: (_int_or_none(_field(item, "hit_frame")) or 0, str(_field(item, "shot_id", ""))))
        for index, shot in enumerate(ordered, start=1):
            shot_id = str(_field(shot, "shot_id", ""))
            contexts[shot_id] = TrajectoryContext(
                rally_shot_index=index,
                hitter_role=_hitter_role_from_shot(shot),
            )
    return contexts


def _empty_features(reason: str, context: TrajectoryContext) -> dict[str, Any]:
    return {
        "schema": "trajectory_action_features_v1",
        "usable": False,
        "reason": reason,
        "frame_count": 0,
        "visible_count": 0,
        "visibility_ratio": 0.0,
        "mean_shuttle_confidence": 0.0,
        "hitter_role": context.hitter_role,
        "rally_shot_index": context.rally_shot_index,
        "is_first_rally_shot": context.rally_shot_index == 1,
    }


def _shuttle_sample(observation: dict[str, Any] | None) -> dict[str, Any] | None:
    if observation is None:
        return None
    shuttle = _field(observation, "shuttle")
    if not isinstance(shuttle, dict):
        return None
    x, y = _xy_from_payload(shuttle)
    if x is None or y is None or not bool(shuttle.get("visible", True)):
        return None
    frame_index = _int_or_none(_field(observation, "frame_index"))
    if frame_index is None:
        return None
    sample = {
        "frame_index": frame_index,
        "x": x,
        "y": y,
        "confidence": _clamp01(_float_or_zero(shuttle.get("confidence", shuttle.get("peak")))),
        "image_shape": _image_shape(observation, shuttle),
    }
    court_xy = _court_xy_from_observation(observation, x, y)
    if court_xy is not None:
        sample["court_xy"] = court_xy
    return sample


def _xy_from_payload(payload: dict[str, Any]) -> tuple[float | None, float | None]:
    xy = payload.get("xy")
    if isinstance(xy, (list, tuple)) and len(xy) >= 2:
        return _float_or_none(xy[0]), _float_or_none(xy[1])
    return _float_or_none(payload.get("x")), _float_or_none(payload.get("y"))


def _image_shape(observation: dict[str, Any], shuttle: dict[str, Any] | None = None) -> tuple[int, int] | None:
    if shuttle and isinstance(shuttle.get("image_shape"), list) and len(shuttle["image_shape"]) == 2:
        return int(shuttle["image_shape"][0]), int(shuttle["image_shape"][1])
    features = _field(observation, "features")
    if isinstance(features, dict):
        pose = features.get("pose_coco17")
        if isinstance(pose, dict) and isinstance(pose.get("image_shape"), list) and len(pose["image_shape"]) == 2:
            return int(pose["image_shape"][0]), int(pose["image_shape"][1])
    court = _field(observation, "court")
    if isinstance(court, dict) and isinstance(court.get("image_shape"), list) and len(court["image_shape"]) == 2:
        return int(court["image_shape"][0]), int(court["image_shape"][1])
    return None


def _first_image_shape(samples: list[dict[str, Any]]) -> tuple[int, int] | None:
    for sample in samples:
        image_shape = sample.get("image_shape")
        if isinstance(image_shape, tuple) and len(image_shape) == 2:
            return image_shape
    return None


def _nearest_sample(samples: list[dict[str, Any]], frame_index: int) -> dict[str, Any]:
    return min(samples, key=lambda sample: (abs(sample["frame_index"] - frame_index), sample["frame_index"]))


def _velocity_around(samples: list[dict[str, Any]], frame_index: int, *, before: bool, diag: float) -> dict[str, float]:
    if before:
        selected = [sample for sample in samples if sample["frame_index"] <= frame_index]
        pair = selected[-2:] if len(selected) >= 2 else []
    else:
        selected = [sample for sample in samples if sample["frame_index"] >= frame_index]
        pair = selected[:2] if len(selected) >= 2 else []
    if len(pair) < 2:
        nearest = _nearest_sample(samples, frame_index)
        index = samples.index(nearest)
        pair = samples[max(0, index - 1) : min(len(samples), index + 2)]
        if len(pair) > 2:
            pair = pair[:2]
    if len(pair) < 2:
        return {"dx": 0.0, "dy": 0.0, "speed": 0.0}
    first, second = pair[0], pair[1]
    gap = max(1, int(second["frame_index"]) - int(first["frame_index"]))
    dx = (float(second["x"]) - float(first["x"])) / gap / max(1e-6, diag)
    dy = (float(second["y"]) - float(first["y"])) / gap / max(1e-6, diag)
    return {"dx": dx, "dy": dy, "speed": math.hypot(dx, dy)}


def _role_pose(observation: dict[str, Any] | None, role: str | None) -> dict[str, Any] | None:
    if observation is None or role is None:
        return None
    features = _field(observation, "features")
    if not isinstance(features, dict):
        return None
    pose = features.get("pose_coco17")
    if not isinstance(pose, dict):
        return None
    instances = pose.get("instances")
    if not isinstance(instances, list):
        return None
    for instance in instances:
        if isinstance(instance, dict) and instance.get("role") == role:
            return instance
    return None


def _pose_center(instance: dict[str, Any] | None) -> tuple[float, float] | None:
    if not isinstance(instance, dict):
        return None
    bbox = instance.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        x1, y1, x2, y2 = (_float_or_none(value) for value in bbox[:4])
        if x1 is not None and y1 is not None and x2 is not None and y2 is not None:
            return (x1 + x2) / 2.0, (y1 + y2) / 2.0
    keypoints = instance.get("keypoints")
    if isinstance(keypoints, list):
        points = [
            (_float_or_none(point[0]), _float_or_none(point[1]))
            for point in keypoints
            if isinstance(point, (list, tuple)) and len(point) >= 2
        ]
        points = [(x, y) for x, y in points if x is not None and y is not None]
        if points:
            return sum(x for x, _ in points) / len(points), sum(y for _, y in points) / len(points)
    return None


def _nearest_keypoint_distance(
    xy: tuple[float, float],
    instance: dict[str, Any] | None,
    indices: tuple[int, ...],
    diag: float,
) -> float | None:
    if not isinstance(instance, dict):
        return None
    keypoints = instance.get("keypoints")
    if not isinstance(keypoints, list):
        return None
    distances = []
    for index in indices:
        if index >= len(keypoints):
            continue
        point = keypoints[index]
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        x = _float_or_none(point[0])
        y = _float_or_none(point[1])
        if x is not None and y is not None:
            distances.append(math.dist(xy, (x, y)) / max(1e-6, diag))
    return min(distances) if distances else None


def _normalized_distance(
    first: tuple[float, float],
    second: tuple[float, float] | None,
    diag: float,
) -> float | None:
    if second is None:
        return None
    return math.dist(first, second) / max(1e-6, diag)


def _normalize_xy(x: float, y: float, image_shape: tuple[int, int] | None) -> list[float] | None:
    if image_shape is None:
        return None
    height, width = image_shape
    if width <= 0 or height <= 0:
        return None
    return [x / width, y / height]


def _landing_proxy(shot: dict[str, Any]) -> dict[str, Any] | None:
    summary = _field(shot, "summary")
    if not isinstance(summary, dict):
        return None
    landing = summary.get("landing_proxy")
    return landing if isinstance(landing, dict) else None


def _landing_features(landing: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(landing, dict):
        return {"landing_proxy_status": "missing", "landing_depth": None, "landing_lane": None}
    zone = landing.get("zone") if isinstance(landing.get("zone"), dict) else {}
    court = landing.get("court") if isinstance(landing.get("court"), dict) else {}
    return {
        "landing_proxy_status": landing.get("status", "unknown"),
        "landing_confidence": _clamp01(_float_or_zero(landing.get("confidence"))),
        "landing_depth": zone.get("depth"),
        "landing_lane": zone.get("lane"),
        "landing_half": zone.get("half"),
        "landing_zone_label": zone.get("zone_label") or zone.get("tactical_zone_label"),
        "landing_court_x": _float_or_none(court.get("x")),
        "landing_court_y": _float_or_none(court.get("y")),
    }


def _court_xy(sample: dict[str, Any]) -> list[float] | None:
    value = sample.get("court_xy")
    if isinstance(value, list) and len(value) >= 2:
        x = _float_or_none(value[0])
        y = _float_or_none(value[1])
        if x is not None and y is not None:
            return [x, y]
    return None


def _court_xy_from_observation(observation: dict[str, Any], x: float, y: float) -> list[float] | None:
    court = _field(observation, "court")
    if not isinstance(court, dict):
        return None
    homography = court.get("homography")
    if not isinstance(homography, list) or len(homography) != 3:
        return None
    try:
        h = [[float(value) for value in row] for row in homography]
    except (TypeError, ValueError):
        return None
    denom = h[2][0] * x + h[2][1] * y + h[2][2]
    if abs(denom) < 1e-9:
        return None
    return [
        (h[0][0] * x + h[0][1] * y + h[0][2]) / denom,
        (h[1][0] * x + h[1][1] * y + h[1][2]) / denom,
    ]


def _hitter_role_from_shot(shot: dict[str, Any]) -> str | None:
    hitter = _field(shot, "hitter")
    if not isinstance(hitter, dict):
        return None
    role = hitter.get("role")
    if role in {"top", "bottom"}:
        return str(role)
    role_hint = hitter.get("role_hint")
    if role_hint in {"top", "bottom"}:
        return str(role_hint)
    return None


def _opponent_role(role: str | None) -> str | None:
    if role == "top":
        return "bottom"
    if role == "bottom":
        return "top"
    return None


def _is_clear_or_lift(label: str) -> bool:
    return "高球" in label or "挑球" in label or "推挑球" in label


def _is_net_shot(label: str) -> bool:
    return "搓" in label or "放网" in label or "勾球" in label or "扑球" in label or "封网" in label


def _is_attack(label: str) -> bool:
    return "杀球" in label or "抽球" in label


def _is_drop(label: str) -> bool:
    return "吊球" in label


def summarize_fusion_changes(original: list[dict[str, Any]], fused: list[dict[str, Any]]) -> dict[str, Any]:
    original_top1 = {str(row.get("shot_id")): _top1_label(row) for row in original}
    changes = []
    for row in fused:
        shot_id = str(row.get("shot_id"))
        before = original_top1.get(shot_id)
        after = _top1_label(row)
        if before != after:
            changes.append({"shot_id": shot_id, "before": before, "after": after})
    return {
        "changed_top1_count": len(changes),
        "changed_top1": changes,
        "fused_top1_distribution": dict(sorted(Counter(_top1_label(row) for row in fused if _top1_label(row)).items())),
    }


def _top1_label(action: dict[str, Any]) -> str | None:
    candidates = _candidate_rows(action)
    return candidates[0]["label"] if candidates else None


def _softmax(scores: list[float]) -> list[float]:
    if not scores:
        return []
    top = max(scores)
    exp_values = [math.exp(score - top) for score in scores]
    total = sum(exp_values)
    if total <= 0:
        return [0.0 for _ in scores]
    return [value / total for value in exp_values]


def _field(row: Any, name: str, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(name, default)
    return getattr(row, name, default)


def _float_or_none(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _float_or_zero(value: Any) -> float:
    result = _float_or_none(value)
    return result if result is not None else 0.0


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _positive_int(value: Any, name: str) -> int:
    parsed = _int_or_none(value)
    if parsed is None or parsed <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return parsed


def _non_negative_float(value: Any, name: str) -> float:
    parsed = _float_or_none(value)
    if parsed is None or parsed < 0:
        raise ValueError(f"{name} must be a non-negative number")
    return parsed


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))

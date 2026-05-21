from __future__ import annotations

import importlib
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from badminton_platform.action.trajectory_fusion import (
    TrajectoryFusionConfig,
    build_trajectory_contexts,
    fuse_action_row,
)
from badminton_platform.contracts import ActionCandidate, ActionPrediction, FrameObservation, Provenance, ShotRecord
from badminton_platform.fake_pipeline import _pipeline_config


COLLAPSE_RATIO_WARNING_THRESHOLD = 0.9
COLLAPSE_CONFIDENCE_WARNING_THRESHOLD = 0.95


@dataclass(frozen=True)
class ActionRecognitionResult:
    actions: list[ActionPrediction]
    device: str | None
    failed_count: int
    summary: dict[str, Any]


@dataclass(frozen=True)
class PoseSequence:
    pose_results: list[dict[str, Any]]
    image_shape: tuple[int, int]
    valid_frames: int
    effective_frames: int
    coordinate_mode: str


def run_ctrgcn_coco17(
    config: dict[str, Any],
    observations: list[FrameObservation],
    shots: list[ShotRecord],
) -> ActionRecognitionResult:
    pipeline = _pipeline_config(config)
    action_config = _action_config(pipeline)
    labels = _load_label_map(Path(_required(action_config, "label_map")))
    role_map = _role_map(pipeline, action_config)
    top_k = int(action_config.get("top_k", 5))
    if top_k <= 0:
        raise ValueError("ctrgcn_coco17.top_k must be positive")
    coordinate_mode = _coordinate_mode(action_config)
    trajectory_fusion = TrajectoryFusionConfig.from_dict(action_config.get("trajectory_fusion"))
    trajectory_contexts = build_trajectory_contexts(shots)

    observations_by_frame = {observation.frame_index: observation for observation in observations}
    prepared: list[tuple[ShotRecord, str, PoseSequence]] = []
    actions: list[ActionPrediction] = []
    for shot in shots:
        role = _hitter_role(shot, role_map)
        pose_sequence = _pose_sequence(shot, role, observations_by_frame, coordinate_mode)
        if pose_sequence.valid_frames == 0:
            actions.append(_failed_action(shot, "no pose frames for hitter", role, pose_sequence, top_k))
            continue
        prepared.append((shot, role, pose_sequence))

    if not prepared:
        return ActionRecognitionResult(
            actions=actions,
            device=None,
            failed_count=len(actions),
            summary=_collapse_summary(actions),
        )

    mmaction2_path = action_config.get("mmaction2_path")
    if mmaction2_path:
        _insert_mmaction_paths(Path(str(mmaction2_path)))
    torch = importlib.import_module("torch")
    device = _resolve_device(torch, str(action_config.get("device", "auto")))
    mmaction_apis = importlib.import_module("mmaction.apis")
    model = mmaction_apis.init_recognizer(
        str(_required(action_config, "config")),
        str(_required(action_config, "checkpoint")),
        device=device,
    )
    test_pipeline = _build_test_pipeline(Path(str(_required(action_config, "config"))))

    for shot, role, pose_sequence in prepared:
        result = mmaction_apis.inference_skeleton(
            model,
            pose_sequence.pose_results,
            pose_sequence.image_shape,
            test_pipeline=test_pipeline,
        )
        scores = result.pred_score.detach().cpu().numpy()
        score_vector = _score_vector(scores, labels)
        candidates = _top_candidates(score_vector, labels, top_k)
        diagnostics = _action_diagnostics(shot, pose_sequence, score_vector, top_k, len(candidates))
        fusion_diagnostics = None
        if trajectory_fusion.enabled:
            fused_payload, fusion_diagnostics = fuse_action_row(
                {
                    "shot_id": shot.shot_id,
                    "status": "ok",
                    "confidence": candidates[0].confidence if candidates else 0.0,
                    "top_k": [candidate.model_dump() for candidate in candidates],
                    "metadata": {},
                },
                shot,
                observations_by_frame,
                trajectory_fusion,
                context=trajectory_contexts.get(shot.shot_id),
            )
            candidates = [
                ActionCandidate(label=str(candidate["label"]), confidence=float(candidate["confidence"]))
                for candidate in fused_payload.get("top_k", [])
            ]
            diagnostics["trajectory_fusion"] = fusion_diagnostics
        provenance_config = {
            "config": str(_required(action_config, "config")),
            "label_map": str(_required(action_config, "label_map")),
            "device": device,
            "top_k": top_k,
            "coordinate_mode": coordinate_mode,
        }
        if trajectory_fusion.enabled:
            provenance_config["trajectory_fusion"] = {
                "enabled": True,
                "trajectory_weight": trajectory_fusion.trajectory_weight,
                "top_k": trajectory_fusion.top_k,
            }
        metadata = {
            "hitter_role": role,
            "valid_pose_frames": pose_sequence.valid_frames,
            "total_pose_frames": len(pose_sequence.pose_results),
            "diagnostics": diagnostics,
            "eval": {
                "gold_major": shot.summary.get("major"),
                "gold_minor": shot.summary.get("minor"),
                "gold_hand": shot.summary.get("hand"),
            },
        }
        if fusion_diagnostics is not None:
            metadata["trajectory_fusion"] = fusion_diagnostics
        actions.append(
            ActionPrediction(
                shot_id=shot.shot_id,
                status="ok",
                confidence=candidates[0].confidence if candidates else 0.0,
                provenance=Provenance(
                    producer="ctrgcn_coco17_action_adapter",
                    method_id="ctrgcn_coco17_v1",
                    source=str(_required(action_config, "checkpoint")),
                    config=provenance_config,
                ),
                top_k=candidates,
                metadata=metadata,
            )
        )

    ordered = {action.shot_id: action for action in actions}
    final_actions = [ordered[shot.shot_id] for shot in shots]
    failed_count = sum(1 for action in final_actions if action.status == "failed")
    return ActionRecognitionResult(
        actions=final_actions,
        device=device,
        failed_count=failed_count,
        summary=_collapse_summary(final_actions),
    )


def _pose_sequence(
    shot: ShotRecord,
    role: str,
    observations_by_frame: dict[int, FrameObservation],
    coordinate_mode: str,
) -> PoseSequence:
    np = importlib.import_module("numpy")
    pose_results: list[dict[str, Any]] = []
    image_shape: tuple[int, int] | None = None
    valid_frames = 0
    effective_frames = 0
    zero_keypoints = np.zeros((1, 17, 2), dtype=np.float32)
    zero_scores = np.zeros((1, 17), dtype=np.float32)

    for frame_index in range(shot.start_frame, shot.end_frame + 1):
        observation = observations_by_frame.get(frame_index)
        instance = _find_pose_instance(observation, role) if observation else None
        if observation and image_shape is None:
            image_shape = _image_shape(observation)
        if instance is None:
            pose_results.append({"keypoints": zero_keypoints.copy(), "keypoint_scores": zero_scores.copy()})
            continue
        keypoints = _coordinate_keypoints(instance["keypoints"], image_shape, coordinate_mode)
        scores = instance["scores"]
        pose_results.append(
            {
                "keypoints": np.asarray([keypoints], dtype=np.float32),
                "keypoint_scores": np.asarray([scores], dtype=np.float32),
            }
        )
        valid_frames += 1
        if _has_effective_pose(keypoints, scores):
            effective_frames += 1

    if image_shape is None:
        image_shape = (1, 1)
    return PoseSequence(
        pose_results=pose_results,
        image_shape=image_shape,
        valid_frames=valid_frames,
        effective_frames=effective_frames,
        coordinate_mode=coordinate_mode,
    )


def _coordinate_keypoints(keypoints: Any, image_shape: tuple[int, int] | None, coordinate_mode: str) -> Any:
    if coordinate_mode == "normalized":
        return _normalize_keypoints(keypoints, image_shape)
    if coordinate_mode == "raw_pixel":
        return _raw_pixel_keypoints(keypoints, image_shape)
    raise ValueError(f"unsupported CTR-GCN coordinate mode: {coordinate_mode}")


def _normalize_keypoints(keypoints: Any, image_shape: tuple[int, int] | None) -> Any:
    np = importlib.import_module("numpy")
    points = np.asarray(keypoints, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 2:
        return points
    xy = points[:, :2]
    finite_xy = xy[np.isfinite(xy)]
    if finite_xy.size == 0 or float(np.max(np.abs(finite_xy))) <= 1.5:
        return points
    if image_shape is None:
        return points
    height, width = image_shape
    if height <= 0 or width <= 0:
        return points
    normalized = points.copy()
    normalized[:, 0] = normalized[:, 0] / float(width)
    normalized[:, 1] = normalized[:, 1] / float(height)
    return normalized


def _raw_pixel_keypoints(keypoints: Any, image_shape: tuple[int, int] | None) -> Any:
    np = importlib.import_module("numpy")
    points = np.asarray(keypoints, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 2:
        return points
    xy = points[:, :2]
    finite_xy = xy[np.isfinite(xy)]
    if finite_xy.size == 0 or float(np.max(np.abs(finite_xy))) > 1.5:
        return points
    if image_shape is None:
        return points
    height, width = image_shape
    if height <= 0 or width <= 0:
        return points
    raw = points.copy()
    raw[:, 0] = raw[:, 0] * float(width)
    raw[:, 1] = raw[:, 1] * float(height)
    return raw


def _has_effective_pose(keypoints: Any, scores: Any) -> bool:
    np = importlib.import_module("numpy")
    points = np.asarray(keypoints, dtype=np.float32)
    score_values = np.asarray(scores, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 2 or score_values.size == 0:
        return False
    xy = points[:, :2]
    finite_xy = xy[np.isfinite(xy)]
    finite_scores = score_values[np.isfinite(score_values)]
    if finite_xy.size == 0 or finite_scores.size == 0:
        return False
    return bool(float(np.max(finite_scores)) > 0.0 and float(np.max(np.abs(finite_xy))) > 0.0)


def _find_pose_instance(observation: FrameObservation | None, role: str) -> dict[str, Any] | None:
    if observation is None:
        return None
    pose = observation.features.get("pose_coco17")
    if not isinstance(pose, dict):
        return None
    instances = pose.get("instances")
    if not isinstance(instances, list):
        return None
    for instance in instances:
        if isinstance(instance, dict) and instance.get("role") == role:
            return instance
    return None


def _image_shape(observation: FrameObservation) -> tuple[int, int] | None:
    pose = observation.features.get("pose_coco17")
    if not isinstance(pose, dict):
        return None
    image_shape = pose.get("image_shape")
    if not isinstance(image_shape, list) or len(image_shape) != 2:
        return None
    height, width = image_shape
    if isinstance(height, bool) or isinstance(width, bool) or not isinstance(height, int) or not isinstance(width, int):
        return None
    return height, width


def _failed_action(
    shot: ShotRecord,
    reason: str,
    role: str | None = None,
    pose_sequence: PoseSequence | None = None,
    top_k: int = 0,
) -> ActionPrediction:
    return ActionPrediction(
        shot_id=shot.shot_id,
        status="failed",
        confidence=0.0,
        provenance=Provenance(
            producer="ctrgcn_coco17_action_adapter",
            method_id="ctrgcn_coco17_v1",
            source=shot.shot_id,
        ),
        top_k=[],
        metadata={
            "error": reason,
            "hitter_role": role,
            "diagnostics": _failed_action_diagnostics(shot, pose_sequence, top_k),
            "eval": {
                "gold_major": shot.summary.get("major"),
                "gold_minor": shot.summary.get("minor"),
                "gold_hand": shot.summary.get("hand"),
            },
        },
    )


def _score_vector(scores: Any, labels: list[str]) -> Any:
    np = importlib.import_module("numpy")
    raw_scores = np.asarray(scores, dtype=np.float32)
    if raw_scores.ndim == 0:
        score_vector = raw_scores.reshape(1)
    elif raw_scores.ndim == 1:
        score_vector = raw_scores
    elif raw_scores.ndim == 2 and 1 in raw_scores.shape:
        score_vector = raw_scores.reshape(-1)
    else:
        raise ValueError(f"CTR-GCN pred_score must be one score vector, got shape {raw_scores.shape}")
    if score_vector.shape[0] != len(labels):
        raise ValueError(
            f"CTR-GCN score dimension {score_vector.shape[0]} does not match label map size {len(labels)}"
        )
    return score_vector


def _top_candidates(scores: Any, labels: list[str], top_k: int) -> list[ActionCandidate]:
    np = importlib.import_module("numpy")
    score_vector = _score_vector(scores, labels)
    order = np.argsort(-score_vector)[:top_k]
    candidates: list[ActionCandidate] = []
    for index in order:
        label = labels[int(index)]
        confidence = float(score_vector[int(index)])
        candidates.append(ActionCandidate(label=label, confidence=max(0.0, min(1.0, confidence))))
    return candidates


def _action_diagnostics(
    shot: ShotRecord,
    pose_sequence: PoseSequence,
    score_vector: Any,
    top_k_requested: int,
    top_k_returned: int,
) -> dict[str, Any]:
    total_pose_frames = len(pose_sequence.pose_results)
    return {
        "coordinate_mode": pose_sequence.coordinate_mode,
        "valid_pose_frames": pose_sequence.valid_frames,
        "effective_pose_frames": pose_sequence.effective_frames,
        "total_pose_frames": total_pose_frames,
        "effective_pose_ratio": pose_sequence.effective_frames / total_pose_frames if total_pose_frames else 0.0,
        "window_length_frames": max(0, shot.end_frame - shot.start_frame + 1),
        "top_k_requested": top_k_requested,
        "top_k_returned": top_k_returned,
        "entropy": _score_entropy(score_vector),
        "top1_top2_margin": _top1_top2_margin(score_vector),
    }


def _failed_action_diagnostics(
    shot: ShotRecord,
    pose_sequence: PoseSequence | None,
    top_k_requested: int,
) -> dict[str, Any]:
    if pose_sequence is None:
        total_pose_frames = max(0, shot.end_frame - shot.start_frame + 1)
        valid_frames = 0
        effective_frames = 0
        coordinate_mode = "normalized"
    else:
        total_pose_frames = len(pose_sequence.pose_results)
        valid_frames = pose_sequence.valid_frames
        effective_frames = pose_sequence.effective_frames
        coordinate_mode = pose_sequence.coordinate_mode
    return {
        "coordinate_mode": coordinate_mode,
        "valid_pose_frames": valid_frames,
        "effective_pose_frames": effective_frames,
        "total_pose_frames": total_pose_frames,
        "effective_pose_ratio": effective_frames / total_pose_frames if total_pose_frames else 0.0,
        "window_length_frames": max(0, shot.end_frame - shot.start_frame + 1),
        "top_k_requested": top_k_requested,
        "top_k_returned": 0,
        "entropy": None,
        "top1_top2_margin": None,
    }


def _score_entropy(score_vector: Any) -> float:
    np = importlib.import_module("numpy")
    probabilities = _probability_vector(score_vector)
    positive = probabilities[probabilities > 0.0]
    if positive.size == 0:
        return 0.0
    return float(-np.sum(positive * np.log(positive)))


def _top1_top2_margin(score_vector: Any) -> float | None:
    np = importlib.import_module("numpy")
    values = np.asarray(score_vector, dtype=np.float32).reshape(-1)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    ordered = np.sort(finite)[::-1]
    if ordered.size == 1:
        return float(ordered[0])
    return float(ordered[0] - ordered[1])


def _probability_vector(score_vector: Any) -> Any:
    np = importlib.import_module("numpy")
    values = np.asarray(score_vector, dtype=np.float32).reshape(-1)
    finite_values = np.where(np.isfinite(values), values, 0.0)
    if finite_values.size == 0:
        return finite_values
    total = float(np.sum(finite_values))
    if float(np.min(finite_values)) >= 0.0 and total > 0.0:
        return finite_values / total
    shifted = finite_values - float(np.max(finite_values))
    exp_values = np.exp(shifted)
    exp_total = float(np.sum(exp_values))
    return exp_values / exp_total if exp_total > 0.0 else exp_values


def _load_label_map(path: Path) -> list[str]:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"CTR-GCN label map does not exist: {path}")
    labels: dict[int, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            label, raw_index = line.rsplit(maxsplit=1)
            index = int(raw_index)
        except ValueError as exc:
            raise ValueError(f"invalid CTR-GCN label map line: {line!r}") from exc
        if index in labels:
            raise ValueError(f"duplicate CTR-GCN label index {index} in {path}")
        labels[index] = label
    if not labels:
        raise ValueError(f"CTR-GCN label map is empty: {path}")
    expected = list(range(max(labels) + 1))
    observed = sorted(labels)
    if observed != expected:
        missing = sorted(set(expected) - set(observed))
        raise ValueError(f"CTR-GCN label map indices must be contiguous from 0; missing {missing}")
    return [labels[index] for index in sorted(labels)]


def _collapse_summary(actions: list[ActionPrediction]) -> dict[str, Any]:
    top1 = [action.top_k[0] for action in actions if action.status == "ok" and action.top_k]
    distribution = Counter(candidate.label for candidate in top1)
    total = len(top1)
    if total == 0:
        return {
            "action_top1_count": 0,
            "action_top1_label_distribution": {},
            "action_top1_dominant_label": None,
            "action_top1_collapse_ratio": 0.0,
            "action_top1_mean_confidence": 0.0,
            "action_top1_collapse_warning": False,
        }
    dominant_label, dominant_count = distribution.most_common(1)[0]
    collapse_ratio = dominant_count / total
    mean_confidence = sum(candidate.confidence for candidate in top1) / total
    warning = (
        collapse_ratio > COLLAPSE_RATIO_WARNING_THRESHOLD
        and mean_confidence >= COLLAPSE_CONFIDENCE_WARNING_THRESHOLD
    )
    summary: dict[str, Any] = {
        "action_top1_count": total,
        "action_top1_label_distribution": dict(sorted(distribution.items())),
        "action_top1_dominant_label": dominant_label,
        "action_top1_collapse_ratio": collapse_ratio,
        "action_top1_mean_confidence": mean_confidence,
        "action_top1_collapse_warning": warning,
    }
    if warning:
        summary["action_warning"] = (
            f"CTR-GCN top1 predictions collapsed to {dominant_label!r}: "
            f"{dominant_count}/{total} at mean confidence {mean_confidence:.3f}"
        )
    return summary


def _build_test_pipeline(config_path: Path) -> Any:
    config_module = importlib.import_module("mmengine.config")
    dataset_module = importlib.import_module("mmengine.dataset")
    registry_module = importlib.import_module("mmengine.registry")
    cfg = config_module.Config.fromfile(str(config_path))
    registry_module.init_default_scope(cfg.get("default_scope", "mmaction"))
    if "test_pipeline" in cfg:
        pipeline = cfg.test_pipeline
    else:
        pipeline = cfg.test_dataloader.dataset.pipeline
    return dataset_module.Compose(pipeline)


def _hitter_role(shot: ShotRecord, role_map: dict[str, str]) -> str:
    role = shot.hitter.get("role")
    if isinstance(role, str) and role:
        return role
    player_name = shot.hitter.get("player_name")
    if not isinstance(player_name, str) or not player_name:
        raise ValueError(f"shot {shot.shot_id} is missing hitter.player_name")
    mapped = role_map.get(player_name)
    if mapped not in {"top", "bottom"}:
        raise ValueError(f"no top/bottom role mapping for hitter {player_name!r}")
    return mapped


def _role_map(pipeline: dict[str, Any], action_config: dict[str, Any]) -> dict[str, str]:
    value = action_config.get("player_role_map", pipeline.get("player_role_map", {}))
    if not isinstance(value, dict):
        raise ValueError("player_role_map must be an object")
    return {str(key): str(role) for key, role in value.items()}


def _insert_mmaction_paths(path: Path) -> None:
    resolved = path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"mmaction2_path does not exist: {path}")
    candidates = [resolved, resolved / "projects" / "ctrgcn", resolved.parent]
    for candidate in reversed(candidates):
        candidate_str = str(candidate)
        if candidate.exists() and candidate_str not in sys.path:
            sys.path.insert(0, candidate_str)


def _action_config(pipeline: dict[str, Any]) -> dict[str, Any]:
    value = pipeline.get("ctrgcn_coco17", {})
    if not isinstance(value, dict):
        raise ValueError("pipeline.ctrgcn_coco17 must be an object")
    return value


def _coordinate_mode(action_config: dict[str, Any]) -> str:
    value = str(action_config.get("coordinate_mode", "normalized"))
    if value not in {"normalized", "raw_pixel"}:
        raise ValueError("ctrgcn_coco17.coordinate_mode must be 'normalized' or 'raw_pixel'")
    return value


def _required(config: dict[str, Any], key: str) -> Any:
    value = config.get(key)
    if value in (None, ""):
        raise ValueError(f"ctrgcn_coco17.{key} is required")
    return value


def _resolve_device(torch: Any, configured: str) -> str:
    if configured == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if configured.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError(f"requested CTR-GCN device is unavailable: {configured}")
    return configured

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from badminton_platform.action.dataset import build_pose_tensor
from badminton_platform.action.models import build_action_model
from badminton_platform.action.trajectory_feature_masks import apply_trajectory_feature_mask
from badminton_platform.action.trajectory_features import build_trajectory_feature_vector, trajectory_feature_names
from badminton_platform.adapters.ctrgcn_coco17 import (
    ActionRecognitionResult,
    PoseSequence,
    _action_diagnostics,
    _collapse_summary,
    _coordinate_keypoints,
    _find_pose_instance,
    _has_effective_pose,
    _hitter_role,
    _image_shape,
    _load_label_map,
    _required,
    _resolve_device,
    _role_map,
    _score_vector,
    _top_candidates,
)
from badminton_platform.contracts import ActionCandidate, ActionPrediction, FrameObservation, Provenance, ShotRecord
from badminton_platform.fake_pipeline import _pipeline_config


@dataclass(frozen=True)
class PreparedActionSample:
    shot: ShotRecord
    role: str
    pose_sequence: PoseSequence
    sample: dict[str, Any]
    hit_index: int


def run_action_24class(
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
        raise ValueError("action_24class.top_k must be positive")
    coordinate_mode = str(action_config.get("coordinate_mode", "normalized"))
    if coordinate_mode not in {"normalized", "raw_pixel"}:
        raise ValueError("action_24class.coordinate_mode must be 'normalized' or 'raw_pixel'")

    checkpoint_path = Path(str(_required(action_config, "checkpoint")))
    if not checkpoint_path.exists() or not checkpoint_path.is_file():
        raise FileNotFoundError(f"action_24class checkpoint does not exist: {checkpoint_path}")

    torch = importlib.import_module("torch")
    device = _resolve_device(torch, str(action_config.get("device", "auto")))
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError(f"action_24class checkpoint must contain a dict payload: {checkpoint_path}")
    checkpoint_config = checkpoint.get("config", {})
    if not isinstance(checkpoint_config, dict):
        checkpoint_config = {}

    clip_len = int(action_config.get("clip_len", checkpoint_config.get("clip_len", 30)))
    num_joints = int(action_config.get("num_joints", checkpoint_config.get("num_joints") or 17))
    hit_index = int(action_config.get("hit_index", clip_len // 2))
    hidden_dim = int(action_config.get("hidden_dim", checkpoint_config.get("hidden_dim", 128)))
    model_candidate = str(
        action_config.get(
            "model_candidate",
            checkpoint_config.get("model_candidate", checkpoint_config.get("candidate", "stgcnpp_traj_fusion")),
        )
    )
    if clip_len <= 0:
        raise ValueError("action_24class.clip_len must be positive")
    if not 0 <= hit_index < clip_len:
        raise ValueError("action_24class.hit_index must be inside the clip window")

    class_names = checkpoint.get("class_names")
    if isinstance(class_names, list) and class_names and [str(name) for name in class_names] != labels:
        raise ValueError("action_24class checkpoint class_names do not match label_map order")

    feature_mask_config = action_config.get(
        "trajectory_feature_mask",
        checkpoint_config.get("trajectory_feature_mask", checkpoint.get("trajectory_feature_mask")),
    )
    observations_by_frame = {observation.frame_index: observation for observation in observations}
    prepared: list[PreparedActionSample] = []
    actions: list[ActionPrediction] = []
    for shot in shots:
        role = _hitter_role(shot, role_map)
        frame_indices = _clip_frame_indices(shot.hit_frame, clip_len=clip_len, hit_index=hit_index)
        pose_sequence = _pose_sequence_from_frames(frame_indices, role, observations_by_frame, coordinate_mode)
        if pose_sequence.valid_frames == 0:
            actions.append(_failed_action(shot, "no pose frames for hitter", role, pose_sequence, top_k))
            continue
        prepared.append(
            PreparedActionSample(
                shot=shot,
                role=role,
                pose_sequence=pose_sequence,
                sample=_runtime_sample(shot, role, frame_indices, pose_sequence, observations_by_frame, hit_index),
                hit_index=hit_index,
            )
        )

    if not prepared:
        return ActionRecognitionResult(
            actions=actions,
            device=None,
            failed_count=len(actions),
            summary=_collapse_summary(actions),
        )

    np = importlib.import_module("numpy")
    pose = np.stack(
        [build_pose_tensor(item.sample, clip_len=clip_len, num_joints=num_joints) for item in prepared],
        axis=0,
    ).astype(np.float32)
    trajectory = np.stack(
        [build_trajectory_feature_vector(item.sample, clip_len=clip_len) for item in prepared],
        axis=0,
    ).astype(np.float32)
    feature_names = trajectory_feature_names(clip_len)
    trajectory, mask_metadata = apply_trajectory_feature_mask(trajectory, feature_names, feature_mask_config)

    model = build_action_model(
        model_candidate,
        num_classes=len(labels),
        num_joints=num_joints,
        trajectory_dim=int(trajectory.shape[1]),
        clip_len=clip_len,
        hidden_dim=hidden_dim,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    scores = []
    batch_size = int(action_config.get("batch_size", 32))
    with torch.no_grad():
        for start in range(0, len(prepared), batch_size):
            end = start + batch_size
            batch = {
                "pose": torch.from_numpy(pose[start:end]).to(device),
                "trajectory": torch.from_numpy(trajectory[start:end]).to(device),
            }
            logits = model(batch)
            probabilities = torch.softmax(logits, dim=1).detach().cpu().numpy()
            scores.extend(probabilities)

    provenance_config = {
        "checkpoint": str(checkpoint_path),
        "label_map": str(_required(action_config, "label_map")),
        "device": device,
        "top_k": top_k,
        "coordinate_mode": coordinate_mode,
        "clip_len": clip_len,
        "hit_index": hit_index,
        "model_candidate": model_candidate,
        "trajectory_feature_mask": _compact_mask_metadata(mask_metadata),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_metrics": _checkpoint_metric_summary(checkpoint.get("metrics")),
    }
    for item, score_row in zip(prepared, scores):
        score_vector = _score_vector(score_row, labels)
        candidates = _top_candidates(score_vector, labels, top_k)
        diagnostics = _action_diagnostics(item.shot, item.pose_sequence, score_vector, top_k, len(candidates))
        diagnostics.update(
            {
                "model_candidate": model_candidate,
                "clip_len": clip_len,
                "hit_index": item.hit_index,
                "trajectory_dim": int(trajectory.shape[1]),
                "trajectory_feature_mask": _compact_mask_metadata(mask_metadata),
            }
        )
        actions.append(
            ActionPrediction(
                shot_id=item.shot.shot_id,
                status="ok",
                confidence=candidates[0].confidence if candidates else 0.0,
                provenance=Provenance(
                    producer="action_24class_adapter",
                    method_id="action_24class_v1",
                    source=str(checkpoint_path),
                    config=provenance_config,
                ),
                top_k=candidates,
                metadata={
                    "hitter_role": item.role,
                    "valid_pose_frames": item.pose_sequence.valid_frames,
                    "total_pose_frames": len(item.pose_sequence.pose_results),
                    "diagnostics": diagnostics,
                    "eval": {
                        "gold_major": item.shot.summary.get("major"),
                        "gold_minor": item.shot.summary.get("minor"),
                        "gold_hand": item.shot.summary.get("hand"),
                    },
                },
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


def _action_config(pipeline: dict[str, Any]) -> dict[str, Any]:
    value = pipeline.get("action_24class", {})
    if not isinstance(value, dict):
        raise ValueError("pipeline.action_24class must be an object")
    return value


def _clip_frame_indices(hit_frame: int, *, clip_len: int, hit_index: int) -> list[int]:
    start = int(hit_frame) - hit_index
    return [start + offset for offset in range(clip_len)]


def _pose_sequence_from_frames(
    frame_indices: list[int],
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

    for frame_index in frame_indices:
        observation = observations_by_frame.get(frame_index) if frame_index >= 0 else None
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


def _runtime_sample(
    shot: ShotRecord,
    role: str,
    frame_indices: list[int],
    pose_sequence: PoseSequence,
    observations_by_frame: dict[int, FrameObservation],
    hit_index: int,
) -> dict[str, Any]:
    np = importlib.import_module("numpy")
    keypoint_rows = []
    frame_rows = []
    for frame_index, pose_row in zip(frame_indices, pose_sequence.pose_results):
        keypoints = pose_row["keypoints"][0]
        scores = pose_row["keypoint_scores"][0]
        keypoint_rows.append(np.concatenate([keypoints, scores.reshape(-1, 1)], axis=1))
        observation = observations_by_frame.get(frame_index) if frame_index >= 0 else None
        frame_rows.append(_runtime_frame_row(frame_index, observation, pose_sequence.image_shape))

    return {
        "sample_id": shot.shot_id,
        "shot_id": shot.shot_id,
        "keypoint": np.asarray([keypoint_rows], dtype=np.float32),
        "frames": frame_rows,
        "hit_index": hit_index,
        "hit_frame": shot.hit_frame,
        "start_frame": frame_indices[0] if frame_indices else shot.start_frame,
        "end_frame": frame_indices[-1] if frame_indices else shot.end_frame,
        "hitter": shot.hitter,
        "hitter_role": role,
        "summary": shot.summary,
        "rally_shot_index": _rally_shot_index(shot),
    }


def _runtime_frame_row(
    frame_index: int,
    observation: FrameObservation | None,
    image_shape: tuple[int, int],
) -> dict[str, Any]:
    row: dict[str, Any] = {"frame_index": frame_index}
    if observation is None:
        row["shuttle"] = {"visible": False, "xy": None, "confidence": 0.0, "evaluated": False, "image_shape": list(image_shape)}
        return row

    row["features"] = observation.features
    if observation.court is not None:
        row["court"] = observation.court
    shuttle = dict(observation.shuttle) if isinstance(observation.shuttle, dict) else {}
    if shuttle:
        shuttle.setdefault("evaluated", True)
    else:
        shuttle.update({"visible": False, "xy": None, "confidence": 0.0, "evaluated": False})
    shuttle.setdefault("image_shape", list(image_shape))
    row["shuttle"] = shuttle
    return row


def _rally_shot_index(shot: ShotRecord) -> int | None:
    value = shot.summary.get("shot_index", shot.summary.get("rally_shot_index"))
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _compact_mask_metadata(mask_metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        key: mask_metadata[key]
        for key in ("mode", "dim", "kept_count", "dropped_count", "kept_groups")
        if key in mask_metadata
    }


def _checkpoint_metric_summary(metrics: Any) -> dict[str, Any]:
    if not isinstance(metrics, dict):
        return {}
    return {
        key: metrics[key]
        for key in ("top1", "top5", "macro_f1", "collapse_ratio", "support")
        if key in metrics
    }


def _failed_action(
    shot: ShotRecord,
    reason: str,
    role: str | None,
    pose_sequence: PoseSequence,
    top_k: int,
) -> ActionPrediction:
    return ActionPrediction(
        shot_id=shot.shot_id,
        status="failed",
        confidence=0.0,
        provenance=Provenance(
            producer="action_24class_adapter",
            method_id="action_24class_v1",
            source=shot.shot_id,
        ),
        top_k=[],
        metadata={
            "error": reason,
            "hitter_role": role,
            "diagnostics": {
                "coordinate_mode": pose_sequence.coordinate_mode,
                "valid_pose_frames": pose_sequence.valid_frames,
                "effective_pose_frames": pose_sequence.effective_frames,
                "total_pose_frames": len(pose_sequence.pose_results),
                "effective_pose_ratio": (
                    pose_sequence.effective_frames / len(pose_sequence.pose_results)
                    if pose_sequence.pose_results
                    else 0.0
                ),
                "window_length_frames": len(pose_sequence.pose_results),
                "top_k_requested": top_k,
                "top_k_returned": 0,
                "entropy": None,
                "top1_top2_margin": None,
            },
            "eval": {
                "gold_major": shot.summary.get("major"),
                "gold_minor": shot.summary.get("minor"),
                "gold_hand": shot.summary.get("hand"),
            },
        },
    )

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from badminton_platform.adapters.tracknet_v2 import clip_local_frame_count, load_clip_manifest
from badminton_platform.contracts import FrameObservation, Provenance
from badminton_platform.fake_pipeline import _pipeline_config


DET_MODEL = "yolox_l_8x8_300e_coco"
POSE_MODEL = "rtmpose-l_8xb256-420e_coco-256x192"
DEFAULT_MAX_INSTANCES = 6


@dataclass(frozen=True)
class PoseProbeResult:
    observations: list[FrameObservation]
    device: str
    frame_count: int
    instance_count: int


def run_rtmpose_coco17(config: dict[str, Any]) -> PoseProbeResult:
    pipeline = _pipeline_config(config)
    pose_config = _pose_config(pipeline)
    manifest_path = Path(_required(pipeline, "clip_manifest"))
    clip_limit = _clip_limit(pipeline, pose_config)
    clips = load_clip_manifest(manifest_path)[:clip_limit]
    for clip in clips:
        if not clip.file.exists() or not clip.file.is_file():
            raise FileNotFoundError(f"clip file does not exist: {clip.file}")

    torch, cv2, np, mmdet_apis, mmpose_apis = _import_runtime()
    device = _resolve_device(torch, str(pose_config.get("device", "auto")))
    det_model_name = str(pose_config.get("det_model", DET_MODEL))
    pose_model_name = str(pose_config.get("pose2d", POSE_MODEL))
    det_weights = _optional_path(pose_config.get("det_weights"))
    pose2d_weights = _optional_path(pose_config.get("pose2d_weights"))
    bbox_thr = float(pose_config.get("bbox_thr", 0.3))
    max_instances = int(pose_config.get("max_instances", DEFAULT_MAX_INSTANCES))
    if bbox_thr < 0 or bbox_thr > 1:
        raise ValueError("rtmpose_coco17.bbox_thr must be between 0 and 1")
    if max_instances <= 0:
        raise ValueError("rtmpose_coco17.max_instances must be positive")

    det_inferencer = mmdet_apis.DetInferencer(
        model=det_model_name,
        weights=str(det_weights) if det_weights is not None else None,
        device=device,
        show_progress=False,
    )
    pose_inferencer = mmpose_apis.MMPoseInferencer(
        pose2d=pose_model_name,
        pose2d_weights=str(pose2d_weights) if pose2d_weights is not None else None,
        device=device,
        det_model="whole_image",
        show_progress=False,
    )
    pose_model = pose_inferencer.inferencer.model

    provenance = Provenance(
        producer="rtmpose_coco17_adapter",
        method_id="rtmpose_coco17_v1",
        source=str(manifest_path),
        config={
            "det_model": det_model_name,
            "pose2d": pose_model_name,
            "det_weights": str(det_weights) if det_weights is not None else None,
            "pose2d_weights": str(pose2d_weights) if pose2d_weights is not None else None,
            "device": device,
            "bbox_thr": bbox_thr,
            "max_instances": max_instances,
            "clip_limit": clip_limit,
        },
    )

    observations: list[FrameObservation] = []
    instance_count = 0
    for clip in clips:
        clip_observations = _run_clip(
            cv2=cv2,
            np=np,
            det_inferencer=det_inferencer,
            pose_model=pose_model,
            inference_topdown=mmpose_apis.inference_topdown,
            clip=clip,
            bbox_thr=bbox_thr,
            max_instances=max_instances,
            provenance=provenance,
        )
        instance_count += sum(len(_pose_instances(observation)) for observation in clip_observations)
        observations.extend(clip_observations)

    return PoseProbeResult(
        observations=observations,
        device=device,
        frame_count=len(observations),
        instance_count=instance_count,
    )


def _run_clip(
    *,
    cv2: Any,
    np: Any,
    det_inferencer: Any,
    pose_model: Any,
    inference_topdown: Any,
    clip: Any,
    bbox_thr: float,
    max_instances: int,
    provenance: Provenance,
) -> list[FrameObservation]:
    cap = cv2.VideoCapture(str(clip.file))
    if not cap.isOpened():
        raise ValueError(f"could not open clip file: {clip.file}")
    try:
        observations: list[FrameObservation] = []
        local_frame = 0
        max_local_frames = clip_local_frame_count(clip)
        while max_local_frames is None or local_frame < max_local_frames:
            ok, frame = cap.read()
            if not ok:
                break
            frame_height, frame_width = frame.shape[:2]
            boxes = _detect_person_boxes(
                np=np,
                det_inferencer=det_inferencer,
                frame=frame,
                bbox_thr=bbox_thr,
                max_instances=max_instances,
            )
            instances = _estimate_instances(
                np=np,
                pose_model=pose_model,
                inference_topdown=inference_topdown,
                frame=frame,
                boxes=boxes,
                frame_shape=(frame_height, frame_width),
            )
            observations.append(
                make_pose_frame_observation(
                    clip=clip,
                    local_frame=local_frame,
                    instances=instances,
                    image_shape=(frame_height, frame_width),
                    provenance=provenance,
                )
            )
            local_frame += 1
        return observations
    finally:
        cap.release()


def make_pose_frame_observation(
    *,
    clip: Any,
    local_frame: int,
    instances: list[dict[str, Any]],
    image_shape: tuple[int, int],
    provenance: Provenance,
) -> FrameObservation:
    frame_index = clip.start_frame + local_frame
    confidence = max((float(item["confidence"]) for item in instances), default=0.0)
    feature = {
        "schema": "coco17",
        "image_shape": [image_shape[0], image_shape[1]],
        "instances": instances,
        "provenance": provenance.model_dump(mode="json"),
    }
    return FrameObservation(
        frame_index=frame_index,
        timestamp_s=frame_index / clip.fps,
        status="ok" if instances else "warning",
        confidence=_clamp01(confidence),
        provenance=provenance,
        player_boxes=[
            {
                "role": item["role"],
                "bbox": item["bbox"],
                "confidence": item["bbox_score"],
            }
            for item in instances
        ],
        features={"pose_coco17": feature},
    )


def _detect_person_boxes(
    *,
    np: Any,
    det_inferencer: Any,
    frame: Any,
    bbox_thr: float,
    max_instances: int,
) -> Any:
    det_output = det_inferencer(frame, return_datasamples=True)
    det_sample = det_output["predictions"][0]
    pred = det_sample.pred_instances.cpu().numpy()
    bboxes = pred.bboxes
    scores = pred.scores
    labels = pred.labels
    mask = (labels == 0) & (scores >= bbox_thr)
    boxes = np.concatenate((bboxes[mask], scores[mask][:, None]), axis=1)
    if len(boxes) == 0:
        return boxes
    order = np.argsort(-boxes[:, 4])
    return boxes[order[:max_instances]]


def _estimate_instances(
    *,
    np: Any,
    pose_model: Any,
    inference_topdown: Any,
    frame: Any,
    boxes: Any,
    frame_shape: tuple[int, int],
) -> list[dict[str, Any]]:
    if len(boxes) == 0:
        return []
    pose_samples = inference_topdown(pose_model, frame, boxes[:, :4], bbox_format="xyxy")
    rows: list[dict[str, Any]] = []
    for candidate_index, (box, sample) in enumerate(zip(boxes, pose_samples)):
        pred = sample.pred_instances.cpu().numpy()
        keypoints = pred.keypoints[0]
        scores = pred.keypoint_scores[0]
        rows.append(
            {
                "candidate_id": f"person_{candidate_index}",
                "bbox": [float(value) for value in box[:4].tolist()],
                "bbox_score": float(box[4]),
                "keypoints": keypoints.astype(float).tolist(),
                "scores": scores.astype(float).tolist(),
                "confidence": _clamp01(float(np.mean(scores))),
            }
        )
    return _assign_top_bottom_roles(rows, frame_shape)


def _assign_top_bottom_roles(instances: list[dict[str, Any]], frame_shape: tuple[int, int]) -> list[dict[str, Any]]:
    if not instances:
        return []
    frame_height = max(float(frame_shape[0]), 1.0)
    midline_y = frame_height / 2.0
    assigned: list[dict[str, Any]] = []
    for index, instance in enumerate(instances):
        row = dict(instance)
        bbox = row.get("bbox", [0.0, 0.0, 0.0, 0.0])
        center_y = (float(bbox[1]) + float(bbox[3])) / 2.0
        row.setdefault("candidate_id", f"person_{index}")
        row["role"] = "top" if center_y < midline_y else "bottom"
        row["role_confidence"] = _clamp01(0.5 + 0.5 * abs(center_y - midline_y) / midline_y)
        row["role_assignment"] = "image_half_candidate"
        assigned.append(row)
    return assigned


def _pose_instances(observation: FrameObservation) -> list[dict[str, Any]]:
    pose = observation.features.get("pose_coco17")
    if not isinstance(pose, dict):
        return []
    instances = pose.get("instances", [])
    return instances if isinstance(instances, list) else []


def _pose_config(pipeline: dict[str, Any]) -> dict[str, Any]:
    value = pipeline.get("rtmpose_coco17", {})
    if not isinstance(value, dict):
        raise ValueError("pipeline.rtmpose_coco17 must be an object")
    return value


def _clip_limit(pipeline: dict[str, Any], pose_config: dict[str, Any]) -> int:
    value = pose_config.get("clip_limit", pipeline.get("rally_limit", 3))
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("rtmpose_coco17.clip_limit must be a non-negative integer")
    return value


def _required(config: dict[str, Any], key: str) -> Any:
    value = config.get(key)
    if value in (None, ""):
        raise ValueError(f"pipeline.{key} is required")
    return value


def _optional_path(value: Any) -> Path | None:
    if value in (None, ""):
        return None
    if not isinstance(value, (str, Path)):
        raise ValueError("rtmpose_coco17 weight paths must be strings")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"RTMPose/MMDet weight does not exist: {path}")
    return path.resolve()


def _resolve_device(torch: Any, configured: str) -> str:
    if configured == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if configured.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError(f"requested RTMPose device is unavailable: {configured}")
    return configured


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _import_runtime() -> tuple[Any, Any, Any, Any, Any]:
    return (
        importlib.import_module("torch"),
        importlib.import_module("cv2"),
        importlib.import_module("numpy"),
        importlib.import_module("mmdet.apis"),
        importlib.import_module("mmpose.apis"),
    )

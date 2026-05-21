from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from badminton_platform.adapters.tracknet_v2 import (
    TrackNetProbeResult,
    clip_local_frame_count,
    decode_heatmap,
    load_clip_manifest,
    make_frame_observation,
)
from badminton_platform.contracts import FrameObservation, Provenance
from badminton_platform.fake_pipeline import _pipeline_config
from badminton_platform.models.tracknet_v4_like import TrackNetV4Like
from badminton_platform.training.tracknet_v4_train import v4_diagnostics


def run_tracknet_v4_like_probe(config: dict[str, Any]) -> TrackNetProbeResult:
    pipeline = _pipeline_config(config)
    tracknet_config = _tracknet_config(pipeline)
    manifest_path = Path(_required(pipeline, "clip_manifest"))
    clips = load_clip_manifest(manifest_path)[: _non_negative_int(tracknet_config.get("clip_limit", pipeline.get("rally_limit", 3)), "tracknet_v4_like.clip_limit")]
    checkpoint = Path(_required(tracknet_config, "checkpoint"))
    input_size = _input_size(tracknet_config.get("input_size", [512, 288]))
    threshold = float(tracknet_config.get("threshold", 0.5))
    top_k = _positive_int(tracknet_config.get("top_k", 3), "tracknet_v4_like.top_k")
    nms_radius = _non_negative_int(tracknet_config.get("nms_radius", 3), "tracknet_v4_like.nms_radius")

    torch = importlib.import_module("torch")
    cv2 = importlib.import_module("cv2")
    device = _resolve_device(torch, str(tracknet_config.get("device", "auto")))
    model = _load_model(torch, checkpoint, device)
    provenance = Provenance(
        producer="tracknet_v4_like_probe",
        method_id="tracknet_v4_like_probe_v1",
        source=str(checkpoint),
        config={
            "checkpoint": str(checkpoint),
            "device": device,
            "threshold": threshold,
            "top_k": top_k,
            "nms_radius": nms_radius,
            "input_size": list(input_size),
        },
    )

    observations: list[FrameObservation] = []
    skipped_tail_frames = 0
    with torch.no_grad():
        for clip in clips:
            clip_observations, skipped = _run_clip(
                torch=torch,
                cv2=cv2,
                model=model,
                clip=clip,
                input_size=input_size,
                threshold=threshold,
                top_k=top_k,
                nms_radius=nms_radius,
                device=device,
                provenance=provenance,
            )
            observations.extend(clip_observations)
            skipped_tail_frames += skipped
    return TrackNetProbeResult(observations=observations, skipped_tail_frames=skipped_tail_frames, device=device)


def _run_clip(
    *,
    torch: Any,
    cv2: Any,
    model: Any,
    clip: Any,
    input_size: tuple[int, int],
    threshold: float,
    top_k: int,
    nms_radius: int,
    device: str,
    provenance: Provenance,
) -> tuple[list[FrameObservation], int]:
    cap = cv2.VideoCapture(str(clip.file))
    if not cap.isOpened():
        raise ValueError(f"could not open clip file: {clip.file}")
    try:
        observations: list[FrameObservation] = []
        window: list[Any] = []
        local_start = 0
        local_frame = 0
        max_local_frames = clip_local_frame_count(clip)
        while max_local_frames is None or local_frame < max_local_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if not window:
                local_start = local_frame
            window.append(frame)
            local_frame += 1
            if len(window) != 3:
                continue
            frame_height, frame_width = window[0].shape[:2]
            tensor = _frames_to_tensor(torch, cv2, window, input_size, device)
            aux = model(tensor, return_aux=True)
            heatmaps = aux["output"].detach().cpu().numpy()[0]
            diagnostics = v4_diagnostics(aux)
            for offset in range(3):
                detection = decode_heatmap(
                    heatmaps[offset],
                    frame_size=(frame_width, frame_height),
                    input_size=input_size,
                    threshold=threshold,
                    top_k=top_k,
                    nms_radius=nms_radius,
                )
                observation = make_frame_observation(
                    clip=clip,
                    local_frame=local_start + offset,
                    detection=detection,
                    provenance=provenance,
                    frame_size=(frame_width, frame_height),
                )
                shuttle = dict(observation.shuttle)
                shuttle["motion_diagnostics"] = diagnostics
                observations.append(observation.model_copy(update={"shuttle": shuttle}))
            window = []
        return observations, len(window)
    finally:
        cap.release()


def _frames_to_tensor(torch: Any, cv2: Any, frames: list[Any], input_size: tuple[int, int], device: str) -> Any:
    np = importlib.import_module("numpy")
    resized = []
    for frame in frames:
        image = cv2.resize(frame, input_size)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        resized.append(image.astype("float32") / 255.0)
    stacked = np.concatenate(resized, axis=2)
    return torch.from_numpy(stacked.transpose(2, 0, 1)).unsqueeze(0).to(device)


def _load_model(torch: Any, checkpoint: Path, device: str) -> Any:
    checkpoint_data = torch.load(str(checkpoint), map_location=device)
    param_dict = checkpoint_data.get("param_dict", {}) if isinstance(checkpoint_data, dict) else {}
    model = TrackNetV4Like(
        motion_channels=int(param_dict.get("motion_channels", 16)),
        fusion_type=str(param_dict.get("fusion_type", "residual")),
        prior_channels=int(param_dict.get("prior_channels", 0)),
    ).to(device)
    state_dict = checkpoint_data.get("model_state_dict", checkpoint_data) if isinstance(checkpoint_data, dict) else checkpoint_data
    model.load_state_dict(state_dict)
    model.eval()
    return model


def _tracknet_config(pipeline: dict[str, Any]) -> dict[str, Any]:
    value = pipeline.get("tracknet_v4_like", pipeline.get("tracknet_v4", {}))
    if not isinstance(value, dict):
        raise ValueError("pipeline.tracknet_v4_like must be an object")
    return value


def _input_size(value: Any) -> tuple[int, int]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("tracknet_v4_like.input_size must be [width, height]")
    width, height = int(value[0]), int(value[1])
    if width <= 0 or height <= 0:
        raise ValueError("tracknet_v4_like.input_size dimensions must be positive")
    return width, height


def _resolve_device(torch: Any, configured: str) -> str:
    if configured == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if configured.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError(f"requested TrackNetV4-like device is unavailable: {configured}")
    return configured


def _required(config: dict[str, Any], key: str) -> Any:
    value = config.get(key)
    if value in (None, ""):
        raise ValueError(f"pipeline.{key} is required")
    return value


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or int(value) <= 0:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or int(value) < 0:
        raise ValueError(f"{name} must be non-negative")
    return int(value)

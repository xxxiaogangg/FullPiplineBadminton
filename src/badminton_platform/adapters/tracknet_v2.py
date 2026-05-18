from __future__ import annotations

import importlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from badminton_platform.contracts import FrameObservation, Provenance
from badminton_platform.fake_pipeline import _pipeline_config


@dataclass(frozen=True)
class TrackNetClip:
    file: Path
    start_frame: int
    end_frame: int | None
    fps: float
    metadata: dict[str, Any]


@dataclass(frozen=True)
class TrackNetDetection:
    visible: bool
    x: float | None
    y: float | None
    confidence: float


@dataclass(frozen=True)
class TrackNetProbeResult:
    observations: list[FrameObservation]
    skipped_tail_frames: int
    device: str


def decode_heatmap(
    heatmap: Any,
    *,
    frame_size: tuple[int, int],
    input_size: tuple[int, int],
    threshold: float,
) -> TrackNetDetection:
    """Convert one model heatmap to original-frame coordinates."""
    np = _import_numpy()
    array = np.asarray(heatmap)
    if array.ndim > 2:
        array = np.squeeze(array)
    if array.ndim != 2:
        raise ValueError(f"heatmap must be 2D after squeeze, got shape {array.shape}")
    if array.size == 0:
        raise ValueError("heatmap must not be empty")

    flat_index = int(np.argmax(array))
    heatmap_y, heatmap_x = np.unravel_index(flat_index, array.shape)
    confidence = float(array[heatmap_y, heatmap_x])
    visible = confidence >= threshold
    if not visible:
        return TrackNetDetection(visible=False, x=None, y=None, confidence=confidence)

    frame_width, frame_height = frame_size
    input_width, input_height = input_size
    x = (float(heatmap_x) + 0.5) * frame_width / input_width
    y = (float(heatmap_y) + 0.5) * frame_height / input_height
    return TrackNetDetection(visible=True, x=x, y=y, confidence=confidence)


def load_clip_manifest(manifest_path: Path | str) -> list[TrackNetClip]:
    path = Path(manifest_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("clip manifest must be a JSON object")
    fps = _positive_float(data.get("fps"), "clip manifest fps")
    clips = data.get("clips")
    if not isinstance(clips, list):
        raise ValueError("clip manifest must contain a clips list")

    loaded: list[TrackNetClip] = []
    for index, item in enumerate(clips):
        if not isinstance(item, dict):
            raise ValueError(f"clip manifest clips[{index}] must be an object")
        file_value = item.get("file")
        if not isinstance(file_value, str) or not file_value:
            raise ValueError(f"clip manifest clips[{index}].file must be a non-empty string")
        clip_fps = _positive_float(item.get("fps", fps), f"clip manifest clips[{index}].fps")
        start_frame = _non_negative_int(item.get("start_frame"), f"clip manifest clips[{index}].start_frame")
        end_frame_value = item.get("end_frame")
        end_frame = None
        if end_frame_value is not None:
            end_frame = _non_negative_int(end_frame_value, f"clip manifest clips[{index}].end_frame")
            if end_frame < start_frame:
                raise ValueError(f"clip manifest clips[{index}].end_frame must be >= start_frame")

        clip_file = Path(file_value)
        if not clip_file.is_absolute():
            clip_file = path.parent / clip_file
        loaded.append(
            TrackNetClip(
                file=clip_file,
                start_frame=start_frame,
                end_frame=end_frame,
                fps=clip_fps,
                metadata=dict(item),
            )
        )
    return loaded


def run_tracknet_probe(config: dict[str, Any]) -> TrackNetProbeResult:
    pipeline = _pipeline_config(config)
    tracknet_config = _tracknet_config(pipeline)
    manifest_path = Path(_required(pipeline, "clip_manifest"))
    clip_limit = _clip_limit(pipeline, tracknet_config)
    clips = load_clip_manifest(manifest_path)[:clip_limit]

    root = Path(_required(tracknet_config, "root"))
    checkpoint = Path(_required(tracknet_config, "checkpoint"))
    if not root.exists():
        raise FileNotFoundError(f"TrackNetV2 root does not exist: {root}")
    if not checkpoint.exists() or not checkpoint.is_file():
        raise FileNotFoundError(f"TrackNetV2 checkpoint does not exist: {checkpoint}")
    for clip in clips:
        if not clip.file.exists() or not clip.file.is_file():
            raise FileNotFoundError(f"clip file does not exist: {clip.file}")

    input_size = _input_size(tracknet_config.get("input_size", [512, 288]))
    threshold = float(tracknet_config.get("threshold", 0.5))
    if threshold < 0 or threshold > 1:
        raise ValueError("tracknet_v2.threshold must be between 0 and 1")

    torch, cv2 = _import_runtime()
    device = _resolve_device(torch, str(tracknet_config.get("device", "auto")))
    model = _load_model(torch, root, checkpoint, device)

    observations: list[FrameObservation] = []
    skipped_tail_frames = 0
    provenance = Provenance(
        producer="tracknet_v2_probe",
        method_id="tracknet_v2_probe_v1",
        source=str(manifest_path),
        config={
            "root": str(root),
            "checkpoint": str(checkpoint),
            "device": device,
            "threshold": threshold,
            "input_size": list(input_size),
            "clip_limit": clip_limit,
        },
    )

    with torch.no_grad():
        for clip in clips:
            clip_observations, clip_skipped = _run_clip(
                torch=torch,
                cv2=cv2,
                model=model,
                clip=clip,
                input_size=input_size,
                threshold=threshold,
                device=device,
                provenance=provenance,
            )
            observations.extend(clip_observations)
            skipped_tail_frames += clip_skipped

    return TrackNetProbeResult(observations=observations, skipped_tail_frames=skipped_tail_frames, device=device)


def _run_clip(
    *,
    torch: Any,
    cv2: Any,
    model: Any,
    clip: TrackNetClip,
    input_size: tuple[int, int],
    threshold: float,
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
            if len(window) == 0:
                local_start = local_frame
            window.append(frame)
            local_frame += 1
            if len(window) != 3:
                continue

            frame_height, frame_width = window[0].shape[:2]
            tensor = _frames_to_tensor(torch, cv2, window, input_size, device)
            output = model(tensor).detach().cpu().numpy()
            heatmaps = output[0]
            if heatmaps.shape[0] != 3:
                raise ValueError(f"TrackNetV2 expected 3 output heatmaps, got shape {heatmaps.shape}")
            for offset in range(3):
                detection = decode_heatmap(
                    heatmaps[offset],
                    frame_size=(frame_width, frame_height),
                    input_size=input_size,
                    threshold=threshold,
                )
                observations.append(
                    make_frame_observation(
                        clip=clip,
                        local_frame=local_start + offset,
                        detection=detection,
                        provenance=provenance,
                    )
                )
            window = []
        return observations, len(window)
    finally:
        cap.release()


def clip_local_frame_count(clip: TrackNetClip) -> int | None:
    if clip.end_frame is None:
        return None
    return clip.end_frame - clip.start_frame + 1


def make_frame_observation(
    *,
    clip: TrackNetClip,
    local_frame: int,
    detection: TrackNetDetection,
    provenance: Provenance,
) -> FrameObservation:
    shuttle: dict[str, Any] = {
        "visible": detection.visible,
        "confidence": detection.confidence,
    }
    if detection.visible:
        shuttle["xy"] = [detection.x, detection.y]
    return FrameObservation(
        frame_index=clip.start_frame + local_frame,
        timestamp_s=(clip.start_frame + local_frame) / clip.fps,
        confidence=detection.confidence,
        provenance=provenance,
        player_boxes=[],
        shuttle=shuttle,
        court=None,
    )


def _frames_to_tensor(torch: Any, cv2: Any, frames: list[Any], input_size: tuple[int, int], device: str) -> Any:
    np = _import_numpy()
    resized = []
    for frame in frames:
        image = cv2.resize(frame, input_size)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        resized.append(image.astype("float32") / 255.0)
    stacked = np.concatenate(resized, axis=2)
    tensor = torch.from_numpy(stacked.transpose(2, 0, 1)).unsqueeze(0)
    return tensor.to(device)


def _load_model(torch: Any, root: Path, checkpoint: Path, device: str) -> Any:
    module_path = root.resolve() / "models" / "tracknetv2.py"
    if not module_path.exists():
        raise FileNotFoundError(f"TrackNetV2 model file does not exist: {module_path}")
    module = _load_tracknet_module(module_path)
    model = module.TrackNetV2().to(device)
    checkpoint_data = torch.load(str(checkpoint), map_location=device)
    state_dict = _state_dict(checkpoint_data)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def _load_tracknet_module(module_path: Path) -> Any:
    module_name = "_badminton_platform_tracknetv2"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load TrackNetV2 module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _state_dict(checkpoint_data: Any) -> dict[str, Any]:
    if isinstance(checkpoint_data, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            value = checkpoint_data.get(key)
            if isinstance(value, dict):
                return _strip_module_prefix(value)
        if checkpoint_data and all(isinstance(key, str) for key in checkpoint_data):
            return _strip_module_prefix(checkpoint_data)
    raise ValueError("TrackNetV2 checkpoint does not contain a model state dict")


def _strip_module_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    return {key.removeprefix("module."): value for key, value in state_dict.items()}


def _resolve_device(torch: Any, configured: str) -> str:
    if configured == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if configured.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError(f"requested TrackNetV2 device is unavailable: {configured}")
    return configured


def _tracknet_config(pipeline: dict[str, Any]) -> dict[str, Any]:
    value = pipeline.get("tracknet_v2", {})
    if not isinstance(value, dict):
        raise ValueError("pipeline.tracknet_v2 must be an object")
    return value


def _clip_limit(pipeline: dict[str, Any], tracknet_config: dict[str, Any]) -> int:
    if "clip_limit" in tracknet_config:
        return _non_negative_int(tracknet_config["clip_limit"], "tracknet_v2.clip_limit")
    return _non_negative_int(pipeline.get("rally_limit", 3), "pipeline.rally_limit")


def _input_size(value: Any) -> tuple[int, int]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("tracknet_v2.input_size must be [width, height]")
    width = _non_negative_int(value[0], "tracknet_v2.input_size[0]")
    height = _non_negative_int(value[1], "tracknet_v2.input_size[1]")
    if width == 0 or height == 0:
        raise ValueError("tracknet_v2.input_size dimensions must be positive")
    return width, height


def _required(config: dict[str, Any], key: str) -> Any:
    value = config.get(key)
    if value in (None, ""):
        raise ValueError(f"pipeline.{key} is required")
    return value


def _positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"{name} must be a positive number")
    return float(value)


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return int(value)


def _import_numpy() -> Any:
    return importlib.import_module("numpy")


def _import_runtime() -> tuple[Any, Any]:
    return importlib.import_module("torch"), importlib.import_module("cv2")

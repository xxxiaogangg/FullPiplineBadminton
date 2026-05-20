from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from badminton_platform.adapters.tracknet_v2 import (
    TrackNetClip,
    TrackNetDetection,
    clip_local_frame_count,
    decode_heatmap,
    load_clip_manifest,
    make_frame_observation,
)
from badminton_platform.contracts import FrameObservation, Provenance
from badminton_platform.fake_pipeline import _pipeline_config


VALID_BG_MODES = {"", "subtract", "subtract_concat", "concat"}
VALID_EVAL_MODES = {"nonoverlap", "average", "weight"}
VALID_MEDIAN_STRATEGIES = {"window", "clip_video"}


@dataclass(frozen=True)
class TrackNetV3RuntimeConfig:
    root: Path | None
    checkpoint: Path
    inpaintnet_checkpoint: Path | None
    device: str
    threshold: float
    input_size: tuple[int, int]
    seq_len: int
    bg_mode: str
    eval_mode: str
    batch_size: int
    clip_limit: int
    model_source: str = "internal"
    median_strategy: str = "window"
    top_k: int = 1
    nms_radius: int = 0
    inpaintnet_seq_len: int | None = None


@dataclass(frozen=True)
class TrackNetV3ProbeResult:
    observations: list[FrameObservation]
    skipped_tail_frames: int
    device: str


def run_tracknet_v3_probe(config: dict[str, Any]) -> TrackNetV3ProbeResult:
    pipeline = _pipeline_config(config)
    tracknet_config = _tracknet_config(pipeline)
    manifest_path = Path(_required(pipeline, "clip_manifest"))
    clip_limit = _clip_limit(pipeline, tracknet_config)
    clips = load_clip_manifest(manifest_path)[:clip_limit]

    runtime_config, torch = _runtime_config(tracknet_config, pipeline)
    cv2 = importlib.import_module("cv2")
    models = _load_models(torch, runtime_config)

    for clip in clips:
        if not clip.file.exists() or not clip.file.is_file():
            raise FileNotFoundError(f"clip file does not exist: {clip.file}")

    observations: list[FrameObservation] = []
    skipped_tail_frames = 0
    provenance = Provenance(
        producer="tracknet_v3_probe",
        method_id="tracknet_v3",
        source=str(manifest_path),
        config={
            "root": str(runtime_config.root) if runtime_config.root is not None else None,
            "checkpoint": str(runtime_config.checkpoint),
            "inpaintnet_checkpoint": str(runtime_config.inpaintnet_checkpoint)
            if runtime_config.inpaintnet_checkpoint is not None
            else None,
            "device": runtime_config.device,
            "threshold": runtime_config.threshold,
            "input_size": list(runtime_config.input_size),
            "seq_len": runtime_config.seq_len,
            "bg_mode": runtime_config.bg_mode,
            "eval_mode": runtime_config.eval_mode,
            "batch_size": runtime_config.batch_size,
            "clip_limit": runtime_config.clip_limit,
            "model_source": runtime_config.model_source,
            "median_strategy": runtime_config.median_strategy,
            "top_k": runtime_config.top_k,
            "nms_radius": runtime_config.nms_radius,
            "inpaintnet_seq_len": runtime_config.inpaintnet_seq_len,
        },
    )

    with torch.no_grad():
        for clip in clips:
            clip_observations, clip_skipped = _run_clip(
                torch=torch,
                cv2=cv2,
                tracknet=models["tracknet"],
                inpaintnet=models.get("inpaintnet"),
                clip=clip,
                config=runtime_config,
                provenance=provenance,
            )
            observations.extend(clip_observations)
            skipped_tail_frames += clip_skipped

    return TrackNetV3ProbeResult(observations=observations, skipped_tail_frames=skipped_tail_frames, device=runtime_config.device)


def _runtime_config(tracknet_config: dict[str, Any], pipeline: dict[str, Any]) -> tuple[TrackNetV3RuntimeConfig, Any]:
    model_source = str(tracknet_config.get("model_source", "internal"))
    if model_source not in {"internal", "legacy"}:
        raise ValueError('tracknet_v3.model_source must be "internal" or "legacy"')
    root_value = tracknet_config.get("root")
    root = Path(root_value) if root_value not in (None, "") else None
    if model_source == "legacy":
        if root is None:
            raise ValueError("pipeline.tracknet_v3.root is required when model_source is legacy")
        if not root.exists():
            raise FileNotFoundError(f"TrackNetV3 root does not exist: {root}")

    checkpoint = _resolve_checkpoint(
        tracknet_config,
        checkpoint_key="checkpoint",
        fallback_key="fallback_checkpoint",
        label="TrackNetV3 checkpoint",
    )
    inpaintnet_checkpoint = _resolve_optional_checkpoint(
        tracknet_config,
        checkpoint_key="inpaintnet_checkpoint",
        fallback_key="inpaintnet_fallback_checkpoint",
        label="TrackNetV3 InpaintNet checkpoint",
    )

    input_size = _input_size(tracknet_config.get("input_size", [512, 288]))
    threshold = float(tracknet_config.get("threshold", 0.5))
    if threshold < 0 or threshold > 1:
        raise ValueError("tracknet_v3.threshold must be between 0 and 1")
    eval_mode = str(tracknet_config.get("eval_mode", "weight"))
    if eval_mode not in VALID_EVAL_MODES:
        raise ValueError('tracknet_v3.eval_mode must be one of "nonoverlap", "average", or "weight"')
    bg_mode = str(tracknet_config.get("bg_mode", ""))
    if bg_mode not in VALID_BG_MODES:
        raise ValueError('tracknet_v3.bg_mode must be one of "", "subtract", "subtract_concat", or "concat"')
    median_strategy = str(tracknet_config.get("median_strategy", "window"))
    if median_strategy not in VALID_MEDIAN_STRATEGIES:
        raise ValueError('tracknet_v3.median_strategy must be one of "window" or "clip_video"')
    seq_len = _positive_int(tracknet_config.get("seq_len", 8), "tracknet_v3.seq_len")
    inpaintnet_seq_len = (
        _positive_int(tracknet_config["inpaintnet_seq_len"], "tracknet_v3.inpaintnet_seq_len")
        if "inpaintnet_seq_len" in tracknet_config and tracknet_config["inpaintnet_seq_len"] not in (None, "")
        else None
    )
    batch_size = _positive_int(tracknet_config.get("batch_size", 16), "tracknet_v3.batch_size")
    top_k = _positive_int(tracknet_config.get("top_k", 1), "tracknet_v3.top_k")
    nms_radius = _non_negative_int(tracknet_config.get("nms_radius", 0), "tracknet_v3.nms_radius")

    torch = importlib.import_module("torch")
    device = _resolve_device(torch, str(tracknet_config.get("device", "auto")))
    runtime_config = TrackNetV3RuntimeConfig(
        root=root,
        checkpoint=checkpoint,
        inpaintnet_checkpoint=inpaintnet_checkpoint,
        device=device,
        threshold=threshold,
        input_size=input_size,
        seq_len=seq_len,
        bg_mode=bg_mode,
        eval_mode=eval_mode,
        batch_size=batch_size,
        clip_limit=_clip_limit(pipeline, tracknet_config),
        model_source=model_source,
        median_strategy=median_strategy,
        top_k=top_k,
        nms_radius=nms_radius,
        inpaintnet_seq_len=inpaintnet_seq_len,
    )
    return runtime_config, torch


def _run_clip(
    *,
    torch: Any,
    cv2: Any,
    tracknet: Any,
    inpaintnet: Any | None,
    clip: TrackNetClip,
    config: TrackNetV3RuntimeConfig,
    provenance: Provenance,
) -> tuple[list[FrameObservation], int]:
    frames = _read_clip_frames(cv2, clip)
    if not frames:
        return [], 0

    frame_height, frame_width = frames[0].shape[:2]
    detections, skipped_tail_frames = _predict_tracknet_detections(
        torch=torch,
        cv2=cv2,
        model=tracknet,
        frames=frames,
        frame_size=(frame_width, frame_height),
        config=config,
    )
    if inpaintnet is not None:
        detections = _inpaint_detections(torch, inpaintnet, detections, (frame_width, frame_height), config)

    observations = [
        make_frame_observation(
            clip=clip,
            local_frame=local_frame,
            detection=detection,
            provenance=provenance,
            frame_size=(frame_width, frame_height),
        )
        for local_frame, detection in enumerate(detections)
    ]
    return observations, skipped_tail_frames


def _read_clip_frames(cv2: Any, clip: TrackNetClip) -> list[Any]:
    cap = cv2.VideoCapture(str(clip.file))
    if not cap.isOpened():
        raise ValueError(f"could not open clip file: {clip.file}")
    try:
        frames: list[Any] = []
        max_local_frames = clip_local_frame_count(clip)
        while max_local_frames is None or len(frames) < max_local_frames:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        return frames
    finally:
        cap.release()


def _predict_tracknet_detections(
    *,
    torch: Any,
    cv2: Any,
    model: Any,
    frames: list[Any],
    frame_size: tuple[int, int],
    config: TrackNetV3RuntimeConfig,
) -> tuple[list[TrackNetDetection], int]:
    np = importlib.import_module("numpy")
    seq_len = config.seq_len
    original_len = len(frames)

    starts = _window_starts(original_len, seq_len, config.eval_mode)
    scores: list[Any] = [None for _ in range(original_len)]
    score_weights = [0.0 for _ in range(original_len)]
    weights = _ensemble_weights(np, seq_len, config.eval_mode)
    processed = _preprocess_frames(np, cv2, frames, config.input_size, config.bg_mode, config.median_strategy)

    batch_inputs: list[Any] = []
    batch_starts: list[int] = []
    for start in starts:
        batch_inputs.append(_window_data(processed, start, seq_len))
        batch_starts.append(start)
        if len(batch_inputs) == config.batch_size:
            _accumulate_batch_scores(torch, model, batch_inputs, batch_starts, weights, scores, score_weights, config)
            batch_inputs = []
            batch_starts = []
    if batch_inputs:
        _accumulate_batch_scores(torch, model, batch_inputs, batch_starts, weights, scores, score_weights, config)

    detections: list[TrackNetDetection] = []
    for score, score_weight in zip(scores, score_weights):
        if score is None:
            detections.append(TrackNetDetection(visible=False, x=None, y=None, confidence=0.0))
            continue
        if score_weight > 0:
            score = score / score_weight
        detections.append(
            decode_heatmap(
                score,
                frame_size=frame_size,
                input_size=config.input_size,
                threshold=config.threshold,
                top_k=config.top_k,
                nms_radius=config.nms_radius,
            )
        )
    return detections, 0


def _window_starts(frame_count: int, seq_len: int, eval_mode: str) -> list[int]:
    if frame_count <= 0:
        return []
    if frame_count <= seq_len:
        return [0]
    step = seq_len if eval_mode == "nonoverlap" else 1
    starts = list(range(0, frame_count - seq_len + 1, step))
    tail_start = frame_count - seq_len
    if starts[-1] != tail_start:
        starts.append(tail_start)
    return starts


def _accumulate_batch_scores(
    torch: Any,
    model: Any,
    batch_inputs: list[Any],
    batch_starts: list[int],
    weights: Any,
    scores: list[Any],
    score_weights: list[float],
    config: TrackNetV3RuntimeConfig,
) -> None:
    np = importlib.import_module("numpy")
    batch = np.stack([_window_to_tensor_array(window, config.bg_mode) for window in batch_inputs], axis=0).astype("float32")
    tensor = torch.from_numpy(batch).to(config.device)
    outputs = model(tensor).detach().cpu().numpy()
    if outputs.ndim != 4 or outputs.shape[1] != config.seq_len:
        raise ValueError(f"TrackNetV3 expected output shape (N, {config.seq_len}, H, W), got {outputs.shape}")
    for batch_index, start in enumerate(batch_starts):
        for offset in range(config.seq_len):
            local_frame = start + offset
            weight = float(weights[offset])
            if local_frame < len(scores):
                weighted = outputs[batch_index, offset] * weight
                scores[local_frame] = weighted if scores[local_frame] is None else scores[local_frame] + weighted
                score_weights[local_frame] += weight


def _preprocess_frames(
    np: Any,
    cv2: Any,
    frames: list[Any],
    input_size: tuple[int, int],
    bg_mode: str,
    median_strategy: str = "window",
) -> Any:
    rgb_frames = []
    for frame in frames:
        image = cv2.resize(frame, input_size)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb_frames.append(image.astype("float32"))
    array = np.asarray(rgb_frames, dtype="float32")
    if bg_mode and median_strategy == "clip_video":
        median = np.median(array, axis=0)
        return {"frames": array, "median": median}
    return {"frames": array, "median": None}


def _window_data(processed: dict[str, Any], start: int, seq_len: int) -> dict[str, Any]:
    np = importlib.import_module("numpy")
    frames = processed["frames"][start : start + seq_len]
    if len(frames) < seq_len:
        pad = np.repeat(frames[-1:,:,:,:], seq_len - len(frames), axis=0)
        frames = np.concatenate((frames, pad), axis=0)
    median = processed["median"]
    if median is None:
        median = np.median(frames, axis=0)
    return {"frames": frames, "median": median}


def _window_to_tensor_array(window_data: Any, bg_mode: str) -> Any:
    np = importlib.import_module("numpy")
    frames = window_data["frames"] if isinstance(window_data, dict) else window_data
    median = window_data.get("median") if isinstance(window_data, dict) else None
    channels = []
    if bg_mode == "concat" and median is not None:
        channels.append(np.moveaxis(median, -1, 0))
    for frame in frames:
        if bg_mode == "subtract" and median is not None:
            channels.append(np.sum(np.abs(frame - median), axis=2, keepdims=False).reshape(1, frame.shape[0], frame.shape[1]))
        elif bg_mode == "subtract_concat" and median is not None:
            rgb = np.moveaxis(frame, -1, 0)
            diff = np.sum(np.abs(frame - median), axis=2, keepdims=False).reshape(1, frame.shape[0], frame.shape[1])
            channels.append(np.concatenate((rgb, diff), axis=0))
        else:
            channels.append(np.moveaxis(frame, -1, 0))
    return np.concatenate(channels, axis=0) / 255.0


def _inpaint_detections(
    torch: Any,
    model: Any,
    detections: list[TrackNetDetection],
    frame_size: tuple[int, int],
    config: TrackNetV3RuntimeConfig,
) -> list[TrackNetDetection]:
    seq_len = config.inpaintnet_seq_len or config.seq_len
    if len(detections) < seq_len:
        return detections
    np = importlib.import_module("numpy")
    frame_width, frame_height = frame_size
    coordinates = np.asarray(
        [
            [
                0.0 if detection.x is None else detection.x / frame_width,
                0.0 if detection.y is None else detection.y / frame_height,
            ]
            for detection in detections
        ],
        dtype="float32",
    )
    mask = np.asarray([[0.0 if detection.visible else 1.0] for detection in detections], dtype="float32")
    outputs: list[Any] = [None for _ in detections]
    for start in _window_starts(len(detections), seq_len, "weight"):
        coor = torch.from_numpy(_pad_sequence(coordinates[start : start + seq_len], seq_len)[None, ...]).to(config.device)
        inpaint_mask = torch.from_numpy(_pad_sequence(mask[start : start + seq_len], seq_len)[None, ...]).to(config.device)
        pred = model(coor, inpaint_mask).detach().cpu().numpy()[0]
        mask_window = _pad_sequence(mask[start : start + seq_len], seq_len)
        coord_window = _pad_sequence(coordinates[start : start + seq_len], seq_len)
        merged = pred * mask_window + coord_window * (1 - mask_window)
        for offset in range(seq_len):
            local_frame = start + offset
            if local_frame < len(outputs):
                outputs[local_frame] = merged[offset] if outputs[local_frame] is None else (outputs[local_frame] + merged[offset]) / 2
    updated: list[TrackNetDetection] = []
    for detection, coordinate in zip(detections, outputs):
        if coordinate is None:
            updated.append(detection)
            continue
        x = float(coordinate[0] * frame_width)
        y = float(coordinate[1] * frame_height)
        visible = x > 0 or y > 0
        updated.append(TrackNetDetection(visible=visible, x=x if visible else None, y=y if visible else None, confidence=detection.confidence))
    return updated


def _pad_sequence(array: Any, seq_len: int) -> Any:
    np = importlib.import_module("numpy")
    if len(array) >= seq_len:
        return array
    return np.concatenate((array, np.repeat(array[-1:], seq_len - len(array), axis=0)), axis=0)


def _load_models(torch: Any, config: TrackNetV3RuntimeConfig) -> dict[str, Any]:
    module = _load_model_module(config)

    tracknet_checkpoint = torch.load(str(config.checkpoint), map_location=config.device)
    seq_len, bg_mode = _checkpoint_params(tracknet_checkpoint, config)
    tracknet = module.TrackNet(in_dim=_tracknet_input_channels(seq_len, bg_mode), out_dim=seq_len).to(config.device)
    tracknet.load_state_dict(_state_dict(tracknet_checkpoint, "TrackNetV3 checkpoint"))
    tracknet.eval()

    models: dict[str, Any] = {"tracknet": tracknet}
    if config.inpaintnet_checkpoint is not None:
        inpaintnet_checkpoint = torch.load(str(config.inpaintnet_checkpoint), map_location=config.device)
        inpaintnet_seq_len = _inpaintnet_checkpoint_seq_len(inpaintnet_checkpoint, config)
        object.__setattr__(config, "inpaintnet_seq_len", inpaintnet_seq_len)
        inpaintnet = module.InpaintNet().to(config.device)
        inpaintnet.load_state_dict(_state_dict(inpaintnet_checkpoint, "TrackNetV3 InpaintNet checkpoint"))
        inpaintnet.eval()
        models["inpaintnet"] = inpaintnet
    return models


def _inpaintnet_checkpoint_seq_len(checkpoint_data: Any, config: TrackNetV3RuntimeConfig) -> int:
    configured = config.inpaintnet_seq_len
    checkpoint_seq_len = None
    if isinstance(checkpoint_data, dict) and isinstance(checkpoint_data.get("param_dict"), dict):
        params = checkpoint_data["param_dict"]
        value = params.get("inpaintnet_seq_len", params.get("seq_len"))
        if value not in (None, ""):
            checkpoint_seq_len = _positive_int(value, "TrackNetV3 InpaintNet checkpoint param_dict.seq_len")
    seq_len = checkpoint_seq_len or configured or 16
    if configured is not None and checkpoint_seq_len is not None and configured != checkpoint_seq_len:
        raise ValueError(
            f"tracknet_v3.inpaintnet_seq_len ({configured}) does not match InpaintNet checkpoint seq_len ({checkpoint_seq_len})"
        )
    return seq_len


def _load_model_module(config: TrackNetV3RuntimeConfig) -> Any:
    if config.model_source == "legacy":
        if config.root is None:
            raise ValueError("TrackNetV3 legacy model source requires root")
        module_path = config.root.resolve() / "model.py"
        if not module_path.exists():
            raise FileNotFoundError(f"TrackNetV3 model file does not exist: {module_path}")
        return _load_tracknet_module(module_path)
    return importlib.import_module("badminton_platform.models.tracknet_v3")


def _load_tracknet_module(module_path: Path) -> Any:
    module_name = "_badminton_platform_tracknetv3"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load TrackNetV3 module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _checkpoint_params(checkpoint_data: Any, config: TrackNetV3RuntimeConfig) -> tuple[int, str]:
    if not isinstance(checkpoint_data, dict):
        return config.seq_len, config.bg_mode
    params = checkpoint_data.get("param_dict")
    if not isinstance(params, dict):
        return config.seq_len, config.bg_mode
    seq_len = _positive_int(params.get("seq_len", config.seq_len), "TrackNetV3 checkpoint param_dict.seq_len")
    bg_mode = str(params.get("bg_mode", config.bg_mode))
    if bg_mode not in VALID_BG_MODES:
        raise ValueError(f"TrackNetV3 checkpoint param_dict.bg_mode is invalid: {bg_mode}")
    median_strategy = str(params.get("median_strategy", config.median_strategy))
    if median_strategy not in {"window", "dataset_video", "clip_video"}:
        raise ValueError(f"TrackNetV3 checkpoint param_dict.median_strategy is invalid: {median_strategy}")
    if seq_len != config.seq_len:
        raise ValueError(f"tracknet_v3.seq_len ({config.seq_len}) does not match checkpoint seq_len ({seq_len})")
    if bg_mode != config.bg_mode:
        raise ValueError(f"tracknet_v3.bg_mode ({config.bg_mode}) does not match checkpoint bg_mode ({bg_mode})")
    compatible_median = median_strategy == config.median_strategy or (median_strategy == "dataset_video" and config.median_strategy == "clip_video")
    if not compatible_median:
        raise ValueError(
            f"tracknet_v3.median_strategy ({config.median_strategy}) does not match checkpoint median_strategy ({median_strategy})"
        )
    return seq_len, bg_mode


def _tracknet_input_channels(seq_len: int, bg_mode: str) -> int:
    if bg_mode == "subtract":
        return seq_len
    if bg_mode == "subtract_concat":
        return seq_len * 4
    if bg_mode == "concat":
        return (seq_len + 1) * 3
    return seq_len * 3


def _state_dict(checkpoint_data: Any, label: str) -> dict[str, Any]:
    if isinstance(checkpoint_data, dict):
        for key in ("model", "model_state_dict", "state_dict"):
            value = checkpoint_data.get(key)
            if isinstance(value, dict):
                return _strip_module_prefix(value)
        if checkpoint_data and all(isinstance(key, str) for key in checkpoint_data):
            return _strip_module_prefix(checkpoint_data)
    raise ValueError(f"{label} does not contain a model state dict")


def _strip_module_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    return {key.removeprefix("module."): value for key, value in state_dict.items()}


def _ensemble_weights(np: Any, seq_len: int, eval_mode: str) -> Any:
    if eval_mode == "nonoverlap":
        return np.ones(seq_len, dtype="float32")
    if eval_mode == "average":
        return np.ones(seq_len, dtype="float32") / seq_len
    weight = np.ones(seq_len, dtype="float32")
    for index in range((seq_len + 1) // 2):
        value = index + 1
        weight[index] = value
        weight[seq_len - index - 1] = value
    return weight / weight.sum()


def _resolve_checkpoint(config: dict[str, Any], *, checkpoint_key: str, fallback_key: str, label: str) -> Path:
    primary_value = config.get(checkpoint_key)
    if primary_value in (None, ""):
        raise ValueError(f"pipeline.tracknet_v3.{checkpoint_key} is required")
    primary = Path(primary_value)
    if primary.exists() and primary.is_file():
        return primary
    fallback_value = config.get(fallback_key)
    if fallback_value not in (None, ""):
        fallback = Path(fallback_value)
        if fallback.exists() and fallback.is_file():
            return fallback
        raise FileNotFoundError(f"{label} does not exist: {primary}; fallback checkpoint does not exist: {fallback}")
    raise FileNotFoundError(f"{label} does not exist: {primary}")


def _resolve_optional_checkpoint(config: dict[str, Any], *, checkpoint_key: str, fallback_key: str, label: str) -> Path | None:
    checkpoint_value = config.get(checkpoint_key)
    fallback_value = config.get(fallback_key)
    if checkpoint_value in (None, "") and fallback_value in (None, ""):
        return None
    optional_config = {checkpoint_key: checkpoint_value or fallback_value}
    if fallback_value not in (None, ""):
        optional_config[fallback_key] = fallback_value
    return _resolve_checkpoint(optional_config, checkpoint_key=checkpoint_key, fallback_key=fallback_key, label=label)


def _resolve_device(torch: Any, configured: str) -> str:
    if configured == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if configured.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError(f"requested TrackNetV3 device is unavailable: {configured}")
    return configured


def _tracknet_config(pipeline: dict[str, Any]) -> dict[str, Any]:
    value = pipeline.get("tracknet_v3", {})
    if not isinstance(value, dict):
        raise ValueError("pipeline.tracknet_v3 must be an object")
    return value


def _clip_limit(pipeline: dict[str, Any], tracknet_config: dict[str, Any]) -> int:
    if "clip_limit" in tracknet_config:
        return _non_negative_int(tracknet_config["clip_limit"], "tracknet_v3.clip_limit")
    return _non_negative_int(pipeline.get("rally_limit", 3), "pipeline.rally_limit")


def _input_size(value: Any) -> tuple[int, int]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("tracknet_v3.input_size must be [width, height]")
    width = _non_negative_int(value[0], "tracknet_v3.input_size[0]")
    height = _non_negative_int(value[1], "tracknet_v3.input_size[1]")
    if width == 0 or height == 0:
        raise ValueError("tracknet_v3.input_size dimensions must be positive")
    return width, height


def _required(config: dict[str, Any], key: str) -> Any:
    value = config.get(key)
    if value in (None, ""):
        raise ValueError(f"pipeline.{key} is required")
    return value


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return int(value)

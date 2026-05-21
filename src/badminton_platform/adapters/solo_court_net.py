from __future__ import annotations

import ast
import hashlib
import importlib.machinery
import importlib.util
import json
import math
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from badminton_platform.adapters.haoge_court_zones import build_court_geometry
from badminton_platform.contracts import FrameObservation, Provenance


METHOD_ID = "solo_court_net_v0"
DEFAULT_SCORE_THRESHOLD = 0.7
DEFAULT_REFERENCE_FRAME_COUNT = 10
OUTLIER_MIN_DETECTIONS = 3
OUTLIER_MIN_THRESHOLD_PX = 25.0
OUTLIER_THRESHOLD_SCALE = 3.0
SOLO_SCORE_THRESHOLD_NAME = "BADMINTON_PLATFORM_SOLO_SCORE_THRESHOLD"


@dataclass(frozen=True)
class SoloCourtNetDetection:
    frame_index: int
    court_info: list[list[float]]
    net_info: list[list[float]]
    image_shape: list[int]


@dataclass(frozen=True)
class SoloCourtNetResult:
    observations: list[FrameObservation]
    summary: dict[str, Any]


@dataclass(frozen=True)
class SoloDetectors:
    court: Any
    net: Any
    device: str


def run_solo_court_net(
    video_path: Path | str,
    observations: list[FrameObservation],
    video_info: dict[str, Any],
    config: dict[str, Any] | None = None,
    rallies: list[Any] | None = None,
) -> SoloCourtNetResult:
    cfg = _config(config)
    sample_frames = (
        sample_first_n_frames(video_info, cfg["reference_frame_count"])
        if cfg["reference_strategy"] == "first_n"
        else sample_frames_for_detection(observations, video_info, rallies, cfg["sample_offsets_frames"])
    )
    summary_base: dict[str, Any] = {
        "court_detector": METHOD_ID,
        "court_detector_source": METHOD_ID,
        "court_detector_sample_frames": sample_frames,
        "court_detector_reference_strategy": cfg["reference_strategy"],
        "court_detector_count": 0,
    }
    if not observations:
        return SoloCourtNetResult(
            observations=observations,
            summary={**summary_base, "court_detector_status": "empty", "court_detector_reason": "no_observations"},
        )
    if not sample_frames:
        return SoloCourtNetResult(
            observations=observations,
            summary={**summary_base, "court_detector_status": "empty", "court_detector_reason": "no_sample_frames"},
        )

    detectors = _load_solo_detectors(cfg)
    detections: list[SoloCourtNetDetection] = []
    for source_path, read_frame_index, report_frame_index in _sample_frame_reads(video_path, sample_frames, cfg):
        frame = _read_video_frame(source_path, read_frame_index)
        detection = _detect_frame(detectors, frame, report_frame_index, video_info)
        if detection is not None:
            detections.append(detection)

    if not detections:
        raise RuntimeError(f"Solo court/net detector did not return court/net for sampled frames: {sample_frames}")

    selected, consensus_detections, rejected_frames, rejection_threshold = _select_reference_detection(detections, cfg)
    success_frames = [detection.frame_index for detection in detections]
    consensus_rms_px = _consensus_rms_px(selected, consensus_detections)
    confidence = _reference_confidence(len(consensus_detections), len(sample_frames), consensus_rms_px)
    court = _court_payload(
        selected,
        video_path,
        cfg,
        sample_frames=sample_frames,
        success_frames=success_frames,
        detection_count=len(detections),
        consensus_detection_count=len(consensus_detections),
        rejected_frames=rejected_frames,
        rejection_threshold=rejection_threshold,
        consensus_rms_px=consensus_rms_px,
        confidence=confidence,
    )
    updated = [observation.model_copy(update={"court": dict(court)}) for observation in observations]
    summary = {
        **summary_base,
        "court_detector_status": "ok",
        "court_detector_count": len(updated),
        "court_detector_frame": selected.frame_index,
        "court_detector_success_frames": success_frames,
        "court_detector_device": detectors.device,
        "court_detector_detection_count": len(detections),
        "court_detector_consensus_detection_count": len(consensus_detections),
        "court_detector_rejected_frames": rejected_frames,
        "court_detector_rejection_threshold": rejection_threshold,
        "court_detector_confidence": court["confidence"],
        "court_detector_homography_confidence": court["homography_confidence"],
        "court_detector_court_reference_id": court["court_reference_id"],
        "court_detector_consensus_rms_px": consensus_rms_px,
    }
    return SoloCourtNetResult(observations=updated, summary=summary)


def sample_first_n_frames(video_info: dict[str, Any], frame_count: int = DEFAULT_REFERENCE_FRAME_COUNT) -> list[int]:
    available = _optional_non_negative_int(video_info.get("frame_count"))
    count = min(frame_count, available) if available is not None else frame_count
    return list(range(max(0, count)))


def sample_frames_for_detection(
    observations: list[FrameObservation],
    video_info: dict[str, Any],
    rallies: list[Any] | None = None,
    sample_offsets_frames: list[int] | None = None,
) -> list[int]:
    base_frame = _representative_frame(observations, video_info, rallies)
    if base_frame is None:
        return []
    offsets = sample_offsets_frames if sample_offsets_frames else [0]
    frame_count = _optional_non_negative_int(video_info.get("frame_count"))
    max_frame = frame_count - 1 if frame_count and frame_count > 0 else None
    frames: list[int] = []
    seen: set[int] = set()
    for offset in offsets:
        frame = max(0, base_frame + int(offset))
        if max_frame is not None:
            frame = min(frame, max_frame)
        if frame in seen:
            continue
        seen.add(frame)
        frames.append(frame)
    return frames


def _config(config: dict[str, Any] | None) -> dict[str, Any]:
    raw = dict(config or {})
    solo_root = _path(raw.get("solo_root", "third_party/solo_shuttle_pose"))
    weights_dir = _path(raw.get("weights_dir", "models/solo_shuttle_pose"))
    device = _device(raw.get("device", "auto"))
    score_threshold = _score_threshold(raw.get("score_threshold", DEFAULT_SCORE_THRESHOLD))
    reference_strategy = _reference_strategy(raw.get("reference_strategy", "sample_offsets"))
    reference_frame_count = _reference_frame_count(raw.get("reference_frame_count", DEFAULT_REFERENCE_FRAME_COUNT))
    sample_offsets = _sample_offsets(raw.get("sample_offsets_frames", [0]))
    sample_video_path = raw.get("sample_video_path")
    sample_frame_indices = raw.get("sample_frame_indices")
    return {
        "solo_root": solo_root,
        "weights_dir": weights_dir,
        "device": device,
        "score_threshold": score_threshold,
        "reference_strategy": reference_strategy,
        "reference_frame_count": reference_frame_count,
        "sample_offsets_frames": sample_offsets,
        "sample_video_path": _path(sample_video_path) if sample_video_path not in (None, "") else None,
        "sample_frame_indices": _sample_frame_indices(sample_frame_indices),
    }


def _representative_frame(
    observations: list[FrameObservation],
    video_info: dict[str, Any],
    rallies: list[Any] | None,
) -> int | None:
    first_rally = rallies[0] if rallies else None
    if first_rally is not None:
        start = _optional_non_negative_int(getattr(first_rally, "start_frame", None))
        end = _optional_non_negative_int(getattr(first_rally, "end_frame", None))
        if start is not None and end is not None and end >= start:
            return start + (end - start) // 2

    if observations:
        ordered = sorted(observations, key=lambda observation: observation.frame_index)
        return ordered[len(ordered) // 2].frame_index

    frame_count = _optional_non_negative_int(video_info.get("frame_count"))
    if frame_count is None or frame_count <= 0:
        return None
    return frame_count // 2


def _load_solo_detectors(config: dict[str, Any]) -> SoloDetectors:
    solo_root = Path(config["solo_root"])
    weights_dir = Path(config["weights_dir"])
    court_module_path = solo_root / "src" / "models" / "CourtDetect.py"
    net_module_path = solo_root / "src" / "models" / "NetDetect.py"
    if not court_module_path.exists():
        raise FileNotFoundError(f"Solo CourtDetect.py does not exist: {court_module_path}")
    if not net_module_path.exists():
        raise FileNotFoundError(f"Solo NetDetect.py does not exist: {net_module_path}")
    for filename in ("court_kpRCNN.pth", "net_kpRCNN.pth"):
        weight = weights_dir / filename
        if not weight.exists() or not weight.is_file():
            raise FileNotFoundError(f"Solo weight does not exist: {weight}")

    score_threshold = float(config["score_threshold"])
    with _solo_import_context(solo_root):
        court_module = _load_solo_module(court_module_path, "_badminton_platform_solo_court_detect", score_threshold)
        net_module = _load_solo_module(net_module_path, "_badminton_platform_solo_net_detect", score_threshold)
        with _patched_torch_runtime(court_module.torch, weights_dir, str(config["device"])):
            court = court_module.CourtDetect()
            net = net_module.NetDetect()
    device = _detector_device(court, str(config["device"]))
    return SoloDetectors(court=court, net=net, device=device)


def _sample_frame_reads(
    default_video_path: Path | str,
    sample_frames: list[int],
    config: dict[str, Any],
) -> list[tuple[Path | str, int, int]]:
    sample_video_path = config.get("sample_video_path")
    sample_frame_indices = config.get("sample_frame_indices")
    if sample_video_path is None and sample_frame_indices is None:
        return [(default_video_path, frame_index, frame_index) for frame_index in sample_frames]
    if sample_video_path is None or sample_frame_indices is None:
        raise ValueError("solo_court_net.sample_video_path and sample_frame_indices must be set together")
    if len(sample_frame_indices) != len(sample_frames):
        raise ValueError("solo_court_net.sample_frame_indices must match sampled global frame count")
    return [
        (Path(sample_video_path), local_frame_index, global_frame_index)
        for local_frame_index, global_frame_index in zip(sample_frame_indices, sample_frames)
    ]


def _load_solo_module(module_path: Path, module_name: str, score_threshold: float) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None:
        raise ImportError(f"could not create import spec for {module_path}")
    module = importlib.util.module_from_spec(
        importlib.machinery.ModuleSpec(module_name, loader=spec.loader, origin=str(module_path))
    )
    module.__file__ = str(module_path)
    module.__dict__[SOLO_SCORE_THRESHOLD_NAME] = score_threshold
    sys.modules[module_name] = module
    source = module_path.read_text(encoding="utf-8")
    tree = _ScoreThresholdTransformer().visit(ast.parse(source, filename=str(module_path)))
    ast.fix_missing_locations(tree)
    exec(compile(tree, str(module_path), "exec"), module.__dict__)
    return module


class _ScoreThresholdTransformer(ast.NodeTransformer):
    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        node = self.generic_visit(node)
        if (
            isinstance(node.left, ast.Name)
            and node.left.id == "scores"
            and len(node.ops) == 1
            and isinstance(node.ops[0], ast.Gt)
            and len(node.comparators) == 1
            and isinstance(node.comparators[0], ast.Constant)
            and node.comparators[0].value == DEFAULT_SCORE_THRESHOLD
        ):
            node.comparators[0] = ast.Name(id=SOLO_SCORE_THRESHOLD_NAME, ctx=ast.Load())
        return node


@contextmanager
def _solo_import_context(solo_root: Path) -> Iterator[None]:
    previous_cwd = Path.cwd()
    previous_sys_path = list(sys.path)
    sentinel = object()
    previous_utils = sys.modules.get("utils", sentinel)
    sys.path[:0] = [
        str((solo_root / "src" / "models").resolve()),
        str((solo_root / "src" / "tools").resolve()),
        str((solo_root / "src").resolve()),
    ]
    os.chdir(solo_root)
    try:
        yield
    finally:
        os.chdir(previous_cwd)
        sys.path[:] = previous_sys_path
        if previous_utils is sentinel:
            sys.modules.pop("utils", None)
        else:
            sys.modules["utils"] = previous_utils


@contextmanager
def _patched_torch_runtime(torch: Any, weights_dir: Path, device: str) -> Iterator[None]:
    original_load = torch.load
    original_is_available = torch.cuda.is_available

    def load(path: Any, *args: Any, **kwargs: Any) -> Any:
        mapped_path = _mapped_weight_path(path, weights_dir)
        if device != "auto" and "map_location" not in kwargs:
            kwargs["map_location"] = device
        return original_load(str(mapped_path), *args, **kwargs)

    if device == "cuda" and not original_is_available():
        raise ValueError("requested Solo device is unavailable: cuda")

    torch.load = load
    if device == "cpu":
        torch.cuda.is_available = lambda: False
    elif device == "cuda":
        torch.cuda.is_available = lambda: True
    try:
        yield
    finally:
        torch.load = original_load
        torch.cuda.is_available = original_is_available


def _mapped_weight_path(path: Any, weights_dir: Path) -> Path:
    value = Path(path)
    if value.name in {"court_kpRCNN.pth", "net_kpRCNN.pth"}:
        return weights_dir / value.name
    return value


def _read_video_frame(video_path: Path | str, frame_index: int) -> Any:
    cv2 = importlib.import_module("cv2")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"could not open video file: {video_path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"could not read video frame {frame_index} from {video_path}")
        return frame
    finally:
        cap.release()


def _detect_frame(
    detectors: SoloDetectors,
    frame: Any,
    frame_index: int,
    video_info: dict[str, Any],
) -> SoloCourtNetDetection | None:
    court_info_raw, have_court = detectors.court.get_court_info(frame)
    net_info_raw, have_net = detectors.net.get_net_info(frame)
    if not have_court or not have_net:
        return None
    court_info = _points(court_info_raw, "court_info", expected_count=6)
    solo_net_info = _points(net_info_raw, "net_info", expected_count=4)
    solo_net_info[1][1] = court_info[2][1]
    solo_net_info[2][1] = court_info[3][1]
    return SoloCourtNetDetection(
        frame_index=frame_index,
        court_info=court_info,
        net_info=_ui_net_info(solo_net_info),
        image_shape=_image_shape(frame, video_info),
    )


def _ui_net_info(solo_net_info: list[list[float]]) -> list[list[float]]:
    # Solo NetDetect returns left-top, left-bottom, right-bottom, right-top.
    return [solo_net_info[0], solo_net_info[3], solo_net_info[1], solo_net_info[2]]


def _select_detection(detections: list[SoloCourtNetDetection]) -> SoloCourtNetDetection:
    if len(detections) == 1:
        return detections[0]
    return min(
        detections,
        key=lambda detection: (
            sum(_mean_squared_distance(detection, other) for other in detections if other is not detection),
            detection.frame_index,
        ),
    )


def _select_reference_detection(
    detections: list[SoloCourtNetDetection],
    config: dict[str, Any],
) -> tuple[SoloCourtNetDetection, list[SoloCourtNetDetection], list[int], float | None]:
    if config["reference_strategy"] != "first_n":
        return _select_detection(detections), detections, [], None
    kept, rejected_frames, threshold = _filter_outlier_detections(detections)
    return _consensus_detection(kept), kept, rejected_frames, threshold


def _filter_outlier_detections(
    detections: list[SoloCourtNetDetection],
) -> tuple[list[SoloCourtNetDetection], list[int], float | None]:
    if len(detections) < OUTLIER_MIN_DETECTIONS:
        return detections, [], None
    reference = _median_detection(detections)
    rms_rows = [(detection, _rms_distance(reference, detection)) for detection in detections]
    finite = [rms for _, rms in rms_rows if math.isfinite(rms)]
    if not finite:
        return detections, [], None
    threshold = round(max(OUTLIER_MIN_THRESHOLD_PX, _median(finite) * OUTLIER_THRESHOLD_SCALE), 3)
    kept = [detection for detection, rms in rms_rows if rms <= threshold]
    rejected_frames = [detection.frame_index for detection, rms in rms_rows if rms > threshold]
    return kept or detections, rejected_frames if kept else [], threshold


def _consensus_detection(detections: list[SoloCourtNetDetection]) -> SoloCourtNetDetection:
    if len(detections) == 1:
        return detections[0]
    return SoloCourtNetDetection(
        frame_index=detections[0].frame_index,
        court_info=_mean_points([detection.court_info for detection in detections]),
        net_info=_mean_points([detection.net_info for detection in detections]),
        image_shape=detections[0].image_shape,
    )


def _median_detection(detections: list[SoloCourtNetDetection]) -> SoloCourtNetDetection:
    if len(detections) == 1:
        return detections[0]
    return SoloCourtNetDetection(
        frame_index=detections[0].frame_index,
        court_info=_median_points([detection.court_info for detection in detections]),
        net_info=_median_points([detection.net_info for detection in detections]),
        image_shape=detections[0].image_shape,
    )


def _mean_points(groups: list[list[list[float]]]) -> list[list[float]]:
    point_count = len(groups[0])
    return [
        [
            sum(points[index][axis] for points in groups) / len(groups)
            for axis in range(2)
        ]
        for index in range(point_count)
    ]


def _median_points(groups: list[list[list[float]]]) -> list[list[float]]:
    point_count = len(groups[0])
    return [
        [
            _median([points[index][axis] for points in groups])
            for axis in range(2)
        ]
        for index in range(point_count)
    ]


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    midpoint = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return float(ordered[midpoint])
    return float((ordered[midpoint - 1] + ordered[midpoint]) / 2)


def _mean_squared_distance(left: SoloCourtNetDetection, right: SoloCourtNetDetection) -> float:
    left_values = _flatten_points([*left.court_info, *left.net_info])
    right_values = _flatten_points([*right.court_info, *right.net_info])
    if len(left_values) != len(right_values) or not left_values:
        return float("inf")
    return sum((a - b) ** 2 for a, b in zip(left_values, right_values)) / len(left_values)


def _rms_distance(left: SoloCourtNetDetection, right: SoloCourtNetDetection) -> float:
    distance = _mean_squared_distance(left, right)
    return math.sqrt(distance) if math.isfinite(distance) else float("inf")


def _consensus_rms_px(consensus: SoloCourtNetDetection, detections: list[SoloCourtNetDetection]) -> float:
    distances = [_mean_squared_distance(consensus, detection) for detection in detections]
    finite = [distance for distance in distances if math.isfinite(distance)]
    if not finite:
        return float("inf")
    return round(math.sqrt(sum(finite) / len(finite)), 3)


def _reference_confidence(success_count: int, sample_count: int, rms_px: float) -> float:
    if sample_count <= 0 or success_count <= 0 or not math.isfinite(rms_px):
        return 0.0
    success_ratio = success_count / sample_count
    consistency = 1.0 / (1.0 + rms_px / 50.0)
    return round(_clamp01(success_ratio * consistency), 3)


def _flatten_points(points: list[list[float]]) -> list[float]:
    return [coordinate for point in points for coordinate in point[:2]]


def _court_payload(
    detection: SoloCourtNetDetection,
    video_path: Path | str,
    config: dict[str, Any],
    *,
    sample_frames: list[int],
    success_frames: list[int],
    detection_count: int,
    consensus_detection_count: int,
    rejected_frames: list[int],
    rejection_threshold: float | None,
    consensus_rms_px: float,
    confidence: float,
) -> dict[str, Any]:
    homography = _homography(detection.court_info)
    homography_confidence = confidence if homography else 0.0
    court_reference_id = _court_reference_id(detection.court_info, detection.net_info, homography)
    provenance = Provenance(
        producer="solo_court_net_adapter",
        method_id=METHOD_ID,
        source=str(video_path),
        config={
            "solo_root": str(config["solo_root"]),
            "weights_dir": str(config["weights_dir"]),
            "device": config["device"],
            "score_threshold": config["score_threshold"],
            "reference_strategy": config["reference_strategy"],
            "reference_frame_count": config["reference_frame_count"],
            "sample_offsets_frames": list(config["sample_offsets_frames"]),
            "sample_frames": sample_frames,
            "success_frames": success_frames,
            "detection_count": detection_count,
            "consensus_detection_count": consensus_detection_count,
            "rejected_frames": rejected_frames,
            "rejection_threshold": rejection_threshold,
            "consensus_rms_px": consensus_rms_px,
        },
    )
    return {
        "schema": METHOD_ID,
        "source": METHOD_ID,
        "method": METHOD_ID,
        "frame": detection.frame_index,
        "court_reference_id": court_reference_id,
        "reference_strategy": config["reference_strategy"],
        "sample_frames": sample_frames,
        "success_frames": success_frames,
        "detection_count": detection_count,
        "consensus_detection_count": consensus_detection_count,
        "rejected_frames": rejected_frames,
        "rejection_threshold": rejection_threshold,
        "consensus_rms_px": consensus_rms_px,
        "confidence": confidence,
        "homography": homography,
        "homography_confidence": homography_confidence,
        "court_info": detection.court_info,
        "net_info": detection.net_info,
        "grid_points": _grid_points(detection.court_info),
        "image_shape": detection.image_shape,
        "provenance": provenance.model_dump(mode="json"),
    }


def _homography(court_info: list[list[float]]) -> list[list[float]] | None:
    geometry = build_court_geometry(court_info=court_info)
    if geometry is None:
        return None
    return [[float(value) for value in row] for row in geometry.homography]


def _court_reference_id(
    court_info: list[list[float]],
    net_info: list[list[float]],
    homography: list[list[float]] | None,
) -> str:
    data = {
        "court_info": _rounded_points(court_info),
        "net_info": _rounded_points(net_info),
        "homography": _rounded_matrix(homography or []),
    }
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"court_ref_{hashlib.sha1(encoded).hexdigest()[:12]}"


def _rounded_points(points: list[list[float]]) -> list[list[float]]:
    return [[round(float(value), 6) for value in point[:2]] for point in points]


def _rounded_matrix(rows: list[list[float]]) -> list[list[float]]:
    return [[round(float(value), 9) for value in row] for row in rows]


def _points(value: Any, key: str, *, expected_count: int) -> list[list[float]]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, list) or len(value) != expected_count:
        raise ValueError(f"Solo {key} must contain {expected_count} points")
    return [_point(item, f"{key}[{index}]") for index, item in enumerate(value)]


def _point(value: Any, key: str) -> list[float]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, dict):
        x = value.get("x")
        y = value.get("y")
    elif isinstance(value, (list, tuple)) and len(value) >= 2:
        x, y = value[0], value[1]
    else:
        raise ValueError(f"Solo {key} must be [x, y] or an object with x/y")
    if isinstance(x, bool) or isinstance(y, bool) or not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
        raise ValueError(f"Solo {key} must contain numeric x/y")
    return [float(x), float(y)]


def _image_shape(frame: Any, video_info: dict[str, Any]) -> list[int]:
    shape = getattr(frame, "shape", None)
    if isinstance(shape, tuple) and len(shape) >= 2:
        return [int(shape[0]), int(shape[1])]
    height = _optional_non_negative_int(video_info.get("height"))
    width = _optional_non_negative_int(video_info.get("width"))
    if height is not None and width is not None:
        return [height, width]
    return [0, 0]


def _grid_points(court_info: list[list[float]]) -> list[list[float]]:
    top_left, top_right, mid_left, mid_right, bottom_left, bottom_right = court_info
    rows = [
        (top_left, top_right),
        (_lerp_point(top_left, mid_left, 1 / 3), _lerp_point(top_right, mid_right, 1 / 3)),
        (_lerp_point(top_left, mid_left, 2 / 3), _lerp_point(top_right, mid_right, 2 / 3)),
        (mid_left, mid_right),
        (_lerp_point(mid_left, bottom_left, 1 / 3), _lerp_point(mid_right, bottom_right, 1 / 3)),
        (_lerp_point(mid_left, bottom_left, 2 / 3), _lerp_point(mid_right, bottom_right, 2 / 3)),
        (bottom_left, bottom_right),
    ]
    return [_lerp_point(left, right, ratio) for left, right in rows for ratio in (0.0, 0.25, 0.5, 0.75, 1.0)]


def _lerp_point(left: list[float], right: list[float], ratio: float) -> list[float]:
    return [
        left[0] + (right[0] - left[0]) * ratio,
        left[1] + (right[1] - left[1]) * ratio,
    ]


def _path(value: Any) -> Path:
    if not isinstance(value, (str, Path)) or str(value) == "":
        raise ValueError("solo_court_net path values must be non-empty strings")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def _device(value: Any) -> str:
    if value in (None, "", "auto"):
        return "auto"
    if value in ("cpu", "cuda"):
        return str(value)
    raise ValueError("solo_court_net.device must be one of: auto, cpu, cuda")


def _score_threshold(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0 or value > 1:
        raise ValueError("solo_court_net.score_threshold must be between 0 and 1")
    return float(value)


def _reference_strategy(value: Any) -> str:
    if value in (None, "", "sample_offsets"):
        return "sample_offsets"
    if value == "first_n":
        return "first_n"
    raise ValueError("solo_court_net.reference_strategy must be one of: sample_offsets, first_n")


def _reference_frame_count(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("solo_court_net.reference_frame_count must be a positive integer")
    return int(value)


def _sample_offsets(value: Any) -> list[int]:
    if not isinstance(value, list):
        raise ValueError("solo_court_net.sample_offsets_frames must be a list of integers")
    if len(value) > 9:
        raise ValueError("solo_court_net.sample_offsets_frames must contain at most 9 offsets")
    offsets = [_non_negative_or_negative_int(item, f"sample_offsets_frames[{index}]") for index, item in enumerate(value)]
    return offsets or [0]


def _sample_frame_indices(value: Any) -> list[int] | None:
    if value in (None, ""):
        return None
    if not isinstance(value, list):
        raise ValueError("solo_court_net.sample_frame_indices must be a list of non-negative integers")
    return [_non_negative_int(item, f"sample_frame_indices[{index}]") for index, item in enumerate(value)]


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"solo_court_net.{name} must be a non-negative integer")
    return int(value)


def _non_negative_or_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"solo_court_net.{name} must be an integer")
    return int(value)


def _optional_non_negative_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return int(value)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _detector_device(court_detector: Any, configured: str) -> str:
    value = getattr(court_detector, "device", None)
    if isinstance(value, str) and value:
        return value
    return configured

from __future__ import annotations

import csv
import importlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np


VALID_BG_MODES = {"", "subtract", "subtract_concat", "concat"}
VALID_GEOMETRY_AUGMENTATIONS = {"none"}


@dataclass(frozen=True)
class TrackNetFrameLabel:
    frame_index: int
    visible: bool
    x: float | None
    y: float | None


@dataclass(frozen=True)
class TrackNetWindow:
    split: str
    video_path: Path
    csv_path: Path
    frame_indices: tuple[int, ...]
    labels: tuple[TrackNetFrameLabel, ...]


def parse_input_size(value: str | tuple[int, int] | list[int]) -> tuple[int, int]:
    if isinstance(value, str):
        parts = value.lower().replace(",", "x").split("x")
        if len(parts) != 2:
            raise ValueError("input size must be WIDTHxHEIGHT")
        width, height = int(parts[0]), int(parts[1])
    else:
        if len(value) != 2:
            raise ValueError("input size must contain width and height")
        width, height = int(value[0]), int(value[1])
    if width <= 0 or height <= 0:
        raise ValueError("input size dimensions must be positive")
    if width % 8 or height % 8:
        raise ValueError("TrackNetV2 input width and height must be divisible by 8")
    return width, height


def resolve_split_names(split: str) -> tuple[str, ...]:
    lowered = split.strip().lower()
    if lowered == "train":
        return ("Professional", "Amateur")
    if lowered in {"val", "valid", "validation", "test"}:
        return ("Test",)
    if lowered == "all":
        return ("Professional", "Amateur", "Test")
    return tuple(part.strip() for part in split.split(",") if part.strip())


def parse_tracknet_csv(csv_path: Path | str) -> list[TrackNetFrameLabel]:
    path = Path(csv_path)
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        sample = handle.read(2048)
        handle.seek(0)
        has_header = csv.Sniffer().has_header(sample) if sample.strip() else False
        if has_header:
            return [_label_from_mapping(row, i) for i, row in enumerate(csv.DictReader(handle), start=2)]
        return [_label_from_sequence(row, i) for i, row in enumerate(csv.reader(handle), start=1)]


def scan_tracknet_v2_dataset(
    root: Path | str,
    *,
    split: str = "train",
    stride: int = 3,
    limit_windows: int | None = None,
) -> list[TrackNetWindow]:
    if stride <= 0:
        raise ValueError("stride must be positive")
    root_path = Path(root)
    windows: list[TrackNetWindow] = []
    for split_name in resolve_split_names(split):
        split_dir = root_path / split_name
        if not split_dir.exists():
            continue
        for csv_path in sorted(split_dir.rglob("*.csv")):
            video_path = nearby_video(csv_path)
            if video_path is None:
                continue
            labels = parse_tracknet_csv(csv_path)
            for index in range(0, max(0, len(labels) - 2), stride):
                window_labels = tuple(labels[index : index + 3])
                if len(window_labels) == 3:
                    windows.append(
                        TrackNetWindow(
                            split=split_name,
                            video_path=video_path,
                            csv_path=csv_path,
                            frame_indices=tuple(label.frame_index for label in window_labels),
                            labels=window_labels,
                        )
                    )
                    if limit_windows is not None and len(windows) >= limit_windows:
                        return windows
    return windows


def build_tracknet_windows(
    data_root: Path | str,
    *,
    limit_windows: int | None = None,
    splits: Iterable[str] = ("Professional", "Amateur", "Test"),
) -> list[TrackNetWindow]:
    return scan_tracknet_v2_dataset(data_root, split=",".join(splits), limit_windows=limit_windows)


def scan_tracknet_v2_windows(
    root: Path | str,
    *,
    seq_len: int = 8,
    sliding_step: int = 1,
    splits: Iterable[str] = ("Professional", "Amateur"),
    limit: int | None = None,
) -> list[TrackNetWindow]:
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    if sliding_step <= 0:
        raise ValueError("sliding_step must be positive")
    root_path = Path(root)
    windows: list[TrackNetWindow] = []
    for split_name in splits:
        split_dir = root_path / split_name
        if not split_dir.exists():
            continue
        for csv_path in sorted(split_dir.glob("match*/csv/*_ball.csv")):
            video_path = nearby_video(csv_path)
            if video_path is None:
                continue
            labels = parse_tracknet_csv(csv_path)
            for index in range(0, len(labels) - seq_len + 1, sliding_step):
                window_labels = tuple(labels[index : index + seq_len])
                windows.append(
                    TrackNetWindow(
                        split=split_name,
                        video_path=video_path,
                        csv_path=csv_path,
                        frame_indices=tuple(label.frame_index for label in window_labels),
                        labels=window_labels,
                    )
                )
                if limit is not None and len(windows) >= limit:
                    return windows
    return windows


def nearby_video(csv_path: Path | str) -> Path | None:
    path = Path(csv_path)
    stem = path.stem.removesuffix("_ball")
    suffixes = (".mp4", ".avi", ".mov", ".mkv")
    candidates = [path.with_name(stem + suffix) for suffix in suffixes]
    if path.parent.name == "csv":
        video_dir = path.parent.parent / "video"
        candidates.extend(video_dir / f"{stem}{suffix}" for suffix in suffixes)
    if path.parent.parent.exists():
        candidates.extend(path.parent.parent.rglob(f"{stem}.mp4"))
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def gaussian_heatmap(height: int, width: int, x: float | None, y: float | None, *, sigma: float, visible: bool) -> np.ndarray:
    heatmap = np.zeros((height, width), dtype=np.float32)
    if not visible or x is None or y is None or x < 0 or y < 0 or x >= width or y >= height:
        return heatmap
    yy, xx = np.mgrid[0:height, 0:width]
    return np.exp(-((xx - float(x)) ** 2 + (yy - float(y)) ** 2) / (2.0 * sigma**2)).astype(np.float32)


def labels_to_heatmaps(
    labels: Iterable[TrackNetFrameLabel],
    *,
    frame_size: tuple[int, int] | None = None,
    source_size: tuple[int, int] | None = None,
    input_size: tuple[int, int],
    sigma: float,
) -> np.ndarray:
    frame_size = source_size if source_size is not None else frame_size
    if frame_size is None:
        raise ValueError("frame_size or source_size is required")
    frame_width, frame_height = frame_size
    input_width, input_height = input_size
    maps = []
    for label in labels:
        x = None if label.x is None else label.x * input_width / frame_width
        y = None if label.y is None else label.y * input_height / frame_height
        maps.append(gaussian_heatmap(input_height, input_width, x, y, sigma=sigma, visible=label.visible))
    if not maps:
        raise ValueError("at least one TrackNet label is required")
    return np.stack(maps, axis=0)


def frames_to_model_input(frames: np.ndarray, *, bg_mode: str = "") -> np.ndarray:
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"frames must be LxHxWx3, got shape {frames.shape}")
    frames = frames.astype(np.float32) / 255.0
    channels: list[np.ndarray] = []
    median = np.median(frames, axis=0) if bg_mode else None
    if bg_mode == "concat" and median is not None:
        channels.append(np.moveaxis(median, -1, 0))
    for frame in frames:
        if bg_mode == "subtract" and median is not None:
            channels.append(np.sum(np.abs(frame - median), axis=2, keepdims=False)[None, ...])
        elif bg_mode == "subtract_concat" and median is not None:
            rgb = np.moveaxis(frame, -1, 0)
            diff = np.sum(np.abs(frame - median), axis=2, keepdims=False)[None, ...]
            channels.append(np.concatenate((rgb, diff), axis=0))
        else:
            channels.append(np.moveaxis(frame, -1, 0))
    return np.concatenate(channels, axis=0).astype(np.float32)


def scan_tracknet_dataset(
    root: Path | str,
    *,
    seq_len: int,
    splits: Iterable[str] = ("Professional", "Amateur", "Test"),
    sliding_step: int | None = None,
    limit_windows: int | None = None,
) -> list[TrackNetWindow]:
    step = seq_len if sliding_step is None else sliding_step
    return scan_tracknet_v2_windows(root, seq_len=seq_len, sliding_step=step, splits=splits, limit=limit_windows)


def split_train_eval_windows(windows: list[TrackNetWindow]) -> tuple[list[TrackNetWindow], list[TrackNetWindow]]:
    eval_windows = [window for window in windows if window.split == "Test"]
    train_windows = [window for window in windows if window.split != "Test"]
    if eval_windows:
        return train_windows, eval_windows
    split_at = max(1, int(len(windows) * 0.8))
    return windows[:split_at], windows[split_at:]


class TrackNetWindowDataset:
    def __init__(
        self,
        windows: list[TrackNetWindow],
        *,
        input_size: tuple[int, int] | str = (128, 72),
        sigma: float = 2.5,
        bg_mode: str = "",
    ) -> None:
        self.windows = windows
        self.input_size = parse_input_size(input_size)
        self.sigma = float(sigma)
        self.bg_mode = bg_mode

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        cv2 = importlib.import_module("cv2")
        window = self.windows[index]
        frames, frame_size = read_video_frames(cv2, window.video_path, window.frame_indices)
        resized = []
        for frame in frames:
            image = cv2.resize(frame, self.input_size)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            resized.append(image)
        frame_array = np.asarray(resized, dtype=np.uint8)
        model_input = frames_to_model_input(frame_array, bg_mode=self.bg_mode)
        heatmaps = labels_to_heatmaps(window.labels, frame_size=frame_size, input_size=self.input_size, sigma=self.sigma)
        meta = {
            "split": window.split,
            "video_path": str(window.video_path),
            "csv_path": str(window.csv_path),
            "frame_indices": list(window.frame_indices),
            "frame_size": list(frame_size),
        }
        return {
            "input": torch.from_numpy(model_input).float(),
            "target": torch.from_numpy(heatmaps).float(),
            "x": torch.from_numpy(model_input).float(),
            "y": torch.from_numpy(heatmaps).float(),
            "labels": window.labels,
            "source_size": frame_size,
            "meta": meta,
        }


class TrackNetV2WindowDataset:
    def __init__(
        self,
        root: Path | str,
        *,
        split: str = "train",
        input_size: tuple[int, int] | str = (128, 72),
        sigma: float = 2.5,
        limit_windows: int | None = None,
    ):
        self.root = Path(root)
        self.input_size = parse_input_size(input_size)
        self.sigma = float(sigma)
        self.windows = scan_tracknet_v2_dataset(self.root, split=split, limit_windows=limit_windows)
        if not self.windows:
            raise ValueError(f"no TrackNetV2 windows found under {self.root} for split={split!r}")

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> tuple[Any, Any, dict[str, Any]]:
        torch = importlib.import_module("torch")
        cv2 = importlib.import_module("cv2")
        window = self.windows[index]
        frames, frame_size = read_video_frames(cv2, window.video_path, window.frame_indices)
        resized = []
        for frame in frames:
            image = cv2.resize(frame, self.input_size)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            resized.append(image.astype("float32") / 255.0)
        stacked = np.concatenate(resized, axis=2).transpose(2, 0, 1)
        heatmaps = labels_to_heatmaps(window.labels, frame_size=frame_size, input_size=self.input_size, sigma=self.sigma)
        meta = {
            "split": window.split,
            "video_path": str(window.video_path),
            "csv_path": str(window.csv_path),
            "frame_indices": list(window.frame_indices),
            "frame_size": list(frame_size),
            "labels": [
                {"frame_index": label.frame_index, "visible": label.visible, "x": label.x, "y": label.y}
                for label in window.labels
            ],
        }
        return torch.from_numpy(stacked).float(), torch.from_numpy(heatmaps).float(), meta


class TrackNetV2VideoWindowDataset:
    def __init__(
        self,
        root: Path | str,
        *,
        seq_len: int = 8,
        input_size: tuple[int, int] | str = (512, 288),
        bg_mode: str = "",
        sigma: float = 2.5,
        splits: Iterable[str] = ("Professional", "Amateur"),
        sliding_step: int = 1,
        limit_windows: int | None = None,
    ):
        if bg_mode not in VALID_BG_MODES:
            raise ValueError('bg_mode must be one of "", "subtract", "subtract_concat", or "concat"')
        self.root = Path(root)
        self.seq_len = seq_len
        self.input_size = parse_input_size(input_size)
        self.bg_mode = bg_mode
        self.sigma = float(sigma)
        self.windows = scan_tracknet_v2_windows(
            self.root,
            seq_len=seq_len,
            sliding_step=sliding_step,
            splits=splits,
            limit=limit_windows,
        )
        if not self.windows:
            raise ValueError(f"no TrackNetV2 windows found under {self.root}")

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> tuple[Any, Any]:
        torch = importlib.import_module("torch")
        cv2 = importlib.import_module("cv2")
        window = self.windows[index]
        bgr_frames, frame_size = read_video_frames(cv2, window.video_path, window.frame_indices)
        rgb_frames = np.asarray([cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in bgr_frames], dtype=np.uint8)
        x, y = tracknet_window_arrays(
            rgb_frames,
            window.labels,
            input_size=self.input_size,
            bg_mode=self.bg_mode,
            sigma=self.sigma,
            source_size=frame_size,
        )
        return torch.from_numpy(x).float(), torch.from_numpy(y).float()


def tracknet_window_arrays(
    frames: np.ndarray,
    labels: Iterable[TrackNetFrameLabel],
    *,
    input_size: tuple[int, int] | str,
    bg_mode: str = "",
    sigma: float = 2.5,
    source_size: tuple[int, int] | None = None,
    geometry_augmentation: str = "none",
) -> tuple[np.ndarray, np.ndarray]:
    if bg_mode not in VALID_BG_MODES:
        raise ValueError('bg_mode must be one of "", "subtract", "subtract_concat", or "concat"')
    if geometry_augmentation not in VALID_GEOMETRY_AUGMENTATIONS:
        raise ValueError("geometry augmentation must transform frames and labels together; only 'none' is implemented")
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("frames must be an LxHxWx3 RGB array")
    input_size = parse_input_size(input_size)
    cv2 = importlib.import_module("cv2")
    resized = np.asarray([cv2.resize(frame, input_size) for frame in frames], dtype=np.float32)
    median = np.median(resized, axis=0) if bg_mode else None
    x = _window_tensor(resized, median=median, bg_mode=bg_mode)
    source_width = float(source_size[0] if source_size is not None else frames.shape[2])
    source_height = float(source_size[1] if source_size is not None else frames.shape[1])
    width, height = input_size
    heatmaps = []
    for label in labels:
        label_x = None if label.x is None else label.x * width / source_width
        label_y = None if label.y is None else label.y * height / source_height
        heatmaps.append(gaussian_heatmap(height, width, label_x, label_y, sigma=sigma, visible=label.visible))
    return x, np.stack(heatmaps, axis=0).astype(np.float32)


def _window_tensor(frames: np.ndarray, *, median: np.ndarray | None, bg_mode: str) -> np.ndarray:
    channels = []
    if bg_mode == "concat" and median is not None:
        channels.append(np.moveaxis(median, -1, 0))
    for frame in frames:
        if bg_mode == "subtract" and median is not None:
            channels.append(np.sum(np.abs(frame - median), axis=2, keepdims=False)[None, :, :])
        elif bg_mode == "subtract_concat" and median is not None:
            rgb = np.moveaxis(frame, -1, 0)
            diff = np.sum(np.abs(frame - median), axis=2, keepdims=False)[None, :, :]
            channels.append(np.concatenate((rgb, diff), axis=0))
        else:
            channels.append(np.moveaxis(frame, -1, 0))
    return (np.concatenate(channels, axis=0) / 255.0).astype(np.float32)


def collate_tracknet_windows(batch: list[tuple[Any, Any, dict[str, Any]]]) -> tuple[Any, Any, list[dict[str, Any]]]:
    torch = importlib.import_module("torch")
    frames, targets, metas = zip(*batch)
    return torch.stack(list(frames), dim=0), torch.stack(list(targets), dim=0), list(metas)


def read_video_frames(cv2: Any, video_path: Path, frame_indices: tuple[int, ...]) -> tuple[list[Any], tuple[int, int]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"could not open TrackNetV2 video: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames = []
        for frame_index in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"could not read frame {frame_index} from {video_path}")
            if width <= 0 or height <= 0:
                height, width = frame.shape[:2]
            frames.append(frame)
        return frames, (width, height)
    finally:
        cap.release()


class VideoFrameCache:
    def __init__(self, *, max_videos: int = 1) -> None:
        self.max_videos = max(1, max_videos)

    def read_frames(
        self,
        cv2: Any,
        video_path: Path,
        frame_indices: tuple[int, ...],
        input_size: tuple[int, int],
    ) -> tuple[np.ndarray, tuple[int, int]]:
        frames, frame_size = read_video_frames(cv2, video_path, frame_indices)
        resized = []
        for frame in frames:
            image = cv2.resize(frame, input_size)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            resized.append(image)
        return np.asarray(resized, dtype=np.uint8), frame_size


def decode_heatmap_xy(
    heatmap: np.ndarray,
    *,
    source_size: tuple[int, int],
    input_size: tuple[int, int],
    threshold: float,
) -> tuple[bool, float | None, float | None, float]:
    if heatmap.ndim != 2:
        raise ValueError(f"heatmap must be 2D, got {heatmap.shape}")
    flat_index = int(np.argmax(heatmap))
    y_index, x_index = np.unravel_index(flat_index, heatmap.shape)
    confidence = float(heatmap[y_index, x_index])
    if confidence < threshold:
        return False, None, None, confidence
    source_width, source_height = source_size
    input_width, input_height = input_size
    x = (float(x_index) + 0.5) * source_width / input_width
    y = (float(y_index) + 0.5) * source_height / input_height
    return True, x, y, confidence


def point_metrics(
    predictions: list[tuple[bool, float | None, float | None]],
    labels: list[TrackNetFrameLabel],
    *,
    tolerance_px: float = 4.0,
) -> dict[str, float | int]:
    tp = tn = fp1 = fp2 = fn = 0
    distances: list[float] = []
    for prediction, label in zip(predictions, labels):
        pred_visible, pred_x, pred_y = prediction
        label_visible = label.visible and label.x is not None and label.y is not None
        if label_visible and pred_visible and pred_x is not None and pred_y is not None:
            distance = math.dist((pred_x, pred_y), (float(label.x), float(label.y)))
            distances.append(distance)
            if distance <= tolerance_px:
                tp += 1
            else:
                fp2 += 1
                fn += 1
        elif label_visible:
            fn += 1
        elif pred_visible:
            fp1 += 1
        else:
            tn += 1
    precision = tp / max(1, tp + fp1 + fp2)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    mae = sum(distances) / len(distances) if distances else 0.0
    rmse = math.sqrt(sum(distance * distance for distance in distances) / len(distances)) if distances else 0.0
    return {
        "tp": tp,
        "tn": tn,
        "fp1": fp1,
        "fp2": fp2,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mae_px": mae,
        "rmse_px": rmse,
        "visible_labels": sum(1 for label in labels if label.visible),
        "total": len(labels),
    }


def evaluate_heatmap_metrics(
    predictions: Any,
    targets: Any,
    *,
    threshold: float,
    distance_tolerance: float,
) -> dict[str, float]:
    pred = _to_numpy(predictions)
    target = _to_numpy(targets)
    if pred.shape != target.shape or pred.ndim != 4:
        raise ValueError(f"prediction and target must be matching NxLxHxW arrays, got {pred.shape} and {target.shape}")
    metrics = {
        "tp": 0.0,
        "tn": 0.0,
        "fp": 0.0,
        "fn": 0.0,
        "distance_sum": 0.0,
        "distance_sq_sum": 0.0,
        "distance_count": 0.0,
    }
    for pred_map, target_map in zip(
        pred.reshape(-1, pred.shape[-2], pred.shape[-1]),
        target.reshape(-1, target.shape[-2], target.shape[-1]),
    ):
        pred_visible = float(np.max(pred_map)) >= threshold
        target_visible = float(np.max(target_map)) >= threshold
        pred_y, pred_x = np.unravel_index(int(np.argmax(pred_map)), pred_map.shape)
        target_y, target_x = np.unravel_index(int(np.argmax(target_map)), target_map.shape)
        if pred_visible and target_visible:
            distance = math.dist((float(pred_x), float(pred_y)), (float(target_x), float(target_y)))
            metrics["distance_sum"] += distance
            metrics["distance_sq_sum"] += distance * distance
            metrics["distance_count"] += 1.0
            if distance <= distance_tolerance:
                metrics["tp"] += 1.0
            else:
                metrics["fp"] += 1.0
                metrics["fn"] += 1.0
        elif pred_visible:
            metrics["fp"] += 1.0
        elif target_visible:
            metrics["fn"] += 1.0
        else:
            metrics["tn"] += 1.0
    return finalize_metric_sums(metrics)


def merge_metric_sums(total: dict[str, float], metrics: dict[str, float]) -> None:
    for key in ("tp", "tn", "fp", "fn", "distance_sum", "distance_sq_sum", "distance_count"):
        total[key] = total.get(key, 0.0) + float(metrics.get(key, 0.0))


def finalize_metric_sums(metrics: dict[str, float]) -> dict[str, float]:
    tp = float(metrics.get("tp", 0.0))
    fp = float(metrics.get("fp", 0.0))
    fn = float(metrics.get("fn", 0.0))
    precision = tp / max(1.0, tp + fp)
    recall = tp / max(1.0, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    distance_count = float(metrics.get("distance_count", 0.0))
    mae = float(metrics.get("distance_sum", 0.0)) / max(1.0, distance_count)
    rmse = math.sqrt(float(metrics.get("distance_sq_sum", 0.0)) / max(1.0, distance_count))
    return {
        "tp": tp,
        "tn": float(metrics.get("tn", 0.0)),
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mae": mae,
        "rmse": rmse,
        "distance_sum": float(metrics.get("distance_sum", 0.0)),
        "distance_sq_sum": float(metrics.get("distance_sq_sum", 0.0)),
        "distance_count": distance_count,
    }


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _label_from_mapping(row: Mapping[str, str], row_number: int) -> TrackNetFrameLabel:
    lowered = {key.strip().lower(): value for key, value in row.items() if key is not None}
    frame = _int_field(lowered, ("frame", "frame_index", "frame_id", "id"), row_number, default=row_number - 2)
    visible = _bool_field(lowered, ("visibility", "visible", "vis", "status"), default=True)
    x = _float_field(lowered, ("x", "x-coordinate", "x_coordinate", "ball_x", "cx"))
    y = _float_field(lowered, ("y", "y-coordinate", "y_coordinate", "ball_y", "cy"))
    if x is None or y is None:
        visible = False
    return TrackNetFrameLabel(frame_index=frame, visible=visible, x=x, y=y)


def _label_from_sequence(row: list[str], row_number: int) -> TrackNetFrameLabel:
    if len(row) < 4:
        raise ValueError(f"{row_number}: expected frame, visibility, x, y")
    frame = int(float(row[0]))
    visible = _parse_bool(row[1])
    x = _parse_optional_float(row[2])
    y = _parse_optional_float(row[3])
    if x is None or y is None:
        visible = False
    return TrackNetFrameLabel(frame_index=frame, visible=visible, x=x, y=y)


def _int_field(row: Mapping[str, str], names: tuple[str, ...], row_number: int, *, default: int) -> int:
    for name in names:
        value = row.get(name)
        if value not in (None, ""):
            return int(float(value))
    return default


def _bool_field(row: Mapping[str, str], names: tuple[str, ...], *, default: bool) -> bool:
    for name in names:
        value = row.get(name)
        if value not in (None, ""):
            return _parse_bool(value)
    return default


def _float_field(row: Mapping[str, str], names: tuple[str, ...]) -> float | None:
    for name in names:
        parsed = _parse_optional_float(row.get(name))
        if parsed is not None:
            return parsed
    return None


def _parse_optional_float(value: str | None) -> float | None:
    if value is None or value.strip() == "":
        return None
    parsed = float(value)
    if math.isnan(parsed) or parsed < 0:
        return None
    return parsed


def _parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "visible", "v"}:
        return True
    if normalized in {"0", "false", "no", "none", "nan", "invisible", "i"}:
        return False
    return bool(int(float(normalized)))

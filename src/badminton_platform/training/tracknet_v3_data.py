from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal

import numpy as np

VALID_BG_MODES = {"", "subtract", "subtract_concat", "concat"}
VALID_MEDIAN_STRATEGIES = {"window", "dataset_video"}
VALID_HEATMAP_TARGETS = {"gaussian", "binary_disk"}

BgMode = Literal["", "subtract", "subtract_concat", "concat"]
MedianStrategy = Literal["window", "dataset_video"]
HeatmapTarget = Literal["gaussian", "binary_disk"]


@dataclass(frozen=True)
class TrackNetV3FrameLabel:
    frame_index: int
    visible: bool
    x: float | None
    y: float | None


@dataclass(frozen=True)
class TrackNetV3Window:
    split: str
    video_path: Path
    csv_path: Path
    frame_indices: tuple[int, ...]
    labels: tuple[TrackNetV3FrameLabel, ...]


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
        raise ValueError("TrackNetV3 input width and height must be divisible by 8")
    return width, height


def split_names(split: str) -> tuple[str, ...]:
    normalized = split.strip().lower()
    if normalized == "train":
        return ("Professional", "Amateur")
    if normalized in {"val", "valid", "validation", "test"}:
        return ("Test",)
    if normalized == "all":
        return ("Professional", "Amateur", "Test")
    return tuple(part.strip() for part in split.split(",") if part.strip())


def parse_tracknet_v2_csv(csv_path: Path | str) -> list[TrackNetV3FrameLabel]:
    path = Path(csv_path)
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        sample = handle.read(2048)
        handle.seek(0)
        has_header = csv.Sniffer().has_header(sample) if sample.strip() else False
        if has_header:
            return [_label_from_mapping(row, row_number) for row_number, row in enumerate(csv.DictReader(handle), start=2)]
        return [_label_from_row(row, row_number) for row_number, row in enumerate(csv.reader(handle), start=1)]


def scan_tracknet_v3_windows(
    root: Path | str,
    *,
    split: str = "train",
    seq_len: int = 8,
    sliding_step: int = 1,
    offset_windows: int = 0,
    limit_windows: int | None = None,
) -> list[TrackNetV3Window]:
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    if sliding_step <= 0:
        raise ValueError("sliding_step must be positive")
    if limit_windows is not None and limit_windows <= 0:
        raise ValueError("limit_windows must be positive when set")
    if offset_windows < 0:
        raise ValueError("offset_windows must be non-negative")

    root_path = Path(root)
    windows: list[TrackNetV3Window] = []
    seen_windows = 0
    for split_name in split_names(split):
        split_dir = root_path / split_name
        if not split_dir.exists():
            continue
        for csv_path in sorted(split_dir.glob("match*/csv/*_ball.csv")):
            video_path = video_for_csv(csv_path)
            if video_path is None:
                continue
            labels = parse_tracknet_v2_csv(csv_path)
            for start in range(0, len(labels), sliding_step):
                window_labels = labels[start : start + seq_len]
                if len(window_labels) < seq_len:
                    break
                if seen_windows < offset_windows:
                    seen_windows += 1
                    continue
                labels_tuple = tuple(window_labels)
                windows.append(
                    TrackNetV3Window(
                        split=split_name,
                        video_path=video_path,
                        csv_path=csv_path,
                        frame_indices=tuple(label.frame_index for label in labels_tuple),
                        labels=labels_tuple,
                    )
                )
                seen_windows += 1
                if limit_windows is not None and len(windows) >= limit_windows:
                    return windows
    return windows


def video_for_csv(csv_path: Path | str) -> Path | None:
    path = Path(csv_path)
    stem = path.stem.removesuffix("_ball")
    for suffix in (".mp4", ".avi", ".mov", ".mkv"):
        candidate = path.parent.parent / "video" / f"{stem}{suffix}"
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def make_heatmap(
    height: int,
    width: int,
    x: float | None,
    y: float | None,
    *,
    visible: bool,
    sigma: float,
    target: HeatmapTarget = "gaussian",
) -> np.ndarray:
    heatmap = np.zeros((height, width), dtype=np.float32)
    if not visible or x is None or y is None or x < 0 or y < 0 or x >= width or y >= height:
        return heatmap
    yy, xx = np.mgrid[0:height, 0:width]
    distance_sq = (xx - float(x)) ** 2 + (yy - float(y)) ** 2
    if target == "binary_disk":
        heatmap[distance_sq <= sigma**2] = 1.0
        return heatmap
    if target != "gaussian":
        raise ValueError(f"invalid heatmap target: {target}")
    return np.exp(-distance_sq / (2.0 * sigma**2)).astype(np.float32)


def window_to_arrays(
    frames_rgb: np.ndarray,
    labels: Iterable[TrackNetV3FrameLabel],
    *,
    input_size: tuple[int, int],
    source_size: tuple[int, int],
    bg_mode: str = "",
    median_strategy: str = "window",
    video_median_rgb: np.ndarray | None = None,
    sigma: float = 2.5,
    heatmap_target: str = "gaussian",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if bg_mode not in VALID_BG_MODES:
        raise ValueError(f"invalid bg_mode: {bg_mode}")
    if median_strategy not in VALID_MEDIAN_STRATEGIES:
        raise ValueError(f"invalid median_strategy: {median_strategy}")
    if heatmap_target not in VALID_HEATMAP_TARGETS:
        raise ValueError(f"invalid heatmap_target: {heatmap_target}")
    if frames_rgb.ndim != 4 or frames_rgb.shape[-1] != 3:
        raise ValueError(f"frames must be LxHxWx3 RGB, got {frames_rgb.shape}")

    cv2 = _cv2()
    width, height = input_size
    resized = np.asarray([cv2.resize(frame, input_size) for frame in frames_rgb], dtype=np.float32)
    median = None
    if bg_mode:
        if median_strategy == "dataset_video":
            if video_median_rgb is None:
                raise ValueError("video median is required when median_strategy='dataset_video'")
            median = cv2.resize(video_median_rgb, input_size).astype(np.float32)
        else:
            median = np.median(resized, axis=0).astype(np.float32)

    x = frames_to_model_input(resized, bg_mode=bg_mode, median=median)
    source_width, source_height = source_size
    heatmaps = []
    visibility = []
    for label in labels:
        label_visible = bool(label.visible and label.x is not None and label.y is not None)
        visibility.append(1.0 if label_visible else 0.0)
        label_x = None if label.x is None else label.x * width / source_width
        label_y = None if label.y is None else label.y * height / source_height
        heatmaps.append(
            make_heatmap(
                height,
                width,
                label_x,
                label_y,
                visible=label_visible,
                sigma=sigma,
                target=heatmap_target,  # type: ignore[arg-type]
            )
        )
    return x, np.stack(heatmaps, axis=0).astype(np.float32), np.asarray(visibility, dtype=np.float32)


def frames_to_model_input(frames_rgb_resized: np.ndarray, *, bg_mode: str = "", median: np.ndarray | None = None) -> np.ndarray:
    channels = []
    if bg_mode == "concat" and median is not None:
        channels.append(np.moveaxis(median, -1, 0))
    for frame in frames_rgb_resized:
        if bg_mode == "subtract" and median is not None:
            channels.append(np.sum(np.abs(frame - median), axis=2, keepdims=False)[None, :, :])
        elif bg_mode == "subtract_concat" and median is not None:
            rgb = np.moveaxis(frame, -1, 0)
            diff = np.sum(np.abs(frame - median), axis=2, keepdims=False)[None, :, :]
            channels.append(np.concatenate((rgb, diff), axis=0))
        else:
            channels.append(np.moveaxis(frame, -1, 0))
    return (np.concatenate(channels, axis=0) / 255.0).astype(np.float32)


class TrackNetV3HeatmapDataset:
    def __init__(
        self,
        root: Path | str,
        *,
        split: str = "train",
        seq_len: int = 8,
        sliding_step: int = 1,
        input_size: tuple[int, int] | str = (512, 288),
        bg_mode: str = "",
        median_strategy: str = "window",
        sigma: float = 2.5,
        heatmap_target: str = "gaussian",
        offset_windows: int = 0,
        limit_windows: int | None = None,
        overfit_mode: str = "none",
    ):
        self.root = Path(root)
        self.seq_len = seq_len
        self.input_size = parse_input_size(input_size)
        self.bg_mode = bg_mode
        self.median_strategy = median_strategy
        self.sigma = float(sigma)
        self.heatmap_target = heatmap_target
        self.windows = scan_tracknet_v3_windows(
            self.root,
            split=split,
            seq_len=seq_len,
            sliding_step=sliding_step,
            offset_windows=offset_windows,
            limit_windows=limit_windows,
        )
        if not self.windows:
            raise ValueError(f"no TrackNetV3 windows found under {self.root} split={split!r}")
        if overfit_mode == "single-window":
            self.windows = [self.windows[0]]
        elif overfit_mode == "single-video":
            first_video = self.windows[0].video_path
            self.windows = [window for window in self.windows if window.video_path == first_video]
        elif overfit_mode != "none":
            raise ValueError('overfit_mode must be one of "none", "single-window", or "single-video"')
        self._video_median_cache: dict[Path, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        import torch

        window = self.windows[index]
        frames, source_size = read_rgb_video_frames(window.video_path, window.frame_indices)
        video_median = self._video_median(window.video_path) if self.bg_mode and self.median_strategy == "dataset_video" else None
        x, heatmaps, visibility = window_to_arrays(
            frames,
            window.labels,
            input_size=self.input_size,
            source_size=source_size,
            bg_mode=self.bg_mode,
            median_strategy=self.median_strategy,
            video_median_rgb=video_median,
            sigma=self.sigma,
            heatmap_target=self.heatmap_target,
        )
        return {
            "input": torch.from_numpy(x).float(),
            "target": torch.from_numpy(heatmaps).float(),
            "visibility": torch.from_numpy(visibility).float(),
            "meta": {
                "split": window.split,
                "video_path": str(window.video_path),
                "csv_path": str(window.csv_path),
                "frame_indices": list(window.frame_indices),
                "source_size": list(source_size),
                "labels": [
                    {
                        "frame_index": label.frame_index,
                        "visible": label.visible,
                        "x": label.x,
                        "y": label.y,
                    }
                    for label in window.labels
                ],
            },
        }

    def _video_median(self, video_path: Path) -> np.ndarray:
        median = self._video_median_cache.get(video_path)
        if median is None:
            median = compute_video_median_rgb(video_path)
            self._video_median_cache[video_path] = median
        return median


class TrackNetV3InpaintDataset:
    def __init__(
        self,
        root: Path | str,
        *,
        split: str = "train",
        seq_len: int = 16,
        sliding_step: int = 1,
        mask_ratio: float = 0.3,
        limit_windows: int | None = None,
    ):
        if seq_len <= 0:
            raise ValueError("seq_len must be positive")
        if mask_ratio <= 0 or mask_ratio >= 1:
            raise ValueError("mask_ratio must be in (0, 1)")
        self.root = Path(root)
        self.seq_len = seq_len
        self.mask_ratio = float(mask_ratio)
        self.windows = scan_tracknet_v3_windows(
            self.root,
            split=split,
            seq_len=seq_len,
            sliding_step=sliding_step,
            limit_windows=limit_windows,
        )
        if not self.windows:
            raise ValueError(f"no TrackNetV3 inpaint windows found under {self.root} split={split!r}")

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        import torch

        window = self.windows[index]
        source_size = video_size(window.video_path)
        width, height = source_size
        coords = []
        visible = []
        for label in window.labels:
            label_visible = bool(label.visible and label.x is not None and label.y is not None)
            visible.append(1.0 if label_visible else 0.0)
            coords.append(
                [
                    0.0 if label.x is None else float(label.x) / width,
                    0.0 if label.y is None else float(label.y) / height,
                ]
            )
        coord_array = np.asarray(coords, dtype=np.float32)
        visible_array = np.asarray(visible, dtype=np.float32).reshape(-1, 1)
        random_mask = (np.random.random((self.seq_len, 1)) < self.mask_ratio).astype(np.float32)
        inpaint_mask = (random_mask * visible_array).astype(np.float32)
        masked_coords = coord_array * (1.0 - inpaint_mask)
        return {
            "input": torch.from_numpy(masked_coords).float(),
            "mask": torch.from_numpy(inpaint_mask).float(),
            "target": torch.from_numpy(coord_array).float(),
            "visible": torch.from_numpy(visible_array).float(),
            "meta": {
                "split": window.split,
                "video_path": str(window.video_path),
                "csv_path": str(window.csv_path),
                "frame_indices": list(window.frame_indices),
                "source_size": list(source_size),
            },
        }


def read_rgb_video_frames(video_path: Path, frame_indices: tuple[int, ...]) -> tuple[np.ndarray, tuple[int, int]]:
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"could not open video: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames = []
        for frame_index in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f"could not read frame {frame_index} from {video_path}")
            if width <= 0 or height <= 0:
                height, width = bgr.shape[:2]
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return np.asarray(frames, dtype=np.uint8), (width, height)
    finally:
        cap.release()


def compute_video_median_rgb(video_path: Path, *, max_samples: int = 128) -> np.ndarray:
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"could not open video: {video_path}")
    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            indices = list(range(max_samples))
        else:
            indices = np.linspace(0, max(0, frame_count - 1), num=min(max_samples, frame_count), dtype=int).tolist()
        frames = []
        for frame_index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, bgr = cap.read()
            if ok:
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if not frames:
            raise ValueError(f"could not sample frames for median: {video_path}")
        return np.median(np.asarray(frames, dtype=np.float32), axis=0).astype(np.uint8)
    finally:
        cap.release()


def video_size(video_path: Path) -> tuple[int, int]:
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"could not open video: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width > 0 and height > 0:
            return width, height
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"could not read video dimensions: {video_path}")
        height, width = frame.shape[:2]
        return width, height
    finally:
        cap.release()


def _label_from_mapping(row: dict[str, str], row_number: int) -> TrackNetV3FrameLabel:
    lowered = {key.strip().lower(): value for key, value in row.items() if key is not None}
    frame = _int_field(lowered, ("frame", "frame_index", "frame_id", "id"), default=row_number - 2)
    visible = _bool_field(lowered, ("visibility", "visible", "vis", "status"), default=True)
    x = _float_field(lowered, ("x", "x-coordinate", "x_coordinate", "ball_x", "cx"))
    y = _float_field(lowered, ("y", "y-coordinate", "y_coordinate", "ball_y", "cy"))
    if x is None or y is None:
        visible = False
    return TrackNetV3FrameLabel(frame_index=frame, visible=visible, x=x, y=y)


def _label_from_row(row: list[str], row_number: int) -> TrackNetV3FrameLabel:
    if len(row) < 4:
        raise ValueError(f"{row_number}: expected frame, visibility, x, y")
    frame = int(float(row[0]))
    visible = _parse_bool(row[1])
    x = _parse_optional_float(row[2])
    y = _parse_optional_float(row[3])
    if x is None or y is None:
        visible = False
    return TrackNetV3FrameLabel(frame_index=frame, visible=visible, x=x, y=y)


def _int_field(row: dict[str, str], names: tuple[str, ...], *, default: int) -> int:
    for name in names:
        value = row.get(name)
        if value not in (None, ""):
            return int(float(value))
    return default


def _bool_field(row: dict[str, str], names: tuple[str, ...], *, default: bool) -> bool:
    for name in names:
        value = row.get(name)
        if value not in (None, ""):
            return _parse_bool(value)
    return default


def _float_field(row: dict[str, str], names: tuple[str, ...]) -> float | None:
    for name in names:
        value = row.get(name)
        parsed = _parse_optional_float(value)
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


def _cv2() -> Any:
    try:
        import cv2
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise ImportError("OpenCV is required for TrackNetV3 data loading") from exc
    return cv2

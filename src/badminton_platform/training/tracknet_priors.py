from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PriorSidecar:
    by_frame: dict[str, dict[str, Any]]

    @classmethod
    def empty(cls) -> "PriorSidecar":
        return cls(by_frame={})

    def frame(self, video_path: str, frame_index: int) -> dict[str, Any] | None:
        return self.by_frame.get(_frame_key(video_path, frame_index)) or self.by_frame.get(str(frame_index))


def load_prior_sidecar(path: Path | str | None) -> PriorSidecar:
    if path is None:
        return PriorSidecar.empty()
    sidecar_path = Path(path)
    if not sidecar_path.exists():
        raise FileNotFoundError(f"prior sidecar does not exist: {sidecar_path}")
    if sidecar_path.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in sidecar_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        loaded = json.loads(sidecar_path.read_text(encoding="utf-8"))
        rows = loaded.get("frames", loaded) if isinstance(loaded, dict) else loaded
        if isinstance(rows, dict):
            by_frame = {str(key): dict(value) for key, value in rows.items() if isinstance(value, dict)}
            return PriorSidecar(by_frame=by_frame)
    by_frame: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        frame_index = row.get("frame_index", row.get("frame"))
        if frame_index is None:
            continue
        video_path = str(row.get("video_path", row.get("video", "")))
        by_frame[_frame_key(video_path, int(frame_index))] = row
        by_frame.setdefault(str(int(frame_index)), row)
    return PriorSidecar(by_frame=by_frame)


def batch_prior_maps(
    metas: list[dict[str, Any]],
    sidecar: PriorSidecar,
    *,
    input_size: tuple[int, int],
    channels: int = 3,
    sigma: float = 10.0,
) -> np.ndarray:
    width, height = input_size
    maps = []
    for meta in metas:
        frame_indices = _frame_indices(meta)
        video_path = str(meta.get("video_path", ""))
        sequence_maps = []
        for frame_index in frame_indices[:3]:
            row = sidecar.frame(video_path, int(frame_index)) if sidecar.by_frame else None
            sequence_maps.append(frame_prior_map(row, width=width, height=height, channels=channels, sigma=sigma))
        if not sequence_maps:
            sequence_maps = [np.zeros((channels, height, width), dtype=np.float32)]
        maps.append(np.mean(sequence_maps, axis=0).astype(np.float32))
    return np.stack(maps, axis=0).astype(np.float32)


def frame_prior_map(
    row: dict[str, Any] | None,
    *,
    width: int,
    height: int,
    channels: int,
    sigma: float,
) -> np.ndarray:
    prior = np.zeros((channels, height, width), dtype=np.float32)
    if row is None or channels <= 0:
        return prior
    _validate_prior_row(row)
    points = _points_from_row(row, width=width, height=height)
    for point in points:
        prior[0] = np.maximum(prior[0], _gaussian(height, width, point[0], point[1], sigma=sigma))
    if channels > 1:
        action_conf = _float(row.get("action_confidence", row.get("shot_confidence", row.get("confidence"))), default=0.0)
        prior[1, :, :] = np.clip(action_conf, 0.0, 1.0)
    if channels > 2:
        prior_conf = _float(row.get("pose_confidence", row.get("role_confidence", row.get("confidence"))), default=0.0)
        prior[2, :, :] = np.clip(prior_conf, 0.0, 1.0)
    for channel in range(3, channels):
        prior[channel, :, :] = prior[0]
    return prior


def collated_metas(batch: Any) -> list[dict[str, Any]]:
    if isinstance(batch, dict):
        meta = batch.get("meta")
        if isinstance(meta, list):
            return [dict(item) for item in meta if isinstance(item, dict)]
        if isinstance(meta, dict):
            return _uncollate_meta_dict(meta)
        csv_paths = batch.get("csv_path")
        frame_indices = batch.get("frame_indices")
        if csv_paths is not None and frame_indices is not None:
            return _metas_from_paths_and_indices(csv_paths, frame_indices)
    if isinstance(batch, (tuple, list)) and len(batch) >= 3:
        meta = batch[2]
        if isinstance(meta, list):
            return [dict(item) for item in meta if isinstance(item, dict)]
    return []


def _uncollate_meta_dict(meta: dict[str, Any]) -> list[dict[str, Any]]:
    length = 0
    for value in meta.values():
        if isinstance(value, (list, tuple)):
            length = len(value)
            break
    if length == 0:
        return [dict(meta)]
    rows = []
    for index in range(length):
        row = {}
        for key, value in meta.items():
            row[key] = value[index] if isinstance(value, (list, tuple)) else value
        rows.append(row)
    return rows


def _metas_from_paths_and_indices(csv_paths: Any, frame_indices: Any) -> list[dict[str, Any]]:
    paths = list(csv_paths) if isinstance(csv_paths, (list, tuple)) else [csv_paths]
    if hasattr(frame_indices, "detach"):
        frame_indices = frame_indices.detach().cpu().tolist()
    return [{"csv_path": str(path), "frame_indices": indices} for path, indices in zip(paths, frame_indices)]


def _frame_indices(meta: dict[str, Any]) -> list[int]:
    value = meta.get("frame_indices", [])
    if hasattr(value, "detach"):
        value = value.detach().cpu().tolist()
    return [int(item) for item in value]


def _points_from_row(row: dict[str, Any], *, width: int, height: int) -> list[tuple[float, float]]:
    points = []
    for key in ("racket_xy", "hand_xy", "hitter_xy", "player_center", "court_focus_xy", "hit_prior_xy"):
        value = row.get(key)
        if _is_xy(value):
            points.append(_scale_xy(value, width=width, height=height))
    pose = row.get("pose_coco17", row.get("keypoints"))
    if isinstance(pose, dict):
        pose = pose.get("keypoints", pose.get("points"))
    if isinstance(pose, list):
        for index in (9, 10, 7, 8):
            if index < len(pose) and _is_xy(pose[index]):
                points.append(_scale_xy(pose[index], width=width, height=height))
    return points


def _validate_prior_row(row: dict[str, Any]) -> None:
    provenance = row.get("provenance", row.get("source"))
    if provenance in (None, ""):
        raise ValueError("prior sidecar rows must include provenance or source to avoid GT-label leakage")
    forbidden = {"xy", "ball_xy", "shuttle_xy", "gt_xy", "label_xy", "x", "y"}
    leaked = sorted(key for key in forbidden if key in row)
    if leaked:
        raise ValueError(f"prior sidecar row contains forbidden ball-label fields: {', '.join(leaked)}")


def _is_xy(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and len(value) >= 2 and value[0] is not None and value[1] is not None


def _scale_xy(value: Any, *, width: int, height: int) -> tuple[float, float]:
    x, y = float(value[0]), float(value[1])
    if 0.0 <= x <= 1.5 and 0.0 <= y <= 1.5:
        return x * width, y * height
    return x, y


def _gaussian(height: int, width: int, x: float, y: float, *, sigma: float) -> np.ndarray:
    if x < 0 or y < 0 or x >= width or y >= height:
        return np.zeros((height, width), dtype=np.float32)
    yy, xx = np.mgrid[0:height, 0:width]
    return np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * sigma**2)).astype(np.float32)


def _float(value: Any, *, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _frame_key(video_path: str, frame_index: int) -> str:
    return f"{Path(video_path).as_posix()}#{frame_index}"

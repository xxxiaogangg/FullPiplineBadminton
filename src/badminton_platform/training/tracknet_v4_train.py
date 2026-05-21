from __future__ import annotations

import math
import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from badminton_platform.training.tracknet_data import labels_to_heatmaps, parse_input_size, parse_tracknet_csv


@dataclass(frozen=True)
class V4LossWeights:
    heatmap: float = 1.0
    identity: float = 0.02
    motion_aux: float = 0.05
    dynamics: float = 0.0


def scan_v4_image_windows(
    root: Path | str,
    *,
    split: str,
    limit_windows: int | None = None,
    stride: int = 3,
) -> list[dict[str, Any]]:
    if stride <= 0:
        raise ValueError("stride must be positive")
    windows: list[dict[str, Any]] = []
    for split_name in _split_names(split):
        split_dir = Path(root) / split_name
        if not split_dir.exists():
            continue
        for csv_path in sorted(split_dir.glob("match*/csv/*_ball.csv")):
            stem = csv_path.stem.removesuffix("_ball")
            image_dir = csv_path.parent.parent / "video"
            labels = parse_tracknet_csv(csv_path)
            for index in range(0, max(0, len(labels) - 2), stride):
                window_labels = tuple(labels[index : index + 3])
                if len(window_labels) != 3:
                    continue
                windows.append(
                    {
                        "split": split_name,
                        "csv_path": csv_path,
                        "image_dir": image_dir,
                        "image_stem": stem,
                        "frame_indices": tuple(label.frame_index for label in window_labels),
                        "labels": window_labels,
                    }
                )
                if limit_windows is not None and len(windows) >= limit_windows:
                    return windows
    return windows


class V4ImageWindowDataset:
    def __init__(
        self,
        windows: list[dict[str, Any]],
        *,
        input_size: tuple[int, int] | str,
        sigma: float,
    ) -> None:
        self.windows = windows
        self.input_size = parse_input_size(input_size)
        self.sigma = float(sigma)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        cv2 = importlib.import_module("cv2")
        window = self.windows[index]
        frames = []
        source_size: tuple[int, int] | None = None
        for frame_index in window["frame_indices"]:
            frame_path = Path(window["image_dir"]) / f"{window['image_stem']}_{int(frame_index):04d}.jpg"
            frame = cv2.imread(str(frame_path))
            if frame is None:
                raise FileNotFoundError(f"could not read TrackNet frame image: {frame_path}")
            if source_size is None:
                source_size = (int(frame.shape[1]), int(frame.shape[0]))
            image = cv2.resize(frame, self.input_size)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            frames.append(image.astype("float32") / 255.0)
        stacked = np.concatenate(frames, axis=2).transpose(2, 0, 1).astype(np.float32)
        heatmaps = labels_to_heatmaps(
            window["labels"],
            frame_size=source_size,
            input_size=self.input_size,
            sigma=self.sigma,
        )
        return {
            "input": torch.from_numpy(stacked).float(),
            "target": torch.from_numpy(heatmaps).float(),
            "meta": {
                "split": window["split"],
                "csv_path": str(window["csv_path"]),
                "video_path": str(window["image_dir"]),
                "frame_indices": list(window["frame_indices"]),
                "frame_size": list(source_size or self.input_size),
            },
        }


def soft_argmax_2d(heatmaps: Any, *, temperature: float = 1.0, normalized: bool = True) -> Any:
    import torch

    if heatmaps.ndim != 4:
        raise ValueError(f"expected BxCxHxW heatmaps, got {tuple(heatmaps.shape)}")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    batch, channels, height, width = heatmaps.shape
    flat = (heatmaps.reshape(batch, channels, -1) / temperature).softmax(dim=-1)
    ys = torch.linspace(0, height - 1, height, device=heatmaps.device, dtype=heatmaps.dtype)
    xs = torch.linspace(0, width - 1, width, device=heatmaps.device, dtype=heatmaps.dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    x = (flat * grid_x.reshape(1, 1, -1)).sum(dim=-1)
    y = (flat * grid_y.reshape(1, 1, -1)).sum(dim=-1)
    if normalized:
        x = x / float(max(width - 1, 1))
        y = y / float(max(height - 1, 1))
    return torch.stack((x, y), dim=-1)


def visible_mask_from_targets(targets: Any, *, threshold: float = 0.05) -> Any:
    return targets.amax(dim=(-2, -1)).gt(threshold)


def motion_target_from_heatmaps(targets: Any) -> Any:
    union = targets.amax(dim=1, keepdim=True)
    return union.expand_as(targets)


def identity_regularization(aux: dict[str, Any]) -> Any:
    return aux["residual"].pow(2).mean() + 0.1 * aux["raw_residual"].pow(2).mean() * aux["residual_gate"].abs().mean()


def motion_auxiliary_loss(aux: dict[str, Any], targets: Any) -> Any:
    import torch.nn.functional as F

    target = motion_target_from_heatmaps(targets)
    logits = aux.get("motion_attention_logits")
    if logits is not None:
        return F.binary_cross_entropy_with_logits(logits, target)
    return F.binary_cross_entropy(aux["motion_attention"].clamp(1e-6, 1.0 - 1e-6), target)


def trajectory_dynamics_loss(
    predictions: Any,
    targets: Any,
    *,
    visible_threshold: float = 0.05,
    temperature: float = 0.05,
) -> Any:
    import torch

    if predictions.shape[1] < 2:
        return predictions.new_tensor(0.0)
    coords = soft_argmax_2d(predictions, temperature=temperature, normalized=True)
    visible = visible_mask_from_targets(targets, threshold=visible_threshold)
    velocity = coords[:, 1:, :] - coords[:, :-1, :]
    velocity_visible = torch.logical_and(visible[:, 1:], visible[:, :-1])
    losses = []
    if velocity.shape[1] > 1:
        acceleration = velocity[:, 1:, :] - velocity[:, :-1, :]
        acceleration_visible = torch.logical_and(velocity_visible[:, 1:], velocity_visible[:, :-1])
        if acceleration_visible.any():
            losses.append(acceleration[acceleration_visible].pow(2).mean())
    if velocity_visible.any():
        losses.append(0.01 * velocity[velocity_visible].pow(2).mean())
    if not losses:
        return predictions.new_tensor(0.0)
    return sum(losses)


def v4_training_loss(
    aux: dict[str, Any],
    targets: Any,
    heatmap_loss_fn: Any,
    *,
    weights: V4LossWeights,
) -> tuple[Any, dict[str, float]]:
    heatmap_loss = heatmap_loss_fn(aux["logits"], targets)
    motion_loss = motion_auxiliary_loss(aux, targets)
    dynamics_loss = trajectory_dynamics_loss(aux["output"], targets)
    identity_loss = identity_regularization(aux)
    total = (
        weights.heatmap * heatmap_loss
        + weights.motion_aux * motion_loss
        + weights.dynamics * dynamics_loss
        + weights.identity * identity_loss
    )
    return total, {
        "loss": float(total.detach().cpu()),
        "heatmap_loss": float(heatmap_loss.detach().cpu()),
        "motion_aux_loss": float(motion_loss.detach().cpu()),
        "dynamics_loss": float(dynamics_loss.detach().cpu()),
        "identity_loss": float(identity_loss.detach().cpu()),
    }


def v4_diagnostics(aux: dict[str, Any]) -> dict[str, float]:
    import torch

    residual = aux["residual"].detach()
    raw_residual = aux["raw_residual"].detach()
    motion = aux["motion_attention"].detach()
    gate = aux["residual_gate"].detach()
    return {
        "residual_norm": float(torch.linalg.vector_norm(residual).cpu()),
        "raw_residual_norm": float(torch.linalg.vector_norm(raw_residual).cpu()),
        "residual_mean_abs": float(residual.abs().mean().cpu()),
        "residual_gate": float(gate.reshape(-1)[0].cpu()),
        "motion_attention_mean": float(motion.mean().cpu()),
        "motion_attention_max": float(motion.max().cpu()),
        "motion_attention_min": float(motion.min().cpu()),
        "motion_attention_entropy": _attention_entropy(motion),
    }


def merge_running_average(total: dict[str, float], values: dict[str, float], *, weight: int) -> None:
    total["_weight"] = total.get("_weight", 0.0) + float(weight)
    for key, value in values.items():
        if math.isnan(value):
            continue
        total[key] = total.get(key, 0.0) + float(value) * float(weight)


def finalize_running_average(total: dict[str, float]) -> dict[str, float]:
    weight = max(total.get("_weight", 0.0), 1.0)
    return {key: value / weight for key, value in total.items() if key != "_weight"}


def _attention_entropy(attention: Any) -> float:
    import torch

    flat = attention.reshape(attention.shape[0], attention.shape[1], -1)
    probs = flat / flat.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    entropy = -(probs * (probs + 1e-12).log()).sum(dim=-1)
    return float(entropy.mean().cpu())


def _split_names(split: str) -> tuple[str, ...]:
    lowered = split.strip().lower()
    if lowered == "all":
        return ("train", "val", "test")
    return tuple(part.strip() for part in split.split(",") if part.strip())

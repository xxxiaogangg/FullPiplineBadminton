from __future__ import annotations

import json
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from badminton_platform.training.tracknet_losses import heatmap_loss
from badminton_platform.training.tracknet_protocol import (
    DEFAULT_THRESHOLDS,
    DEFAULT_TOLERANCES,
    build_dataset_manifest,
    compute_protocol_metrics,
    postprocess_records_identity,
    stable_hash,
    write_history_csv,
    write_json,
    write_jsonl,
)
from badminton_platform.training.tracknet_data import (
    TrackNetFrameLabel,
    TrackNetWindow,
    VideoFrameCache,
    decode_heatmap_xy,
    frames_to_model_input,
    labels_to_heatmaps,
    point_metrics,
    scan_tracknet_dataset,
)


@dataclass(frozen=True)
class TrackNetTrainConfig:
    route: str
    data_root: Path
    output_dir: Path
    train_splits: tuple[str, ...]
    eval_splits: tuple[str, ...]
    epochs: int
    batch_size: int
    lr: float
    device: str
    input_size: tuple[int, int]
    sigma: float
    threshold: float
    tolerance_px: float
    limit_train_windows: int | None
    limit_eval_windows: int | None
    seq_len: int
    bg_mode: str
    motion_channels: int
    warm_start_v2_checkpoint: Path | None = None
    freeze_base_epochs: int = 0
    sliding_step: int | None = None
    eval_sliding_step: int | None = None
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS
    tolerances: tuple[float, ...] = DEFAULT_TOLERANCES
    loss_name: str = "weighted_bce_logits"
    positive_weight: float = 50.0
    focal_gamma: float = 2.0
    weight_decay: float = 1e-4
    backbone_lr: float | None = None
    head_lr: float | None = None
    freeze_bn: bool = False
    freeze_encoder_epochs: int = 0
    gradient_clip_norm: float | None = 1.0
    early_stop_patience: int = 0
    seed: int = 7
    num_workers: int = 0
    run_command: tuple[str, ...] = ()
    smoke_overfit: bool = False
    min_smoke_f1: float = 0.1
    val_fraction: float = 0.15
    final_test_splits: tuple[str, ...] = ("Test",)
    guard_threshold: float = 0.5
    guard_tolerance_px: float = 10.0
    write_records: bool = False


class TrackNetWindowDataset:
    def __init__(
        self,
        windows: list[TrackNetWindow],
        *,
        input_size: tuple[int, int],
        sigma: float,
        bg_mode: str = "",
    ) -> None:
        self.windows = windows
        self.input_size = input_size
        self.sigma = sigma
        self.bg_mode = bg_mode
        self.cache = VideoFrameCache(max_videos=1)
        self.cv2 = __import__("cv2")

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        window = self.windows[index]
        frames, source_size = self.cache.read_frames(self.cv2, window.video_path, window.frame_indices, self.input_size)
        x = frames_to_model_input(frames, bg_mode=self.bg_mode)
        y = labels_to_heatmaps(window.labels, source_size=source_size, input_size=self.input_size, sigma=self.sigma)
        return {
            "x": x,
            "y": y,
            "labels": window.labels,
            "source_size": source_size,
            "video_path": str(window.video_path),
            "frame_indices": window.frame_indices,
        }


def run_training(config: TrackNetTrainConfig) -> dict[str, Any]:
    torch = __import__("torch")
    from torch.utils.data import DataLoader

    _set_seed(torch, config.seed)
    _validate_config(config)
    train_windows = scan_tracknet_dataset(
        config.data_root,
        seq_len=config.seq_len,
        splits=config.train_splits,
        sliding_step=config.sliding_step if config.sliding_step is not None else config.seq_len,
        limit_windows=config.limit_train_windows,
    )
    if not train_windows:
        raise ValueError(f"no training windows found under {config.data_root}")
    if _uses_train_val(config.eval_splits):
        train_windows, eval_windows = _split_train_val(train_windows, val_fraction=config.val_fraction)
    else:
        eval_windows = scan_tracknet_dataset(
            config.data_root,
            seq_len=config.seq_len,
            splits=config.eval_splits,
            sliding_step=config.eval_sliding_step if config.eval_sliding_step is not None else config.seq_len,
            limit_windows=config.limit_eval_windows,
        )
    if config.smoke_overfit:
        eval_windows = train_windows[: config.limit_eval_windows] if config.limit_eval_windows is not None else list(train_windows)
    if not eval_windows:
        raise ValueError(f"no eval windows found under {config.data_root}")

    config.output_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(config).to(config.device)
    optimizer = None

    train_loader = DataLoader(
        TrackNetWindowDataset(train_windows, input_size=config.input_size, sigma=config.sigma, bg_mode=config.bg_mode),
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=str(config.device).startswith("cuda"),
        collate_fn=_collate_batch,
    )
    eval_loader = DataLoader(
        TrackNetWindowDataset(eval_windows, input_size=config.input_size, sigma=config.sigma, bg_mode=config.bg_mode),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=str(config.device).startswith("cuda"),
        collate_fn=_collate_batch,
    )

    config_payload = _config_payload(config)
    manifest = build_dataset_manifest(
        data_root=config.data_root,
        train_windows=train_windows,
        eval_windows=eval_windows,
        config=config_payload,
    )
    write_json(config.output_dir / "config.json", config_payload)
    write_json(config.output_dir / "manifest.json", manifest)

    best_f1 = -1.0
    best_metrics: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    stale_epochs = 0
    started = time.time()
    initial_metrics = evaluate_model(torch, model, eval_loader, config, write_prefix=config.output_dir / "epoch_000")
    initial_row = {"epoch": 0, "train_loss": None, **initial_metrics}
    history.append(initial_row)
    best_f1 = float(_score_metric(initial_metrics))
    best_metrics = initial_row
    _save_checkpoint(torch, config, model, 0, initial_row, config.output_dir / "best.pt")
    _save_checkpoint(torch, config, model, 0, initial_row, config.output_dir / "latest.pt")
    _write_history(config.output_dir, history)
    for epoch in range(1, config.epochs + 1):
        _apply_trainability(model, config, epoch)
        if optimizer is None or _trainability_changed(config, epoch):
            optimizer = _build_optimizer(torch, model, config)
        train_loss = _train_epoch(torch, model, train_loader, optimizer, config, epoch)
        metrics = evaluate_model(torch, model, eval_loader, config, write_prefix=config.output_dir / f"epoch_{epoch:03d}")
        row = {"epoch": epoch, "train_loss": train_loss, **metrics}
        history.append(row)
        _save_checkpoint(torch, config, model, epoch, row, config.output_dir / "latest.pt")
        score = float(_score_metric(metrics))
        if score > best_f1:
            best_f1 = score
            best_metrics = row
            _save_checkpoint(torch, config, model, epoch, row, config.output_dir / "best.pt")
            stale_epochs = 0
        else:
            stale_epochs += 1
        _write_history(config.output_dir, history)
        if config.early_stop_patience > 0 and stale_epochs >= config.early_stop_patience:
            break

    final_metrics = dict(best_metrics or history[-1])
    final_test_metrics = None
    if config.final_test_splits and not config.smoke_overfit:
        best_path = config.output_dir / "best.pt"
        if best_path.exists():
            _load_state_into_model(model, config, _checkpoint_state(torch.load(str(best_path), map_location=config.device)))
        final_test_metrics = evaluate_splits(torch, model, config, config.final_test_splits, write_prefix=config.output_dir / "final_test")
        write_json(config.output_dir / "final_test_metrics.json", final_test_metrics)
    final_metrics.update(
        {
            "route": config.route,
            "train_windows": len(train_windows),
            "eval_windows": len(eval_windows),
            "duration_s": round(time.time() - started, 3),
            "output_dir": str(config.output_dir),
            "manifest_hash": manifest["window_hash"],
            "manifest_config_hash": manifest["config_hash"],
            "best_checkpoint_sha256": _file_sha256(config.output_dir / "best.pt") if (config.output_dir / "best.pt").exists() else None,
            "latest_checkpoint_sha256": _file_sha256(config.output_dir / "latest.pt") if (config.output_dir / "latest.pt").exists() else None,
            "selection_metric": "raw.guard.f1",
            "final_test": final_test_metrics,
        }
    )
    write_json(config.output_dir / "metrics.json", final_metrics)
    write_json(config.output_dir / "history.json", history)
    if config.smoke_overfit and final_metrics.get("raw", {}).get("default", {}).get("f1", 0.0) < config.min_smoke_f1:
        final_metrics["smoke_blocker"] = f"smoke F1 below {config.min_smoke_f1}; do not start full training"
        write_json(config.output_dir / "metrics.json", final_metrics)
    return final_metrics


def evaluate_checkpoint(config: TrackNetTrainConfig, checkpoint: Path) -> dict[str, Any]:
    torch = __import__("torch")
    from torch.utils.data import DataLoader

    _validate_config(config)
    eval_windows = scan_tracknet_dataset(
        config.data_root,
        seq_len=config.seq_len,
        splits=config.eval_splits,
        sliding_step=config.eval_sliding_step if config.eval_sliding_step is not None else config.seq_len,
        limit_windows=config.limit_eval_windows,
    )
    model = build_model(config).to(config.device)
    state = _checkpoint_state(torch.load(str(checkpoint), map_location=config.device))
    _load_state_into_model(model, config, state)
    model.eval()
    loader = DataLoader(
        TrackNetWindowDataset(eval_windows, input_size=config.input_size, sigma=config.sigma, bg_mode=config.bg_mode),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=_collate_batch,
    )
    metrics = evaluate_model(torch, model, loader, config)
    metrics.update(
        {
            "route": config.route,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": _file_sha256(checkpoint),
            "eval_windows": len(eval_windows),
            "selection_metric": "raw.guard.f1",
        }
    )
    manifest = build_dataset_manifest(data_root=config.data_root, train_windows=[], eval_windows=eval_windows, config=_config_payload(config))
    metrics["manifest_hash"] = manifest["window_hash"]
    if config.output_dir:
        config.output_dir.mkdir(parents=True, exist_ok=True)
        write_json(config.output_dir / "config.json", _config_payload(config))
        write_json(config.output_dir / "manifest.json", manifest)
        write_json(config.output_dir / "metrics.json", metrics)
    return metrics


def build_model(config: TrackNetTrainConfig) -> Any:
    torch = __import__("torch")
    if config.route == "tracknet_v2":
        from badminton_platform.models.tracknet_v2 import TrackNetV2, load_tracknet_v2_state_dict

        model = TrackNetV2()
        if config.warm_start_v2_checkpoint is not None:
            load_tracknet_v2_state_dict(
                model,
                _checkpoint_state(torch.load(str(config.warm_start_v2_checkpoint), map_location="cpu")),
                strict=False,
            )
        _apply_trainability(model, config, epoch=0)
        return model
    if config.route == "tracknet_v3":
        from badminton_platform.models.tracknet_v3 import TrackNet, tracknet_input_channels

        return TrackNet(in_dim=tracknet_input_channels(config.seq_len, config.bg_mode), out_dim=config.seq_len)
    if config.route == "tracknet_v4_like":
        from badminton_platform.models.tracknet_v4_like import TrackNetV4Like

        model = TrackNetV4Like(motion_channels=config.motion_channels)
        if config.warm_start_v2_checkpoint is not None:
            model.load_v2_state_dict(
                _checkpoint_state(torch.load(str(config.warm_start_v2_checkpoint), map_location="cpu")),
                strict=False,
            )
        return model
    raise ValueError(f"unsupported TrackNet route: {config.route}")


def evaluate_model(torch: Any, model: Any, loader: Any, config: TrackNetTrainConfig, write_prefix: Path | None = None) -> dict[str, Any]:
    model.eval()
    records: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(config.device)
            outputs = model(x)
            outputs_np = outputs.detach().cpu().numpy()
            for batch_index in range(outputs_np.shape[0]):
                source_size = batch["source_size"][batch_index]
                window_labels = batch["labels"][batch_index]
                video_path = batch["video_path"][batch_index]
                frame_indices = batch["frame_indices"][batch_index]
                for offset in range(outputs_np.shape[1]):
                    visible, x_pred, y_pred, _confidence = decode_heatmap_xy(
                        outputs_np[batch_index, offset],
                        source_size=source_size,
                        input_size=config.input_size,
                        threshold=0.0,
                    )
                    label = window_labels[offset]
                    records.append(
                        {
                            "video_path": video_path,
                            "match": _match_from_video(video_path),
                            "frame_index": int(frame_indices[offset]),
                            "offset": offset,
                            "confidence": float(_confidence),
                            "pred_visible": bool(visible),
                            "pred_x": x_pred,
                            "pred_y": y_pred,
                            "label_visible": bool(label.visible and label.x is not None and label.y is not None),
                            "label_x": label.x,
                            "label_y": label.y,
                        }
                    )
    raw = compute_protocol_metrics(
        records,
        thresholds=config.thresholds,
        tolerances=config.tolerances,
        requested_threshold=config.threshold,
        requested_tolerance=config.tolerance_px,
        guard_threshold=config.guard_threshold,
        guard_tolerance=config.guard_tolerance_px,
    )
    post_records, post_info = postprocess_records_identity(records)
    post = compute_protocol_metrics(
        post_records,
        thresholds=config.thresholds,
        tolerances=config.tolerances,
        requested_threshold=config.threshold,
        requested_tolerance=config.tolerance_px,
        guard_threshold=config.guard_threshold,
        guard_tolerance=config.guard_tolerance_px,
    )
    metrics = {
        "raw": raw,
        "postprocess": {"info": post_info, **post},
        "f1": raw["default"]["f1"],
        "precision": raw["default"]["precision"],
        "recall": raw["default"]["recall"],
        "mae_px": raw["default"]["mae_px"],
        "rmse_px": raw["default"]["rmse_px"],
        "tp": raw["default"]["tp"],
        "tn": raw["default"]["tn"],
        "fp1": raw["default"]["fp1"],
        "fp2": raw["default"]["fp2"],
        "fn": raw["default"]["fn"],
        "visible_labels": raw["default"]["visible_count"],
        "total": raw["default"]["total_count"],
    }
    if write_prefix is not None:
        write_json(write_prefix.with_name(write_prefix.name + "_raw_metrics.json"), raw)
        write_json(write_prefix.with_name(write_prefix.name + "_postprocess_metrics.json"), metrics["postprocess"])
        if config.write_records:
            write_jsonl(write_prefix.with_name(write_prefix.name + "_records.jsonl"), records)
    return metrics


def _train_epoch(torch: Any, model: Any, loader: Any, optimizer: Any, config: TrackNetTrainConfig, epoch: int) -> float:
    model.train()
    if config.freeze_bn:
        _freeze_batch_norm(model)
    total_loss = 0.0
    total_batches = 0
    for batch in loader:
        x = batch["x"].to(config.device)
        y = batch["y"].to(config.device)
        optimizer.zero_grad(set_to_none=True)
        outputs, from_logits = _model_outputs(model, x, config)
        loss = heatmap_loss(
            torch,
            outputs,
            y,
            loss_name=config.loss_name,
            positive_weight=config.positive_weight,
            focal_gamma=config.focal_gamma,
            from_logits=from_logits,
        )
        loss.backward()
        if config.gradient_clip_norm is not None and config.gradient_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(config.gradient_clip_norm))
        optimizer.step()
        total_loss += float(loss.detach().cpu())
        total_batches += 1
    return total_loss / max(1, total_batches)


def weighted_heatmap_bce(torch: Any, outputs: Any, targets: Any) -> Any:
    return heatmap_loss(torch, outputs, targets, loss_name="weighted_bce", positive_weight=50.0, from_logits=False)


def _collate_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    torch = __import__("torch")
    return {
        "x": torch.from_numpy(np.stack([item["x"] for item in items], axis=0)),
        "y": torch.from_numpy(np.stack([item["y"] for item in items], axis=0)),
        "labels": [item["labels"] for item in items],
        "source_size": [item["source_size"] for item in items],
        "video_path": [item["video_path"] for item in items],
        "frame_indices": [item["frame_indices"] for item in items],
    }


def _save_checkpoint(torch: Any, config: TrackNetTrainConfig, model: Any, epoch: int, metrics: dict[str, Any], path: Path) -> None:
    payload = {
        "model": model.state_dict(),
        "model_state_dict": model.state_dict(),
        "param_dict": {
            "route": config.route,
            "seq_len": config.seq_len,
            "bg_mode": config.bg_mode,
            "input_size": list(config.input_size),
            "sigma": config.sigma,
            "threshold": config.threshold,
            "motion_channels": config.motion_channels,
            "warm_start_v2_checkpoint": str(config.warm_start_v2_checkpoint) if config.warm_start_v2_checkpoint else None,
            "loss_name": config.loss_name,
            "seed": config.seed,
        },
        "epoch": epoch,
        "metrics": metrics,
        "lineage": {
            "source_checkpoint": str(config.warm_start_v2_checkpoint) if config.warm_start_v2_checkpoint else None,
            "source_checkpoint_sha256": _file_sha256(config.warm_start_v2_checkpoint) if config.warm_start_v2_checkpoint else None,
            "run_config_hash": stable_hash(_config_payload(config)),
        },
    }
    torch.save(payload, str(path))


def _checkpoint_state(checkpoint_data: Any) -> dict[str, Any]:
    if isinstance(checkpoint_data, dict):
        for key in ("model", "model_state_dict", "state_dict"):
            value = checkpoint_data.get(key)
            if isinstance(value, dict):
                return {name.removeprefix("module."): tensor for name, tensor in value.items()}
        if checkpoint_data and all(isinstance(key, str) for key in checkpoint_data):
            return {name.removeprefix("module."): tensor for name, tensor in checkpoint_data.items()}
    raise ValueError("checkpoint does not contain a model state dict")


def _load_state_into_model(model: Any, config: TrackNetTrainConfig, state: dict[str, Any]) -> None:
    if config.route == "tracknet_v2":
        from badminton_platform.models.tracknet_v2 import load_tracknet_v2_state_dict

        load_tracknet_v2_state_dict(model, state, strict=False)
    elif config.route == "tracknet_v4_like":
        if any(key.startswith("base.") or key.startswith("motion.") or key.startswith("fusion.") for key in state):
            model.load_state_dict(state, strict=False)
        else:
            model.load_v2_state_dict(state, strict=False)
    else:
        model.load_state_dict(state, strict=False)


def _set_v4_base_trainable(model: Any, trainable: bool) -> None:
    base = getattr(model, "base", None)
    if base is None:
        return
    for parameter in base.parameters():
        parameter.requires_grad = trainable


def _build_optimizer(torch: Any, model: Any, config: TrackNetTrainConfig) -> Any:
    groups = _parameter_groups(model, config)
    return torch.optim.AdamW(groups, lr=config.lr, weight_decay=config.weight_decay)


def _parameter_groups(model: Any, config: TrackNetTrainConfig) -> list[dict[str, Any]]:
    backbone_lr = config.backbone_lr if config.backbone_lr is not None else config.lr
    head_lr = config.head_lr if config.head_lr is not None else config.lr
    groups: dict[str, dict[str, Any]] = {
        "backbone": {"params": [], "lr": backbone_lr},
        "head": {"params": [], "lr": head_lr},
    }
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        group_name = "head" if _is_head_parameter(name) else "backbone"
        groups[group_name]["params"].append(parameter)
    return [group for group in groups.values() if group["params"]]


def _apply_trainability(model: Any, config: TrackNetTrainConfig, epoch: int) -> None:
    if config.route == "tracknet_v4_like":
        _set_v4_base_trainable(model, epoch > config.freeze_base_epochs)
    if config.route != "tracknet_v2":
        return
    freeze_encoder = config.freeze_encoder_epochs > 0 and epoch <= config.freeze_encoder_epochs
    for name, parameter in model.named_parameters():
        parameter.requires_grad = not (freeze_encoder and _is_v2_encoder_parameter(name))
    if config.freeze_bn:
        _freeze_batch_norm(model)


def _is_v2_encoder_parameter(name: str) -> bool:
    return any(f"conv{index}." in name for index in range(1, 11))


def _is_head_parameter(name: str) -> bool:
    return any(f"conv{index}." in name for index in range(11, 19)) or "fusion" in name or "motion" in name


def _trainability_changed(config: TrackNetTrainConfig, epoch: int) -> bool:
    return epoch == config.freeze_encoder_epochs + 1 or (
        config.route == "tracknet_v4_like" and epoch == config.freeze_base_epochs + 1
    )


def _freeze_batch_norm(model: Any) -> None:
    torch = __import__("torch")
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad = False


def _model_outputs(model: Any, x: Any, config: TrackNetTrainConfig) -> tuple[Any, bool]:
    if config.loss_name.endswith("_logits"):
        try:
            return model(x, return_logits=True), True
        except TypeError:
            return model(x), False
    return model(x), False


def _score_metric(metrics: dict[str, Any]) -> float:
    raw = metrics.get("raw")
    if isinstance(raw, dict):
        guard = raw.get("guard")
        if isinstance(guard, dict):
            return float(guard.get("f1", 0.0))
    return float(metrics.get("f1", 0.0))


def _set_seed(torch: Any, seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch, "cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _config_payload(config: TrackNetTrainConfig) -> dict[str, Any]:
    payload = {
        key: (str(value) if isinstance(value, Path) else list(value) if isinstance(value, tuple) else value)
        for key, value in config.__dict__.items()
    }
    payload["argv"] = list(config.run_command) if config.run_command else sys.argv
    payload["cwd"] = os.getcwd()
    return payload


def _write_history(output_dir: Path, history: list[dict[str, Any]]) -> None:
    write_json(output_dir / "history.json", history)
    write_jsonl(output_dir / "history.jsonl", history)
    write_history_csv(output_dir / "history.csv", history)


def _match_from_video(video_path: str) -> str:
    path = Path(video_path)
    try:
        return f"{path.parts[-4]}/{path.parts[-3]}"
    except IndexError:
        return path.parent.name


def _file_sha256(path: Path) -> str:
    digest = __import__("hashlib").sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate_splits(torch: Any, model: Any, config: TrackNetTrainConfig, splits: tuple[str, ...], *, write_prefix: Path | None = None) -> dict[str, Any]:
    from torch.utils.data import DataLoader

    windows = scan_tracknet_dataset(
        config.data_root,
        seq_len=config.seq_len,
        splits=splits,
        sliding_step=config.eval_sliding_step if config.eval_sliding_step is not None else config.seq_len,
        limit_windows=None,
    )
    loader = DataLoader(
        TrackNetWindowDataset(windows, input_size=config.input_size, sigma=config.sigma, bg_mode=config.bg_mode),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=str(config.device).startswith("cuda"),
        collate_fn=_collate_batch,
    )
    metrics = evaluate_model(torch, model, loader, config, write_prefix=write_prefix)
    metrics.update({"splits": list(splits), "eval_windows": len(windows)})
    return metrics


def _validate_config(config: TrackNetTrainConfig) -> None:
    if config.route == "tracknet_v2" and config.bg_mode:
        raise ValueError("TrackNetV2 route only supports empty bg_mode")
    if _uses_train_val(config.eval_splits) and not config.train_splits:
        raise ValueError("train-val eval requires training splits")
    if config.val_fraction <= 0 or config.val_fraction >= 0.5:
        raise ValueError("val_fraction must be > 0 and < 0.5")


def _uses_train_val(splits: tuple[str, ...]) -> bool:
    return any(split.lower() in {"train-val", "train_val", "val-from-train"} for split in splits)


def _split_train_val(windows: list[TrackNetWindow], *, val_fraction: float) -> tuple[list[TrackNetWindow], list[TrackNetWindow]]:
    if len(windows) < 2:
        return windows, windows
    ordered = sorted(windows, key=lambda window: (str(window.csv_path), window.frame_indices))
    val_count = max(1, int(round(len(ordered) * val_fraction)))
    val_count = min(val_count, len(ordered) - 1)
    val_windows = ordered[-val_count:]
    train_windows = ordered[:-val_count]
    return train_windows, val_windows

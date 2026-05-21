#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from badminton_platform.action.dataset import (  # noqa: E402
    build_numpy_arrays,
    classification_metrics,
    load_action_matrix_data,
    load_label_map,
    load_label_remap,
    synthetic_action_rows,
)
from badminton_platform.action.models import build_action_model  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Train one 24-class badminton action model candidate.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--candidate", default=None)
    parser.add_argument("--data-ready", type=Path, default=None)
    parser.add_argument("--train-manifest", type=Path, default=None)
    parser.add_argument("--val-manifest", type=Path, default=None)
    parser.add_argument("--test-manifest", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--schedule", choices=("short", "long"), default="short")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--clip-len", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--synthetic-smoke", action="store_true")
    args = parser.parse_args()

    cfg = _load_config(args.config)
    cfg = _merge_args(cfg, args)
    candidate = str(cfg.get("candidate"))
    model_candidate = str(cfg.get("model_candidate", candidate))
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    phase = PhaseLogger(output_dir, candidate)
    started = time.time()
    phase.write("started", {"candidate": candidate, "model_candidate": model_candidate, "schedule": args.schedule, "config": cfg})

    if args.check_only:
        phase.write("check_only", {"status": "ok"})
        _write_json(output_dir / "metrics.json", {"candidate": candidate, "status": "check_only", "config": cfg})
        return 0

    if not args.synthetic_smoke and args.data_ready is not None and not args.data_ready.exists():
        payload = {
            "candidate": candidate,
            "status": "blocked",
            "blocked_reason": "ACTION_DATA_READY missing",
            "data_ready": str(args.data_ready),
            "config": cfg,
        }
        phase.write("blocked_data_ready", payload)
        _write_json(output_dir / "metrics.json", payload)
        return 2

    try:
        import torch
    except ModuleNotFoundError:
        payload = {
            "candidate": candidate,
            "status": "blocked",
            "blocked_reason": "PyTorch is not installed in this environment",
            "config": cfg,
        }
        phase.write("blocked_torch", payload)
        _write_json(output_dir / "metrics.json", payload)
        return 2

    _set_seed(torch, int(cfg.get("seed", 7)))
    device = _resolve_device(torch, str(cfg.get("device", "auto")))
    labels = load_label_map(PROJECT_ROOT / "configs/action/ctrgcn_coco17/label_map_minor_group24.txt")
    remap = load_label_remap(PROJECT_ROOT / "configs/action/ctrgcn_coco17/minor_label_remap_group24.json")
    class_names = [name for name, _ in sorted(labels.items(), key=lambda item: item[1])]
    clip_len = int(cfg.get("clip_len", 30))
    num_joints = int(cfg.get("num_joints", 17))
    trajectory_mask_config = _trajectory_mask_config(cfg)

    if args.synthetic_smoke:
        rows = synthetic_action_rows(count=48, clip_len=clip_len)
        train_rows = [row for row in rows if row.get("split") == "train"]
        val_rows = [row for row in rows if row.get("split") == "val"]
        source = {"synthetic_smoke": True, "train_count": len(train_rows), "val_count": len(val_rows)}
    else:
        data = load_action_matrix_data(
            data_ready=args.data_ready,
            train_manifest=args.train_manifest,
            val_manifest=args.val_manifest,
            test_manifest=args.test_manifest,
            split_name=str(cfg.get("split", "holdout_v1")),
        )
        train_rows, val_rows, source = data.train, data.val, data.source
    phase.write("data_loaded", source)

    train_arrays = build_numpy_arrays(
        train_rows,
        label_map=labels,
        remap=remap,
        clip_len=clip_len,
        num_joints=num_joints,
        trajectory_feature_mask=trajectory_mask_config,
    )
    val_arrays = build_numpy_arrays(
        val_rows,
        label_map=labels,
        remap=remap,
        clip_len=clip_len,
        num_joints=num_joints,
        trajectory_feature_mask=trajectory_mask_config,
    )
    trajectory_dim = int(train_arrays["trajectory"].shape[1])
    trajectory_feature_mask = dict(train_arrays.get("trajectory_feature_mask", {}))
    model = build_action_model(
        model_candidate,
        num_classes=len(labels),
        num_joints=num_joints,
        trajectory_dim=trajectory_dim,
        clip_len=clip_len,
        hidden_dim=int(cfg.get("hidden_dim", 128)),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("lr", 1e-3)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    loss_config = _loss_config(cfg)
    train_class_counts = _class_counts(train_arrays["labels"], num_classes=len(labels))
    class_weights = _class_weights(torch, train_class_counts, loss_config, device=device)
    batch_size = int(cfg.get("batch_size", 16))
    epochs = int(cfg.get("epochs", 3))
    phase.write(
        "training_config",
        {
            "candidate": candidate,
            "model_candidate": model_candidate,
            "loss": loss_config,
            "sampler": cfg.get("sampler", {}),
            "augmentation": cfg.get("augmentation", {}),
            "early_stop": cfg.get("early_stop", {}),
            "trajectory_feature_mask": trajectory_feature_mask,
            "class_counts": train_class_counts.tolist(),
        },
    )

    best_metrics: dict[str, Any] | None = None
    best_score = -1.0
    history: list[dict[str, Any]] = []
    stopped_early = False
    for epoch in range(1, epochs + 1):
        train_loss = _train_epoch(
            torch,
            model,
            optimizer,
            train_arrays,
            batch_size=batch_size,
            device=device,
            loss_config=loss_config,
            class_weights=class_weights,
            sampler_config=cfg.get("sampler", {}),
            augmentation_config=cfg.get("augmentation", {}),
        )
        metrics = _evaluate(torch, model, val_arrays, batch_size=batch_size, device=device, class_names=class_names)
        row = {"epoch": epoch, "train_loss": train_loss, **metrics}
        history.append(row)
        phase.write("epoch", row)
        if float(metrics["macro_f1"]) > best_score:
            best_score = float(metrics["macro_f1"])
            best_metrics = row
            _save_checkpoint(
                output_dir / "best.pt",
                torch,
                model,
                cfg,
                class_names,
                trajectory_dim,
                epoch,
                metrics,
                trajectory_feature_mask=trajectory_feature_mask,
            )
        if _should_stop_early(metrics, epoch=epoch, config=cfg.get("early_stop", {})):
            stopped_early = True
            phase.write("early_stopped", {"epoch": epoch, "metrics": metrics, "early_stop": cfg.get("early_stop", {})})
            break
    final_metrics = dict(best_metrics or (history[-1] if history else {}))
    final_metrics.update(
        {
            "candidate": candidate,
            "model_candidate": model_candidate,
            "status": "early_stopped" if stopped_early else "ok",
            "schedule": args.schedule,
            "duration_s": round(time.time() - started, 3),
            "source": source,
            "loss": loss_config,
            "sampler": cfg.get("sampler", {}),
            "augmentation": cfg.get("augmentation", {}),
            "early_stop": cfg.get("early_stop", {}),
            "trajectory_feature_mask": trajectory_feature_mask,
            "history": history,
            "best_checkpoint": str(output_dir / "best.pt") if (output_dir / "best.pt").exists() else None,
        }
    )
    final_metrics["tracked_class_f1"] = _tracked_class_f1(final_metrics.get("per_class_f1", {}), cfg.get("track_classes"))
    phase.write("completed", final_metrics)
    _write_json(output_dir / "metrics.json", final_metrics)
    return 0


def _train_epoch(
    torch: Any,
    model: Any,
    optimizer: Any,
    arrays: dict[str, Any],
    *,
    batch_size: int,
    device: str,
    loss_config: dict[str, Any],
    class_weights: Any,
    sampler_config: Any,
    augmentation_config: Any,
) -> float:
    model.train()
    losses = []
    order = _sample_order(torch, arrays["labels"], sampler_config)
    for start in range(0, order.shape[0], batch_size):
        index = order[start : start + batch_size]
        batch = _batch(torch, arrays, index, device=device)
        batch["pose"] = _augment_pose(torch, batch["pose"], augmentation_config)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch)
        loss = _compute_loss(torch, logits, batch["labels"], loss_config=loss_config, class_weights=class_weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return sum(losses) / max(1, len(losses))


def _evaluate(torch: Any, model: Any, arrays: dict[str, Any], *, batch_size: int, device: str, class_names: list[str]) -> dict[str, Any]:
    import numpy as np

    model.eval()
    logits = []
    with torch.no_grad():
        indices = torch.arange(arrays["labels"].shape[0])
        for start in range(0, indices.shape[0], batch_size):
            batch = _batch(torch, arrays, indices[start : start + batch_size], device=device)
            logits.append(model(batch).detach().cpu().numpy())
    scores = np.concatenate(logits, axis=0) if logits else np.zeros((0, len(class_names)), dtype=np.float32)
    return classification_metrics(arrays["labels"], scores, class_names=class_names)


def _batch(torch: Any, arrays: dict[str, Any], index: Any, *, device: str) -> dict[str, Any]:
    if hasattr(index, "detach"):
        index_np = index.detach().cpu().numpy()
    else:
        index_np = index
    return {
        "pose": torch.from_numpy(arrays["pose"][index_np]).to(device=device, dtype=torch.float32),
        "trajectory": torch.from_numpy(arrays["trajectory"][index_np]).to(device=device, dtype=torch.float32),
        "base_logits": torch.from_numpy(arrays["base_logits"][index_np]).to(device=device, dtype=torch.float32),
        "labels": torch.from_numpy(arrays["labels"][index_np]).to(device=device, dtype=torch.long),
    }


def _sample_order(torch: Any, labels: Any, sampler_config: Any) -> Any:
    import numpy as np

    if not isinstance(sampler_config, dict) or not sampler_config.get("enabled", False):
        return torch.randperm(labels.shape[0])
    if str(sampler_config.get("type", "class_balanced")) != "class_balanced":
        return torch.randperm(labels.shape[0])
    labels_np = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels_np, minlength=int(labels_np.max()) + 1).astype(np.float64)
    counts[counts <= 0] = 1.0
    power = float(sampler_config.get("power", 1.0))
    max_weight = float(sampler_config.get("max_weight", 50.0))
    class_weights = np.power(counts, -power)
    class_weights = np.minimum(class_weights, class_weights.min() * max_weight)
    weights = class_weights[labels_np]
    weights = weights / max(weights.sum(), 1e-12)
    multiplier = float(sampler_config.get("num_samples_multiplier", 1.0))
    num_samples = max(1, int(round(labels_np.shape[0] * multiplier)))
    return torch.multinomial(torch.tensor(weights, dtype=torch.float32), num_samples=num_samples, replacement=True)


def _loss_config(config: dict[str, Any]) -> dict[str, Any]:
    value = config.get("loss", "ce")
    if isinstance(value, str):
        return {"type": value}
    if isinstance(value, dict):
        return dict(value)
    raise ValueError("loss config must be a string or object")


def _class_counts(labels: Any, *, num_classes: int) -> Any:
    import numpy as np

    return np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.int64)


def _class_weights(torch: Any, counts: Any, loss_config: dict[str, Any], *, device: str) -> Any:
    import numpy as np

    loss_type = str(loss_config.get("type", "ce"))
    weighting = loss_config.get("class_weighting")
    if loss_type == "class_balanced_ce":
        weighting = "effective_num"
    if loss_type == "class_balanced_focal":
        weighting = "effective_num"
    if loss_type == "focal" and weighting is None:
        return None
    if weighting is None or str(weighting) in {"none", "false"}:
        return None
    counts = np.asarray(counts, dtype=np.float64)
    present = counts > 0
    safe_counts = np.where(present, counts, 1.0)
    if str(weighting) == "inverse":
        weights = 1.0 / safe_counts
    elif str(weighting) == "sqrt_inverse":
        weights = 1.0 / np.sqrt(safe_counts)
    elif str(weighting) == "effective_num":
        beta = float(loss_config.get("effective_num_beta", 0.999))
        weights = (1.0 - beta) / np.maximum(1.0 - np.power(beta, safe_counts), 1e-12)
    else:
        raise ValueError(f"unknown class weighting: {weighting}")
    weights = np.where(present, weights, 0.0)
    positive = weights[present]
    if positive.size:
        weights = weights / max(positive.mean(), 1e-12)
    max_weight = float(loss_config.get("max_class_weight", 20.0))
    weights = np.minimum(weights, max_weight)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def _compute_loss(torch: Any, logits: Any, labels: Any, *, loss_config: dict[str, Any], class_weights: Any) -> Any:
    loss_type = str(loss_config.get("type", "ce"))
    label_smoothing = float(loss_config.get("label_smoothing", 0.0))
    if loss_type in {"ce", "class_balanced_ce"}:
        return torch.nn.functional.cross_entropy(logits, labels, weight=class_weights, label_smoothing=label_smoothing)
    if loss_type in {"focal", "class_balanced_focal"}:
        gamma = float(loss_config.get("gamma", 2.0))
        log_probs = torch.nn.functional.log_softmax(logits, dim=1)
        probs = log_probs.exp()
        num_classes = logits.shape[1]
        target = torch.nn.functional.one_hot(labels, num_classes=num_classes).to(dtype=logits.dtype)
        if label_smoothing > 0.0:
            target = target * (1.0 - label_smoothing) + label_smoothing / num_classes
        ce = -(target * log_probs).sum(dim=1)
        pt = (target * probs).sum(dim=1).clamp_min(1e-8)
        focal = torch.pow(1.0 - pt, gamma) * ce
        if class_weights is not None:
            sample_weight = (target * class_weights.view(1, -1)).sum(dim=1)
            focal = focal * sample_weight
        return focal.mean()
    raise ValueError(f"unknown loss type: {loss_type}")


def _augment_pose(torch: Any, pose: Any, config: Any) -> Any:
    if not isinstance(config, dict) or not config.get("enabled", False):
        return pose
    augmented = pose
    xy = augmented[..., :2]
    conf = augmented[..., 2:3] if augmented.shape[-1] > 2 else None
    jitter_std = float(config.get("xy_jitter_std", 0.0))
    if jitter_std > 0.0:
        xy = xy + torch.randn_like(xy) * jitter_std
    scale_std = float(config.get("scale_std", 0.0))
    translate_std = float(config.get("translate_std", 0.0))
    if scale_std > 0.0 or translate_std > 0.0:
        center = xy.mean(dim=(1, 2), keepdim=True)
        if scale_std > 0.0:
            scale = 1.0 + torch.randn((xy.shape[0], 1, 1, 1), device=xy.device, dtype=xy.dtype) * scale_std
            xy = center + (xy - center) * scale.clamp(0.8, 1.2)
        if translate_std > 0.0:
            translate = torch.randn((xy.shape[0], 1, 1, 2), device=xy.device, dtype=xy.dtype) * translate_std
            xy = xy + translate
    if conf is not None:
        joint_dropout = float(config.get("joint_dropout", 0.0))
        if joint_dropout > 0.0:
            keep = (torch.rand((*xy.shape[:3], 1), device=xy.device) >= joint_dropout).to(dtype=xy.dtype)
            conf = conf * keep
        time_mask_prob = float(config.get("time_mask_prob", 0.0))
        if time_mask_prob > 0.0:
            keep_t = (torch.rand((xy.shape[0], xy.shape[1], 1, 1), device=xy.device) >= time_mask_prob).to(dtype=xy.dtype)
            conf = conf * keep_t
        return torch.cat([xy, conf], dim=-1)
    return xy


def _should_stop_early(metrics: dict[str, Any], *, epoch: int, config: Any) -> bool:
    if not isinstance(config, dict) or not config.get("enabled", False):
        return False
    if epoch < int(config.get("min_epoch", 2)):
        return False
    collapse_ratio = float(metrics.get("collapse_ratio", 0.0))
    macro_f1 = float(metrics.get("macro_f1", 0.0))
    return collapse_ratio >= float(config.get("collapse_ratio", 0.9)) and macro_f1 <= float(config.get("macro_f1", 0.02))


def _tracked_class_f1(per_class_f1: Any, names: Any) -> dict[str, float]:
    if not isinstance(per_class_f1, dict):
        return {}
    if not names:
        names = ["反手封网", "反手扑球", "反手杀球", "正手封网", "反手抽球"]
    return {str(name): float(per_class_f1.get(str(name), 0.0)) for name in names}


def _trajectory_mask_config(config: dict[str, Any]) -> Any:
    return config.get("trajectory_feature_mask", config.get("trajectory_mask"))


def _save_checkpoint(
    path: Path,
    torch: Any,
    model: Any,
    config: dict[str, Any],
    class_names: list[str],
    trajectory_dim: int,
    epoch: int,
    metrics: dict[str, Any],
    *,
    trajectory_feature_mask: dict[str, Any],
) -> None:
    payload = {
        "model_state_dict": model.state_dict(),
        "config": {**config, "trajectory_dim": trajectory_dim, "trajectory_feature_mask_resolved": trajectory_feature_mask},
        "class_names": class_names,
        "trajectory_feature_mask": trajectory_feature_mask,
        "epoch": epoch,
        "metrics": metrics,
    }
    torch.save(payload, str(path))


def _load_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    import yaml

    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"config must be a YAML object: {path}")
    return payload


def _merge_args(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    merged = dict(config)
    for key in ("candidate", "epochs", "batch_size", "lr", "weight_decay", "clip_len", "hidden_dim", "device", "seed"):
        value = getattr(args, key)
        if value is not None:
            merged[key] = value
    if "candidate" not in merged or not merged["candidate"]:
        raise ValueError("--candidate or config.candidate is required")
    return merged


def _resolve_device(torch: Any, configured: str) -> str:
    if configured == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if configured.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError(f"requested device is unavailable: {configured}")
    return configured


def _set_seed(torch: Any, seed: int) -> None:
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


class PhaseLogger:
    def __init__(self, output_dir: Path, candidate: str) -> None:
        self.output_dir = output_dir
        self.candidate = candidate
        self.log_path = output_dir / "train.log.jsonl"
        self.phase_dir = output_dir / "phase_nodes"
        self.phase_dir.mkdir(parents=True, exist_ok=True)

    def write(self, phase: str, payload: dict[str, Any]) -> None:
        row = {"time_s": time.time(), "phase": phase, **payload}
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        _write_json(self.phase_dir / f"{phase}.json", row)


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def heatmap_loss(
    logits: Any,
    target: Any,
    *,
    loss_type: str = "soft_bce",
    positive_weight: float = 100.0,
) -> Any:
    import torch
    import torch.nn.functional as F

    if loss_type == "soft_bce":
        weights = 1.0 + target.clamp(0.0, 1.0) * float(positive_weight)
        return F.binary_cross_entropy_with_logits(logits, target, weight=weights)
    if loss_type == "mse":
        return F.mse_loss(torch.sigmoid(logits), target)
    if loss_type == "focal":
        prob = torch.sigmoid(logits)
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        pt = prob * target + (1.0 - prob) * (1.0 - target)
        alpha = 0.75 * target + 0.25 * (1.0 - target)
        return (alpha * (1.0 - pt).pow(2.0) * bce).mean()
    raise ValueError('loss_type must be one of "soft_bce", "mse", or "focal"')


def inpaint_loss(prediction: Any, target: Any, mask: Any, visible: Any) -> Any:
    import torch.nn.functional as F

    valid = (mask * visible).clamp(0.0, 1.0)
    denom = valid.sum().clamp_min(1.0)
    return F.mse_loss(prediction * valid, target * valid, reduction="sum") / denom


def heatmap_argmax_metrics(
    logits_or_prob: Any,
    target: Any,
    *,
    threshold: float = 0.5,
    tolerance_px: float = 10.0,
    from_logits: bool = True,
) -> dict[str, float]:
    pred = _to_numpy(logits_or_prob)
    target_np = _to_numpy(target)
    if pred.shape != target_np.shape or pred.ndim != 4:
        raise ValueError(f"expected matching NxLxHxW arrays, got {pred.shape} and {target_np.shape}")
    if from_logits:
        pred = 1.0 / (1.0 + np.exp(-pred))

    pred_xy, pred_conf = _argmax_xy(pred)
    target_xy, target_conf = _argmax_xy(target_np)
    pred_visible = pred_conf >= threshold
    target_visible = target_conf > 0.0
    distance = np.linalg.norm(pred_xy - target_xy, axis=2)

    correct = distance <= tolerance_px
    tp = int(np.logical_and.reduce((pred_visible, target_visible, correct)).sum())
    fp1 = int(np.logical_and(pred_visible, ~target_visible).sum())
    fp2 = int(np.logical_and.reduce((pred_visible, target_visible, ~correct)).sum())
    fp = fp1 + fp2
    fn = int(np.logical_and(target_visible, np.logical_or(~pred_visible, ~correct)).sum())
    tn = int(np.logical_and(~pred_visible, ~target_visible).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2.0 * precision * recall / max(1e-12, precision + recall)
    visible_distances = distance[np.logical_and(pred_visible, target_visible)]
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fp1": float(fp1),
        "fp2": float(fp2),
        "fn": float(fn),
        "tn": float(tn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "mae_px_input": float(visible_distances.mean()) if visible_distances.size else 0.0,
        "rmse_px_input": float(np.sqrt((visible_distances**2).mean())) if visible_distances.size else 0.0,
        "pred_positive_rate": float(pred_visible.mean()),
        "target_positive_rate": float(target_visible.mean()),
        "pred_conf_mean": float(pred_conf.mean()),
    }


def ensemble_heatmap_metrics(
    predictions: list[dict[str, Any]],
    *,
    eval_mode: str,
    threshold: float,
    tolerance_px: float = 10.0,
) -> dict[str, float]:
    if eval_mode not in {"nonoverlap", "average", "weight"}:
        raise ValueError('eval_mode must be one of "nonoverlap", "average", or "weight"')
    scores: dict[tuple[str, int], np.ndarray] = {}
    targets: dict[tuple[str, int], np.ndarray] = {}
    score_weights: dict[tuple[str, int], float] = {}
    for item in predictions:
        prob = _to_numpy(item["prob"])
        target = _to_numpy(item["target"])
        metas = item["meta"]
        if prob.ndim != 4 or target.ndim != 4:
            raise ValueError("ensemble predictions must be NxLxHxW")
        weights = _ensemble_weights(prob.shape[1], eval_mode)
        for batch_index, meta in enumerate(metas):
            video_path = str(meta["video_path"])
            for offset, frame_index in enumerate(meta["frame_indices"]):
                key = (video_path, int(frame_index))
                weight = float(weights[offset])
                weighted = prob[batch_index, offset] * weight
                scores[key] = weighted if key not in scores else scores[key] + weighted
                score_weights[key] = score_weights.get(key, 0.0) + weight
                targets.setdefault(key, target[batch_index, offset])

    ordered_keys = sorted(scores)
    if not ordered_keys:
        return finalize_metric_totals({})
    pred_stack = []
    target_stack = []
    for key in ordered_keys:
        pred_stack.append(scores[key] / max(1e-12, score_weights[key]))
        target_stack.append(targets[key])
    pred_array = np.asarray(pred_stack, dtype=np.float32).reshape(1, len(pred_stack), *pred_stack[0].shape)
    target_array = np.asarray(target_stack, dtype=np.float32).reshape(1, len(target_stack), *target_stack[0].shape)
    return heatmap_argmax_metrics(pred_array, target_array, threshold=threshold, tolerance_px=tolerance_px, from_logits=False)


def _ensemble_weights(seq_len: int, eval_mode: str) -> np.ndarray:
    if eval_mode == "nonoverlap":
        return np.ones(seq_len, dtype=np.float32)
    if eval_mode == "average":
        return np.ones(seq_len, dtype=np.float32) / float(seq_len)
    weights = np.ones(seq_len, dtype=np.float32)
    for index in range((seq_len + 1) // 2):
        value = float(index + 1)
        weights[index] = value
        weights[seq_len - index - 1] = value
    return weights / weights.sum()


def merge_metric_totals(total: dict[str, float], batch: dict[str, float]) -> dict[str, float]:
    for key in ("tp", "fp", "fp1", "fp2", "fn", "tn"):
        total[key] = total.get(key, 0.0) + batch.get(key, 0.0)
    for key in ("mae_px_input", "rmse_px_input", "pred_positive_rate", "target_positive_rate", "pred_conf_mean"):
        total[f"{key}_sum"] = total.get(f"{key}_sum", 0.0) + batch.get(key, 0.0)
        total[f"{key}_count"] = total.get(f"{key}_count", 0.0) + 1.0
    return total


def finalize_metric_totals(total: dict[str, float]) -> dict[str, float]:
    tp = total.get("tp", 0.0)
    fp = total.get("fp", 0.0)
    fn = total.get("fn", 0.0)
    precision = tp / max(1.0, tp + fp)
    recall = tp / max(1.0, tp + fn)
    f1 = 2.0 * precision * recall / max(1e-12, precision + recall)
    result = {
        "tp": tp,
        "fp": fp,
        "fp1": total.get("fp1", 0.0),
        "fp2": total.get("fp2", 0.0),
        "fn": fn,
        "tn": total.get("tn", 0.0),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
    for key in ("mae_px_input", "rmse_px_input", "pred_positive_rate", "target_positive_rate", "pred_conf_mean"):
        count = total.get(f"{key}_count", 0.0)
        result[key] = total.get(f"{key}_sum", 0.0) / count if count else 0.0
    return result


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def append_jsonl(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(data, sort_keys=True) + "\n")


def _argmax_xy(array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    batch, seq_len, height, width = array.shape
    flat = array.reshape(batch, seq_len, -1)
    indices = flat.argmax(axis=2)
    conf = flat.max(axis=2)
    xy = np.stack((indices % width, indices // width), axis=2).astype(np.float32)
    return xy, conf.astype(np.float32)


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)

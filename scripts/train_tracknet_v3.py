from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    import torch
    from torch.utils.data import DataLoader
except ModuleNotFoundError:  # keep --help usable in lightweight environments
    torch = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from badminton_platform.models.tracknet_v3 import TrackNet, tracknet_input_channels
from badminton_platform.training.tracknet_v3_data import (
    VALID_BG_MODES,
    VALID_HEATMAP_TARGETS,
    VALID_MEDIAN_STRATEGIES,
    TrackNetV3HeatmapDataset,
    parse_input_size,
)
from badminton_platform.training.tracknet_v3_train import (
    append_jsonl,
    ensemble_heatmap_metrics,
    finalize_metric_totals,
    heatmap_argmax_metrics,
    heatmap_loss,
    merge_metric_totals,
    write_json,
)

VALID_EVAL_MODES = {"nonoverlap", "average", "weight"}
VALID_LOSSES = {"soft_bce", "mse", "focal"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train internal TrackNetV3 TrackNet heatmap model.")
    parser.add_argument("--data-root", type=Path, required=True, help="TrackNetV2 dataset root.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for experiment artifacts.")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--limit-windows", type=int, default=None)
    parser.add_argument("--train-offset-windows", type=int, default=0)
    parser.add_argument("--eval-limit-windows", type=int, default=None)
    parser.add_argument("--eval-offset-windows", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--input-size", type=parse_input_size, default=(512, 288))
    parser.add_argument("--sigma", type=float, default=2.5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--eval-mode", type=str, default="weight", choices=sorted(VALID_EVAL_MODES))
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--sliding-step", type=int, default=1)
    parser.add_argument("--bg-mode", type=str, default="", choices=sorted(VALID_BG_MODES))
    parser.add_argument("--median-strategy", type=str, default="window", choices=sorted(VALID_MEDIAN_STRATEGIES))
    parser.add_argument("--heatmap-target", type=str, default="gaussian", choices=sorted(VALID_HEATMAP_TARGETS))
    parser.add_argument("--loss", type=str, default="soft_bce", choices=sorted(VALID_LOSSES))
    parser.add_argument("--positive-weight", type=float, default=100.0)
    parser.add_argument("--train-split", type=str, default="train")
    parser.add_argument("--eval-split", type=str, default="test")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--metric-tolerance-px", type=float, default=10.0)
    parser.add_argument("--metric-tolerances", type=str, default="", help="Comma-separated original-pixel tolerances for eval-only reports, e.g. 5,10,20.")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Optional TrackNet checkpoint used to initialize model weights only. Optimizer state is not restored.",
    )
    parser.add_argument("--eval-checkpoint", type=Path, default=None, help="Checkpoint to evaluate without training when --eval-only is set.")
    parser.add_argument("--eval-only", action="store_true", help="Only evaluate --eval-checkpoint on --eval-split and write final-test artifacts.")
    parser.add_argument("--skip-bad-windows", action="store_true", help="Eval-only: skip windows that fail to read and log DATASET_WINDOW_SKIPPED.")
    parser.add_argument("--exclude-video", action="append", default=[], help="Eval-only: video path to exclude before decoding. May be repeated.")
    parser.add_argument("--exclude-video-reason", default="corrupt/partial video", help="Reason recorded for --exclude-video entries.")
    parser.add_argument("--overfit-mode", type=str, default="none", choices=["none", "single-window", "single-video"])
    parser.add_argument("--overfit-min-f1", type=float, default=None, help="Fail after training if eval-mode ensemble F1 on train windows is below this value.")
    parser.add_argument("--overfit-max-mae", type=float, default=None, help="Fail after training if eval-mode ensemble MAE on train windows is above this value.")
    parser.add_argument("--overfit-bn-calibration-passes", type=int, default=3, help="Forward passes over train windows to calibrate BatchNorm before model.eval overfit gate.")
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--progress-interval", type=int, default=50)
    return parser.parse_args()


def resolve_device(configured: str) -> torch.device:
    if torch is None:
        raise ImportError("PyTorch is required to train TrackNetV3")
    if configured == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if configured.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError(f"requested CUDA device is unavailable: {configured}")
    return torch.device(configured)


def collate_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    if torch is None:
        raise ImportError("PyTorch is required to collate TrackNetV3 batches")
    batch = [item for item in batch if item is not None]
    if not batch:
        return None
    return {
        "input": torch.stack([item["input"] for item in batch], dim=0),
        "target": torch.stack([item["target"] for item in batch], dim=0),
        "visibility": torch.stack([item["visibility"] for item in batch], dim=0),
        "meta": [item["meta"] for item in batch],
    }


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.cuda.amp.GradScaler | None,
    args: argparse.Namespace,
) -> tuple[float, dict[str, float]]:
    training = optimizer is not None
    model.train(training)
    losses: list[float] = []
    metric_totals: dict[str, float] = {}
    total_batches = len(loader)
    epoch_started = time.time()
    for batch_index, batch in enumerate(loader, start=1):
        if batch is None:
            continue
        x = batch["input"].float().to(device, non_blocking=True)
        y = batch["target"].float().to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
            logits = model(x, return_logits=True)
            loss = heatmap_loss(logits, y, loss_type=args.loss, positive_weight=args.positive_weight)
        if training:
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        losses.append(float(loss.detach().cpu()))
        batch_metrics = heatmap_argmax_metrics(
            logits.detach(),
            y.detach(),
            threshold=args.threshold,
            tolerance_px=args.metric_tolerance_px,
        )
        metric_totals = merge_metric_totals(metric_totals, batch_metrics)
        if args.progress_interval > 0 and (batch_index == 1 or batch_index % args.progress_interval == 0 or batch_index == total_batches):
            lr = optimizer.param_groups[0]["lr"] if optimizer is not None else 0.0
            memory_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
            print(
                {
                    "phase": "TRAIN_BATCH" if training else "EVAL_BATCH_RAW",
                    "batch": batch_index,
                    "batches": total_batches,
                    "elapsed_s": round(time.time() - epoch_started, 2),
                    "loss": round(float(loss.detach().cpu()), 6),
                    "lr": lr,
                    "gpu_mem_mb": round(memory_mb, 1),
                },
                flush=True,
            )
    return sum(losses) / max(1, len(losses)), finalize_metric_totals(metric_totals)


def run_eval_protocol(
    model: torch.nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[float, dict[str, float]]:
    model.eval()
    losses: list[float] = []
    predictions: list[dict[str, Any]] = []
    with torch.no_grad():
        total_batches = len(loader)
        started = time.time()
        for batch_index, batch in enumerate(loader, start=1):
            if batch is None:
                continue
            x = batch["input"].float().to(device, non_blocking=True)
            y = batch["target"].float().to(device, non_blocking=True)
            logits = model(x, return_logits=True)
            loss = heatmap_loss(logits, y, loss_type=args.loss, positive_weight=args.positive_weight)
            losses.append(float(loss.detach().cpu()))
            predictions.append(
                {
                    "prob": torch.sigmoid(logits).detach().cpu(),
                    "target": y.detach().cpu(),
                    "meta": batch["meta"],
                }
            )
            if args.progress_interval > 0 and (batch_index == 1 or batch_index % args.progress_interval == 0 or batch_index == total_batches):
                print(
                    {
                        "phase": "EVAL_BATCH",
                        "batch": batch_index,
                        "batches": total_batches,
                        "elapsed_s": round(time.time() - started, 2),
                        "loss": round(float(loss.detach().cpu()), 6),
                    },
                    flush=True,
                )
    metrics = ensemble_heatmap_metrics(
        predictions,
        eval_mode=args.eval_mode,
        threshold=args.threshold,
        tolerance_px=args.metric_tolerance_px,
    )
    return sum(losses) / max(1, len(losses)), metrics


def run_eval_report(
    model: torch.nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    args: argparse.Namespace,
    tolerances: tuple[float, ...],
) -> tuple[float, dict[str, Any]]:
    model.eval()
    losses: list[float] = []
    accumulator = StreamingOriginalEvalReport(
        eval_mode=args.eval_mode,
        threshold=args.threshold,
        tolerances=tolerances,
        input_size=args.input_size,
    )
    with torch.no_grad():
        total_batches = len(loader)
        started = time.time()
        for batch_index, batch in enumerate(loader, start=1):
            if batch is None:
                continue
            x = batch["input"].float().to(device, non_blocking=True)
            y = batch["target"].float().to(device, non_blocking=True)
            logits = model(x, return_logits=True)
            loss = heatmap_loss(logits, y, loss_type=args.loss, positive_weight=args.positive_weight)
            losses.append(float(loss.detach().cpu()))
            accumulator.update(torch.sigmoid(logits).detach().cpu(), batch["meta"])
            if args.progress_interval > 0 and (batch_index == 1 or batch_index % args.progress_interval == 0 or batch_index == total_batches):
                print(
                    {
                        "phase": "EVAL_BATCH",
                        "batch": batch_index,
                        "batches": total_batches,
                        "elapsed_s": round(time.time() - started, 2),
                        "loss": round(float(loss.detach().cpu()), 6),
                    },
                    flush=True,
                )
    report = accumulator.finalize()
    return sum(losses) / max(1, len(losses)), report


def calibrate_batchnorm(model: torch.nn.Module, loader: DataLoader, *, device: torch.device, passes: int) -> None:
    if passes <= 0:
        return
    model.train()
    with torch.no_grad():
        for _ in range(passes):
            for batch in loader:
                if batch is None:
                    continue
                x = batch["input"].float().to(device, non_blocking=True)
                model(x, return_logits=True)


class SafeEvalDataset:
    def __init__(self, dataset: Any, *, output_dir: Path) -> None:
        self.dataset = dataset
        self.skipped: list[dict[str, Any]] = []
        self.output_dir = output_dir
        self.skipped_path = output_dir / "skipped_windows.jsonl"
        self.error_path = output_dir / "data_errors.jsonl"

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Any:
        try:
            return self.dataset[index]
        except Exception as exc:
            window = self.dataset.windows[index]
            record = {
                "index": index,
                "split": window.split,
                "video_path": str(window.video_path),
                "csv_path": str(window.csv_path),
                "frame_indices": list(window.frame_indices),
                "error": str(exc),
            }
            self.skipped.append(record)
            append_jsonl(self.skipped_path, record)
            append_jsonl(self.error_path, record)
            print({"phase": "DATASET_WINDOW_SKIPPED", **record}, flush=True)
            return None


class StreamingOriginalEvalReport:
    def __init__(
        self,
        *,
        eval_mode: str,
        threshold: float,
        tolerances: tuple[float, ...],
        input_size: tuple[int, int],
    ) -> None:
        import numpy as np

        self.eval_mode = eval_mode
        self.threshold = threshold
        self.tolerances = tolerances
        self.input_size = input_size
        self.weights_by_len: dict[int, Any] = {}
        self.current_video: str | None = None
        self.scores: dict[int, Any] = {}
        self.score_weights: dict[int, float] = {}
        self.labels: dict[int, dict[str, Any]] = {}
        self.metas: dict[int, dict[str, Any]] = {}
        self.metric_sums = {tolerance: self._empty_sums() for tolerance in tolerances}
        self.per_match_sums: dict[float, dict[str, dict[str, float]]] = {
            tolerance: defaultdict(self._empty_sums) for tolerance in tolerances
        }
        self.frames = 0
        self.visible_frames = 0
        self.np = np

    @staticmethod
    def _empty_sums() -> dict[str, float]:
        return {
            "tp": 0.0,
            "fp1": 0.0,
            "fp2": 0.0,
            "fn": 0.0,
            "tn": 0.0,
            "distance_sum": 0.0,
            "distance_sq_sum": 0.0,
            "distance_count": 0.0,
        }

    def update(self, prob: Any, metas: list[dict[str, Any]]) -> None:
        prob_np = prob.detach().cpu().numpy() if hasattr(prob, "detach") else self.np.asarray(prob)
        seq_len = int(prob_np.shape[1])
        weights = self.weights_by_len.get(seq_len)
        if weights is None:
            weights = _local_ensemble_weights(seq_len, self.eval_mode)
            self.weights_by_len[seq_len] = weights
        for batch_index, meta in enumerate(metas):
            video_path = str(meta["video_path"])
            if self.current_video is None:
                self.current_video = video_path
            elif video_path != self.current_video:
                self.flush_video()
                self.current_video = video_path
            for offset, frame_index in enumerate(meta["frame_indices"]):
                frame_key = int(frame_index)
                weight = float(weights[offset])
                weighted = prob_np[batch_index, offset] * weight
                self.scores[frame_key] = weighted if frame_key not in self.scores else self.scores[frame_key] + weighted
                self.score_weights[frame_key] = self.score_weights.get(frame_key, 0.0) + weight
                self.labels.setdefault(frame_key, meta["labels"][offset])
                self.metas.setdefault(frame_key, meta)

    def flush_video(self) -> None:
        input_width, input_height = self.input_size
        for frame_index in sorted(self.scores):
            meta = self.metas[frame_index]
            source_width, source_height = meta["source_size"]
            score = self.scores[frame_index] / max(1e-12, self.score_weights[frame_index])
            flat_index = int(score.argmax())
            y_index, x_index = divmod(flat_index, score.shape[1])
            confidence = float(score[y_index, x_index])
            pred_visible = confidence >= self.threshold
            pred_x = (float(x_index) + 0.5) * float(source_width) / float(input_width)
            pred_y = (float(y_index) + 0.5) * float(source_height) / float(input_height)
            label = self.labels[frame_index]
            gt_visible = bool(label["visible"])
            gt_x = None if label["x"] is None else float(label["x"])
            gt_y = None if label["y"] is None else float(label["y"])
            distance = None
            if pred_visible and gt_visible and gt_x is not None and gt_y is not None:
                distance = float(((pred_x - gt_x) ** 2 + (pred_y - gt_y) ** 2) ** 0.5)
            match = f"{meta['split']}/{Path(meta['csv_path']).parent.parent.name}"
            self.frames += 1
            self.visible_frames += 1 if gt_visible else 0
            for tolerance in self.tolerances:
                self._update_sums(self.metric_sums[tolerance], pred_visible=pred_visible, gt_visible=gt_visible, distance=distance, tolerance=tolerance)
                self._update_sums(
                    self.per_match_sums[tolerance][match],
                    pred_visible=pred_visible,
                    gt_visible=gt_visible,
                    distance=distance,
                    tolerance=tolerance,
                )
        self.scores.clear()
        self.score_weights.clear()
        self.labels.clear()
        self.metas.clear()

    @staticmethod
    def _update_sums(
        sums: dict[str, float],
        *,
        pred_visible: bool,
        gt_visible: bool,
        distance: float | None,
        tolerance: float,
    ) -> None:
        if pred_visible and gt_visible and distance is not None and distance <= tolerance:
            sums["tp"] += 1.0
            sums["distance_sum"] += distance
            sums["distance_sq_sum"] += distance * distance
            sums["distance_count"] += 1.0
        elif pred_visible and not gt_visible:
            sums["fp1"] += 1.0
        elif pred_visible and gt_visible:
            sums["fp2"] += 1.0
            sums["fn"] += 1.0
            if distance is not None:
                sums["distance_sum"] += distance
                sums["distance_sq_sum"] += distance * distance
                sums["distance_count"] += 1.0
        elif not pred_visible and gt_visible:
            sums["fn"] += 1.0
        else:
            sums["tn"] += 1.0

    def finalize(self) -> dict[str, Any]:
        self.flush_video()
        by_tolerance: dict[str, Any] = {}
        for tolerance in self.tolerances:
            result = self._finalize_sums(self.metric_sums[tolerance])
            result["per_match"] = {
                match: self._finalize_sums(match_sums)
                for match, match_sums in sorted(self.per_match_sums[tolerance].items())
            }
            by_tolerance[str(_number_key(tolerance))] = result
        return {
            "threshold": self.threshold,
            "tolerances": list(self.tolerances),
            "by_tolerance": by_tolerance,
            "frames": self.frames,
            "visible_frames": self.visible_frames,
        }

    @staticmethod
    def _finalize_sums(sums: dict[str, float]) -> dict[str, float]:
        tp = sums["tp"]
        fp1 = sums["fp1"]
        fp2 = sums["fp2"]
        fp = fp1 + fp2
        fn = sums["fn"]
        precision = tp / max(1.0, tp + fp)
        recall = tp / max(1.0, tp + fn)
        f1 = 2.0 * precision * recall / max(1e-12, precision + recall)
        count = sums["distance_count"]
        return {
            "tp": tp,
            "fp": fp,
            "fp1": fp1,
            "fp2": fp2,
            "fn": fn,
            "tn": sums["tn"],
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "mae_px": sums["distance_sum"] / count if count else 0.0,
            "rmse_px": (sums["distance_sq_sum"] / count) ** 0.5 if count else 0.0,
        }


def original_pixel_eval_report(
    predictions: list[dict[str, Any]],
    *,
    eval_mode: str,
    threshold: float,
    tolerances: tuple[float, ...],
    input_size: tuple[int, int],
) -> dict[str, Any]:
    import numpy as np

    if eval_mode not in VALID_EVAL_MODES:
        raise ValueError(f"unsupported eval mode: {eval_mode}")
    scores: dict[tuple[str, int], np.ndarray] = {}
    score_weights: dict[tuple[str, int], float] = {}
    labels: dict[tuple[str, int], dict[str, Any]] = {}
    metas_by_frame: dict[tuple[str, int], dict[str, Any]] = {}
    for item in predictions:
        prob = item["prob"].detach().cpu().numpy() if hasattr(item["prob"], "detach") else np.asarray(item["prob"])
        weights = _local_ensemble_weights(prob.shape[1], eval_mode)
        for batch_index, meta in enumerate(item["meta"]):
            for offset, frame_index in enumerate(meta["frame_indices"]):
                key = (str(meta["video_path"]), int(frame_index))
                weight = float(weights[offset])
                weighted = prob[batch_index, offset] * weight
                scores[key] = weighted if key not in scores else scores[key] + weighted
                score_weights[key] = score_weights.get(key, 0.0) + weight
                labels.setdefault(key, meta["labels"][offset])
                metas_by_frame.setdefault(key, meta)

    records: list[dict[str, Any]] = []
    input_width, input_height = input_size
    for key in sorted(scores):
        meta = metas_by_frame[key]
        source_width, source_height = meta["source_size"]
        score = scores[key] / max(1e-12, score_weights[key])
        flat_index = int(score.argmax())
        y_index, x_index = divmod(flat_index, score.shape[1])
        confidence = float(score[y_index, x_index])
        pred_visible = confidence >= threshold
        pred_x = (float(x_index) + 0.5) * float(source_width) / float(input_width)
        pred_y = (float(y_index) + 0.5) * float(source_height) / float(input_height)
        label = labels[key]
        gt_visible = bool(label["visible"])
        gt_x = None if label["x"] is None else float(label["x"])
        gt_y = None if label["y"] is None else float(label["y"])
        distance = None
        if pred_visible and gt_visible and gt_x is not None and gt_y is not None:
            distance = float(((pred_x - gt_x) ** 2 + (pred_y - gt_y) ** 2) ** 0.5)
        records.append(
            {
                "split": meta["split"],
                "match": f"{meta['split']}/{Path(meta['csv_path']).parent.parent.name}",
                "video_path": meta["video_path"],
                "csv_path": meta["csv_path"],
                "frame_index": key[1],
                "pred_visible": pred_visible,
                "pred_x": pred_x,
                "pred_y": pred_y,
                "confidence": confidence,
                "gt_visible": gt_visible,
                "gt_x": gt_x,
                "gt_y": gt_y,
                "distance_px": distance,
            }
        )

    by_tolerance = {str(_number_key(tolerance)): _point_metrics(records, tolerance=tolerance, include_per_match=True) for tolerance in tolerances}
    return {
        "threshold": threshold,
        "tolerances": list(tolerances),
        "by_tolerance": by_tolerance,
        "frames": len(records),
        "visible_frames": sum(1 for record in records if record["gt_visible"]),
    }


def _point_metrics(records: list[dict[str, Any]], *, tolerance: float, include_per_match: bool) -> dict[str, Any]:
    per_match_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    tp = fp1 = fp2 = fn = tn = 0
    distances: list[float] = []
    for record in records:
        if include_per_match:
            per_match_records[record["match"]].append(record)
        pred_visible = bool(record["pred_visible"])
        gt_visible = bool(record["gt_visible"])
        distance = record["distance_px"]
        if pred_visible and gt_visible and distance is not None and distance <= tolerance:
            tp += 1
            distances.append(float(distance))
        elif pred_visible and not gt_visible:
            fp1 += 1
        elif pred_visible and gt_visible:
            fp2 += 1
            fn += 1
            if distance is not None:
                distances.append(float(distance))
        elif not pred_visible and gt_visible:
            fn += 1
        else:
            tn += 1
    fp = fp1 + fp2
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2.0 * precision * recall / max(1e-12, precision + recall)
    import numpy as np

    distance_array = np.asarray(distances, dtype=np.float64)
    result: dict[str, Any] = {
        "tp": float(tp),
        "fp": float(fp),
        "fp1": float(fp1),
        "fp2": float(fp2),
        "fn": float(fn),
        "tn": float(tn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "mae_px": float(distance_array.mean()) if distance_array.size else 0.0,
        "rmse_px": float(np.sqrt((distance_array**2).mean())) if distance_array.size else 0.0,
    }
    if include_per_match:
        result["per_match"] = {
            match: _point_metrics(match_records, tolerance=tolerance, include_per_match=False)
            for match, match_records in sorted(per_match_records.items())
        }
    return result


def _local_ensemble_weights(seq_len: int, eval_mode: str) -> Any:
    import numpy as np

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


def _float_csv(value: str, *, default: tuple[float, ...]) -> tuple[float, ...]:
    if not value.strip():
        return default
    return tuple(float(part.strip()) for part in value.split(",") if part.strip())


def _number_key(value: float) -> int | float:
    return int(value) if float(value).is_integer() else float(value)


def exclude_eval_videos(dataset: Any, *, video_paths: list[str], reason: str, output_dir: Path) -> list[dict[str, Any]]:
    if not video_paths:
        return []
    excluded_set = {str(Path(path)) for path in video_paths}
    kept = []
    excluded_records: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, Any]] = {}
    for index, window in enumerate(dataset.windows):
        video_path = str(window.video_path)
        if video_path not in excluded_set:
            kept.append(window)
            continue
        record = {
            "index": index,
            "split": window.split,
            "video_path": video_path,
            "csv_path": str(window.csv_path),
            "frame_indices": list(window.frame_indices),
            "error": reason,
            "policy": "excluded_video",
        }
        excluded_records.append(record)
        append_jsonl(output_dir / "skipped_windows.jsonl", record)
        append_jsonl(output_dir / "data_errors.jsonl", record)
        summary = summaries.setdefault(
            video_path,
            {
                "video_path": video_path,
                "csv_paths": set(),
                "reason": reason,
                "skipped_windows": 0,
            },
        )
        summary["csv_paths"].add(str(window.csv_path))
        summary["skipped_windows"] += 1
    dataset.windows = kept
    excluded_videos = [
        {
            "video_path": item["video_path"],
            "csv_paths": sorted(item["csv_paths"]),
            "reason": item["reason"],
            "skipped_windows": item["skipped_windows"],
        }
        for item in summaries.values()
    ]
    write_json(output_dir / "excluded_videos.json", {"excluded_videos": excluded_videos})
    print({"phase": "DATASET_EXCLUDED_VIDEOS", "videos": excluded_videos, "skipped_windows": len(excluded_records)}, flush=True)
    return excluded_records


def param_dict(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "model_name": "TrackNet",
        "seq_len": args.seq_len,
        "bg_mode": args.bg_mode,
        "median_strategy": args.median_strategy,
        "median_strategy_scope": args.median_strategy,
        "input_size": list(args.input_size),
        "sigma": args.sigma,
        "heatmap_target": args.heatmap_target,
        "loss": args.loss,
        "positive_weight": args.positive_weight,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "eval_mode": args.eval_mode,
        "sliding_step": args.sliding_step,
        "threshold": args.threshold,
        "metric_tolerance_px": args.metric_tolerance_px,
        "seed": args.seed,
        "data_root": str(args.data_root),
        "train_split": args.train_split,
        "eval_split": args.eval_split,
        "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint is not None else None,
    }


def load_init_checkpoint(model: torch.nn.Module, checkpoint_path: Path, *, device: torch.device) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("model", checkpoint)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    return {
        "checkpoint": str(checkpoint_path),
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
        "checkpoint_param_dict": checkpoint.get("param_dict", {}) if isinstance(checkpoint, dict) else {},
    }


def write_metric_artifacts(
    output_dir: Path,
    *,
    history: list[dict[str, Any]],
    best_record: dict[str, Any] | None,
    best_checkpoint: Path | None,
) -> None:
    last_record = history[-1] if history else None
    selection_metric = "eval.f1"
    best_eval = best_record.get("eval") if best_record is not None else None
    last_eval = last_record.get("eval") if last_record is not None else None
    summary = {
        "selection_metric": selection_metric,
        "best_epoch": best_record.get("epoch") if best_record is not None else None,
        "best_eval": best_eval,
        "last_epoch": last_record.get("epoch") if last_record is not None else None,
        "last_eval": last_eval,
        "best_checkpoint": str(best_checkpoint) if best_checkpoint is not None else None,
        "history_path": str(output_dir / "history.json"),
        "history_jsonl_path": str(output_dir / "history.jsonl"),
        "history": history,
    }
    write_json(output_dir / "history.json", history)
    write_json(output_dir / "metrics.json", summary)
    if best_record is not None:
        write_json(
            output_dir / "best_metrics.json",
            {
                "selection_metric": selection_metric,
                "best_epoch": best_record.get("epoch"),
                "best_eval": best_eval,
                "best_checkpoint": str(best_checkpoint) if best_checkpoint is not None else None,
                "record": best_record,
            },
        )


def main() -> int:
    args = parse_args()
    print({"phase": "START", "script": "train_tracknet_v3.py", "output_dir": str(args.output_dir)}, flush=True)
    if torch is None or DataLoader is None:
        raise ImportError("PyTorch is required to train TrackNetV3")
    if args.epochs < 0:
        raise ValueError("--epochs must be non-negative")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.seq_len <= 0:
        raise ValueError("--seq-len must be positive")
    if args.sliding_step <= 0:
        raise ValueError("--sliding-step must be positive")
    if args.eval_only and args.eval_checkpoint is None:
        raise ValueError("--eval-only requires --eval-checkpoint")
    if args.exclude_video and not args.eval_only:
        raise ValueError("--exclude-video is only supported with --eval-only")

    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print({"phase": "DATASET_SCAN", "split": args.train_split, "limit_windows": args.limit_windows}, flush=True)
    train_dataset = TrackNetV3HeatmapDataset(
        args.data_root,
        split=args.train_split,
        seq_len=args.seq_len,
        sliding_step=args.sliding_step,
        input_size=args.input_size,
        bg_mode=args.bg_mode,
        median_strategy=args.median_strategy,
        sigma=args.sigma,
        heatmap_target=args.heatmap_target,
        offset_windows=args.train_offset_windows,
        limit_windows=args.limit_windows,
        overfit_mode=args.overfit_mode,
    )
    print({"phase": "MANIFEST_READY", "name": "train", "windows": len(train_dataset)}, flush=True)
    print({"phase": "DATASET_SCAN", "split": args.eval_split, "limit_windows": args.eval_limit_windows}, flush=True)
    eval_dataset = TrackNetV3HeatmapDataset(
        args.data_root,
        split=args.eval_split,
        seq_len=args.seq_len,
        sliding_step=args.seq_len if args.eval_mode == "nonoverlap" else 1,
        input_size=args.input_size,
        bg_mode=args.bg_mode,
        median_strategy=args.median_strategy,
        sigma=args.sigma,
        heatmap_target=args.heatmap_target,
        offset_windows=args.eval_offset_windows,
        limit_windows=args.eval_limit_windows,
        overfit_mode="none",
    )
    print({"phase": "MANIFEST_READY", "name": "eval", "windows": len(eval_dataset)}, flush=True)
    excluded_records: list[dict[str, Any]] = []
    if args.eval_only and args.exclude_video:
        excluded_records = exclude_eval_videos(
            eval_dataset,
            video_paths=args.exclude_video,
            reason=args.exclude_video_reason,
            output_dir=args.output_dir,
        )
        print({"phase": "MANIFEST_READY", "name": "eval_after_exclude", "windows": len(eval_dataset)}, flush=True)
    if args.eval_only and args.skip_bad_windows:
        eval_dataset = SafeEvalDataset(eval_dataset, output_dir=args.output_dir)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_batch,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_batch,
    )
    overfit_gate_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_batch,
    )

    model = TrackNet(in_dim=tracknet_input_channels(args.seq_len, args.bg_mode), out_dim=args.seq_len).to(device)
    init_info: dict[str, Any] | None = None
    if args.init_checkpoint is not None:
        init_info = load_init_checkpoint(model, args.init_checkpoint, device=device)
    if args.eval_checkpoint is not None:
        init_info = load_init_checkpoint(model, args.eval_checkpoint, device=device)
    loaded_checkpoint = args.eval_checkpoint if args.eval_checkpoint is not None else args.init_checkpoint
    print({"phase": "CHECKPOINT_LOAD", "checkpoint": str(loaded_checkpoint) if loaded_checkpoint is not None else None, "model": "TrackNet", "init_info": init_info}, flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and device.type == "cuda"))
    params = param_dict(args)
    config = {
        "param_dict": params,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "amp": bool(args.amp),
        "overfit_mode": args.overfit_mode,
        "overfit_bn_calibration_passes": args.overfit_bn_calibration_passes,
        "train_windows": len(train_dataset),
        "eval_windows": len(eval_dataset),
        "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint is not None else None,
        "init_info": init_info,
    }
    write_json(args.output_dir / "config.json", config)
    print({"phase": "ARTIFACTS_WRITTEN", "path": str(args.output_dir / "config.json")}, flush=True)
    print(f"train_windows={len(train_dataset)} eval_windows={len(eval_dataset)} device={device}")

    if args.eval_only:
        tolerances = _float_csv(args.metric_tolerances, default=(args.metric_tolerance_px,))
        print({"phase": "FINAL_TEST_START", "checkpoint": str(args.eval_checkpoint), "eval_split": args.eval_split, "eval_mode": args.eval_mode}, flush=True)
        eval_loss, eval_report = run_eval_report(model, eval_loader, device=device, args=args, tolerances=tolerances)
        payload = {
            "phase": "final_test",
            "checkpoint": str(args.eval_checkpoint),
            "eval_split": args.eval_split,
            "eval_windows": len(eval_dataset),
            "eval_loss": eval_loss,
            "eval_mode": args.eval_mode,
            "threshold": args.threshold,
            "input_size": list(args.input_size),
            "metrics": eval_report,
            "skipped_windows": len(excluded_records) + len(getattr(eval_dataset, "skipped", [])),
            "skipped_videos": sorted({record["video_path"] for record in excluded_records + getattr(eval_dataset, "skipped", [])}),
            "excluded_videos": json.loads((args.output_dir / "excluded_videos.json").read_text(encoding="utf-8")).get("excluded_videos", [])
            if (args.output_dir / "excluded_videos.json").exists()
            else [],
            "skipped_windows_path": str(args.output_dir / "skipped_windows.jsonl"),
            "data_errors_path": str(args.output_dir / "data_errors.jsonl"),
        }
        write_json(args.output_dir / "final_test_metrics.json", payload)
        write_json(args.output_dir / "metrics.json", payload)
        print({"phase": "FINAL_TEST_END", "metrics": eval_report}, flush=True)
        print({"phase": "ARTIFACTS_WRITTEN", "path": str(args.output_dir / "final_test_metrics.json")}, flush=True)
        print({"phase": "DONE", "output_dir": str(args.output_dir)}, flush=True)
        return 0

    best_f1 = -1.0
    best_record: dict[str, Any] | None = None
    best_checkpoint = args.output_dir / "TrackNet_best.pt"
    history: list[dict[str, Any]] = []
    print({"phase": "TRAIN_START", "epochs": args.epochs}, flush=True)
    for epoch in range(args.epochs):
        print({"phase": "EPOCH_START", "epoch": epoch}, flush=True)
        started = time.time()
        train_loss, train_metrics = run_epoch(
            model,
            train_loader,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
            args=args,
        )
        print({"phase": "EVAL_START", "epoch": epoch, "eval_mode": args.eval_mode}, flush=True)
        eval_loss, eval_metrics = run_eval_protocol(model, eval_loader, device=device, args=args)
        print({"phase": "EVAL_END", "epoch": epoch, "metrics": eval_metrics}, flush=True)
        record = {
            "epoch": epoch,
            "seconds": time.time() - started,
            "train_loss": train_loss,
            "eval_loss": eval_loss,
            "train": train_metrics,
            "eval": eval_metrics,
        }
        history.append(record)
        append_jsonl(args.output_dir / "history.jsonl", record)
        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "param_dict": params,
            "history": history,
            "metrics": record,
            "selection_metric": "eval.f1",
        }
        torch.save(ckpt, args.output_dir / "TrackNet_last.pt")
        if args.save_every > 0 and (epoch + 1) % args.save_every == 0:
            torch.save(ckpt, args.output_dir / f"TrackNet_epoch_{epoch + 1:03d}.pt")
        if eval_metrics["f1"] >= best_f1:
            best_f1 = eval_metrics["f1"]
            best_record = record
            torch.save(ckpt, best_checkpoint)
        write_metric_artifacts(
            args.output_dir,
            history=history,
            best_record=best_record,
            best_checkpoint=best_checkpoint if best_record is not None else None,
        )
        print({"phase": "ARTIFACTS_WRITTEN", "path": str(args.output_dir / "metrics.json"), "best_epoch": best_record.get("epoch") if best_record else None}, flush=True)
        print({"phase": "EPOCH_END", "epoch": epoch, "record": record}, flush=True)
        print(record)

    if args.epochs == 0:
        torch.save({"model": model.state_dict(), "param_dict": params}, args.output_dir / "TrackNet_init.pt")
        write_metric_artifacts(args.output_dir, history=history, best_record=best_record, best_checkpoint=None)
    if args.overfit_min_f1 is not None or args.overfit_max_mae is not None:
        print({"phase": "EVAL_START", "name": "overfit_gate", "eval_mode": args.eval_mode}, flush=True)
        calibrate_batchnorm(model, overfit_gate_loader, device=device, passes=args.overfit_bn_calibration_passes)
        gate_loss, gate_metrics = run_eval_protocol(model, overfit_gate_loader, device=device, args=args)
        gate_record = {"loss": gate_loss, "metrics": gate_metrics, "min_f1": args.overfit_min_f1, "max_mae": args.overfit_max_mae}
        write_json(args.output_dir / "overfit_gate.json", gate_record)
        if args.overfit_min_f1 is not None and gate_metrics["f1"] < args.overfit_min_f1:
            print({"overfit_gate": "failed", **gate_record})
            print({"phase": "FAILED", "reason": "overfit_gate", "metrics": gate_metrics}, flush=True)
            return 2
        if args.overfit_max_mae is not None and gate_metrics["mae_px_input"] > args.overfit_max_mae:
            print({"overfit_gate": "failed", **gate_record})
            print({"phase": "FAILED", "reason": "overfit_gate", "metrics": gate_metrics}, flush=True)
            return 2
        print({"overfit_gate": "passed", **gate_record})
        print({"phase": "EVAL_END", "name": "overfit_gate", "metrics": gate_metrics}, flush=True)
    print({"phase": "DONE", "output_dir": str(args.output_dir)}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

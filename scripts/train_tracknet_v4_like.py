from __future__ import annotations

import argparse
import importlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

from badminton_platform.models.tracknet_v4_like import TrackNetV4Like
from badminton_platform.training.tracknet_priors import PriorSidecar, batch_prior_maps, collated_metas, load_prior_sidecar
from badminton_platform.training.tracknet_data import (
    TrackNetWindowDataset,
    build_tracknet_windows,
    evaluate_heatmap_metrics,
    finalize_metric_sums,
    merge_metric_sums,
    parse_input_size,
    scan_tracknet_v2_dataset,
    split_train_eval_windows,
)
from badminton_platform.training.tracknet_v4_train import (
    V4ImageWindowDataset,
    V4LossWeights,
    finalize_running_average,
    merge_running_average,
    scan_v4_image_windows,
    v4_diagnostics,
    v4_training_loss,
)


def _phase(name: str, **fields: Any) -> None:
    payload = {"phase": name, **fields}
    print(json.dumps(payload, ensure_ascii=True, sort_keys=True), flush=True)


def main() -> int:
    try:
        return _main()
    except Exception as exc:
        _phase("FAILED", error=f"{type(exc).__name__}: {exc}")
        raise


def _main() -> int:
    parser = argparse.ArgumentParser(description="Train/evaluate the PyTorch TrackNetV4-like route.")
    parser.add_argument("--data-root", type=Path, required=True, help="Dataset root containing TrackNetV2-style splits.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for latest/best checkpoints.")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="train-val", help="Validation split used for best checkpoint selection.")
    parser.add_argument("--eval-split", default=None, help="Deprecated alias for --val-split; never use held-out Test for best.")
    parser.add_argument("--final-test-split", default="test", help="Held-out final test split reported after training; not used for best.")
    parser.add_argument("--skip-final-test", action="store_true", help="Skip held-out final-test evaluation for train-val-only matrix runs.")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--limit-windows", type=int, default=None)
    parser.add_argument(
        "--final-test-limit-windows",
        type=int,
        default=0,
        help="Optional cap for final-test windows. Defaults to 0/full so train gate limits do not truncate final Test.",
    )
    parser.add_argument(
        "--exclude-video",
        type=Path,
        action="append",
        default=[],
        help="Video path to exclude from train/val/final-test windows. Repeat for multiple bad videos.",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--input-size", default="640x360", help="WIDTHxHEIGHT, for example 640x360.")
    parser.add_argument("--sigma", type=float, default=2.5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--base-lr", type=float, default=None, help="Optional LR for the TrackNetV2 base/backbone parameter group.")
    parser.add_argument("--motion-lr", type=float, default=None, help="Optional LR for the motion branch parameter group.")
    parser.add_argument("--fusion-lr", type=float, default=None, help="Optional LR for fusion/residual parameter groups.")
    parser.add_argument("--freeze-base-epochs", type=int, default=1)
    parser.add_argument("--motion-channels", type=int, default=16)
    parser.add_argument("--fusion-type", default="residual", choices=("residual",))
    parser.add_argument("--prior-sidecar", type=Path, default=None)
    parser.add_argument("--prior-channels", type=int, default=0)
    parser.add_argument("--prior-sigma", type=float, default=10.0)
    parser.add_argument("--checkpoint", type=Path, default=None, help="TrackNetV4-like checkpoint to load before evaluation/training.")
    parser.add_argument("--warm-start-v2-checkpoint", type=Path, default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--distance-tolerance", type=float, default=5.0)
    parser.add_argument("--identity-loss-weight", type=float, default=0.02)
    parser.add_argument("--motion-aux-loss-weight", type=float, default=0.05)
    parser.add_argument("--dynamics-loss-weight", type=float, default=0.0)
    parser.add_argument("--dynamics-warmup-epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--residual-gate-clamp", type=float, default=None, help="Clamp residual gate to +/- value after each optimizer step.")
    parser.add_argument("--eval-progress-interval", type=int, default=20)
    args = parser.parse_args()
    started = time.time()
    _phase("START", command=list(sys.argv), output_dir=str(args.output_dir))

    torch = importlib.import_module("torch")
    _set_seed(torch, args.seed)
    device = _resolve_device(torch, args.device)
    input_size = parse_input_size(args.input_size)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    val_split = args.eval_split or args.val_split
    if _is_test_split(val_split):
        raise ValueError("--val-split/--eval-split must not be Test; use --final-test-split for held-out Test reporting")
    _phase(
        "DATASET_SCAN",
        data_root=str(args.data_root),
        train_split=args.train_split,
        val_split=val_split,
        final_test_split=None if args.skip_final_test else args.final_test_split,
        limit_windows=args.limit_windows,
        final_test_limit_windows=_limit_or_none(args.final_test_limit_windows),
        excluded_videos=[str(path) for path in args.exclude_video],
    )
    train_windows, eval_windows = _build_train_eval_windows(
        args.data_root,
        train_split=args.train_split,
        eval_split=val_split,
        limit_windows=args.limit_windows,
    )
    train_windows, excluded_train = _filter_excluded_videos(train_windows, args.exclude_video)
    eval_windows, excluded_eval = _filter_excluded_videos(eval_windows, args.exclude_video)
    final_test_windows = [] if args.skip_final_test else _build_windows_for_split(
        args.data_root,
        split=args.final_test_split,
        limit_windows=_limit_or_none(args.final_test_limit_windows),
    )
    final_test_windows, excluded_final_test = _filter_excluded_videos(final_test_windows, args.exclude_video)
    windows = [*train_windows, *eval_windows]
    if not train_windows:
        raise ValueError(f"no trainable TrackNet windows found under {args.data_root}")
    print(f"indexed_windows={len(windows)} train_windows={len(train_windows)} eval_windows={len(eval_windows)}")

    sidecar = load_prior_sidecar(args.prior_sidecar)
    model = TrackNetV4Like(
        motion_channels=args.motion_channels,
        fusion_type=args.fusion_type,
        prior_channels=args.prior_channels,
    ).to(device)
    model.freeze_base(frozen=args.freeze_base_epochs >= 0)
    _phase(
        "CHECKPOINT_LOAD",
        checkpoint=str(args.checkpoint) if args.checkpoint else None,
        warm_start_requested=args.warm_start_v2_checkpoint is not None,
        warm_start_checkpoint=str(args.warm_start_v2_checkpoint) if args.warm_start_v2_checkpoint else None,
    )
    checkpoint_loaded = _load_checkpoint(model, args.checkpoint, torch, device)
    warm_start = False if checkpoint_loaded else _warm_start(model, args.warm_start_v2_checkpoint, torch, device)
    optimizer = _build_optimizer(
        torch,
        model,
        lr=args.lr,
        base_lr=args.base_lr,
        motion_lr=args.motion_lr,
        fusion_lr=args.fusion_lr,
    )
    loss_fn = torch.nn.BCEWithLogitsLoss()

    train_loader = _loader(torch, train_windows, input_size=input_size, sigma=args.sigma, batch_size=args.batch_size, shuffle=True)
    eval_loader = _loader(torch, eval_windows or train_windows, input_size=input_size, sigma=args.sigma, batch_size=args.batch_size, shuffle=False)
    final_test_loader = (
        _loader(torch, final_test_windows, input_size=input_size, sigma=args.sigma, batch_size=args.batch_size, shuffle=False)
        if final_test_windows
        else None
    )

    param_dict = {
        "route": "tracknet_v4_like",
        "motion_channels": args.motion_channels,
        "fusion_type": args.fusion_type,
        "prior_channels": args.prior_channels,
        "prior_sidecar": str(args.prior_sidecar) if args.prior_sidecar else None,
        "prior_sigma": args.prior_sigma,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "checkpoint_loaded": checkpoint_loaded,
        "warm_start": warm_start,
        "warm_start_checkpoint": str(args.warm_start_v2_checkpoint) if args.warm_start_v2_checkpoint else None,
        "train_split": args.train_split,
        "val_split": val_split,
        "final_test_split": args.final_test_split,
        "skip_final_test": args.skip_final_test,
        "input_size": [input_size[0], input_size[1]],
        "sigma": args.sigma,
        "lr": args.lr,
        "base_lr": args.base_lr,
        "motion_lr": args.motion_lr,
        "fusion_lr": args.fusion_lr,
        "freeze_base_epochs": args.freeze_base_epochs,
        "identity_loss_weight": args.identity_loss_weight,
        "motion_aux_loss_weight": args.motion_aux_loss_weight,
        "dynamics_loss_weight": args.dynamics_loss_weight,
        "dynamics_warmup_epochs": args.dynamics_warmup_epochs,
        "seed": args.seed,
        "grad_clip_norm": args.grad_clip_norm,
        "residual_gate_clamp": args.residual_gate_clamp,
        "base_default_frozen": True,
        "excluded_videos": [str(path) for path in args.exclude_video],
        "excluded_window_counts": {
            "train": excluded_train,
            "val": excluded_eval,
            "final_test": excluded_final_test,
        },
        "entrypoint_note": (
            "scripts/run_tracknet_experiment.py --route tracknet_v4_like uses the shared TrackNet training path; "
            "this standalone script is the V4-specific motion/physics/prior training entrypoint."
        ),
    }
    history: list[dict[str, Any]] = []
    weights = V4LossWeights(
        identity=args.identity_loss_weight,
        motion_aux=args.motion_aux_loss_weight,
        dynamics=args.dynamics_loss_weight,
    )
    (args.output_dir / "config.json").write_text(json.dumps(param_dict, indent=2, sort_keys=True), encoding="utf-8")
    _write_manifest(
        args.output_dir,
        args=args,
        train_windows=len(train_windows),
        val_windows=len(eval_windows),
        final_test_windows=len(final_test_windows),
        excluded_window_counts={
            "train": excluded_train,
            "val": excluded_eval,
            "final_test": excluded_final_test,
        },
        param_dict=param_dict,
    )
    _phase(
        "MANIFEST_READY",
        train_windows=len(train_windows),
        val_windows=len(eval_windows),
        final_test_windows=len(final_test_windows),
        output_dir=str(args.output_dir),
    )

    best_score = -math.inf
    if args.eval_only or args.epochs == 0:
        _phase("EVAL_START", epoch=0, split=val_split, windows=len(eval_windows or train_windows))
        metrics = evaluate(
            model,
            eval_loader,
            device=device,
            input_size=input_size,
            sidecar=sidecar,
            prior_channels=args.prior_channels,
            prior_sigma=args.prior_sigma,
            threshold=args.threshold,
            distance_tolerance=args.distance_tolerance,
            loss_fn=loss_fn,
            weights=weights,
            progress_label=val_split,
            progress_interval=args.eval_progress_interval,
        )
        _phase(
            "EVAL_END",
            epoch=0,
            split=val_split,
            loss=metrics["loss"],
            precision=metrics["precision"],
            recall=metrics["recall"],
            f1=metrics["f1"],
            mae=metrics["mae"],
            rmse=metrics["rmse"],
        )
        print(_format_epoch("eval", None, metrics))
        _save_checkpoint(torch, args.output_dir / "latest.pth", model, optimizer, 0, None, metrics, param_dict, history)
        if final_test_loader is not None:
            _phase("FINAL_TEST_START", split=args.final_test_split, windows=len(final_test_windows))
            metrics["final_test"] = evaluate(
                model,
                final_test_loader,
                device=device,
                input_size=input_size,
                sidecar=sidecar,
                prior_channels=args.prior_channels,
                prior_sigma=args.prior_sigma,
                threshold=args.threshold,
                distance_tolerance=args.distance_tolerance,
                loss_fn=loss_fn,
                weights=weights,
                progress_label=args.final_test_split,
                progress_interval=args.eval_progress_interval,
            )
            final_metrics = metrics["final_test"]
            (args.output_dir / "final_test_metrics.json").write_text(
                json.dumps(final_metrics, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            _phase(
                "FINAL_TEST_END",
                split=args.final_test_split,
                loss=final_metrics["loss"],
                precision=final_metrics["precision"],
                recall=final_metrics["recall"],
                f1=final_metrics["f1"],
                mae=final_metrics["mae"],
                rmse=final_metrics["rmse"],
            )
        _write_metrics(args.output_dir, metrics, param_dict, duration_s=time.time() - started)
        _phase("ARTIFACTS_WRITTEN", output_dir=str(args.output_dir), latest=str(args.output_dir / "latest.pth"))
        _phase("DONE", output_dir=str(args.output_dir), duration_s=round(time.time() - started, 3))
        return 0

    _phase("TRAIN_START", epochs=args.epochs, train_windows=len(train_windows), val_windows=len(eval_windows), device=device)
    for epoch in range(1, args.epochs + 1):
        model.freeze_base(frozen=epoch <= args.freeze_base_epochs)
        _phase("EPOCH_START", epoch=epoch, base_frozen=epoch <= args.freeze_base_epochs)
        epoch_weights = V4LossWeights(
            identity=args.identity_loss_weight,
            motion_aux=args.motion_aux_loss_weight,
            dynamics=_ramped_weight(args.dynamics_loss_weight, epoch=epoch, warmup_epochs=args.dynamics_warmup_epochs),
        )
        train_record = train_one_epoch(
            model,
            train_loader,
            optimizer,
            loss_fn,
            device=device,
            torch=torch,
            input_size=input_size,
            sidecar=sidecar,
            prior_channels=args.prior_channels,
            prior_sigma=args.prior_sigma,
            weights=epoch_weights,
            grad_clip_norm=args.grad_clip_norm,
            residual_gate_clamp=args.residual_gate_clamp,
            epoch=epoch,
        )
        _phase("EVAL_START", epoch=epoch, split=val_split, windows=len(eval_windows or train_windows))
        metrics = evaluate(
            model,
            eval_loader,
            device=device,
            input_size=input_size,
            sidecar=sidecar,
            prior_channels=args.prior_channels,
            prior_sigma=args.prior_sigma,
            threshold=args.threshold,
            distance_tolerance=args.distance_tolerance,
            loss_fn=loss_fn,
            weights=epoch_weights,
            progress_label=val_split,
            progress_interval=args.eval_progress_interval,
        )
        _phase(
            "EVAL_END",
            epoch=epoch,
            split=val_split,
            loss=metrics["loss"],
            precision=metrics["precision"],
            recall=metrics["recall"],
            f1=metrics["f1"],
            mae=metrics["mae"],
            rmse=metrics["rmse"],
        )
        train_loss = train_record["loss"]
        metrics.update({f"train_{key}": value for key, value in train_record.items()})
        metrics["train_dynamics_weight"] = epoch_weights.dynamics
        history.append({"epoch": epoch, **metrics})
        print(_format_epoch(epoch, train_loss, metrics))
        _save_checkpoint(torch, args.output_dir / "latest.pth", model, optimizer, epoch, train_loss, metrics, param_dict, history)
        _write_metrics(args.output_dir, metrics, param_dict, duration_s=time.time() - started)
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2, sort_keys=True), encoding="utf-8")
        score = metrics["f1"]
        if score >= best_score:
            best_score = score
            _save_checkpoint(torch, args.output_dir / "best.pth", model, optimizer, epoch, train_loss, metrics, param_dict, history)
        _phase(
            "EPOCH_END",
            epoch=epoch,
            train_loss=train_loss,
            precision=metrics["precision"],
            recall=metrics["recall"],
            f1=metrics["f1"],
            best_f1=best_score,
            latest=str(args.output_dir / "latest.pth"),
            best=str(args.output_dir / "best.pth") if best_score == score else None,
        )
    if final_test_loader is not None:
        _phase("FINAL_TEST_START", split=args.final_test_split, windows=len(final_test_windows))
        final_metrics = evaluate(
            model,
            final_test_loader,
            device=device,
            input_size=input_size,
            sidecar=sidecar,
            prior_channels=args.prior_channels,
            prior_sigma=args.prior_sigma,
            threshold=args.threshold,
            distance_tolerance=args.distance_tolerance,
            loss_fn=loss_fn,
            weights=epoch_weights,
            progress_label=args.final_test_split,
            progress_interval=args.eval_progress_interval,
        )
        (args.output_dir / "final_test_metrics.json").write_text(
            json.dumps(final_metrics, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        _phase(
            "FINAL_TEST_END",
            split=args.final_test_split,
            loss=final_metrics["loss"],
            precision=final_metrics["precision"],
            recall=final_metrics["recall"],
            f1=final_metrics["f1"],
            mae=final_metrics["mae"],
            rmse=final_metrics["rmse"],
        )
    _phase("ARTIFACTS_WRITTEN", output_dir=str(args.output_dir), latest=str(args.output_dir / "latest.pth"), best=str(args.output_dir / "best.pth"))
    _phase("DONE", output_dir=str(args.output_dir), duration_s=round(time.time() - started, 3))
    return 0


def train_one_epoch(
    model: Any,
    loader: Any,
    optimizer: Any,
    loss_fn: Any,
    *,
    device: str,
    torch: Any,
    input_size: tuple[int, int],
    sidecar: PriorSidecar,
    prior_channels: int,
    prior_sigma: float,
    weights: V4LossWeights,
    grad_clip_norm: float,
    residual_gate_clamp: float | None = None,
    epoch: int | None = None,
) -> dict[str, float]:
    model.train()
    running: dict[str, float] = {}
    batch_count = len(loader) if hasattr(loader, "__len__") else None
    epoch_started = time.time()
    for batch_index, batch in enumerate(loader, start=1):
        inputs, targets, prior_map = _batch_tensors(
            batch,
            torch=torch,
            device=device,
            input_size=input_size,
            sidecar=sidecar,
            prior_channels=prior_channels,
            prior_sigma=prior_sigma,
        )
        optimizer.zero_grad(set_to_none=True)
        aux = model(inputs, prior_map=prior_map, return_aux=True)
        loss, loss_parts = v4_training_loss(aux, targets, loss_fn, weights=weights)
        loss.backward()
        if grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()
        _clamp_residual_gate(model, residual_gate_clamp)
        batch_size = int(inputs.shape[0])
        merge_running_average(running, loss_parts, weight=batch_size)
        merge_running_average(running, v4_diagnostics(aux), weight=batch_size)
        if batch_index == 1 or (batch_count is not None and batch_index == batch_count) or batch_index % 10 == 0:
            progress: dict[str, Any] = {
                "epoch": epoch,
                "batch": batch_index,
                "batches": batch_count,
                "loss": float(loss.detach().cpu().item()),
                "elapsed_s": round(time.time() - epoch_started, 3),
                "lr": float(optimizer.param_groups[0]["lr"]) if optimizer.param_groups else None,
            }
            if torch.cuda.is_available() and str(device).startswith("cuda"):
                progress["gpu_mem_mb"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
            _phase("TRAIN_PROGRESS", **progress)
    return finalize_running_average(running)


def _build_optimizer(
    torch: Any,
    model: Any,
    *,
    lr: float,
    base_lr: float | None = None,
    motion_lr: float | None = None,
    fusion_lr: float | None = None,
) -> Any:
    if base_lr is None and motion_lr is None and fusion_lr is None:
        return torch.optim.AdamW(model.parameters(), lr=lr)
    groups: dict[str, dict[str, Any]] = {
        "base": {"params": [], "lr": lr if base_lr is None else base_lr},
        "motion": {"params": [], "lr": lr if motion_lr is None else motion_lr},
        "fusion": {"params": [], "lr": lr if fusion_lr is None else fusion_lr},
    }
    for name, parameter in model.named_parameters():
        if name.startswith("base."):
            groups["base"]["params"].append(parameter)
        elif name.startswith("motion."):
            groups["motion"]["params"].append(parameter)
        else:
            groups["fusion"]["params"].append(parameter)
    return torch.optim.AdamW([group for group in groups.values() if group["params"]], lr=lr)


def _clamp_residual_gate(model: Any, clamp: float | None) -> None:
    if clamp is None or clamp <= 0 or not hasattr(model, "residual_gate"):
        return
    model.residual_gate.data.clamp_(min=-float(clamp), max=float(clamp))


def evaluate(
    model: Any,
    loader: Any,
    *,
    device: str,
    input_size: tuple[int, int],
    sidecar: PriorSidecar,
    prior_channels: int,
    prior_sigma: float,
    threshold: float = 0.5,
    distance_tolerance: float = 5.0,
    loss_fn: Any | None = None,
    weights: V4LossWeights | None = None,
    progress_label: str | None = None,
    progress_interval: int = 20,
) -> dict[str, float]:
    import torch

    model.eval()
    loss_fn = loss_fn or torch.nn.BCEWithLogitsLoss()
    weights = weights or V4LossWeights(identity=0.0, motion_aux=0.0, dynamics=0.0)
    metric_sums: dict[str, float] = {}
    diagnostics: dict[str, float] = {}
    batch_count = len(loader) if hasattr(loader, "__len__") else None
    eval_started = time.time()
    processed = 0
    with torch.no_grad():
        for batch_index, batch in enumerate(loader, start=1):
            inputs, targets, prior_map = _batch_tensors(
                batch,
                torch=torch,
                device=device,
                input_size=input_size,
                sidecar=sidecar,
                prior_channels=prior_channels,
                prior_sigma=prior_sigma,
            )
            aux = model(inputs, prior_map=prior_map, return_aux=True)
            loss, loss_parts = v4_training_loss(aux, targets, loss_fn, weights=weights)
            predictions = aux["output"]
            batch_metrics = evaluate_heatmap_metrics(
                predictions,
                targets,
                threshold=threshold,
                distance_tolerance=distance_tolerance,
            )
            merge_metric_sums(metric_sums, batch_metrics)
            batch_size = int(inputs.shape[0])
            processed += batch_size
            merge_running_average(diagnostics, loss_parts, weight=batch_size)
            merge_running_average(diagnostics, v4_diagnostics(aux), weight=batch_size)
            should_log = (
                batch_index == 1
                or (batch_count is not None and batch_index == batch_count)
                or (progress_interval > 0 and batch_index % progress_interval == 0)
            )
            if should_log:
                progress: dict[str, Any] = {
                    "split": progress_label,
                    "batch": batch_index,
                    "batches": batch_count,
                    "processed_windows": processed,
                    "elapsed_s": round(time.time() - eval_started, 3),
                    "loss": float(loss.detach().cpu().item()),
                }
                if torch.cuda.is_available() and str(device).startswith("cuda"):
                    progress["gpu_mem_mb"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
                _phase("EVAL_PROGRESS", **progress)
    metrics = finalize_metric_sums(metric_sums)
    metrics.update(finalize_running_average(diagnostics))
    return metrics


def _loader(torch: Any, windows: list[Any], *, input_size: tuple[int, int], sigma: float, batch_size: int, shuffle: bool) -> Any:
    if windows and isinstance(windows[0], dict) and "image_dir" in windows[0]:
        dataset = V4ImageWindowDataset(windows, input_size=input_size, sigma=sigma)
    else:
        dataset = TrackNetWindowDataset(windows, input_size=input_size, sigma=sigma)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0, collate_fn=_collate_v4)


def _build_train_eval_windows(
    data_root: Path,
    *,
    train_split: str,
    eval_split: str,
    limit_windows: int | None,
) -> tuple[list[Any], list[Any]]:
    if limit_windows is not None and limit_windows <= 0:
        limit_windows = None
    train_windows = _build_windows_for_split(data_root, split=train_split, limit_windows=limit_windows)
    if _is_train_val_split(eval_split):
        if len(train_windows) < 2:
            return train_windows, train_windows
        split_at = max(1, int(len(train_windows) * 0.8))
        return train_windows[:split_at], train_windows[split_at:]
    eval_windows = _build_windows_for_split(data_root, split=eval_split, limit_windows=limit_windows)
    if train_windows or eval_windows:
        return train_windows, eval_windows
    windows = build_tracknet_windows(data_root, limit_windows=limit_windows)
    return split_train_eval_windows(windows)


def _build_windows_for_split(data_root: Path, *, split: str, limit_windows: int | None) -> list[Any]:
    if not split:
        return []
    try:
        windows = scan_tracknet_v2_dataset(data_root, split=split, limit_windows=limit_windows)
        if windows:
            return windows
    except TypeError:
        pass
    return scan_v4_image_windows(data_root, split=split, limit_windows=limit_windows)


def _limit_or_none(value: int | None) -> int | None:
    if value is None or value <= 0:
        return None
    return value


def _filter_excluded_videos(windows: list[Any], excluded_videos: list[Path] | tuple[Path, ...]) -> tuple[list[Any], int]:
    if not excluded_videos:
        return windows, 0
    excluded = {_normalized_path(path) for path in excluded_videos}
    kept: list[Any] = []
    removed = 0
    for window in windows:
        video_path = _window_video_path(window)
        if video_path is not None and _normalized_path(video_path) in excluded:
            removed += 1
            continue
        kept.append(window)
    return kept, removed


def _window_video_path(window: Any) -> Path | None:
    if isinstance(window, dict):
        value = window.get("video_path") or window.get("video")
    else:
        value = getattr(window, "video_path", None) or getattr(window, "video", None)
    if value in (None, ""):
        return None
    return Path(value)


def _normalized_path(path: Path) -> str:
    return str(Path(path).expanduser().resolve(strict=False))


def _collate_v4(batch: list[Any]) -> dict[str, Any]:
    if not batch:
        return {}
    first = batch[0]
    if isinstance(first, dict):
        import torch

        return {
            "input": torch.stack([item.get("input", item.get("x")) for item in batch], dim=0),
            "target": torch.stack([item.get("target", item.get("y")) for item in batch], dim=0),
            "meta": [dict(item.get("meta", {})) for item in batch],
        }
    if isinstance(first, (tuple, list)) and len(first) >= 2:
        import torch

        return {
            "input": torch.stack([item[0] for item in batch], dim=0),
            "target": torch.stack([item[1] for item in batch], dim=0),
            "meta": [dict(item[2]) if len(item) > 2 and isinstance(item[2], dict) else {} for item in batch],
        }
    raise TypeError(f"unsupported TrackNetV4 batch item: {type(first).__name__}")


def _batch_tensors(
    batch: Any,
    *,
    torch: Any,
    device: str,
    input_size: tuple[int, int],
    sidecar: PriorSidecar,
    prior_channels: int,
    prior_sigma: float,
) -> tuple[Any, Any, Any | None]:
    inputs = batch["input"].to(device=device, dtype=torch.float32)
    targets = batch["target"].to(device=device, dtype=torch.float32)
    if prior_channels <= 0:
        return inputs, targets, None
    metas = collated_metas(batch)
    prior_np = batch_prior_maps(metas, sidecar, input_size=input_size, channels=prior_channels, sigma=prior_sigma)
    prior = torch.from_numpy(prior_np).to(device=device, dtype=torch.float32)
    return inputs, targets, prior


def _warm_start(model: Any, checkpoint: Path | None, torch: Any, device: str) -> bool:
    if checkpoint is None:
        return False
    checkpoint_data = torch.load(str(checkpoint), map_location=device)
    state_dict = _state_dict(checkpoint_data)
    loaded_keys = _matching_base_key_count(model, state_dict)
    if loaded_keys == 0:
        raise ValueError(f"warm-start checkpoint has no TrackNetV2-compatible keys: {checkpoint}")
    result = model.load_v2_state_dict(state_dict, strict=False)
    print(
        f"warm_start_v2={checkpoint} loaded={loaded_keys} "
        f"missing={len(result.missing_keys)} unexpected={len(result.unexpected_keys)}"
    )
    return True


def _load_checkpoint(model: Any, checkpoint: Path | None, torch: Any, device: str) -> bool:
    if checkpoint is None:
        return False
    checkpoint_data = torch.load(str(checkpoint), map_location=device)
    state_dict = _state_dict(checkpoint_data)
    result = model.load_state_dict(state_dict, strict=False)
    print(
        f"checkpoint={checkpoint} loaded={len(state_dict)} "
        f"missing={len(result.missing_keys)} unexpected={len(result.unexpected_keys)}"
    )
    return True


def _state_dict(checkpoint_data: Any) -> dict[str, Any]:
    if isinstance(checkpoint_data, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            value = checkpoint_data.get(key)
            if isinstance(value, dict):
                return {str(k).removeprefix("module."): v for k, v in value.items()}
        if checkpoint_data and all(isinstance(key, str) for key in checkpoint_data):
            return {str(k).removeprefix("module."): v for k, v in checkpoint_data.items()}
    raise ValueError("checkpoint does not contain a model state dict")


def _matching_base_key_count(model: Any, state_dict: dict[str, Any]) -> int:
    base_keys = set(model.base.state_dict())
    count = 0
    for key in state_dict:
        normalized = str(key).removeprefix("module.").removeprefix("base.")
        if normalized in base_keys:
            count += 1
    return count


def _save_checkpoint(
    torch: Any,
    path: Path,
    model: Any,
    optimizer: Any,
    epoch: int,
    train_loss: float | None,
    metrics: dict[str, float],
    param_dict: dict[str, Any],
    history: list[dict[str, Any]],
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "metrics": metrics,
            "param_dict": param_dict,
            "history": history,
            "lineage": {
                "route": "tracknet_v4_like",
                "warm_start_checkpoint": param_dict.get("warm_start_checkpoint"),
                "fusion_type": param_dict.get("fusion_type"),
            },
        },
        str(path),
    )


def _resolve_device(torch: Any, configured: str) -> str:
    if configured == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if configured.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError(f"requested device is unavailable: {configured}")
    return configured


def _set_seed(torch: Any, seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ModuleNotFoundError:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _ramped_weight(target: float, *, epoch: int, warmup_epochs: int) -> float:
    if target <= 0:
        return 0.0
    if warmup_epochs <= 0:
        return float(target)
    return float(target) * min(1.0, max(0.0, epoch / float(warmup_epochs)))


def _is_test_split(value: str) -> bool:
    return value.strip().lower() in {"test", "final-test", "final_test"}


def _is_train_val_split(value: str) -> bool:
    return value.strip().lower() in {"train-val", "train_val", "val-from-train"}


def _format_epoch(epoch: int | str, train_loss: float | None, metrics: dict[str, float]) -> str:
    loss_part = "" if train_loss is None else f" train_loss={train_loss:.6f}"
    return (
        f"epoch={epoch}{loss_part} precision={metrics['precision']:.4f} recall={metrics['recall']:.4f} "
        f"f1={metrics['f1']:.4f} mae={metrics['mae']:.4f} rmse={metrics['rmse']:.4f} "
        f"gate={metrics.get('residual_gate', 0.0):.6f} residual={metrics.get('residual_mean_abs', 0.0):.6f}"
    )


def _write_metrics(output_dir: Path, metrics: dict[str, float], param_dict: dict[str, Any], *, duration_s: float) -> None:
    payload = {
        **metrics,
        "duration_s": duration_s,
        "route": "tracknet_v4_like",
        "param_dict": param_dict,
    }
    output_dir.joinpath("metrics.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_manifest(
    output_dir: Path,
    *,
    args: argparse.Namespace,
    train_windows: int,
    val_windows: int,
    final_test_windows: int,
    excluded_window_counts: dict[str, int],
    param_dict: dict[str, Any],
) -> None:
    payload = {
        "route": "tracknet_v4_like",
        "command": list(sys.argv),
        "data_root": str(args.data_root),
        "output_dir": str(output_dir),
        "train_windows": train_windows,
        "val_windows": val_windows,
        "final_test_windows": final_test_windows,
        "final_test_limit_windows": _limit_or_none(args.final_test_limit_windows),
        "excluded_videos": [str(path) for path in args.exclude_video],
        "excluded_window_counts": excluded_window_counts,
        "seed": args.seed,
        "checkpoint_lineage": {
            "warm_start_checkpoint": param_dict.get("warm_start_checkpoint"),
            "warm_start": param_dict.get("warm_start"),
            "fusion_type": param_dict.get("fusion_type"),
        },
        "entrypoint_note": param_dict["entrypoint_note"],
    }
    output_dir.joinpath("manifest.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from badminton_platform.training.tracknet_data import parse_input_size
from badminton_platform.training.tracknet_train import TrackNetTrainConfig, evaluate_checkpoint, run_training


def main() -> int:
    parser = argparse.ArgumentParser(description="Train/evaluate one TrackNet route with shared data and metrics.")
    parser.add_argument("--route", choices=["tracknet_v2", "tracknet_v3", "tracknet_v4_like"], required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true", help="Allow writing into a non-empty output directory.")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--input-size", default="128x72")
    parser.add_argument("--sigma", type=float, default=2.5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--tolerance", type=float, default=5.0)
    parser.add_argument("--thresholds", default="0.2,0.3,0.4,0.5,0.6,0.7")
    parser.add_argument("--tolerances", default="5,10,20")
    parser.add_argument("--limit-train-windows", type=int, default=16)
    parser.add_argument("--limit-eval-windows", type=int, default=16)
    parser.add_argument("--train-splits", default="Professional,Amateur")
    parser.add_argument("--eval-splits", default="train-val", help="Validation split for best/early-stop; default is train-val, not Test.")
    parser.add_argument("--final-test", default="Test", help="Held-out final test split; empty disables final-test evaluation.")
    parser.add_argument("--sliding-step", type=int, default=None)
    parser.add_argument("--eval-sliding-step", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--bg-mode", default="")
    parser.add_argument("--motion-channels", type=int, default=16)
    parser.add_argument("--warm-start-v2-checkpoint", type=Path, default=None)
    parser.add_argument("--freeze-base-epochs", type=int, default=0)
    parser.add_argument("--freeze-encoder-epochs", type=int, default=None)
    parser.add_argument("--freeze-bn", action="store_true", default=None)
    parser.add_argument("--unsafe-warm-start", action="store_true", help="Disable V2 warm-start safety defaults.")
    parser.add_argument("--backbone-lr", type=float, default=None)
    parser.add_argument("--head-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--early-stop-patience", type=int, default=0)
    parser.add_argument("--loss", default="weighted_bce_logits")
    parser.add_argument("--positive-weight", type=float, default=50.0)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--smoke-overfit", action="store_true")
    parser.add_argument("--min-smoke-f1", type=float, default=0.1)
    parser.add_argument("--eval-checkpoint", type=Path, default=None)
    args = parser.parse_args()

    output_dir = _resolve_output_dir(args.output_dir, args.route, args.overwrite)
    if args.route == "tracknet_v2" and args.warm_start_v2_checkpoint is None:
        default_v2 = PROJECT_ROOT / "models" / "tracknet_v2" / "best_model.pth"
        if default_v2.exists():
            args.warm_start_v2_checkpoint = default_v2
    if args.route == "tracknet_v2" and args.bg_mode:
        raise ValueError("TrackNetV2 route only supports empty --bg-mode")
    lr, backbone_lr, head_lr, freeze_bn, freeze_encoder_epochs = _safe_v2_defaults(args)
    seq_len = args.seq_len if args.seq_len is not None else (8 if args.route == "tracknet_v3" else 3)
    if args.route == "tracknet_v4_like":
        seq_len = 3
    config = TrackNetTrainConfig(
        route=args.route,
        data_root=args.data_root,
        output_dir=output_dir,
        train_splits=_split_names(args.train_splits),
        eval_splits=_split_names(args.eval_splits),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=lr,
        device=_resolve_device(args.device),
        input_size=parse_input_size(args.input_size),
        sigma=args.sigma,
        threshold=args.threshold,
        tolerance_px=args.tolerance,
        limit_train_windows=_limit(args.limit_train_windows),
        limit_eval_windows=_limit(args.limit_eval_windows),
        seq_len=seq_len,
        bg_mode=args.bg_mode,
        motion_channels=args.motion_channels,
        warm_start_v2_checkpoint=args.warm_start_v2_checkpoint,
        freeze_base_epochs=args.freeze_base_epochs,
        sliding_step=args.sliding_step,
        eval_sliding_step=args.eval_sliding_step,
        thresholds=_float_csv(args.thresholds),
        tolerances=_float_csv(args.tolerances),
        loss_name=args.loss,
        positive_weight=args.positive_weight,
        focal_gamma=args.focal_gamma,
        weight_decay=args.weight_decay,
        backbone_lr=backbone_lr,
        head_lr=head_lr,
        freeze_bn=freeze_bn,
        freeze_encoder_epochs=freeze_encoder_epochs,
        gradient_clip_norm=args.gradient_clip_norm,
        early_stop_patience=args.early_stop_patience,
        seed=args.seed,
        num_workers=args.num_workers,
        run_command=tuple(sys.argv),
        smoke_overfit=args.smoke_overfit,
        min_smoke_f1=args.min_smoke_f1,
        final_test_splits=_split_names(args.final_test),
        guard_threshold=0.5,
        guard_tolerance_px=10.0,
    )
    if args.eval_checkpoint is not None:
        metrics = evaluate_checkpoint(config, args.eval_checkpoint)
    else:
        metrics = run_training(config)
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


def _split_names(value: str) -> tuple[str, ...]:
    names: list[str] = []
    for part in value.split(","):
        stripped = part.strip()
        lowered = stripped.lower()
        if not stripped:
            continue
        if lowered == "train":
            names.extend(["Professional", "Amateur"])
        elif lowered in {"test", "final-test", "final_test"}:
            names.append("Test")
        elif lowered in {"val", "valid", "validation", "train-val", "train_val", "val-from-train"}:
            names.append("train-val")
        else:
            names.append(stripped)
    return tuple(names)


def _limit(value: int) -> int | None:
    return None if value <= 0 else value


def _float_csv(value: str) -> tuple[float, ...]:
    return tuple(float(part.strip()) for part in value.split(",") if part.strip())


def _resolve_device(configured: str) -> str:
    import torch

    if configured == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if configured.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError(f"requested device is unavailable: {configured}")
    return configured


def _resolve_output_dir(configured: Path | None, route: str, overwrite: bool) -> Path:
    if configured is None:
        base = PROJECT_ROOT / "models" / "experiments" / route
        for _attempt in range(100):
            run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{uuid4().hex[:8]}"
            candidate = base / run_id
            if not candidate.exists():
                return candidate
        raise RuntimeError(f"could not allocate a unique output directory under {base}")
    if configured.exists() and any(configured.iterdir()) and not overwrite:
        raise FileExistsError(f"output directory is non-empty; pass --overwrite to reuse it: {configured}")
    return configured


def _safe_v2_defaults(args: argparse.Namespace) -> tuple[float, float | None, float | None, bool, int]:
    lr = args.lr if args.lr is not None else 1e-4
    backbone_lr = args.backbone_lr
    head_lr = args.head_lr
    freeze_bn = bool(args.freeze_bn) if args.freeze_bn is not None else False
    freeze_encoder_epochs = args.freeze_encoder_epochs if args.freeze_encoder_epochs is not None else 0
    if args.route == "tracknet_v2" and args.warm_start_v2_checkpoint is not None and not args.unsafe_warm_start:
        lr = args.lr if args.lr is not None else 1e-5
        backbone_lr = min(backbone_lr if backbone_lr is not None else 1e-6, 1e-6)
        head_lr = min(head_lr if head_lr is not None else 1e-5, 3e-5)
        freeze_bn = True if args.freeze_bn is None else bool(args.freeze_bn)
        freeze_encoder_epochs = max(1, freeze_encoder_epochs)
    return lr, backbone_lr, head_lr, freeze_bn, freeze_encoder_epochs


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import sys
import time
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

from badminton_platform.models.tracknet_v3 import InpaintNet
from badminton_platform.training.tracknet_v3_data import TrackNetV3InpaintDataset
from badminton_platform.training.tracknet_v3_train import append_jsonl, inpaint_loss, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TrackNetV3 InpaintNet on masked GT coordinates.")
    parser.add_argument(
        "--mode",
        type=str,
        default="gt-mask-only",
        choices=["gt-mask-only"],
        help="Only GT masked-coordinate training is supported here; TrackNet-predicted two-stage data is not claimed by this CLI.",
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--limit-windows", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--sliding-step", type=int, default=1)
    parser.add_argument("--mask-ratio", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train-split", type=str, default="train")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


def resolve_device(configured: str) -> torch.device:
    if torch is None:
        raise ImportError("PyTorch is required to train TrackNetV3 InpaintNet")
    if configured == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if configured.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError(f"requested CUDA device is unavailable: {configured}")
    return torch.device(configured)


def collate_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    if torch is None:
        raise ImportError("PyTorch is required to collate InpaintNet batches")
    return {
        "input": torch.stack([item["input"] for item in batch], dim=0),
        "mask": torch.stack([item["mask"] for item in batch], dim=0),
        "target": torch.stack([item["target"] for item in batch], dim=0),
        "visible": torch.stack([item["visible"] for item in batch], dim=0),
        "meta": [item["meta"] for item in batch],
    }


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> tuple[float, dict[str, float]]:
    training = optimizer is not None
    model.train(training)
    losses: list[float] = []
    inpaint_mae: list[float] = []
    linear_mae: list[float] = []
    for batch in loader:
        coords = batch["input"].float().to(device)
        mask = batch["mask"].float().to(device)
        target = batch["target"].float().to(device)
        visible = batch["visible"].float().to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        prediction = model(coords, mask)
        loss = inpaint_loss(prediction, target, mask, visible)
        if training:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        losses.append(float(loss.detach().cpu()))
        with torch.no_grad():
            valid = (mask * visible).bool().expand_as(target)
            if valid.any():
                inpaint_mae.append(float(torch.abs(prediction - target)[valid].mean().detach().cpu()))
                linear = linear_interpolate(coords, mask, visible)
                linear_mae.append(float(torch.abs(linear - target)[valid].mean().detach().cpu()))
    metrics = {
        "inpaint_masked_mae": sum(inpaint_mae) / max(1, len(inpaint_mae)),
        "linear_masked_mae": sum(linear_mae) / max(1, len(linear_mae)),
    }
    return sum(losses) / max(1, len(losses)), metrics


def linear_interpolate(coords: torch.Tensor, mask: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
    output = coords.detach().clone()
    batch_size, seq_len, _ = output.shape
    for batch_index in range(batch_size):
        known = ((1.0 - mask[batch_index, :, 0]) * visible[batch_index, :, 0]).bool()
        known_indices = torch.nonzero(known, as_tuple=False).flatten()
        if known_indices.numel() == 0:
            continue
        for index in range(seq_len):
            if mask[batch_index, index, 0] <= 0:
                continue
            before = known_indices[known_indices < index]
            after = known_indices[known_indices > index]
            if before.numel() and after.numel():
                left = int(before[-1])
                right = int(after[0])
                ratio = float(index - left) / float(right - left)
                output[batch_index, index] = output[batch_index, left] * (1.0 - ratio) + output[batch_index, right] * ratio
            elif before.numel():
                output[batch_index, index] = output[batch_index, int(before[-1])]
            elif after.numel():
                output[batch_index, index] = output[batch_index, int(after[0])]
    return output


def main() -> int:
    args = parse_args()
    if torch is None or DataLoader is None:
        raise ImportError("PyTorch is required to train TrackNetV3 InpaintNet")
    if args.mode != "gt-mask-only":
        raise ValueError("only --mode gt-mask-only is implemented")
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = TrackNetV3InpaintDataset(
        args.data_root,
        split=args.train_split,
        seq_len=args.seq_len,
        sliding_step=args.sliding_step,
        mask_ratio=args.mask_ratio,
        limit_windows=args.limit_windows,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_batch,
    )
    model = InpaintNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    params = {
        "model_name": "InpaintNet",
        "seq_len": args.seq_len,
        "inpaintnet_seq_len": args.seq_len,
        "mode": args.mode,
        "sliding_step": args.sliding_step,
        "mask_ratio": args.mask_ratio,
        "lr": args.lr,
        "data_root": str(args.data_root),
        "train_split": args.train_split,
    }
    write_json(args.output_dir / "config.json", {"param_dict": params, "windows": len(dataset), "batch_size": args.batch_size})
    print(f"windows={len(dataset)} device={device}")
    best_loss = float("inf")
    for epoch in range(args.epochs):
        started = time.time()
        loss, metrics = run_epoch(model, loader, device=device, optimizer=optimizer)
        record = {"epoch": epoch, "train_loss": loss, "seconds": time.time() - started, **metrics}
        append_jsonl(args.output_dir / "history.jsonl", record)
        write_json(args.output_dir / "metrics.json", record)
        ckpt = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "param_dict": params, "history": record}
        torch.save(ckpt, args.output_dir / "InpaintNet_last.pt")
        if loss <= best_loss:
            best_loss = loss
            torch.save(ckpt, args.output_dir / "InpaintNet_best.pt")
        print(record)
    if args.epochs == 0:
        torch.save({"model": model.state_dict(), "param_dict": params}, args.output_dir / "InpaintNet_init.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

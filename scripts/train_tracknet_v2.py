from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from badminton_platform.models.tracknet_v2 import TrackNetV2
from badminton_platform.training.tracknet_data import TrackNetV2WindowDataset, collate_tracknet_windows, parse_input_size


def main() -> int:
    parser = argparse.ArgumentParser(description="Train internal TrackNetV2 on TrackNetV2 CSV+video data.")
    parser.add_argument("--data-root", type=Path, required=True, help="Root containing Professional/Amateur/Test.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "models" / "experiments" / "tracknet_v2")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--limit-windows", type=int, default=8, help="Small default keeps smoke runs short; <=0 means all.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--input-size", default="128x72", help="WIDTHxHEIGHT, divisible by 8.")
    parser.add_argument("--sigma", type=float, default=2.5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--split", default="train", help="train, test, all, or comma-separated dataset dirs.")
    args = parser.parse_args()

    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    import torch
    from torch.utils.data import DataLoader

    input_size = parse_input_size(args.input_size)
    limit_windows = None if args.limit_windows <= 0 else args.limit_windows
    device = resolve_device(args.device)

    train_dataset = TrackNetV2WindowDataset(
        args.data_root,
        split=args.split,
        input_size=input_size,
        sigma=args.sigma,
        limit_windows=limit_windows,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_tracknet_windows,
    )

    model = TrackNetV2().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = torch.nn.BCELoss()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    param_dict = {
        "model": "TrackNetV2",
        "data_root": str(args.data_root),
        "split": args.split,
        "input_size": list(input_size),
        "sigma": args.sigma,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "limit_windows": limit_windows,
    }
    best_loss = float("inf")
    history: list[dict[str, Any]] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for frames, targets, _meta in train_loader:
            frames = frames.to(device=device, dtype=torch.float32)
            targets = targets.to(device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(frames)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * frames.shape[0]
        train_loss = total_loss / len(train_dataset)
        record = {"epoch": epoch, "train_loss": train_loss}
        history.append(record)
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "param_dict": param_dict,
            "metrics": record,
            "history": history,
        }
        latest_path = args.output_dir / "latest.pt"
        torch.save(checkpoint, latest_path)
        if train_loss < best_loss:
            best_loss = train_loss
            torch.save(checkpoint, args.output_dir / "best.pt")
        print(f"epoch={epoch} train_loss={train_loss:.6f} latest={latest_path}")

    (args.output_dir / "params.json").write_text(json.dumps(param_dict, indent=2), encoding="utf-8")
    print(f"best={args.output_dir / 'best.pt'} latest={args.output_dir / 'latest.pt'}")
    return 0


def resolve_device(configured: str) -> str:
    import torch

    if configured == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if configured.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError(f"requested device is unavailable: {configured}")
    return configured


if __name__ == "__main__":
    raise SystemExit(main())

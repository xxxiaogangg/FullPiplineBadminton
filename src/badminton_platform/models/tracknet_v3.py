from __future__ import annotations

from typing import Any

try:
    import torch
    import torch.nn as nn

    _TORCH_AVAILABLE = True
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False

    class _MissingModule:
        pass

    class _MissingNN:
        Module = _MissingModule

    nn = _MissingNN()  # type: ignore[assignment]


VALID_BG_MODES = {"", "subtract", "subtract_concat", "concat"}


def _require_torch() -> None:
    if not _TORCH_AVAILABLE:
        raise ImportError("TrackNetV3 requires PyTorch")


class Conv2DBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        _require_torch()
        super().__init__()
        self.conv = nn.Conv2d(in_dim, out_dim, kernel_size=3, padding="same", bias=False)
        self.bn = nn.BatchNorm2d(out_dim)
        self.relu = nn.ReLU()

    def forward(self, x: Any) -> Any:
        return self.relu(self.bn(self.conv(x)))


class Double2DConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        _require_torch()
        super().__init__()
        self.conv_1 = Conv2DBlock(in_dim, out_dim)
        self.conv_2 = Conv2DBlock(out_dim, out_dim)

    def forward(self, x: Any) -> Any:
        return self.conv_2(self.conv_1(x))


class Triple2DConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        _require_torch()
        super().__init__()
        self.conv_1 = Conv2DBlock(in_dim, out_dim)
        self.conv_2 = Conv2DBlock(out_dim, out_dim)
        self.conv_3 = Conv2DBlock(out_dim, out_dim)

    def forward(self, x: Any) -> Any:
        return self.conv_3(self.conv_2(self.conv_1(x)))


class TrackNet(nn.Module):
    def __init__(self, in_dim: int | None = None, out_dim: int | None = None, *, seq_len: int = 8, bg_mode: str = ""):
        _require_torch()
        super().__init__()
        in_channels = tracknet_input_channels(seq_len, bg_mode) if in_dim is None else in_dim
        out_channels = seq_len if out_dim is None else out_dim
        self.down_block_1 = Double2DConv(in_channels, 64)
        self.down_block_2 = Double2DConv(64, 128)
        self.down_block_3 = Triple2DConv(128, 256)
        self.bottleneck = Triple2DConv(256, 512)
        self.up_block_1 = Triple2DConv(768, 256)
        self.up_block_2 = Double2DConv(384, 128)
        self.up_block_3 = Double2DConv(192, 64)
        self.predictor = nn.Conv2d(64, out_channels, (1, 1))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Any, *, return_logits: bool = False) -> Any:
        x1 = self.down_block_1(x)
        x = nn.MaxPool2d((2, 2), stride=(2, 2))(x1)
        x2 = self.down_block_2(x)
        x = nn.MaxPool2d((2, 2), stride=(2, 2))(x2)
        x3 = self.down_block_3(x)
        x = nn.MaxPool2d((2, 2), stride=(2, 2))(x3)
        x = self.bottleneck(x)
        x = torch.cat([nn.Upsample(scale_factor=2)(x), x3], dim=1)
        x = self.up_block_1(x)
        x = torch.cat([nn.Upsample(scale_factor=2)(x), x2], dim=1)
        x = self.up_block_2(x)
        x = torch.cat([nn.Upsample(scale_factor=2)(x), x1], dim=1)
        x = self.up_block_3(x)
        logits = self.predictor(x)
        return logits if return_logits else self.sigmoid(logits)


class Conv1DBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        _require_torch()
        super().__init__()
        self.conv = nn.Conv1d(in_dim, out_dim, kernel_size=3, padding="same", bias=True)
        self.relu = nn.LeakyReLU()

    def forward(self, x: Any) -> Any:
        return self.relu(self.conv(x))


class Double1DConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        _require_torch()
        super().__init__()
        self.conv_1 = Conv1DBlock(in_dim, out_dim)
        self.conv_2 = Conv1DBlock(out_dim, out_dim)

    def forward(self, x: Any) -> Any:
        return self.conv_2(self.conv_1(x))


class InpaintNet(nn.Module):
    def __init__(self):
        _require_torch()
        super().__init__()
        self.down_1 = Conv1DBlock(3, 32)
        self.down_2 = Conv1DBlock(32, 64)
        self.down_3 = Conv1DBlock(64, 128)
        self.buttleneck = Double1DConv(128, 256)
        self.up_1 = Conv1DBlock(384, 128)
        self.up_2 = Conv1DBlock(192, 64)
        self.up_3 = Conv1DBlock(96, 32)
        self.predictor = nn.Conv1d(32, 2, 3, padding="same")
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Any, m: Any) -> Any:
        x = torch.cat([x, m], dim=2)
        x = x.permute(0, 2, 1)
        x1 = self.down_1(x)
        x2 = self.down_2(x1)
        x3 = self.down_3(x2)
        x = self.buttleneck(x3)
        x = torch.cat([x, x3], dim=1)
        x = self.up_1(x)
        x = torch.cat([x, x2], dim=1)
        x = self.up_2(x)
        x = torch.cat([x, x1], dim=1)
        x = self.up_3(x)
        x = self.predictor(x)
        return self.sigmoid(x).permute(0, 2, 1)


def tracknet_input_channels(seq_len: int, bg_mode: str) -> int:
    if bg_mode not in VALID_BG_MODES:
        raise ValueError(f"invalid TrackNetV3 bg_mode: {bg_mode}")
    if bg_mode == "subtract":
        return seq_len
    if bg_mode == "subtract_concat":
        return seq_len * 4
    if bg_mode == "concat":
        return (seq_len + 1) * 3
    return seq_len * 3

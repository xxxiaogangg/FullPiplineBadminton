from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

try:
    import torch
    from torch import Tensor, nn

    _TORCH_AVAILABLE = True
except ModuleNotFoundError:  # pragma: no cover - exercised in environments without torch
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[misc,assignment]
    _TORCH_AVAILABLE = False

    class _MissingModule:
        pass

    class _MissingNN:
        Module = _MissingModule

    nn = _MissingNN()  # type: ignore[assignment]


def _require_torch() -> None:
    if not _TORCH_AVAILABLE:
        raise ImportError("TrackNetV4Like requires PyTorch; install torch to instantiate or run the model")


class Conv(nn.Module):
    """TrackNetV2-compatible conv block: conv -> relu -> batch norm."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple[int, int] = (3, 3), act: bool = True):
        _require_torch()
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding="same")
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU() if act else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv(x)
        x = self.relu(x)
        return self.bn(x)


class TrackNetV2Base(nn.Module):
    """PyTorch TrackNetV2 backbone/head with optional final feature return."""

    def __init__(self):
        _require_torch()
        super().__init__()
        self.conv1 = Conv(9, 64)
        self.conv2 = Conv(64, 64)
        self.max_pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv3 = Conv(64, 128)
        self.conv4 = Conv(128, 128)
        self.max_pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv5 = Conv(128, 256)
        self.conv6 = Conv(256, 256)
        self.conv7 = Conv(256, 256)
        self.max_pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv8 = Conv(256, 512)
        self.conv9 = Conv(512, 512)
        self.conv10 = Conv(512, 512)

        self.up_sample1 = nn.UpsamplingBilinear2d(scale_factor=2)
        self.conv11 = Conv(768, 256)
        self.conv12 = Conv(256, 256)
        self.conv13 = Conv(256, 256)

        self.up_sample2 = nn.UpsamplingBilinear2d(scale_factor=2)
        self.conv14 = Conv(384, 128)
        self.conv15 = Conv(128, 128)

        self.up_sample3 = nn.UpsamplingBilinear2d(scale_factor=2)
        self.conv16 = Conv(192, 64)
        self.conv17 = Conv(64, 64)
        self.conv18 = nn.Conv2d(64, 3, kernel_size=(1, 1), padding="same")

    def forward(self, x: Tensor, *, return_features: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        x = self.conv1(x)
        x1 = self.conv2(x)
        x = self.max_pool1(x1)

        x = self.conv3(x)
        x2 = self.conv4(x)
        x = self.max_pool2(x2)

        x = self.conv5(x)
        x = self.conv6(x)
        x3 = self.conv7(x)
        x = self.max_pool3(x3)

        x = self.conv8(x)
        x = self.conv9(x)
        x = self.conv10(x)

        x = self.up_sample1(x)
        x = torch.cat((x, x3), dim=1)
        x = self.conv11(x)
        x = self.conv12(x)
        x = self.conv13(x)

        x = self.up_sample2(x)
        x = torch.cat((x, x2), dim=1)
        x = self.conv14(x)
        x = self.conv15(x)

        x = self.up_sample3(x)
        x = torch.cat((x, x1), dim=1)
        x = self.conv16(x)
        feature = self.conv17(x)
        logits = self.conv18(feature)
        if return_features:
            return logits, feature
        return logits


class MotionAttention(nn.Module):
    """Lightweight motion encoder built from frame differences."""

    def __init__(self, channels: int = 16):
        _require_torch()
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(6, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.attention = nn.Conv2d(channels, 3, kernel_size=1)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if x.ndim != 4 or x.shape[1] != 9:
            raise ValueError(f"TrackNetV4Like expects Bx9xHxW input, got {tuple(x.shape)}")
        f0, f1, f2 = torch.chunk(x, 3, dim=1)
        motion = torch.cat((torch.abs(f1 - f0), torch.abs(f2 - f1)), dim=1)
        features = self.encoder(motion)
        logits = self.attention(features)
        attention = torch.sigmoid(logits)
        return attention, features, logits


class TrackNetV4Like(nn.Module):
    """TrackNetV4-like PyTorch model with V2-compatible base initialization.

    The residual gate is zero-initialized, so the initial forward pass is
    exactly the TrackNetV2 base output when the base weights are loaded while
    still allowing the residual branch to receive a gate gradient.
    """

    def __init__(
        self,
        motion_channels: int = 16,
        *,
        fusion_type: str = "residual",
        prior_channels: int = 0,
    ):
        _require_torch()
        super().__init__()
        if fusion_type != "residual":
            raise ValueError("only fusion_type='residual' is implemented; type_a/type_b are reserved placeholders")
        if prior_channels < 0:
            raise ValueError("prior_channels must be non-negative")
        self.motion_channels = motion_channels
        self.fusion_type = fusion_type
        self.prior_channels = prior_channels
        self.base = TrackNetV2Base()
        self.motion = MotionAttention(channels=motion_channels)
        fusion_in_channels = 3 + 64 + 3 + motion_channels + prior_channels
        self.fusion = nn.Sequential(
            nn.Conv2d(fusion_in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, kernel_size=1),
        )
        self.residual_gate = nn.Parameter(torch.zeros(1))
        self.reset_fusion_to_identity()

    def reset_fusion_to_identity(self) -> None:
        last = self.fusion[-1]
        if not isinstance(last, nn.Conv2d):
            raise TypeError("fusion tail must be Conv2d")
        nn.init.kaiming_normal_(last.weight, nonlinearity="linear")
        nn.init.zeros_(last.bias)
        nn.init.zeros_(self.residual_gate)

    def freeze_base(self, *, frozen: bool = True, eval_bn: bool = True) -> None:
        for parameter in self.base.parameters():
            parameter.requires_grad = not frozen
        if frozen and eval_bn:
            self.base.eval()

    def train(self, mode: bool = True) -> "TrackNetV4Like":
        super().train(mode)
        if mode and not any(parameter.requires_grad for parameter in self.base.parameters()):
            self.base.eval()
        return self

    def forward(
        self,
        x: Tensor,
        *,
        prior_map: Tensor | None = None,
        return_logits: bool = False,
        return_aux: bool = False,
    ) -> Tensor | dict[str, Tensor]:
        base_logits, base_feature = self.base(x, return_features=True)
        motion_attention, motion_feature, motion_attention_logits = self.motion(x)
        prior = self._prior_map_or_zeros(x, prior_map)
        fusion_inputs = [base_logits, base_feature, motion_attention, motion_feature]
        if prior is not None:
            fusion_inputs.append(prior)
        raw_residual = self.fusion(torch.cat(fusion_inputs, dim=1))
        gate = self.residual_gate.view(1, 1, 1, 1)
        residual = gate * raw_residual
        fused_logits = base_logits + residual
        output = fused_logits if return_logits else torch.sigmoid(fused_logits)
        if return_aux:
            return {
                "output": output,
                "logits": fused_logits,
                "base_logits": base_logits,
                "motion_attention": motion_attention,
                "motion_attention_logits": motion_attention_logits,
                "motion_feature": motion_feature,
                "raw_residual": raw_residual,
                "residual": residual,
                "residual_gate": self.residual_gate.detach().reshape(1),
                "prior_map": prior if prior is not None else x.new_zeros((x.shape[0], 0, x.shape[2], x.shape[3])),
            }
        return output

    def _prior_map_or_zeros(self, x: Tensor, prior_map: Tensor | None) -> Tensor | None:
        if self.prior_channels == 0:
            return None
        if prior_map is None:
            return x.new_zeros((x.shape[0], self.prior_channels, x.shape[2], x.shape[3]))
        if prior_map.ndim != 4:
            raise ValueError(f"prior_map must be BxCxHxW, got {tuple(prior_map.shape)}")
        if prior_map.shape[1] != self.prior_channels:
            raise ValueError(f"expected {self.prior_channels} prior channels, got {prior_map.shape[1]}")
        if prior_map.shape[0] != x.shape[0] or prior_map.shape[2:] != x.shape[2:]:
            raise ValueError(f"prior_map shape {tuple(prior_map.shape)} is incompatible with input {tuple(x.shape)}")
        return prior_map.to(device=x.device, dtype=x.dtype)

    def load_v2_state_dict(self, state_dict: Mapping[str, Any], *, strict: bool = False) -> nn.modules.module._IncompatibleKeys:
        """Load a TrackNetV2 state dict into the base network only.

        Keys may be plain V2 keys (``conv1.conv.weight``), DataParallel keys
        (``module.conv1.conv.weight``), or already-prefixed base keys.
        """

        cleaned: dict[str, Any] = {}
        for key, value in state_dict.items():
            normalized = key.removeprefix("module.")
            normalized = normalized.removeprefix("base.")
            if normalized in self.base.state_dict():
                cleaned[normalized] = value
        return self.base.load_state_dict(cleaned, strict=strict)


@dataclass(frozen=True)
class TrackNetFrameLabel:
    frame_index: int
    visible: bool
    x: float | None
    y: float | None


@dataclass(frozen=True)
class TrackNetWindow:
    split: str
    video_path: Path | None
    csv_path: Path
    frame_indices: tuple[int, int, int]
    labels: tuple[TrackNetFrameLabel, TrackNetFrameLabel, TrackNetFrameLabel]


def gaussian_heatmap(
    height: int,
    width: int,
    x: float | None,
    y: float | None,
    *,
    sigma: float = 2.5,
    visible: bool = True,
) -> np.ndarray:
    if height <= 0 or width <= 0:
        raise ValueError("heatmap dimensions must be positive")
    heatmap = np.zeros((height, width), dtype=np.float32)
    if not visible or x is None or y is None:
        return heatmap
    if x < 0 or y < 0 or x >= width or y >= height:
        return heatmap
    yy, xx = np.mgrid[0:height, 0:width]
    heatmap = np.exp(-((xx - float(x)) ** 2 + (yy - float(y)) ** 2) / (2.0 * sigma**2))
    return heatmap.astype(np.float32)


def window_heatmaps(labels: Iterable[TrackNetFrameLabel], *, height: int, width: int, sigma: float = 2.5) -> np.ndarray:
    maps = [
        gaussian_heatmap(height, width, label.x, label.y, sigma=sigma, visible=label.visible)
        for label in labels
    ]
    if len(maps) != 3:
        raise ValueError("TrackNet windows require exactly 3 labels")
    return np.stack(maps, axis=0)


def scan_tracknet_v2_dataset(root: Path | str, *, splits: Iterable[str] = ("Professional", "Amateur", "Test")) -> list[TrackNetWindow]:
    root_path = Path(root)
    windows: list[TrackNetWindow] = []
    for split in splits:
        split_dir = root_path / split
        if not split_dir.exists():
            continue
        for csv_path in sorted(split_dir.rglob("*.csv")):
            labels = parse_tracknet_csv(csv_path)
            video_path = _nearby_video(csv_path)
            for index in range(0, max(0, len(labels) - 2), 3):
                window_labels = tuple(labels[index : index + 3])
                if len(window_labels) == 3:
                    windows.append(
                        TrackNetWindow(
                            split=split,
                            video_path=video_path,
                            csv_path=csv_path,
                            frame_indices=tuple(label.frame_index for label in window_labels),
                            labels=window_labels,
                        )
                    )
    return windows


def parse_tracknet_csv(csv_path: Path | str) -> list[TrackNetFrameLabel]:
    path = Path(csv_path)
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        sample = handle.read(2048)
        handle.seek(0)
        has_header = csv.Sniffer().has_header(sample) if sample.strip() else False
        if has_header:
            return [_label_from_mapping(row, row_number) for row_number, row in enumerate(csv.DictReader(handle), start=2)]
        return [_label_from_sequence(row, row_number) for row_number, row in enumerate(csv.reader(handle), start=1)]


def _label_from_mapping(row: Mapping[str, str], row_number: int) -> TrackNetFrameLabel:
    lowered = {key.strip().lower(): value for key, value in row.items() if key is not None}
    frame = _int_field(lowered, ("frame", "frame_index", "frame_id", "id"), row_number, default=row_number - 2)
    visibility = _bool_field(lowered, ("visibility", "visible", "vis", "status"), default=True)
    x = _float_field(lowered, ("x", "x-coordinate", "x_coordinate", "ball_x", "cx"))
    y = _float_field(lowered, ("y", "y-coordinate", "y_coordinate", "ball_y", "cy"))
    if x is None or y is None:
        visibility = False
    return TrackNetFrameLabel(frame_index=frame, visible=visibility, x=x, y=y)


def _label_from_sequence(row: list[str], row_number: int) -> TrackNetFrameLabel:
    if len(row) < 4:
        raise ValueError(f"{row_number}: expected at least 4 CSV columns for frame, visibility, x, y")
    frame = int(float(row[0]))
    visible = _parse_bool(row[1])
    x = _parse_optional_float(row[2])
    y = _parse_optional_float(row[3])
    if x is None or y is None:
        visible = False
    return TrackNetFrameLabel(frame_index=frame, visible=visible, x=x, y=y)


def _nearby_video(csv_path: Path) -> Path | None:
    stems = [csv_path.with_suffix(suffix) for suffix in (".mp4", ".avi", ".mov", ".mkv")]
    stems.extend(sorted(csv_path.parent.glob("*.mp4")))
    for candidate in stems:
        if candidate.exists():
            return candidate
    return None


def _int_field(row: Mapping[str, str], names: tuple[str, ...], row_number: int, *, default: int) -> int:
    for name in names:
        value = row.get(name)
        if value not in (None, ""):
            return int(float(value))
    return default


def _bool_field(row: Mapping[str, str], names: tuple[str, ...], *, default: bool) -> bool:
    for name in names:
        value = row.get(name)
        if value not in (None, ""):
            return _parse_bool(value)
    return default


def _float_field(row: Mapping[str, str], names: tuple[str, ...]) -> float | None:
    for name in names:
        value = row.get(name)
        parsed = _parse_optional_float(value)
        if parsed is not None:
            return parsed
    return None


def _parse_optional_float(value: str | None) -> float | None:
    if value is None:
        return None
    stripped = value.strip()
    if stripped == "":
        return None
    parsed = float(stripped)
    if math.isnan(parsed) or parsed < 0:
        return None
    return parsed


def _parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "visible", "v"}:
        return True
    if normalized in {"0", "false", "no", "none", "nan", "invisible", "i"}:
        return False
    return bool(int(float(normalized)))

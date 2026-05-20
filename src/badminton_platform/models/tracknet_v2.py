from __future__ import annotations

from typing import Any

try:
    import torch
    from torch import Tensor, nn

    _TORCH_AVAILABLE = True
except ModuleNotFoundError:  # pragma: no cover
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
        raise ImportError("TrackNetV2 requires PyTorch")


class Conv(nn.Module):
    """TrackNetV2 conv block: conv -> relu -> batch norm."""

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


class TrackNetV2Backbone(nn.Module):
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

    def forward(self, x: Tensor) -> Tensor:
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
        x = self.conv17(x)
        return self.conv18(x)


class TrackNetV2(nn.Module):
    def __init__(self):
        _require_torch()
        super().__init__()
        self.backbone = TrackNetV2Backbone()

    def forward(self, x: Tensor, *, return_logits: bool = False) -> Tensor:
        logits = self.backbone(x)
        return logits if return_logits else torch.sigmoid(logits)


def strip_module_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    return {key.removeprefix("module.").removeprefix("backbone."): value for key, value in state_dict.items()}


def load_tracknet_v2_state_dict(model: TrackNetV2, state_dict: dict[str, Any], *, strict: bool = False) -> Any:
    if isinstance(state_dict, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            value = state_dict.get(key)
            if isinstance(value, dict):
                state_dict = value
                break
    cleaned = strip_module_prefix(state_dict)
    if all(key in model.backbone.state_dict() for key in cleaned):
        return model.backbone.load_state_dict(cleaned, strict=strict)
    return model.load_state_dict({key.removeprefix("module."): value for key, value in state_dict.items()}, strict=strict)

from __future__ import annotations

from typing import Any


VALID_LOSSES = {"weighted_bce", "weighted_bce_logits", "focal_bce", "focal_bce_logits", "mse"}


def heatmap_loss(
    torch: Any,
    outputs: Any,
    targets: Any,
    *,
    loss_name: str = "weighted_bce_logits",
    positive_weight: float = 50.0,
    focal_gamma: float = 2.0,
    from_logits: bool = False,
) -> Any:
    """Heatmap loss for soft Gaussian labels.

    The weighting is continuous in ``targets`` and does not depend on
    ``target == 1.0``, so wider Gaussian labels remain meaningful.
    """

    if loss_name not in VALID_LOSSES:
        raise ValueError(f"unsupported TrackNet loss: {loss_name}")
    if loss_name == "mse":
        predictions = torch.sigmoid(outputs) if from_logits else outputs
        return torch.nn.functional.mse_loss(predictions, targets)

    use_logits = from_logits or loss_name.endswith("_logits")
    weights = 1.0 + targets.clamp(0.0, 1.0) * float(positive_weight)
    if use_logits:
        bce = torch.nn.functional.binary_cross_entropy_with_logits(outputs, targets, reduction="none")
        probabilities = torch.sigmoid(outputs)
    else:
        probabilities = outputs.clamp(1e-6, 1.0 - 1e-6)
        bce = torch.nn.functional.binary_cross_entropy(probabilities, targets, reduction="none")

    if loss_name.startswith("focal_bce"):
        pt = probabilities * targets + (1.0 - probabilities) * (1.0 - targets)
        bce = bce * (1.0 - pt).clamp(0.0, 1.0).pow(float(focal_gamma))
    return (bce * weights).mean()

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn.functional as F

from mmaction.models.losses import BaseWeightedLoss
from mmaction.registry import MODELS


@MODELS.register_module()
class StableFocalLoss(BaseWeightedLoss):
    """Numerically stable focal loss for single-label classification."""

    def __init__(
        self,
        loss_weight: float = 1.0,
        gamma: float = 1.0,
        class_weight: Optional[List[float]] = None,
    ) -> None:
        super().__init__(loss_weight=loss_weight)
        self.gamma = gamma
        self.class_weight = None
        if class_weight is not None:
            self.class_weight = torch.tensor(class_weight, dtype=torch.float32)

    def _forward(self, cls_score: torch.Tensor, label: torch.Tensor,
                 **kwargs) -> torch.Tensor:
        if cls_score.size() == label.size():
            raise ValueError('StableFocalLoss expects hard integer labels.')

        ce = F.cross_entropy(cls_score, label, reduction='none', **kwargs)
        pt = torch.exp(-ce)
        focal = torch.pow(1 - pt, self.gamma) * ce

        if self.class_weight is None:
            return focal.mean()

        sample_weight = self.class_weight.to(cls_score.device)[label]
        return (focal * sample_weight).sum() / sample_weight.sum().clamp_min(1e-6)

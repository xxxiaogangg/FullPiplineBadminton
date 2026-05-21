from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from badminton_platform.action.models import build_action_model  # noqa: E402


def test_stgcnpp_trajectory_fusion_forward_uses_pose_and_trajectory_shapes():
    model = build_action_model(
        "stgcnpp_traj_fusion",
        num_classes=24,
        num_joints=17,
        trajectory_dim=539,
        clip_len=30,
        hidden_dim=32,
    )
    batch = {
        "pose": torch.zeros((2, 30, 17, 3), dtype=torch.float32),
        "trajectory": torch.zeros((2, 539), dtype=torch.float32),
    }

    logits = model(batch)

    assert logits.shape == (2, 24)

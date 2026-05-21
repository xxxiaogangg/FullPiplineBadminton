from __future__ import annotations

from typing import Any


try:
    import torch
    from torch import Tensor, nn

    TORCH_AVAILABLE = True
except ModuleNotFoundError:  # pragma: no cover - exercised in CPU-light CI envs without torch.
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[misc,assignment]
    nn = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


MODEL_CANDIDATES = (
    "ctrgcn_baseline",
    "stgcnpp_coco17",
    "stgcnpp_traj_fusion",
    "posec3d_coco17",
    "trajectory_calibrator",
    "bst_lite",
)


def build_action_model(
    candidate: str,
    *,
    num_classes: int = 24,
    num_joints: int = 17,
    in_channels: int = 3,
    trajectory_dim: int = 0,
    clip_len: int = 30,
    hidden_dim: int = 128,
    base_logits_dim: int = 24,
) -> Any:
    if not TORCH_AVAILABLE:
        raise ModuleNotFoundError("PyTorch is required to build action models")
    if candidate == "ctrgcn_baseline":
        return CTRGCNBaseline(num_classes=num_classes, num_joints=num_joints, in_channels=in_channels, hidden_dim=hidden_dim)
    if candidate == "stgcnpp_coco17":
        return STGCNPP(num_classes=num_classes, num_joints=num_joints, in_channels=in_channels, hidden_dim=hidden_dim)
    if candidate == "stgcnpp_traj_fusion":
        return STGCNPPTrajectoryFusion(
            num_classes=num_classes,
            num_joints=num_joints,
            in_channels=in_channels,
            trajectory_dim=trajectory_dim,
            hidden_dim=hidden_dim,
        )
    if candidate == "posec3d_coco17":
        return PoseC3DLite(num_classes=num_classes, clip_len=clip_len, num_joints=num_joints, in_channels=in_channels)
    if candidate == "trajectory_calibrator":
        return TrajectoryCalibrator(
            num_classes=num_classes,
            trajectory_dim=trajectory_dim,
            base_logits_dim=base_logits_dim,
            hidden_dim=hidden_dim,
        )
    if candidate == "bst_lite":
        return BSTLite(
            num_classes=num_classes,
            num_joints=num_joints,
            in_channels=in_channels,
            trajectory_dim=trajectory_dim,
            hidden_dim=hidden_dim,
        )
    raise ValueError(f"unknown action model candidate: {candidate}")


if TORCH_AVAILABLE:

    class GraphTemporalBlock(nn.Module):
        def __init__(self, channels: int, num_joints: int, *, adaptive: bool = False):
            super().__init__()
            adjacency = coco17_adjacency(num_joints)
            self.register_buffer("base_adjacency", adjacency)
            self.adaptive = nn.Parameter(torch.zeros_like(adjacency)) if adaptive else None
            self.proj = nn.Conv2d(channels, channels, kernel_size=1)
            self.temporal = nn.Sequential(
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels, channels, kernel_size=(5, 1), padding=(2, 0), groups=1),
                nn.BatchNorm2d(channels),
            )
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x: Tensor) -> Tensor:
            adjacency = self.base_adjacency
            if self.adaptive is not None:
                adjacency = adjacency + torch.tanh(self.adaptive) * 0.1
            support = torch.einsum("nctv,vw->nctw", x, adjacency)
            return self.relu(x + self.temporal(self.proj(support)))


    class CTRGCNBaseline(nn.Module):
        """Small CTR-GCN-like baseline for the 24-class matrix.

        This is a local, reproducible baseline rather than a replacement for the
        MMAction2 project CTR-GCN config. It keeps the same skeleton-only input
        contract and gives the matrix a cheap comparable point.
        """

        def __init__(self, *, num_classes: int, num_joints: int, in_channels: int, hidden_dim: int):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU(inplace=True),
            )
            self.blocks = nn.Sequential(
                GraphTemporalBlock(hidden_dim, num_joints, adaptive=True),
                GraphTemporalBlock(hidden_dim, num_joints, adaptive=True),
                GraphTemporalBlock(hidden_dim, num_joints, adaptive=True),
            )
            self.head = nn.Sequential(nn.Dropout(0.35), nn.Linear(hidden_dim, num_classes))

        def forward(self, batch: dict[str, Tensor]) -> Tensor:
            x = pose_to_nctv(batch["pose"])
            x = self.blocks(self.stem(x))
            pooled = x.mean(dim=(-1, -2))
            return self.head(pooled)


    class STGCNPP(nn.Module):
        def __init__(self, *, num_classes: int, num_joints: int, in_channels: int, hidden_dim: int):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
                nn.BatchNorm2d(hidden_dim),
                nn.GELU(),
            )
            self.blocks = nn.ModuleList(
                [
                    GraphTemporalBlock(hidden_dim, num_joints, adaptive=True),
                    GraphTemporalBlock(hidden_dim, num_joints, adaptive=True),
                    GraphTemporalBlock(hidden_dim, num_joints, adaptive=True),
                    GraphTemporalBlock(hidden_dim, num_joints, adaptive=True),
                ]
            )
            self.norm = nn.LayerNorm(hidden_dim)
            self.head = nn.Linear(hidden_dim, num_classes)

        def forward(self, batch: dict[str, Tensor]) -> Tensor:
            x = self.stem(pose_to_nctv(batch["pose"]))
            for block in self.blocks:
                x = block(x)
            pooled = x.mean(dim=(-1, -2))
            return self.head(self.norm(pooled))


    class STGCNPPTrajectoryFusion(nn.Module):
        def __init__(self, *, num_classes: int, num_joints: int, in_channels: int, trajectory_dim: int, hidden_dim: int):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
                nn.BatchNorm2d(hidden_dim),
                nn.GELU(),
            )
            self.blocks = nn.ModuleList(
                [
                    GraphTemporalBlock(hidden_dim, num_joints, adaptive=True),
                    GraphTemporalBlock(hidden_dim, num_joints, adaptive=True),
                    GraphTemporalBlock(hidden_dim, num_joints, adaptive=True),
                    GraphTemporalBlock(hidden_dim, num_joints, adaptive=True),
                ]
            )
            self.pose_norm = nn.LayerNorm(hidden_dim)
            self.trajectory = nn.Sequential(
                nn.LayerNorm(max(trajectory_dim, 1)),
                nn.Linear(max(trajectory_dim, 1), hidden_dim),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.head = nn.Sequential(
                nn.LayerNorm(hidden_dim * 2),
                nn.Dropout(0.25),
                nn.Linear(hidden_dim * 2, num_classes),
            )

        def forward(self, batch: dict[str, Tensor]) -> Tensor:
            x = self.stem(pose_to_nctv(batch["pose"]))
            for block in self.blocks:
                x = block(x)
            pose_embedding = self.pose_norm(x.mean(dim=(-1, -2)))
            trajectory = batch.get("trajectory")
            if trajectory is None:
                trajectory = torch.zeros((pose_embedding.shape[0], 1), device=pose_embedding.device, dtype=pose_embedding.dtype)
            trajectory_embedding = self.trajectory(trajectory)
            return self.head(torch.cat([pose_embedding, trajectory_embedding], dim=1))


    class PoseC3DLite(nn.Module):
        def __init__(self, *, num_classes: int, clip_len: int, num_joints: int, in_channels: int):
            super().__init__()
            self.clip_len = clip_len
            self.num_joints = num_joints
            self.net = nn.Sequential(
                nn.Conv3d(in_channels, 32, kernel_size=(3, 3, 1), padding=(1, 1, 0)),
                nn.BatchNorm3d(32),
                nn.ReLU(inplace=True),
                nn.Conv3d(32, 64, kernel_size=(3, 3, 1), padding=(1, 1, 0)),
                nn.BatchNorm3d(64),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool3d((1, 1, 1)),
            )
            self.head = nn.Linear(64, num_classes)

        def forward(self, batch: dict[str, Tensor]) -> Tensor:
            # Coordinate-volume approximation: B,T,V,C -> B,C,T,V,1.
            x = batch["pose"].permute(0, 3, 1, 2).unsqueeze(-1).contiguous()
            return self.head(self.net(x).flatten(1))


    class TrajectoryCalibrator(nn.Module):
        def __init__(self, *, num_classes: int, trajectory_dim: int, base_logits_dim: int, hidden_dim: int):
            super().__init__()
            if trajectory_dim <= 0:
                raise ValueError("trajectory_calibrator requires trajectory_dim > 0")
            self.mlp = nn.Sequential(
                nn.LayerNorm(trajectory_dim + base_logits_dim),
                nn.Linear(trajectory_dim + base_logits_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(hidden_dim, num_classes),
            )

        def forward(self, batch: dict[str, Tensor]) -> Tensor:
            base_logits = batch.get("base_logits")
            if base_logits is None:
                base_logits = torch.zeros((batch["trajectory"].shape[0], 24), device=batch["trajectory"].device)
            return self.mlp(torch.cat([base_logits, batch["trajectory"]], dim=1))


    class BSTLite(nn.Module):
        def __init__(
            self,
            *,
            num_classes: int,
            num_joints: int,
            in_channels: int,
            trajectory_dim: int,
            hidden_dim: int,
        ):
            super().__init__()
            self.pose_token = nn.Linear(in_channels, hidden_dim)
            self.trajectory_token = nn.Linear(max(trajectory_dim, 1), hidden_dim)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=4,
                dim_feedforward=hidden_dim * 4,
                dropout=0.15,
                batch_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
            self.cls = nn.Parameter(torch.zeros(1, 1, hidden_dim))
            self.type_embed = nn.Parameter(torch.zeros(1, 3, hidden_dim))
            self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, num_classes))

        def forward(self, batch: dict[str, Tensor]) -> Tensor:
            pose = batch["pose"]
            batch_size = pose.shape[0]
            pose_tokens = self.pose_token(pose.reshape(batch_size, -1, pose.shape[-1]))
            trajectory = batch.get("trajectory")
            if trajectory is None:
                trajectory = torch.zeros((batch_size, 1), device=pose.device, dtype=pose.dtype)
            trajectory_tokens = self.trajectory_token(trajectory).unsqueeze(1)
            cls = self.cls.expand(batch_size, -1, -1)
            tokens = torch.cat([cls, pose_tokens, trajectory_tokens], dim=1)
            tokens[:, :1] = tokens[:, :1] + self.type_embed[:, :1]
            tokens[:, 1 : 1 + pose_tokens.shape[1]] = tokens[:, 1 : 1 + pose_tokens.shape[1]] + self.type_embed[:, 1:2]
            tokens[:, -1:] = tokens[:, -1:] + self.type_embed[:, 2:3]
            encoded = self.encoder(tokens)
            return self.head(encoded[:, 0])


    def pose_to_nctv(pose: Tensor) -> Tensor:
        if pose.ndim != 4:
            raise ValueError(f"pose tensor must be BxTxVxC, got {tuple(pose.shape)}")
        return pose.permute(0, 3, 1, 2).contiguous()


    def coco17_adjacency(num_joints: int) -> Tensor:
        edges = [
            (0, 1),
            (0, 2),
            (1, 3),
            (2, 4),
            (5, 6),
            (5, 7),
            (7, 9),
            (6, 8),
            (8, 10),
            (5, 11),
            (6, 12),
            (11, 12),
            (11, 13),
            (13, 15),
            (12, 14),
            (14, 16),
        ]
        adjacency = torch.eye(num_joints, dtype=torch.float32)
        for left, right in edges:
            if left < num_joints and right < num_joints:
                adjacency[left, right] = 1.0
                adjacency[right, left] = 1.0
        degree = adjacency.sum(dim=1, keepdim=True).clamp_min(1.0)
        return adjacency / degree


else:

    class CTRGCNBaseline:  # pragma: no cover
        pass

    class STGCNPP:  # pragma: no cover
        pass

    class STGCNPPTrajectoryFusion:  # pragma: no cover
        pass

    class PoseC3DLite:  # pragma: no cover
        pass

    class TrajectoryCalibrator:  # pragma: no cover
        pass

    class BSTLite:  # pragma: no cover
        pass

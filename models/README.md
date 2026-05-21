# Local Model Artifacts

Keep runtime weights and training outputs under this directory so the pipeline does
not depend on sibling repositories or external model folders.

Current layout:

- `tracknet_v2/`: imported TrackNetV2 checkpoint used for warm starts and baseline
  inference.
- `ctrgcn_coco17/`: CTR-GCN action checkpoint.
- `openmmlab/`: OpenMMLab detector and pose checkpoints.
- `solo_shuttle_pose/`: SoloShuttlePose court/net detector checkpoints.
- `experiments/`: local training runs and comparisons. This path is ignored by git
  because it contains generated checkpoints and metrics.

The Python model definitions used by training live in `src/badminton_platform/models`.
Third-party source snapshots that are still needed by adapters live in `third_party/`.
Training entry points should write their outputs below `models/experiments/`.

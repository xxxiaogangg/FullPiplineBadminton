# Training Index

TrackNet training outputs are stored below `models/experiments/tracknet_full_20260519/`.

## Records

- [TrackNetV2 训练记录](TRACKNET_V2_TRAINING.md)
- [TrackNetV3 训练记录](TRACKNET_V3_TRAINING.md)
- [训练踩坑记录](TRAINING_PITFALLS.md)
- [Action Trajectory Fusion Round 03](ACTION_TRAJECTORY_FUSION_ROUND03_REPORT.md)
- [Action Trajectory Fusion Round 04 Full](ACTION_TRAJECTORY_FUSION_ROUND04_FULL_REPORT.md)

## Current Selection

- V2 remains a fixed baseline.
- V3 is the current preferred model for the 10-rally demo.
- The demo checkpoint is `models/experiments/tracknet_full_20260519/v3/phase2_medium_20260519_232158/TrackNet_best.pt`.
- For 24-class action recognition, the current best full-data candidate is `round03_pose_traj` from Round04 hit±12.

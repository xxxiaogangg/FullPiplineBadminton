# 24-Class Action Recognition Scale Report

Date: 2026-05-20

## Scope

This report covers the first matrix pass for 24-class badminton action recognition. The run intentionally stops optimizing the existing single CTR-GCN path and compares multiple model families under the same `holdout_v1` split.

The available data source for this pass is:

- `existing_coco17_dataset`
- Train samples: 8024
- Validation samples: 1943
- Classes: 24
- Readiness file: `models/experiments/action_24class_scale/20260520_scale_01/pose_sources/ACTION_DATA_READY.json`

The data agent marked the existing localized COCO17 pkl data as the preferred full source. ViTPose-H smoke became available later for source validation, but only smoke frames were generated; RTMPose full features were not generated. The matrix and long schedule therefore use `existing_coco17_dataset`.

## Literature Notes

- CTR-GCN learns channel-wise graph topology refinements over skeleton joints, using shared topology plus channel-specific correlations. This supports keeping a CTR-GCN-like baseline as the skeleton GCN reference, but not continuing to overfit only that model.
- PoseC3D argues for 3D heatmap stacks instead of graph sequences, emphasizing robustness to pose noise and easier early fusion with other modalities.
- BST frames badminton stroke recognition as a multi-signal problem: pose, shuttle trajectory, and court/player position are all inputs. This directly motivates `bst_lite` and the trajectory/court feature contract.
- EfficientGCN highlights that stronger skeleton baselines can be obtained with efficient blocks and scaling rather than very large bespoke networks; this supports short-budget matrixing before long training.
- MMAction2’s skeleton model zoo documents GCN and PoseC3D-style skeleton recognition families and is the practical integration target for a fuller ST-GCN++/PoseC3D implementation.

References:

- CTR-GCN: https://arxiv.org/abs/2107.12213
- PoseC3D: https://arxiv.org/abs/2104.13586
- BST: https://arxiv.org/abs/2502.21085
- EfficientGCN: https://arxiv.org/abs/2106.15125
- MMAction2 skeleton models: https://mmaction2.readthedocs.io/en/latest/model_zoo/skeleton.html

## Implemented Files

- `src/badminton_platform/action/dataset.py`
  - 24-class label map loading.
  - `ACTION_DATA_READY.json` manifest resolution.
  - JSON/JSONL/pkl/npz sample loading.
  - Numpy tensor construction for pose, trajectory, labels, and base logits.
  - Top1/top5/macro-F1/per-class F1/collapse/confusion metrics.

- `src/badminton_platform/action/trajectory_features.py`
  - Fixed trajectory contract: shuttle xy/conf/visible, velocity, acceleration, hit before/after direction, landing proxy, court-normalized coordinates, relative hitter/opponent center, and wrist-distance features.

- `src/badminton_platform/action/models.py`
  - `ctrgcn_baseline`
  - `stgcnpp_coco17`
  - `posec3d_coco17`
  - `trajectory_calibrator`
  - `bst_lite`

- `scripts/train_action_24class.py`
  - Single-candidate train/eval with logs and phase nodes.

- `scripts/run_action_model_matrix.py`
  - Fixed candidate ordering.
  - Serial GPU execution through `flock /tmp/fullpipelinebadminton_gpu.lock`.
  - Matrix summary writing.

- `scripts/evaluate_action_24class.py`
  - Checkpoint or prediction-file evaluation.

- `configs/action/experiments/*.yaml`
  - Short matrix and per-candidate configs.

## Short Matrix Results

Output root:

`models/experiments/action_24class_scale/20260520_scale_01`

| Candidate | Status | Best Epoch | Top1 | Top5 | Macro-F1 | Collapse Ratio | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `stgcnpp_coco17` | ok | 3 | 0.3567 | 0.8734 | 0.1779 | 0.2337 | Best short-run macro-F1 and top5. |
| `ctrgcn_baseline` | ok | 2 | 0.3556 | 0.8477 | 0.1395 | 0.2795 | Baseline remains competitive but less balanced than ST-GCN++. |
| `posec3d_coco17` | ok | 2 | 0.3273 | 0.8224 | 0.1325 | 0.1889 | More distributed predictions but weaker short-run accuracy. |
| `bst_lite` | ok | 4 | 0.2661 | 0.6845 | 0.0694 | 0.3160 | Did not enter top 3; token fusion is underfed by missing real shuttle/court rows. |
| `trajectory_calibrator` | ok | 1 | 0.1235 | 0.5368 | 0.0092 | 1.0000 | Collapsed because current data source has no real base logits or shuttle/court trajectory rows. |

Summary:

- Short ranking: `stgcnpp_coco17`, `ctrgcn_baseline`, `posec3d_coco17`, `bst_lite`, `trajectory_calibrator`.
- Best 2-3 for long schedule: `stgcnpp_coco17`, `ctrgcn_baseline`, `posec3d_coco17`.
- `trajectory_calibrator` should not be judged as a failed idea yet; it did not receive the intended CTR-GCN logits or trajectory/court/player-relative features in this data source.
- `bst_lite` remains structurally important because the badminton-specific BST paper supports shuttle/court/player token fusion, but this short pass shows the local lite version is not competitive without richer trajectory/court tokens and class-balancing.

## Long Schedule Results

The long schedule selected the short top 3 because `bst_lite` did not enter the top 3. Each long run completed with `best.pt`, `metrics.json`, `train.log.jsonl`, and `phase_nodes/` under its candidate directory.

| Candidate | Status | Best Epoch | Top1 | Top5 | Macro-F1 | Collapse Ratio | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `stgcnpp_coco17_long` | ok | 18 | 0.5533 | 0.9326 | 0.3657 | 0.1693 | Current best; strongest macro-F1 and best balance. |
| `ctrgcn_baseline_long` | ok | 20 | 0.5368 | 0.9290 | 0.3004 | 0.1776 | Solid second baseline; lower macro-F1 than ST-GCN++. |
| `posec3d_coco17_long` | ok | 20 | 0.4287 | 0.8451 | 0.1911 | 0.2944 | Improved over short, but still biased toward a few frequent classes. |

Current ranking:

1. `stgcnpp_coco17_long`
2. `ctrgcn_baseline_long`
3. `posec3d_coco17_long`

## Failure And Collapse Analysis

Common zero-F1 classes across all three long runs:

- `反手封网`
- `反手扑球`
- `反手杀球`
- `正手封网`

Additional zero-F1 classes:

- `stgcnpp_coco17_long`: `反手抽球`
- `ctrgcn_baseline_long`: `反手勾球`, `头顶吊球`, `头顶封网`, `正手勾球`, `正手扑球`
- `posec3d_coco17_long`: `反手击高球`, `反手勾球`, `反手吊球`, `反手抽球`, `头顶吊球`, `头顶封网`, `正手勾球`, `正手发球`, `正手扑球`

Prediction concentration remains visible:

- `stgcnpp_coco17_long` predicts most often: `反手推挑球` 329, `正手搓放网前球` 299, `正手推挑球` 286, `反手搓放网前球` 249, `头顶杀球` 165.
- `ctrgcn_baseline_long` predicts most often: `反手推挑球` 345, `正手搓放网前球` 342, `反手搓放网前球` 327, `正手推挑球` 209, `头顶击高球` 174.
- `posec3d_coco17_long` predicts most often: `正手搓放网前球` 572, `头顶杀球` 259, `反手搓放网前球` 252, `头顶击高球` 178, `正手吊球` 176.

## Data and Protocol Notes

- Split: `holdout_v1`.
- Label space: fixed 24 classes from `configs/action/ctrgcn_coco17/label_map_minor_group24.txt`.
- Validation set was used for short matrix model selection; no hidden Test split was available in the readiness payload.
- Existing COCO17 pkl has pose tensors and labels, but not full shuttle trajectory/court/player rows. That limits trajectory-heavy candidates.

## Recommendation

Use `stgcnpp_coco17_long` as the current best checkpoint and keep `ctrgcn_baseline_long` as the second reference. `posec3d_coco17_long` is useful as a different family baseline but is not competitive enough for deployment without a fuller heatmap-volume implementation.

Next optimization round:

- Add class-balanced sampling or class-balanced/focal loss before any larger schedule; rare net and kill classes are still zero-F1.
- Add explicit left/right, forehand/backhand, overhead/net auxiliary targets if labels are available; many confusions are within broad stroke families.
- Require the action-ready manifest to include per-shot shuttle/court/player rows or precomputed trajectory features. Without that, `trajectory_calibrator` and `bst_lite` cannot test the main hypothesis: that badminton stroke recognition improves from ball trajectory and player-court geometry.
- Revisit `bst_lite` only after real trajectory/court tokens are available; the current lite token path underperforms the stronger skeleton baselines.

## Artifacts

- Matrix summary: `models/experiments/action_24class_scale/20260520_scale_01/summary.json`
- Per-candidate metrics:
  - `models/experiments/action_24class_scale/20260520_scale_01/models/ctrgcn_baseline/metrics.json`
  - `models/experiments/action_24class_scale/20260520_scale_01/models/stgcnpp_coco17/metrics.json`
  - `models/experiments/action_24class_scale/20260520_scale_01/models/posec3d_coco17/metrics.json`
  - `models/experiments/action_24class_scale/20260520_scale_01/models/trajectory_calibrator/metrics.json`
  - `models/experiments/action_24class_scale/20260520_scale_01/models/bst_lite/metrics.json`
  - `models/experiments/action_24class_scale/20260520_scale_01/models/stgcnpp_coco17_long/metrics.json`
  - `models/experiments/action_24class_scale/20260520_scale_01/models/ctrgcn_baseline_long/metrics.json`
  - `models/experiments/action_24class_scale/20260520_scale_01/models/posec3d_coco17_long/metrics.json`
- Logs: `models/experiments/action_24class_scale/20260520_scale_01/logs/`
- Short and long checkpoints: `models/experiments/action_24class_scale/20260520_scale_01/models/*/best.pt`

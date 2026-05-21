# Pose Source Round02 Report

Updated: 2026-05-20T15:01:44

## Scope

This round validates whether the skeleton detector is likely to affect 24-class action training. It does not modify action-model training logic or TrackNet. SportHPS ViTPose-H was run through the local adapter with GVHMR-only dependencies isolated.

## Artifacts

- ViTPose stratified dataset: `models/experiments/action_24class_scale/20260520_round02_pose_sources/vitpose_h_coco17_stratified`
- Train pkl: `models/experiments/action_24class_scale/20260520_round02_pose_sources/vitpose_h_coco17_stratified/badminton_train.pkl`
- Val pkl: `models/experiments/action_24class_scale/20260520_round02_pose_sources/vitpose_h_coco17_stratified/badminton_val.pkl`
- Manifest: `models/experiments/action_24class_scale/20260520_round02_pose_sources/vitpose_h_coco17_stratified/feature_manifest.json`
- Quality stats: `models/experiments/action_24class_scale/20260520_round02_pose_sources/vitpose_h_coco17_stratified/quality_stats.json`
- Same-subset existing quality: `models/experiments/action_24class_scale/20260520_round02_pose_sources/vitpose_h_coco17_stratified/existing_same_subset_quality_stats.json`
- Action-ready pointer: `models/experiments/action_24class_scale/20260520_round02_pose_sources/vitpose_h_coco17_stratified/ACTION_DATA_READY.json`
- Run log: `models/experiments/action_24class_scale/20260520_round02_pose_sources/vitpose_h_coco17_stratified/run.log`
- Round02 summary: `models/experiments/action_24class_scale/20260520_round02_pose_sources/pose_source_round02_summary.json`

## Stratified Extraction

- Selected shots: 232
- Successful shots: 232
- Failed shots: 0
- Split counts: `{'train': 185, 'val': 47}`
- Classes covered: 24/24
- Frames extracted: 6960
- Runtime: 596.4s
- Throughput: 0.0857s/frame, 2.571s/shot

Rare classes were capped by available data. Label 4 has only two shots in the source dataset, so the final stratified subset is 232 shots rather than 240.

## Quality: Same 232-Shot Subset

| Metric | existing COCO17 | ViTPose-H stratified | Delta |
|---|---:|---:|---:|
| pose_coverage | 1.000000 | 1.000000 | 0.000000 |
| missing_ratio | 0.000000 | 0.000000 | 0.000000 |
| mean_keypoint_score | 0.725170 | 0.703290 | -0.021880 |
| wrist_score | 0.647340 | 0.654135 | 0.006796 |
| temporal_jitter | 0.006485 | 0.017159 | 0.010674 |

## Quality: Existing Full Baseline vs ViTPose Subset

| Metric | existing full | ViTPose-H stratified | Delta |
|---|---:|---:|---:|
| pose_coverage | 1.000000 | 1.000000 | 0.000000 |
| missing_ratio | 0.000000 | 0.000000 | 0.000000 |
| mean_keypoint_score | 0.710253 | 0.703290 | -0.006963 |
| wrist_score | 0.614598 | 0.654135 | 0.039537 |
| temporal_jitter | 0.005451 | 0.017159 | 0.011708 |

## Full Extraction Estimate

- Full shots: 9967
- Estimated time: 7.12 hours at this run's measured throughput
- Estimated pkl size: 61.5 MiB
- Mean frames per shot: 30.0

The pkl disk footprint is small. The real cost is serialized GPU time. Do not start full extraction while action/TrackNet agents are using the GPU; schedule a dedicated window.

## Training Impact Judgment

ViTPose-H is worth a controlled full-source experiment, but it should not replace `existing_coco17_dataset` for current 24-class training yet. On the same 232-shot subset, ViTPose-H improves wrist confidence, which is relevant for badminton stroke classes, but it also increases temporal jitter. The likely action-training effect is class-dependent: hand/wrist-sensitive labels may benefit, while models sensitive to temporal smoothness may need smoothing or confidence-aware preprocessing.

Current action agent recommendation: keep using `existing_coco17_dataset` for primary training. Use `vitpose_h_coco17_stratified` for pose-source quality/impact validation only. Start full ViTPose extraction only after a short action ablation or when a dedicated ~7.1 hour GPU window is available.

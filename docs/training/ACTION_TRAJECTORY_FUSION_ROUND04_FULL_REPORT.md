# Action Trajectory Fusion Round 04 Full Report

## Summary

Round04 promoted the `hit±12` realtime-oriented TrackNetV3 sidecar from a 512-shot gate to the full 24-class action dataset. The full run confirms that shuttle trajectory fusion is useful for action recognition: `pose+traj` clearly beats the pose-only control on both Top-1 and Macro F1.

The best model is `round03_pose_traj`:

- Best checkpoint: `models/experiments/action_24class_scale/20260520_round04_hit12_full/models_long/models/round03_pose_traj/best.pt`
- Top-1: `0.6838`
- Top-5: `0.9593`
- Macro F1: `0.5529`
- Best epoch: `14`

## Data And Sidecar

- Source action dataset: `9967` shots (`8024` train, `1943` val before sidecar failure filtering)
- Cache: `hit±12`, `512x288`, `10.49GB` cached from `79.88GB` source JPG frames
- TrackNetV3 sidecar output: `9966` ready shots, `1` failed val shot
- Failed shot: `/home/gang/gang_study/Data/Badminton_data/InHome/BWF/TrainingData/2025年世界羽毛球锦标赛-石宇奇vs昆拉武特/set01/rally10/SHOT02`
- Failure reason: one cached frame could not be read: `027352.jpg`

Sidecar quality metrics:

| Metric | Value | Meaning |
| --- | ---: | --- |
| `evaluated_frames` | `249150` | Frames actually sent through TrackNet inside the hit window. |
| `visible_evaluated_frames` | `223229` | Evaluated frames where TrackNet detected a visible shuttle. |
| `evaluated_visibility_ratio` | `0.8960` | Window-internal shuttle visibility; this is the main hit-window quality metric. |
| `shots_with_ge8_visible_evaluated_frames_ratio` | `0.9910` | Fraction of shots with at least 8 usable shuttle points in the hit window. |
| `visibility_ratio` | `0.7466` | Legacy full-30-frame visibility ratio; lower by design for hit-window sidecars. |

Gate result: PASS. Fail rate is `1 / 9967`, evaluated visibility is above `0.75`, and GE8 ratio is above `0.88`.

## Full Training Results

All three candidates used the same full `hit±12` sidecar and ran serially for up to `20` epochs. Model selection uses best validation Macro F1.

| Candidate | Features | Best Epoch | Top-1 | Top-5 | Macro F1 | Result |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `round03_pose_only` | pose only | `17` | `0.5324` | `0.9377` | `0.4126` | control baseline |
| `round03_pose_traj` | pose + shuttle trajectory | `14` | `0.6838` | `0.9593` | `0.5529` | best |
| `round03_pose_traj_court_lite` | pose + trajectory + lite court xy | `13` | `0.6468` | `0.9485` | `0.5224` | useful, but below trajectory-only |

Metric interpretation:

- `Top-1`: the model's first predicted action class is correct.
- `Top-5`: the correct class appears in the top five predictions; useful when visually similar actions are confused.
- `Macro F1`: average F1 over all 24 classes, weighting rare classes equally with common classes. This is the primary selection metric because the dataset is imbalanced.
- `Best Epoch`: epoch with the best validation Macro F1. Later epochs can continue training but are not necessarily better; the saved `best.pt` is selected by this metric.
- `collapse_ratio`: highest single predicted-class share on validation. Lower values mean predictions are less collapsed into one or two dominant classes.

## Conclusion

`pose+traj` is the current survivor. It improves over the pose-only baseline by `+0.1514` Top-1 and `+0.1403` Macro F1. That is a large enough margin to keep trajectory fusion as the main action-recognition path.

`court_lite` should not be promoted as the default yet. It still beats pose-only, but it underperforms trajectory-only by `-0.0371` Top-1 and `-0.0305` Macro F1. The likely issue is that the current court feature is too coarse or noisy for this model head.

## Artifacts

- Frame cache ready: `models/experiments/action_24class_scale/20260520_round04_hit12_full/frame_cache/ACTION_FRAME_CACHE_READY.json`
- Sidecar ready: `models/experiments/action_24class_scale/20260520_round04_hit12_full/trajectory_data/ACTION_DATA_READY.json`
- Sidecar stats: `models/experiments/action_24class_scale/20260520_round04_hit12_full/trajectory_data/feature_stats.json`
- Training summary: `models/experiments/action_24class_scale/20260520_round04_hit12_full/models_long/summary.json`
- Best checkpoint: `models/experiments/action_24class_scale/20260520_round04_hit12_full/models_long/models/round03_pose_traj/best.pt`

## Next Steps

1. Keep `round03_pose_traj` as the default action-recognition model candidate for now.
2. Run per-class error analysis before changing architecture again; Macro F1 still shows rare classes need work.
3. Investigate why `court_lite` hurts compared with trajectory-only before using court features in realtime inference.
4. Do not run full30 full sidecar unless an offline upper-bound comparison is explicitly needed.

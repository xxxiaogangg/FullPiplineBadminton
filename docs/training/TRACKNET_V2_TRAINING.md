# TrackNetV2 Training Record

## Status

V2 is fixed as the baseline. It is no longer the active demo tracker.

## Selected Run

- Output directory: `models/experiments/tracknet_full_20260519/v2/v2_b_safety_ft_epochs2_3_20260519_171121_913979996`
- Role: conservative fine-tuned V2 baseline.

## Full Test Metrics

- F1@5: `0.2524`
- F1@10: `0.8736`
- F1@20: `0.8895`
- MAE: `7.41`
- RMSE: `14.27`

## Notes

The warm-start fine-tune was fragile. Later epochs could improve training metrics while hurting useful test behavior, so V2 is treated as a fixed comparison point instead of the main optimization target.

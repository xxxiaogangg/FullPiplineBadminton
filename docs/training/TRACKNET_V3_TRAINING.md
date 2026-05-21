# TrackNetV3 Training Record

## Status

V3 is the current preferred shuttle tracker and is wired into `configs/pipelines/demo_bwf_10.yaml`.

## Selected Config

- `seq_len`: `8`
- `input_size`: `[512, 288]`
- `bg_mode`: `subtract`
- `median_strategy`: `window`
- `heatmap_target`: `gaussian`
- `loss`: `focal`
- `eval_mode`: `weight`
- `threshold`: `0.5`

## Phase 1 Ablation

- `empty + softbce`: weak, validation F1 around `0.33`.
- `subtract + softbce`: strong, small validation F1 around `0.9138`.
- `subtract_concat + softbce`: slightly weaker, small validation F1 around `0.8955`.
- `subtract + focal`: best small validation result, F1 around `0.9191`, MAE around `1.11`.

## Phase 2 Medium Training

- Output directory: `models/experiments/tracknet_full_20260519/v3/phase2_medium_20260519_232158`
- Best checkpoint: `models/experiments/tracknet_full_20260519/v3/phase2_medium_20260519_232158/TrackNet_best.pt`
- Selection metric: `eval.f1`
- Best epoch: `3`

| Epoch | Val F1@10 | Precision | Recall | MAE | RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | `0.9229` | `0.9748` | `0.8763` | `1.417` | `12.628` |
| 1 | `0.9222` | `0.9813` | `0.8698` | `0.971` | `8.788` |
| 2 | `0.9289` | `0.9785` | `0.8842` | `0.780` | `3.300` |
| 3 | `0.9421` | `0.9728` | `0.9133` | `1.012` | `7.581` |
| 4 | `0.9266` | `0.9738` | `0.8838` | `0.747` | `1.796` |

## Why Best Is Epoch 3

`TrackNet_best.pt` is selected by validation `eval.f1`, not by MAE or RMSE alone. Epoch 4 has lower MAE/RMSE, but its validation F1 drops from `0.9421` to `0.9266` and recall drops from `0.9133` to `0.8838`. For tracking quality in this pipeline, missing the shuttle hurts downstream hit/action alignment more than a slightly larger pixel error on already-matched detections, so epoch 3 is the correct best checkpoint under the configured selection rule.

## Final Test

Full test evaluation hit a corrupt video and was re-run with that video excluded.

- Output directory: `models/experiments/tracknet_full_20260519/v3/phase3_final_test_minus_badvideo_20260520_074807`
- Excluded video: `/home/gang/gang_study/Data/Badminton_data/TrackNetV2/Test/match2/video/2_08_12.mp4`
- Skipped windows from excluded video: `608`
- Evaluated windows: `11845`

Metrics at threshold `0.5`:

| Tolerance | F1 | Precision | Recall | MAE | RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 px | `0.7994` | `0.8558` | `0.7501` | `5.30` | `23.19` |
| 10 px | `0.8964` | `0.9596` | `0.8410` | `5.30` | `23.19` |
| 20 px | `0.9033` | `0.9670` | `0.8475` | `5.30` | `23.19` |

This final test is not a strict apples-to-apples full-test comparison with the V2 baseline because the corrupt V3 test video was excluded.

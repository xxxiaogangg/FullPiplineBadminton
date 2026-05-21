# TrackNet V4 Round02 Stability Report

Date: 2026-05-20

## Status

Paused after `freeze_only_2ep`.

The `grouped_low_lr_2ep` arm was queued behind `/tmp/fullpipelinebadminton_gpu.lock` but did not enter `train_tracknet_v4_like.py` or start GPU work. It was cancelled/left as a command-only artifact so action round02 short/long remains the main GPU line.

## Completed Arm

### freeze_only_2ep

- Output: `models/experiments/tracknet_full_20260519/v4_lite_scale/20260520_round02_stability/freeze_only_2ep`
- Logs: `train.log`, `eval.log`
- Scope: 4096 windows, 2 epochs, base frozen for both epochs, no final-test pass
- Best checkpoint: `best.pth`

Validation:

| epoch | F1@10 | precision | recall | MAE | RMSE | residual_mean_abs | identity_loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.9631 | 0.9758 | 0.9507 | 4.2255 | 7.0720 | 0.0509 | 9617.78 |
| 2 | 0.9631 | 0.9758 | 0.9507 | 4.2106 | 7.0708 | 0.1383 | 28651.66 |

Interpretation: keeping the base frozen avoids the epoch2 F1 collapse seen in the prior unfreeze run. However, train/eval loss spikes and identity loss growth remain, so this is not yet a replacement-ready configuration.

## Paused Arms

- `grouped_low_lr_2ep`: command written, no train log, no GPU work started for this arm before pause.
- `no_identity_grouped_2ep`: not started.

## Baseline Reference

Previous best epoch1 final Test-minus-badvideo:

- F1@10: 0.9022
- Precision: 0.9452
- Recall: 0.8630
- Source: `models/experiments/tracknet_full_20260519/v4_lite_scale/20260520_scale_01/long_train_4096_3ep/final_eval_best_epoch1.json`

## Recommendation

Do not replace the current V3/V4 demo configuration yet. Round02 supports the hypothesis that unfreezing caused the prior regression, but final-test evidence for a new replacement was not collected in this paused round. Next V4 work should resume with grouped low LR or identity-disabled arms only after action round02 GPU work is complete.

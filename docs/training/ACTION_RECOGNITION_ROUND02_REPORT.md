# Action Recognition Round02 Class-Balance Report

Date: 2026-05-20

## Scope

This round focused on 24-class action recognition training only. TrackNet and ViTPose adapter files were not modified. The baseline to beat was the previous `stgcnpp_coco17_long` result:

| baseline | top1 | top5 | macro-F1 | collapse |
|---|---:|---:|---:|---:|
| `stgcnpp_coco17_long` | 0.5533 | 0.9326 | 0.3657 | 0.1693 |

The tracked previous zero-F1 classes were `反手封网`, `反手扑球`, `反手抽球`, `反手杀球`, and `正手封网`.

## Implementation

Implemented configurable class-balance and regularization controls in `scripts/train_action_24class.py`:

- class-balanced sampler with replacement, power, max weight, and sample multiplier.
- CE, class-balanced CE, focal, class-balanced focal, and label smoothing.
- train-only lightweight skeleton augmentation: xy jitter, scale, translation, joint dropout, and time masking.
- early collapse stop guard.
- tracked rare-class F1 written into `metrics.json`.

Round02 configs were added under `configs/action/experiments/`:

- `round02_stgcnpp_cb_sampler.yaml`
- `round02_stgcnpp_focal.yaml`
- `round02_stgcnpp_cb_loss.yaml`
- `round02_stgcnpp_cb_sampler_focal.yaml`
- `round02_ctrgcn_cb_sampler.yaml`
- `round02_stgcnpp_aug_cb.yaml`

Repro note: the completed runs used the script defaults present at launch time. A post-run script fix now lets YAML `seed` and `device` take effect when CLI overrides are omitted.

## Short Matrix

| candidate | top1 | top5 | macro-F1 | collapse | tracked rare-class F1 |
|---|---:|---:|---:|---:|---|
| `stgcnpp_cb_sampler` | 0.4406 | 0.9027 | 0.3346 | 0.1570 | 封网0 / 扑球0.1818 / 抽球0.1143 / 杀球0 / 正手封网0 |
| `stgcnpp_cb_sampler_focal` | 0.4282 | 0.9084 | 0.3137 | 0.1513 | 封网0 / 扑球0.2105 / 抽球0.1463 / 杀球0 / 正手封网0 |
| `ctrgcn_cb_sampler` | 0.3901 | 0.9022 | 0.2457 | 0.1189 | 封网0 / 扑球0.2000 / 抽球0.0769 / 杀球0 / 正手封网0 |
| `stgcnpp_focal` | 0.4833 | 0.8996 | 0.2451 | 0.2244 | all tracked rare classes 0 |
| `stgcnpp_cb_loss` | 0.2898 | 0.8188 | 0.2191 | 0.4807 | 封网0 / 扑球0.0909 / 抽球0.0952 / 杀球0 / 正手封网0 |
| `stgcnpp_aug_cb` | 0.1256 | 0.5888 | 0.1295 | 0.2877 | 封网0 / 扑球0.0488 / 抽球0.0595 / 杀球0 / 正手封网0.0412 |

Long selection:

- `stgcnpp_cb_sampler`: best short macro-F1.
- `stgcnpp_cb_sampler_focal`: second macro-F1, best top5, and better short `反手扑球/反手抽球` than single sampling.

Rejected for long:

- `stgcnpp_focal`: higher short top1, but all tracked rare classes stayed at F1=0.
- `stgcnpp_aug_cb`: severe degradation, likely augmentation too strong for the current pose feature scale.
- `stgcnpp_cb_loss`: high collapse and weak top1/top5.
- `ctrgcn_cb_sampler`: lower collapse, but macro-F1 was too far behind the ST-GCN++ variants.

## Long Results

| candidate | best epoch | top1 | top5 | macro-F1 | collapse | vs prev top1 | vs prev macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `stgcnpp_cb_sampler_long` | 21 | 0.5347 | 0.9367 | 0.3818 | 0.1822 | -0.0185 | +0.0161 |
| `stgcnpp_cb_sampler_focal_long` | 20 | 0.5178 | 0.9341 | 0.3808 | 0.1426 | -0.0355 | +0.0151 |

Both long candidates beat the previous ST-GCN++ long on macro-F1, but neither beat previous top1. `stgcnpp_cb_sampler_long` is the best macro-F1 model; `stgcnpp_cb_sampler_focal_long` has lower collapse and recovers more rare classes.

Tracked rare-class F1:

| candidate | 反手封网 | 反手扑球 | 反手抽球 | 反手杀球 | 正手封网 |
|---|---:|---:|---:|---:|---:|
| `stgcnpp_cb_sampler_long` | 0.0000 | 0.0000 | 0.0769 | 0.0000 | 0.0000 |
| `stgcnpp_cb_sampler_focal_long` | 0.0000 | 0.0000 | 0.0588 | 0.1053 | 0.1429 |

## Failure Analysis

The class-balanced sampler improves macro-F1 but does not solve the hardest rare classes. `反手封网` and `反手扑球` remain zero in both long runs. This suggests the issue is not only global imbalance; these classes likely need targeted data quality review, stronger temporal/trajectory cues, or a rare-class-specific training stage.

Focal loss is useful as a tradeoff, not as a standalone top1 optimizer. In short schedule, standalone focal produced the best top1 but completely failed the tracked rare classes. Combined sampler+focal lowered long collapse and recovered `反手杀球` and `正手封网`, but still lost top1 and did not fix `反手封网/反手扑球`.

The first augmentation setting was too aggressive for the current feature scale. It should not be used as-is for long training.

## Artifacts

Root: `models/experiments/action_24class_scale/20260520_round02_class_balance`

- Summary: `models/experiments/action_24class_scale/20260520_round02_class_balance/summary.json`
- `stgcnpp_cb_sampler_long`: `models/stgcnpp_cb_sampler_long/metrics.json`, `best.pt`, `train.log.jsonl`, `phase_nodes/`
- `stgcnpp_cb_sampler_focal_long`: `models/stgcnpp_cb_sampler_focal_long/metrics.json`, `best.pt`, `train.log.jsonl`, `phase_nodes/`

## Recommendation

Use `stgcnpp_cb_sampler_long` as the new macro-F1 checkpoint. Keep `stgcnpp_cb_sampler_focal_long` as the rare-class/collapse tradeoff checkpoint.

Next round should focus on targeted rare-class recovery:

- rare-class batch quota or two-stage fine-tune on `反手封网`, `反手扑球`, `反手杀球`, and `正手封网` with hard negatives.
- milder sampler+focal sweep, especially focal gamma below 1.5 and sampler power around 0.45-0.65.
- logit adjustment or class-prior correction at eval time.
- label audit and clip inspection for the persistent zero-F1 classes.
- re-test augmentation with much smaller jitter/dropout after confirming pose coordinate scale.

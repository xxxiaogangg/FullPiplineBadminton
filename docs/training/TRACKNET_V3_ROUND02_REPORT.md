# TrackNet V3 Round02 Gate + Long Report

Date: 2026-05-20

Output root: `models/experiments/tracknet_full_20260519/v3_scale/20260520_round02_gate_long/`

Data root: `/home/gang/gang_study/Data/Badminton_data/TrackNetV2`

Reference keeper: V3 Test-minus-corrupt-video F1@10 = 0.8964.

V4-lite previous best for context: F1@10 = 0.902224087284935.

## Protocol

- All GPU commands were run serially through `flock /tmp/fullpipelinebadminton_gpu.lock`.
- Gate and long-train validation used `--eval-split train` with `--eval-offset-windows 60000`; Test was not used for checkpoint selection.
- Final Test excluded `/home/gang/gang_study/Data/Badminton_data/TrackNetV2/Test/match2/video/2_08_12.mp4` as corrupt/partial video.
- Input size was `512x288`; V3 settings matched the existing stronger route: `seq_len=8`, `bg_mode=subtract`, `median_strategy=window`, `loss=focal`, `heatmap_target=gaussian`, `threshold=0.5`.

## Commands And Logs

Gate 512:

```bash
flock /tmp/fullpipelinebadminton_gpu.lock -c "stdbuf -oL -eL conda run -n badminton_full --no-capture-output python scripts/train_tracknet_v3.py --data-root /home/gang/gang_study/Data/Badminton_data/TrackNetV2 --output-dir models/experiments/tracknet_full_20260519/v3_scale/20260520_round02_gate_long/gate_512 --epochs 1 --limit-windows 512 --train-offset-windows 0 --eval-limit-windows 512 --eval-offset-windows 60000 --batch-size 4 --device cuda --input-size 512x288 --sigma 2.5 --lr 0.0001 --weight-decay 0.0001 --eval-mode weight --seq-len 8 --sliding-step 1 --bg-mode subtract --median-strategy window --loss focal --heatmap-target gaussian --threshold 0.5 --metric-tolerance-px 10 --eval-split train --progress-interval 50 --init-checkpoint models/experiments/tracknet_full_20260519/v3/phase1_ablation_20260519_222421/04_subtract_window_focal_gaussian/TrackNet_best.pt 2>&1 | tee models/experiments/tracknet_full_20260519/v3_scale/20260520_round02_gate_long/gate_512/train.log"
```

- Log: `models/experiments/tracknet_full_20260519/v3_scale/20260520_round02_gate_long/gate_512/train.log`
- Metrics: `models/experiments/tracknet_full_20260519/v3_scale/20260520_round02_gate_long/gate_512/metrics.json`

Gate 1024:

```bash
flock /tmp/fullpipelinebadminton_gpu.lock -c "stdbuf -oL -eL conda run -n badminton_full --no-capture-output python scripts/train_tracknet_v3.py --data-root /home/gang/gang_study/Data/Badminton_data/TrackNetV2 --output-dir models/experiments/tracknet_full_20260519/v3_scale/20260520_round02_gate_long/gate_1024 --epochs 1 --limit-windows 1024 --train-offset-windows 0 --eval-limit-windows 1024 --eval-offset-windows 60000 --batch-size 4 --device cuda --input-size 512x288 --sigma 2.5 --lr 0.0001 --weight-decay 0.0001 --eval-mode weight --seq-len 8 --sliding-step 1 --bg-mode subtract --median-strategy window --loss focal --heatmap-target gaussian --threshold 0.5 --metric-tolerance-px 10 --eval-split train --progress-interval 100 --init-checkpoint models/experiments/tracknet_full_20260519/v3/phase1_ablation_20260519_222421/04_subtract_window_focal_gaussian/TrackNet_best.pt 2>&1 | tee models/experiments/tracknet_full_20260519/v3_scale/20260520_round02_gate_long/gate_1024/train.log"
```

- Log: `models/experiments/tracknet_full_20260519/v3_scale/20260520_round02_gate_long/gate_1024/train.log`
- Metrics: `models/experiments/tracknet_full_20260519/v3_scale/20260520_round02_gate_long/gate_1024/metrics.json`

Long 4096 / 3ep:

```bash
flock /tmp/fullpipelinebadminton_gpu.lock -c "stdbuf -oL -eL conda run -n badminton_full --no-capture-output python scripts/train_tracknet_v3.py --data-root /home/gang/gang_study/Data/Badminton_data/TrackNetV2 --output-dir models/experiments/tracknet_full_20260519/v3_scale/20260520_round02_gate_long/long_4096_3ep --epochs 3 --limit-windows 4096 --train-offset-windows 0 --eval-limit-windows 1024 --eval-offset-windows 60000 --batch-size 4 --device cuda --input-size 512x288 --sigma 2.5 --lr 0.0001 --weight-decay 0.0001 --eval-mode weight --seq-len 8 --sliding-step 1 --bg-mode subtract --median-strategy window --loss focal --heatmap-target gaussian --threshold 0.5 --metric-tolerance-px 10 --eval-split train --progress-interval 200 --init-checkpoint models/experiments/tracknet_full_20260519/v3/phase1_ablation_20260519_222421/04_subtract_window_focal_gaussian/TrackNet_best.pt 2>&1 | tee models/experiments/tracknet_full_20260519/v3_scale/20260520_round02_gate_long/long_4096_3ep/train.log"
```

- Logs: `models/experiments/tracknet_full_20260519/v3_scale/20260520_round02_gate_long/long_4096_3ep/train.log`, `models/experiments/tracknet_full_20260519/v3_scale/20260520_round02_gate_long/long_4096_3ep/eval.log`
- Metrics: `models/experiments/tracknet_full_20260519/v3_scale/20260520_round02_gate_long/long_4096_3ep/metrics.json`
- Best checkpoint: `models/experiments/tracknet_full_20260519/v3_scale/20260520_round02_gate_long/long_4096_3ep/TrackNet_best.pt`

Final Test-minus-corrupt-video:

```bash
flock /tmp/fullpipelinebadminton_gpu.lock -c "stdbuf -oL -eL conda run -n badminton_full --no-capture-output python scripts/train_tracknet_v3.py --data-root /home/gang/gang_study/Data/Badminton_data/TrackNetV2 --output-dir models/experiments/tracknet_full_20260519/v3_scale/20260520_round02_gate_long/final_eval_long_best --epochs 0 --limit-windows 1 --batch-size 1 --device cuda --input-size 512x288 --sigma 2.5 --eval-mode weight --seq-len 8 --sliding-step 1 --bg-mode subtract --median-strategy window --loss focal --heatmap-target gaussian --threshold 0.5 --metric-tolerance-px 10 --metric-tolerances 5,10,20 --eval-split test --progress-interval 200 --eval-only --skip-bad-windows --exclude-video /home/gang/gang_study/Data/Badminton_data/TrackNetV2/Test/match2/video/2_08_12.mp4 --exclude-video-reason 'corrupt/partial video' --eval-checkpoint models/experiments/tracknet_full_20260519/v3_scale/20260520_round02_gate_long/long_4096_3ep/TrackNet_best.pt 2>&1 | tee models/experiments/tracknet_full_20260519/v3_scale/20260520_round02_gate_long/final_eval_long_best/eval.log"
```

- Logs: `models/experiments/tracknet_full_20260519/v3_scale/20260520_round02_gate_long/final_eval_long_best/eval.log`, `models/experiments/tracknet_full_20260519/v3_scale/20260520_round02_gate_long/final_eval_long_best/train.log`
- Metrics: `models/experiments/tracknet_full_20260519/v3_scale/20260520_round02_gate_long/final_eval_long_best/final_test_metrics.json`

## Results

| Run | Split | Windows | Epochs | F1@10 | Precision | Recall | MAE | RMSE | FP1 | FP2 | FN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gate_512 | train-val | 512 | 1 | 0.8404 | 0.9942 | 0.7278 | 1.4134 | 1.9568 | 2 | 0 | 129 |
| gate_1024 | train-val | 1024 | 1 | 0.8798 | 0.9792 | 0.7987 | 1.8610 | 6.8551 | 6 | 10 | 190 |
| long_4096_3ep epoch0 | train-val | 1024 eval | 1/3 | 0.8876 | 0.9735 | 0.8157 | 2.1674 | 8.7953 | 8 | 13 | 174 |
| long_4096_3ep epoch1 | train-val | 1024 eval | 2/3 | 0.8830 | 0.9744 | 0.8072 | 1.6405 | 6.3502 | 10 | 10 | 182 |
| long_4096_3ep epoch2 best | train-val | 1024 eval | 3/3 | 0.9052 | 0.9686 | 0.8496 | 2.5719 | 16.2504 | 12 | 14 | 142 |

Final Test-minus-corrupt-video for `long_4096_3ep/TrackNet_best.pt`:

| Tolerance | F1 | Precision | Recall | MAE | RMSE | FP1 | FP2 | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 px | 0.7236 | 0.8123 | 0.6524 | 5.3094 | 22.4552 | 116 | 1391 | 3474 |
| 10 px | 0.8481 | 0.9520 | 0.7647 | 5.3094 | 22.4552 | 116 | 269 | 2352 |
| 20 px | 0.8631 | 0.9689 | 0.7782 | 5.3094 | 22.4552 | 116 | 134 | 2217 |

Per-match F1@10:

| Match | F1@10 | Precision | Recall |
| --- | ---: | ---: | ---: |
| Test/match1 | 0.8592 | 0.9558 | 0.7804 |
| Test/match2 | 0.8319 | 0.9534 | 0.7379 |
| Test/match3 | 0.8493 | 0.9472 | 0.7698 |

## Decision

The 1024 gate was better than 512 and made a small controlled long run reasonable. The 4096-window 3-epoch run improved train-val F1@10 to 0.9052, but final Test-minus-corrupt-video F1@10 was 0.8481.

This is below both the current V3 keeper benchmark of 0.8964 and the V4-lite previous best of 0.902224087284935. Do not replace the current V3 demo/checkpoint with this round02 result.

## Notes And Pitfalls

- Gate validation and long validation used a train split offset window sample, not Test. The validation F1 improved with more training windows, but it overestimated Test transfer.
- Final Test recall remained low at tolerance 10: 0.7647, with 2352 FN. Precision was high at 0.9520, so the failure mode is mostly missed visible balls rather than excessive false positives.
- The best train-val checkpoint was epoch2, but its validation RMSE rose to 16.2504. This makes the improved F1 less clean than the scalar score suggests.
- The final evaluation excluded the known corrupt/partial video and recorded `excluded_videos.json`, `skipped_windows.jsonl`, and `data_errors.jsonl` in `final_eval_long_best`.
- The run produced all logs with phase/batch nodes. No additional training or evaluation was launched after the final Test result.

## Next Steps

- Keep the existing V3 demo/checkpoint and V4-lite previous best as stronger references.
- Before another V3 long run, add or run threshold/smoothing sweeps on the existing round02 checkpoint to confirm whether recall can be recovered without retraining.
- Revisit validation construction: the current train-offset validation did not predict Test-minus-corrupt-video behavior. A match-stratified train-val or fixed held-out match protocol is more useful for gate decisions.
- Investigate missed-ball clusters per Test match, especially Test/match2 where F1@10 was lowest at 0.8319.

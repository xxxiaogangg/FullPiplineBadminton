# Action Trajectory Fusion Round 03 Report

## Summary

Round 03 validated that TrackNet trajectory features can improve small action-model training, but also exposed that full trajectory filling must be optimized before a full run. TrackNet trajectory filling is not action-model training; it is a heavy sidecar generation step with its own I/O and preprocessing costs.

The full weighted TrackNet evaluation/generation path was stopped because it was too slow on uncached 1080p JPG sources. The next path is to build a `512x288` frame cache first, then rerun TrackNet sidecar generation and action training from cached frames.

Update 2026-05-20: for action recognition, full 30-frame trajectory generation is no longer the default operating assumption. A hit-centered window is the preferred realtime path, but the feature schema must distinguish `shuttle.evaluated=false` from `visible=false`; otherwise frames outside the TrackNet window are incorrectly treated as missed shuttle observations.

## Preserved Results

### 512 Weight Gate

- Shots: `512`
- Failed: `0`
- `>=10` visible ratio: `0.871`
- Visibility: `0.7645`

### 512 ST-GCN++ Fusion Small Training

| Features | Top-1 | Macro F1 |
| --- | ---: | ---: |
| `pose_only` | `0.33` | `0.120` |
| `pose+traj` | `0.39` | `0.232` |
| `pose+traj+court_lite` | `0.46` | `0.298` |

### 512 Cached Non-Overlap Gate, Threshold 0.4

| Trajectory Scope | Cached Bytes | TrackNet Time | Evaluated Frames | Evaluated Visibility | GE8 Evaluated-Shot Ratio | Top-1 Best | Macro F1 Best |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full30` | `578MB` | `215s` | `15360` | n/a | n/a | `0.48` | `0.336` |
| `hit±8` | `328MB` | `134s` | `8704` | `0.807` | `0.869` | `0.40` | `0.241` |
| `hit±12` | `482MB` | `190s` | `12800` | `0.799` | `0.916` | `0.48` | `0.299` |

The table uses the post-fix feature schema with a `shuttle_evaluated` sequence channel. Best action-model metrics are from the same 512-shot short ST-GCN++ fusion matrix:

- `full30`: best `pose+traj+court_lite`, Top-1 `0.48`, Macro F1 `0.336`.
- `hit±8`: too narrow; best Macro F1 `0.241`.
- `hit±12`: viable realtime candidate; Top-1 matches `full30`, but Macro F1 remains about `0.037` lower.

## Pitfall

The model consumes `512x288` inputs, but the available source frames are 1080p JPGs. The observed full-run bottleneck is decode, resize, and filesystem I/O. Weighted evaluation is useful and stable as a gate, but running it directly over the full uncached frame set is too slow.

Non-overlap inference is a better throughput proxy for real-time use and should be included in the next benchmark pass.

For hit-window generation, do not compute quality gates over the full 30-frame clip. Use evaluated-window metrics:

- `evaluated_frames`
- `visible_evaluated_frames`
- `evaluated_visibility_ratio`
- `shots_with_ge8_visible_evaluated_frames_ratio`

The legacy `visibility_ratio` remains useful for full-clip sidecars, but it penalizes hit-window datasets by counting intentionally skipped frames.

## Next Operating Plan

1. Use `hit±12` as the next realtime-oriented trajectory sidecar candidate.
2. Keep `full30` as the offline upper-bound baseline, not as the default realtime path.
3. Do not launch full sidecar generation before a sampled gate reports cache size, evaluated visibility, throughput, and action-model delta.
4. If `hit±12` is promoted to a longer run, keep node logs and matrix logs enabled and run candidates sequentially under the GPU lock.

This follows the `AGENTS.md` long-run preflight rule: estimate scale and throughput, validate cache/downsampling choices, and avoid launching full long tasks directly from uncached 1080p sources.

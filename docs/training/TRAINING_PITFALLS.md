# Training Pitfalls

## 1. Warm-Start Fine-Tuning Can Damage V2

The V2 fine-tune showed that starting from a good checkpoint does not guarantee improvement. Later epochs could improve local training behavior while degrading the useful detection balance on evaluation.

Controls added:

- Keep V2 as a fixed baseline after the conservative fine-tune.
- Select checkpoints by validation behavior instead of assuming later epochs are better.
- Avoid using the Test split for checkpoint selection.
- Keep training logs and history JSON so regressions can be audited.

## 2. Full Evaluation Can Be Blocked By One Bad Video

The V3 final test initially failed on a corrupt/partial video:

`/home/gang/gang_study/Data/Badminton_data/TrackNetV2/Test/match2/video/2_08_12.mp4`

Window-level retry still caused timeouts and memory pressure. The practical fix was to support video-level exclusion, record the excluded video and skipped window count, and continue evaluation on the remaining valid Test data.

Controls added:

- `scripts/train_tracknet_v3.py` supports bad-window handling and video-level exclusion.
- Evaluation writes `data_errors.jsonl`, `skipped_windows.jsonl`, and `metrics.json`.
- Final reports must state excluded videos before comparing models.
- Full training/evaluation commands must write logs and phase nodes as required by `AGENTS.md`.

## 3. TrackNet Trajectory Fill Is Not Action Training

Round 03 action-fusion work exposed a planning mistake: running TrackNet to fill trajectory sidecars is data generation for the action model, not action-model training itself. It must be treated as a full-dataset generation/evaluation workload and preflighted before launch.

Observed bottleneck:

- The model input is `512x288`, but the source JPG frames are 1080p.
- The slow path is dominated by JPG decode, resize, and filesystem I/O, not only TrackNet inference.
- Weighted evaluation was stable as a quality gate, but too slow for unprepared full-dataset use.
- Non-overlap inference is closer to real-time behavior and is the better default for throughput checks.

Controls added:

- Before full TrackNet sidecar generation, build or verify a `512x288` frame cache.
- Benchmark cached `512x288` frames before committing to the full run.
- Use sampled gates for quality and throughput before scaling out.
- Treat cache creation, TrackNet sidecar generation, and action-model training as separate phases with separate logs and estimates.

## 4. Hit-Window Trajectory Needs A Different Quality Gate

For action recognition, the shuttle trajectory should usually focus on a hit-centered window instead of blindly filling every frame. The first `hit±8` pass was fast, but the old full-clip visibility gate made the data look worse than it was because frames outside the selected window were counted as missed shuttle detections.

Controls added:

- Mark skipped frames as `shuttle.evaluated=false`; do not conflate them with `visible=false`.
- Add `shuttle_evaluated` to trajectory sequence features so the action model can distinguish skipped frames from failed detections.
- Gate hit-window sidecars with `evaluated_visibility_ratio` and `shots_with_ge8_visible_evaluated_frames_ratio`.
- Current 512-shot result: `hit±8` is too narrow; `hit±12` is the practical realtime candidate, while `full30` remains the offline upper-bound baseline.

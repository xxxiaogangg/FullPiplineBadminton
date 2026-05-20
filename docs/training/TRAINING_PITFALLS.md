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

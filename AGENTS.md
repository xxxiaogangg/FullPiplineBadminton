# Agent Operating Rules

## Long-Run Preflight

Before starting any long-running full training, full-dataset evaluation, or full-dataset generation job, the agent must first complete a documented preflight check.

- Review local docs, prior reports, scripts, and available benchmark logs before launching the full job.
- Estimate input scale, expected I/O volume, source and model resolutions, decode/resize cost, throughput, and wall-clock time.
- Identify and propose practical optimizations before the full run, including cache reuse or creation, downsampling, sampled gates, non-overlap/stride choices, and parallel preprocessing when applicable.
- Validate the chosen path with a small local benchmark or sampled gate when practical.
- Do not launch the full long-running job until the preflight findings and optimization plan have been reported to the user.
- These preflight requirements do not relax the logging and serialization rules below.

## Model Training Logging

Any agent that starts model training or full-dataset evaluation must make progress observable.

- Every training/evaluation command must write a log file under the run output directory, for example `run.log`, `train.log`, or `eval.log`.
- If the script does not have built-in logging, run it with line-buffered stdout/stderr and `tee`, for example:

  ```bash
  stdbuf -oL -eL conda run -n badminton_full python scripts/run_tracknet_experiment.py ... 2>&1 | tee "$OUTPUT_DIR/run.log"
  ```

- Long-running scripts must print clear phase nodes:
  - `START`
  - `DATASET_SCAN`
  - `MANIFEST_READY`
  - `CHECKPOINT_LOAD`
  - `TRAIN_START`
  - `EPOCH_START`
  - `EPOCH_END`
  - `EVAL_START`
  - `EVAL_END`
  - `FINAL_TEST_START`
  - `FINAL_TEST_END`
  - `ARTIFACTS_WRITTEN`
  - `DONE` or `FAILED`
- During training, print periodic progress at least once every 1-5 minutes, or at a fixed batch interval. Include epoch, batch, elapsed time, loss, learning rate, GPU memory when available, and current validation metric if available.
- During full evaluation, print periodic progress with processed windows/frames, current video or match id, elapsed time, and estimated remaining work when practical.
- The agent supervising a run must report the log path, output directory, current phase, and latest visible metrics in status updates. Do not leave the user waiting with no indication of whether the job is scanning data, training, evaluating, or stuck.
- Training runs must still be serialized unless explicitly authorized otherwise. Logging does not justify running multiple model trainings at the same time.
- On failure, preserve the log file and report the last relevant error lines, command, output directory, and whether partial artifacts are usable.

These rules apply to TrackNetV2, TrackNetV3, TrackNetV4-like, pose/action sidecar generation, and any future model training jobs in this repository.

# FullPiplineBadminton Demo

This repo is packaged as a local 10-rally demo for joint development. The demo config avoids runtime imports from sibling directories such as `../2DActionRecognition`, `../TrackNetV2`, and `../CodeStore/SoloShuttlePose`.

## Directory Layout

- `configs/pipelines/demo_bwf_10.yaml`: self-contained 10-rally demo pipeline config.
- `configs/action/ctrgcn_coco17/`: CTR-GCN inference config, label map, and evaluation remap.
- `third_party/tracknet_v2/`: minimal TrackNetV2 model code required at inference time.
- `third_party/solo_shuttle_pose/`: minimal SoloShuttlePose court/net detector code required at inference time.
- `third_party/mmaction2/`: minimal local MMAction2 package plus CTR-GCN project model code.
- `models/`: local heavyweight model artifacts. These files are ignored by git.
- `demo_assets/annotations/`: copied BWF annotation JSON for the 10-rally sample.
- `tests/fixtures/media/real_rallies/`: 10 local rally clips. These `.mp4` files are ignored by git.
- `runs/`: generated pipeline/replay output. Ignored by git.

## Environment

Use a Python environment with the vision dependencies installed. Set `PY` once, then reuse it in the commands below:

```bash
PY=${PY:-python}
```

Run commands from the repo root:

```bash
cd FullPiplineBadminton
```

## Local Artifacts

Large artifacts are intentionally not uploaded. A developer needs to place these files locally:

- `models/tracknet_v2/best_model.pth`
- `models/openmmlab/yolox_l_8x8_300e_coco_20211126_140236-d3bd2b23.pth`
- `models/openmmlab/rtmpose-l_simcc-coco_pt-aic-coco_420e-256x192-1352a4d2_20230127.pth`
- `models/solo_shuttle_pose/court_kpRCNN.pth`
- `models/solo_shuttle_pose/net_kpRCNN.pth`
- `models/ctrgcn_coco17/ctrgcn_exp8_cb_focal/best_acc_mean1_epoch_70.pth`
- `tests/fixtures/media/real_rallies/rally_01_evt_def580_to_evt_ec447c.mp4`
- `tests/fixtures/media/real_rallies/rally_02_evt_447bbc_to_evt_e88384.mp4`
- `tests/fixtures/media/real_rallies/rally_03_evt_4571f1_to_evt_17a40d.mp4`
- `tests/fixtures/media/real_rallies/rally_04_evt_64f593_to_evt_f43365.mp4`
- `tests/fixtures/media/real_rallies/rally_05_evt_e7be19_to_evt_3d1e3a.mp4`
- `tests/fixtures/media/real_rallies/rally_06_evt_ebadfb_to_evt_a4f3f4.mp4`
- `tests/fixtures/media/real_rallies/rally_07_evt_bc4662_to_evt_cc684a.mp4`
- `tests/fixtures/media/real_rallies/rally_08_evt_e67dc6_to_evt_8821c5.mp4`
- `tests/fixtures/media/real_rallies/rally_09_evt_f36867_to_evt_427c91.mp4`
- `tests/fixtures/media/real_rallies/rally_10_evt_d6cc10_to_evt_819cff.mp4`

On the original workstation, these were copied from the sibling runtime repos and source data. In a shared setup, distribute them through shared storage and keep the same destination paths.

## Run Pipeline

```bash
VIDEO="$PWD/tests/fixtures/media/real_rallies/rally_01_evt_def580_to_evt_ec447c.mp4"
ANN="$PWD/demo_assets/annotations/bwf_asy_hanyue_2025_china_masters.json"

$PY scripts/run_pipeline.py \
  --video "$VIDEO" \
  --annotation "$ANN" \
  --config configs/pipelines/demo_bwf_10.yaml \
  --runs-dir runs
```

The command prints a new run directory, for example `runs/run_YYYYMMDDTHHMMSSZ_xxxxxxxx`.

## Render Replay

```bash
RUN_ID=run_YYYYMMDDTHHMMSSZ_xxxxxxxx
$PY scripts/render_replay_video.py --run-id "$RUN_ID" --runs-dir runs --max-segments 10
```

Replay videos are written under `runs/$RUN_ID/analysis/`.

## Evaluate

```bash
$PY scripts/evaluate_action_predictions.py \
  --run-dir "runs/$RUN_ID" \
  --annotation-json "$ANN" \
  --label-remap configs/action/ctrgcn_coco17/minor_label_remap_group24.json

$PY scripts/evaluate_hit_alignment.py \
  --run-dir "runs/$RUN_ID" \
  --annotation-json "$ANN"
```

## UI

The vision environment above does not necessarily include the web dependencies. On this workstation, `badminton_full` runs the pipeline but does not have `fastapi`; use an environment with the `pyproject.toml` app dependencies installed for UI inspection.

```bash
PYTHONPATH=src python -m uvicorn badminton_platform.ui.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/runs?runs_dir=runs`, then open the latest run. If port `8000` is busy, use another port such as `8001`. The raw and AI replay endpoints use `variant=raw_replay` and `variant=ai_replay`.

## Git Hygiene

`.gitignore` keeps generated runs, model weights, and video files out of git. Commit code, configs, annotations, tests, and docs; do not commit `*.pth`, `*.pt`, `*.mp4`, or `runs/`.

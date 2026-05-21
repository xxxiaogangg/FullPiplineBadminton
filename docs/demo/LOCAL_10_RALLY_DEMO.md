# 10-Rally Local Demo

The local demo now uses TrackNetV3 for shuttle detection through `configs/pipelines/demo_bwf_10.yaml`.

## Runtime Layout

- `configs/pipelines/demo_bwf_10.yaml`: self-contained 10-rally demo pipeline config, using TrackNetV3.
- `configs/action/ctrgcn_coco17/`: CTR-GCN inference config, label map, and evaluation remap.
- `src/badminton_platform/models/tracknet_v3.py`: local TrackNetV3 model definition.
- `third_party/solo_shuttle_pose/`: minimal SoloShuttlePose court/net detector code required at inference time.
- `third_party/mmaction2/`: minimal local MMAction2 package plus CTR-GCN project model code.
- `models/`: local heavyweight model artifacts. These files are ignored by git.
- `demo_assets/annotations/`: copied BWF annotation JSON for the 10-rally sample.
- `tests/fixtures/media/real_rallies/`: 10 local rally clips. These `.mp4` files are ignored by git.
- `runs/`: generated pipeline/replay output. Ignored by git.

## Local Artifacts

Large artifacts stay local. The V3 demo needs these files:

- `models/experiments/tracknet_full_20260519/v3/phase2_medium_20260519_232158/TrackNet_best.pt`
- `models/openmmlab/yolox_l_8x8_300e_coco_20211126_140236-d3bd2b23.pth`
- `models/openmmlab/rtmpose-l_simcc-coco_pt-aic-coco_420e-256x192-1352a4d2_20230127.pth`
- `models/solo_shuttle_pose/court_kpRCNN.pth`
- `models/solo_shuttle_pose/net_kpRCNN.pth`
- `models/ctrgcn_coco17/ctrgcn_exp8_cb_focal/best_acc_mean1_epoch_70.pth`
- `demo_assets/annotations/bwf_asy_hanyue_2025_china_masters.json`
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

## Run Pipeline

Run from the repo root:

```bash
VIDEO="$PWD/tests/fixtures/media/real_rallies/rally_01_evt_def580_to_evt_ec447c.mp4"
ANN="$PWD/demo_assets/annotations/bwf_asy_hanyue_2025_china_masters.json"

PYTHONPATH=src conda run -n badminton_full --no-capture-output python scripts/run_pipeline.py \
  --video "$VIDEO" \
  --annotation "$ANN" \
  --config configs/pipelines/demo_bwf_10.yaml \
  --runs-dir runs
```

The command prints a new run directory, for example `runs/run_YYYYMMDDTHHMMSSZ_xxxxxxxx`.

## Render Replay

```bash
RUN_ID=run_YYYYMMDDTHHMMSSZ_xxxxxxxx
PYTHONPATH=src conda run -n badminton_full --no-capture-output python scripts/render_replay_video.py --run-id "$RUN_ID" --runs-dir runs --max-segments 10
```

Replay videos are written under `runs/$RUN_ID/analysis/`.

## UI

```bash
PYTHONPATH=src python -m uvicorn badminton_platform.ui.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/runs?runs_dir=runs`, then open the latest run. If port `8000` is busy, use another port such as `8001`.

The New Run page now pre-fills the V3 demo video, config, and annotation paths.

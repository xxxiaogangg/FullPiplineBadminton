from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from badminton_platform.training.tracknet_data import (
    gaussian_heatmap,
    labels_to_heatmaps,
    nearby_video,
    parse_input_size,
    parse_tracknet_csv,
    scan_tracknet_dataset,
    scan_tracknet_v2_dataset,
)
from badminton_platform.training.tracknet_protocol import build_dataset_manifest, compute_protocol_metrics


def test_scan_tracknet_v2_dataset_pairs_csv_sibling_video_dir(tmp_path):
    match = tmp_path / "Professional" / "match1"
    csv_dir = match / "csv"
    video_dir = match / "video"
    csv_dir.mkdir(parents=True)
    video_dir.mkdir()
    csv_path = csv_dir / "1_01_02_ball.csv"
    video_path = video_dir / "1_01_02.mp4"
    video_path.write_bytes(b"fake")
    csv_path.write_text(
        "Frame,Visibility,X,Y\n"
        "0,1,100,200\n"
        "1,0,0,0\n"
        "2,1,110,210\n"
        "3,1,120,220\n",
        encoding="utf-8",
    )

    windows = scan_tracknet_v2_dataset(tmp_path, split="train")

    assert len(windows) == 1
    assert windows[0].video_path == video_path
    assert windows[0].frame_indices == (0, 1, 2)
    assert windows[0].labels[1].visible is False
    assert nearby_video(csv_path) == video_path


def test_scan_tracknet_dataset_honors_sliding_step(tmp_path):
    match = tmp_path / "Professional" / "match1"
    csv_dir = match / "csv"
    video_dir = match / "video"
    csv_dir.mkdir(parents=True)
    video_dir.mkdir()
    (video_dir / "clip.mp4").write_bytes(b"fake")
    (csv_dir / "clip_ball.csv").write_text(
        "Frame,Visibility,X,Y\n" + "".join(f"{idx},1,{idx + 1},{idx + 2}\n" for idx in range(6)),
        encoding="utf-8",
    )

    stride1 = scan_tracknet_dataset(tmp_path, seq_len=3, splits=("Professional",), sliding_step=1)
    stride3 = scan_tracknet_dataset(tmp_path, seq_len=3, splits=("Professional",), sliding_step=3)

    assert [window.frame_indices for window in stride1] == [(0, 1, 2), (1, 2, 3), (2, 3, 4), (3, 4, 5)]
    assert [window.frame_indices for window in stride3] == [(0, 1, 2), (3, 4, 5)]


def test_parse_tracknet_csv_and_heatmap_scaling(tmp_path):
    csv_path = tmp_path / "plain.csv"
    csv_path.write_text("10,1,20,40\n11,0,0,0\n12,1,40,80\n", encoding="utf-8")

    labels = parse_tracknet_csv(csv_path)
    heatmaps = labels_to_heatmaps(labels, frame_size=(200, 100), input_size=(20, 10), sigma=1.5)

    assert labels[0].frame_index == 10
    assert heatmaps.shape == (3, 10, 20)
    assert heatmaps[0, 4, 2] == pytest.approx(1.0)
    assert heatmaps[1].max() == 0.0
    assert gaussian_heatmap(5, 5, None, None, sigma=1.0, visible=False).max() == 0.0


def test_parse_input_size_requires_divisible_by_eight():
    assert parse_input_size("128x72") == (128, 72)
    with pytest.raises(ValueError, match="divisible by 8"):
        parse_input_size("127x72")


def test_evaluate_metrics_from_csv_tolerance():
    script_path = Path(__file__).resolve().parents[3] / "scripts" / "evaluate_tracknet_model.py"
    spec = importlib.util.spec_from_file_location("evaluate_tracknet_model_for_test", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    outputs = np.zeros((1, 3, 10, 20), dtype=np.float32)
    outputs[0, 0, 4, 2] = 0.9
    outputs[0, 1, 1, 1] = 0.1
    outputs[0, 2, 9, 19] = 0.9
    metas = [
        {
            "frame_size": [200, 100],
            "labels": [
                {"visible": True, "x": 25.0, "y": 45.0},
                {"visible": False, "x": None, "y": None},
                {"visible": True, "x": 40.0, "y": 80.0},
            ],
        }
    ]
    counts = {"tp": 0, "fp": 0, "fn": 0, "visible_count": 0, "total_count": 0}
    distances: list[float] = []

    module.update_metrics(outputs, metas, input_size=(20, 10), threshold=0.5, tolerance=8.0, counts=counts, distances=distances)
    metrics = module.finalize_metrics(counts, distances)

    assert metrics["visible_count"] == 2
    assert metrics["tp"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)


def test_protocol_manifest_and_threshold_tolerance_sweep(tmp_path):
    match = tmp_path / "Test" / "match1"
    csv_dir = match / "csv"
    video_dir = match / "video"
    csv_dir.mkdir(parents=True)
    video_dir.mkdir()
    (video_dir / "clip.mp4").write_bytes(b"fake")
    (csv_dir / "clip_ball.csv").write_text(
        "Frame,Visibility,X,Y\n0,1,10,10\n1,0,0,0\n2,1,20,20\n",
        encoding="utf-8",
    )
    windows = scan_tracknet_dataset(tmp_path, seq_len=3, splits=("Test",), sliding_step=3)

    manifest = build_dataset_manifest(data_root=tmp_path, train_windows=[], eval_windows=windows, config={"seq_len": 3})
    assert manifest["eval"]["splits"]["Test"]["windows"] == 1
    assert len(manifest["window_hash"]) == 64

    records = [
        {"match": "Test/match1", "confidence": 0.9, "label_visible": True, "label_x": 10, "label_y": 10, "pred_x": 11, "pred_y": 11},
        {"match": "Test/match1", "confidence": 0.1, "label_visible": False, "label_x": None, "label_y": None, "pred_x": 1, "pred_y": 1},
        {"match": "Test/match1", "confidence": 0.8, "label_visible": True, "label_x": 20, "label_y": 20, "pred_x": 40, "pred_y": 40},
    ]
    metrics = compute_protocol_metrics(records, thresholds=(0.7,), tolerances=(5.0,), requested_threshold=0.7, requested_tolerance=5.0)

    assert metrics["default"]["threshold"] == 0.7
    assert metrics["guard"]["threshold"] == 0.5
    assert metrics["threshold_sweep"]["0.5"]["5"]["tp"] == 1
    assert metrics["threshold_sweep"]["0.5"]["5"]["fp2"] == 1
    assert "Test/match1" in metrics["threshold_sweep"]["0.5"]["5"]["per_match"]


def test_run_experiment_output_dir_and_v2_safe_defaults(tmp_path):
    script_path = Path(__file__).resolve().parents[3] / "scripts" / "run_tracknet_experiment.py"
    spec = importlib.util.spec_from_file_location("run_tracknet_experiment_for_test", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    non_empty = tmp_path / "existing"
    non_empty.mkdir()
    (non_empty / "metrics.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        module._resolve_output_dir(non_empty, "tracknet_v2", False)

    args = type(
        "Args",
        (),
        {
            "route": "tracknet_v2",
            "warm_start_v2_checkpoint": tmp_path / "best_model.pth",
            "unsafe_warm_start": False,
            "lr": None,
            "backbone_lr": None,
            "head_lr": None,
            "freeze_bn": None,
            "freeze_encoder_epochs": None,
        },
    )()
    lr, backbone_lr, head_lr, freeze_bn, freeze_encoder_epochs = module._safe_v2_defaults(args)

    assert lr == pytest.approx(1e-5)
    assert backbone_lr <= 1e-6
    assert head_lr <= 3e-5
    assert freeze_bn is True
    assert freeze_encoder_epochs >= 1


def test_default_output_dirs_are_unique_and_unallocated():
    run_script = Path(__file__).resolve().parents[3] / "scripts" / "run_tracknet_experiment.py"
    run_spec = importlib.util.spec_from_file_location("run_tracknet_experiment_unique_test", run_script)
    assert run_spec is not None and run_spec.loader is not None
    run_module = importlib.util.module_from_spec(run_spec)
    run_spec.loader.exec_module(run_module)

    eval_script = Path(__file__).resolve().parents[3] / "scripts" / "evaluate_tracknet_model.py"
    eval_spec = importlib.util.spec_from_file_location("evaluate_tracknet_model_unique_test", eval_script)
    assert eval_spec is not None and eval_spec.loader is not None
    eval_module = importlib.util.module_from_spec(eval_spec)
    eval_spec.loader.exec_module(eval_module)

    first_train_dir = run_module._resolve_output_dir(None, "tracknet_v2", False)
    second_train_dir = run_module._resolve_output_dir(None, "tracknet_v2", False)
    first_eval_dir = eval_module._resolve_output_dir(None, False)
    second_eval_dir = eval_module._resolve_output_dir(None, False)

    assert first_train_dir != second_train_dir
    assert first_eval_dir != second_eval_dir
    assert not first_train_dir.exists()
    assert not second_train_dir.exists()
    assert not first_eval_dir.exists()
    assert not second_eval_dir.exists()


def test_soft_label_loss_accepts_gaussian_targets():
    torch = pytest.importorskip("torch")
    from badminton_platform.training.tracknet_losses import heatmap_loss

    logits = torch.zeros(1, 1, 4, 4, requires_grad=True)
    targets = torch.full((1, 1, 4, 4), 0.25)

    loss = heatmap_loss(torch, logits, targets, loss_name="weighted_bce_logits", positive_weight=10.0, from_logits=True)
    loss.backward()

    assert float(loss.detach()) > 0
    assert logits.grad is not None

from __future__ import annotations

import argparse
import json
import pickle
import time
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_EXISTING_DIR = Path("models/experiments/action_24class_scale/20260520_scale_01/pose_sources/existing_coco17_dataset")
DEFAULT_VITPOSE_DIR = Path(
    "models/experiments/action_24class_scale/20260520_round02_pose_sources/vitpose_h_coco17_stratified"
)
DEFAULT_OUTPUT_DIR = Path(
    "models/experiments/action_24class_scale/20260520_round02_pose_sources/pose_compare_232"
)

COCO17_EDGES = [
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 6),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a self-contained 232-shot COCO17 vs ViTPose pose comparison page.")
    parser.add_argument("--existing-dir", type=Path, default=DEFAULT_EXISTING_DIR)
    parser.add_argument("--vitpose-dir", type=Path, default=DEFAULT_VITPOSE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--preview-frames", type=int, default=30)
    parser.add_argument("--score-threshold", type=float, default=0.05)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    print({"phase": "START", "script": "build_pose_source_compare_232.py", "output_dir": str(args.output_dir)}, flush=True)
    print(
        {
            "phase": "DATASET_SCAN",
            "existing_dir": str(args.existing_dir),
            "vitpose_dir": str(args.vitpose_dir),
        },
        flush=True,
    )
    existing_rows = load_pose_rows(args.existing_dir)
    vitpose_rows = load_pose_rows(args.vitpose_dir)
    label_map = read_label_map(args.vitpose_dir / "label_map_minor.txt", fallback=args.existing_dir / "label_map_minor.txt")
    print(
        {
            "phase": "MANIFEST_READY",
            "existing_rows": len(existing_rows),
            "vitpose_rows": len(vitpose_rows),
            "labels": len(label_map),
        },
        flush=True,
    )

    pairs = build_pairs(
        existing_rows=existing_rows,
        vitpose_rows=vitpose_rows,
        label_map=label_map,
        preview_frames=args.preview_frames,
        score_threshold=args.score_threshold,
    )
    summary = build_summary(pairs, label_map=label_map, args=args)
    payload = {"summary": summary, "pairs": pairs, "skeleton_edges": COCO17_EDGES}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "comparison_pairs.json", payload, compact=True)
    (args.output_dir / "compare.html").write_text(render_html(payload), encoding="utf-8")
    write_json(args.output_dir / "summary.json", summary)
    print(
        {
            "phase": "ARTIFACTS_WRITTEN",
            "pairs": len(pairs),
            "json": str(args.output_dir / "comparison_pairs.json"),
            "html": str(args.output_dir / "compare.html"),
        },
        flush=True,
    )
    print({"phase": "DONE", "elapsed_s": round(time.perf_counter() - started, 3)}, flush=True)
    return 0


def load_pose_rows(dataset_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for split, filename in (("train", "badminton_train.pkl"), ("val", "badminton_val.pkl")):
        path = dataset_dir / filename
        with path.open("rb") as handle:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="numpy.core.numeric is deprecated", category=DeprecationWarning)
                split_rows = pickle.load(handle)
        if not isinstance(split_rows, list):
            raise ValueError(f"expected list pkl: {path}")
        for row in split_rows:
            copied = dict(row)
            copied.setdefault("holdout_split", split)
            copied["_source_split_file"] = split
            rows.append(copied)
    return rows


def read_label_map(path: Path, *, fallback: Path | None = None) -> dict[int, str]:
    target = path if path.exists() else fallback
    if target is None or not target.exists():
        return {}
    labels: dict[int, str] = {}
    for line in target.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        name, raw_id = line.rsplit(maxsplit=1)
        labels[int(raw_id)] = name
    return labels


def build_pairs(
    *,
    existing_rows: list[dict[str, Any]],
    vitpose_rows: list[dict[str, Any]],
    label_map: dict[int, str],
    preview_frames: int,
    score_threshold: float,
) -> list[dict[str, Any]]:
    existing_by_video = index_rows(existing_rows)
    pairs = []
    missing = []
    for vitpose in sorted(vitpose_rows, key=sort_key):
        video_path = str(vitpose.get("video_path", ""))
        existing = existing_by_video.get(video_path)
        if existing is None:
            missing.append(video_path)
            continue
        label_id = int(vitpose.get("label", existing.get("label", -1)))
        if int(existing.get("label", label_id)) != label_id:
            raise ValueError(f"label mismatch for {video_path}: existing={existing.get('label')} vitpose={label_id}")
        split = str(vitpose.get("holdout_split", existing.get("holdout_split", "unknown")))
        existing_pose = pose_payload(existing, preview_frames=preview_frames, score_threshold=score_threshold)
        vitpose_pose = pose_payload(vitpose, preview_frames=preview_frames, score_threshold=score_threshold)
        pairs.append(
            {
                "id": len(pairs),
                "video_path": video_path,
                "short_name": short_name(video_path),
                "holdout_split": split,
                "label": label_id,
                "label_name": str(vitpose.get("label_minor") or existing.get("label_minor") or label_map.get(label_id, label_id)),
                "label_map_name": label_map.get(label_id, ""),
                "existing": existing_pose,
                "vitpose": vitpose_pose,
                "delta": metric_delta(existing_pose["metrics"], vitpose_pose["metrics"]),
            }
        )
    if missing:
        raise ValueError(f"missing existing COCO17 rows for {len(missing)} ViTPose shots; first={missing[0]}")
    return pairs


def index_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    duplicates = []
    for row in rows:
        key = str(row.get("video_path", ""))
        if not key:
            raise ValueError("row missing video_path")
        if key in indexed:
            duplicates.append(key)
        indexed[key] = row
    if duplicates:
        raise ValueError(f"duplicate video_path rows are not supported; first={duplicates[0]}")
    return indexed


def sort_key(row: dict[str, Any]) -> tuple[str, int, str]:
    return (str(row.get("holdout_split", "")), int(row.get("label", -1)), str(row.get("video_path", "")))


def pose_payload(row: dict[str, Any], *, preview_frames: int, score_threshold: float) -> dict[str, Any]:
    keypoint = np.asarray(row["keypoint"], dtype=np.float32)
    if keypoint.ndim != 4 or keypoint.shape[-1] < 3:
        raise ValueError(f"expected keypoint shape (M,T,V,3+), got {keypoint.shape}")
    person = keypoint[0, :preview_frames, :, :3]
    metrics = pose_metrics(keypoint, score_threshold=score_threshold)
    return {
        "pose_source": str(row.get("pose_source", row.get("source_type", "existing_coco17"))),
        "keypoint_shape": list(keypoint.shape),
        "total_frames": int(row.get("total_frames", keypoint.shape[1])),
        "metrics": metrics,
        "keypoints": round_nested(person),
    }


def pose_metrics(keypoint: np.ndarray, *, score_threshold: float = 0.05) -> dict[str, float | int]:
    scores = keypoint[..., 2]
    coords = keypoint[..., :2]
    valid = scores > score_threshold
    valid_scores = scores[valid]
    wrist = scores[..., [9, 10]]
    wrist_scores = wrist[wrist > score_threshold]
    frame_valid = (scores[0] > score_threshold).mean(axis=1) >= 0.5 if scores.ndim == 3 else np.asarray([])
    person_coords = coords[0] if coords.ndim == 4 else coords
    person_scores = scores[0] if scores.ndim == 3 else scores
    jitter = 0.0
    if person_coords.shape[0] > 1:
        pair_valid = (person_scores[1:] > score_threshold) & (person_scores[:-1] > score_threshold)
        diffs = np.linalg.norm(person_coords[1:] - person_coords[:-1], axis=-1)
        if pair_valid.any():
            jitter = float(diffs[pair_valid].mean())
    return {
        "pose_coverage": float(valid.mean()) if valid.size else 0.0,
        "missing_ratio": float(1.0 - valid.mean()) if valid.size else 1.0,
        "mean_keypoint_score": float(valid_scores.mean()) if valid_scores.size else 0.0,
        "wrist_score": float(wrist_scores.mean()) if wrist_scores.size else 0.0,
        "temporal_jitter": jitter,
        "effective_frames": int(frame_valid.sum()) if frame_valid.size else 0,
    }


def metric_delta(existing: dict[str, float | int], vitpose: dict[str, float | int]) -> dict[str, float]:
    keys = ["pose_coverage", "missing_ratio", "mean_keypoint_score", "wrist_score", "temporal_jitter", "effective_frames"]
    return {key: float(vitpose[key]) - float(existing[key]) for key in keys}


def round_nested(array: np.ndarray) -> list[Any]:
    rounded = np.round(array.astype(float), 5)
    return rounded.tolist()


def short_name(video_path: str) -> str:
    parts = Path(video_path).parts
    if len(parts) >= 4:
        return "/".join(parts[-4:])
    return video_path


def build_summary(pairs: list[dict[str, Any]], *, label_map: dict[int, str], args: argparse.Namespace) -> dict[str, Any]:
    split_counts = Counter(str(pair["holdout_split"]) for pair in pairs)
    label_counts = Counter(int(pair["label"]) for pair in pairs)
    metrics = {
        "existing": summarize_metrics([pair["existing"]["metrics"] for pair in pairs]),
        "vitpose": summarize_metrics([pair["vitpose"]["metrics"] for pair in pairs]),
        "delta": summarize_metrics([pair["delta"] for pair in pairs]),
    }
    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "pair_count": len(pairs),
        "existing_dir": str(args.existing_dir),
        "vitpose_dir": str(args.vitpose_dir),
        "output_dir": str(args.output_dir),
        "preview_frames": int(args.preview_frames),
        "score_threshold": float(args.score_threshold),
        "split_counts": dict(sorted(split_counts.items())),
        "label_distribution": {str(label): label_counts[label] for label in sorted(label_counts)},
        "label_map": {str(key): value for key, value in sorted(label_map.items())},
        "metrics": metrics,
        "notes": [
            "This artifact is for visual pose-source comparison only.",
            "It does not train action recognition models and does not require GPU.",
        ],
    }


def summarize_metrics(rows: list[dict[str, float | int]]) -> dict[str, dict[str, float | int]]:
    if not rows:
        return {}
    result = {}
    for key in rows[0]:
        values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
        result[key] = {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    return result


def write_json(path: Path, data: dict[str, Any], *, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    else:
        text = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True)
    path.write_text(text + "\n", encoding="utf-8")


def render_html(payload: dict[str, Any]) -> str:
    embedded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Pose Source Compare 232</title>
  <style>
    :root {{
      --bg: #f6f5f2;
      --panel: #ffffff;
      --text: #202124;
      --muted: #62666d;
      --line: #d7d4cd;
      --accent: #146c63;
      --accent-2: #b44d36;
      --track: #27496d;
      --good: #176c43;
      --bad: #9a3412;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      letter-spacing: 0;
    }}
    header {{
      padding: 20px 28px 12px;
      border-bottom: 1px solid var(--line);
      background: #fbfaf7;
    }}
    h1 {{
      margin: 0 0 6px;
      font-size: 24px;
      line-height: 1.25;
      font-weight: 720;
    }}
    .subline {{
      display: flex;
      gap: 16px;
      flex-wrap: wrap;
      color: var(--muted);
      font-size: 13px;
    }}
    main {{
      padding: 18px 28px 28px;
      display: grid;
      gap: 16px;
    }}
    .controls {{
      display: grid;
      grid-template-columns: minmax(160px, 220px) minmax(160px, 220px) minmax(260px, 1fr) minmax(220px, 280px);
      gap: 12px;
      align-items: end;
    }}
    label {{
      display: grid;
      gap: 6px;
      color: var(--muted);
      font-size: 12px;
      font-weight: 650;
      text-transform: uppercase;
    }}
    select, input[type="range"] {{
      width: 100%;
    }}
    select {{
      min-height: 36px;
      padding: 6px 10px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: var(--panel);
      color: var(--text);
      font-size: 14px;
    }}
    .sample-title {{
      display: flex;
      justify-content: space-between;
      gap: 12px;
      align-items: baseline;
      padding-top: 4px;
    }}
    .sample-title h2 {{
      margin: 0;
      font-size: 18px;
      line-height: 1.35;
    }}
    .sample-title code {{
      color: var(--muted);
      font-size: 12px;
      overflow-wrap: anywhere;
    }}
    .metric-strip {{
      display: grid;
      grid-template-columns: repeat(6, minmax(120px, 1fr));
      gap: 8px;
    }}
    .metric {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 10px;
    }}
    .metric b {{
      display: block;
      font-size: 11px;
      color: var(--muted);
      text-transform: uppercase;
      margin-bottom: 4px;
    }}
    .metric span {{
      font-variant-numeric: tabular-nums;
      font-weight: 720;
    }}
    .metric small {{
      display: block;
      margin-top: 2px;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
    }}
    .compare {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
    }}
    .pane {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      overflow: hidden;
    }}
    .pane-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      padding: 10px 12px;
      border-bottom: 1px solid var(--line);
      font-weight: 760;
    }}
    .pane-head span {{
      color: var(--muted);
      font-weight: 520;
      font-size: 12px;
      font-variant-numeric: tabular-nums;
    }}
    canvas {{
      display: block;
      width: 100%;
      aspect-ratio: 16 / 10;
      background: #fdfcf8;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      overflow: hidden;
      font-size: 13px;
    }}
    th, td {{
      padding: 9px 10px;
      border-bottom: 1px solid var(--line);
      text-align: right;
      font-variant-numeric: tabular-nums;
    }}
    th:first-child, td:first-child {{ text-align: left; }}
    tr:last-child td {{ border-bottom: 0; }}
    th {{
      color: var(--muted);
      background: #fbfaf7;
      font-size: 11px;
      text-transform: uppercase;
    }}
    .pos {{ color: var(--good); }}
    .neg {{ color: var(--bad); }}
    @media (max-width: 900px) {{
      header, main {{ padding-left: 16px; padding-right: 16px; }}
      .controls, .compare, .metric-strip {{ grid-template-columns: 1fr; }}
      .sample-title {{ display: grid; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>Pose Source Compare 232</h1>
    <div class="subline">
      <span id="pairCount"></span>
      <span>Existing COCO17 vs ViTPose-H</span>
      <span>Self-contained, CPU-generated</span>
    </div>
  </header>
  <main>
    <section class="controls">
      <label>Split<select id="splitFilter"></select></label>
      <label>Label<select id="labelFilter"></select></label>
      <label>Sample<select id="sampleSelect"></select></label>
      <label>Frame <span id="frameText"></span><input id="frameRange" type="range" min="0" max="0" value="0"></label>
    </section>
    <section class="sample-title">
      <h2 id="sampleHeading"></h2>
      <code id="samplePath"></code>
    </section>
    <section class="metric-strip" id="metricStrip"></section>
    <section class="compare">
      <div class="pane">
        <div class="pane-head">Existing COCO17 <span id="existingShape"></span></div>
        <canvas id="existingCanvas"></canvas>
      </div>
      <div class="pane">
        <div class="pane-head">ViTPose-H <span id="vitposeShape"></span></div>
        <canvas id="vitposeCanvas"></canvas>
      </div>
    </section>
    <table>
      <thead><tr><th>Metric</th><th>Existing</th><th>ViTPose</th><th>Delta</th></tr></thead>
      <tbody id="metricRows"></tbody>
    </table>
  </main>
  <script id="pose-data" type="application/json">{embedded}</script>
  <script>
    const DATA = JSON.parse(document.getElementById('pose-data').textContent);
    const edges = DATA.skeleton_edges;
    let filtered = DATA.pairs.slice();
    const splitFilter = document.getElementById('splitFilter');
    const labelFilter = document.getElementById('labelFilter');
    const sampleSelect = document.getElementById('sampleSelect');
    const frameRange = document.getElementById('frameRange');

    function fmt(value, digits = 4) {{
      if (value === null || value === undefined || Number.isNaN(Number(value))) return '-';
      return Number(value).toFixed(digits);
    }}
    function option(value, text) {{
      const item = document.createElement('option');
      item.value = value;
      item.textContent = text;
      return item;
    }}
    function initFilters() {{
      document.getElementById('pairCount').textContent = `${{DATA.summary.pair_count}} paired shots`;
      splitFilter.appendChild(option('all', 'All splits'));
      Object.keys(DATA.summary.split_counts).sort().forEach(split => {{
        splitFilter.appendChild(option(split, `${{split}} (${{DATA.summary.split_counts[split]}})`));
      }});
      labelFilter.appendChild(option('all', 'All labels'));
      const labels = Object.entries(DATA.summary.label_distribution).sort((a, b) => Number(a[0]) - Number(b[0]));
      labels.forEach(([label, count]) => {{
        const name = DATA.summary.label_map[label] || label;
        labelFilter.appendChild(option(label, `${{label}} · ${{name}} (${{count}})`));
      }});
    }}
    function refreshSamples() {{
      const split = splitFilter.value;
      const label = labelFilter.value;
      filtered = DATA.pairs.filter(pair => (split === 'all' || pair.holdout_split === split) && (label === 'all' || String(pair.label) === label));
      sampleSelect.innerHTML = '';
      filtered.forEach((pair, index) => {{
        sampleSelect.appendChild(option(String(index), `${{pair.holdout_split}} · ${{pair.label}} ${{pair.label_name}} · ${{pair.short_name}}`));
      }});
      sampleSelect.value = '0';
      render();
    }}
    function currentPair() {{
      return filtered[Math.max(0, Number(sampleSelect.value || 0))];
    }}
    function render() {{
      const pair = currentPair();
      if (!pair) return;
      const maxFrame = Math.max(0, Math.min(pair.existing.keypoints.length, pair.vitpose.keypoints.length) - 1);
      frameRange.max = String(maxFrame);
      if (Number(frameRange.value) > maxFrame) frameRange.value = '0';
      const frame = Number(frameRange.value);
      document.getElementById('frameText').textContent = `${{frame + 1}} / ${{maxFrame + 1}}`;
      document.getElementById('sampleHeading').textContent = `${{pair.label}} · ${{pair.label_name}} · ${{pair.holdout_split}}`;
      document.getElementById('samplePath').textContent = pair.video_path;
      document.getElementById('existingShape').textContent = pair.existing.keypoint_shape.join(' x ');
      document.getElementById('vitposeShape').textContent = pair.vitpose.keypoint_shape.join(' x ');
      renderMetricStrip(pair);
      renderTable(pair);
      const bounds = frameBounds(pair, frame);
      drawPose(document.getElementById('existingCanvas'), pair.existing.keypoints[frame], bounds, '#27496d');
      drawPose(document.getElementById('vitposeCanvas'), pair.vitpose.keypoints[frame], bounds, '#b44d36');
    }}
    function renderMetricStrip(pair) {{
      const metrics = [
        ['Mean score', 'mean_keypoint_score'],
        ['Wrist score', 'wrist_score'],
        ['Jitter', 'temporal_jitter'],
        ['Coverage', 'pose_coverage'],
        ['Missing', 'missing_ratio'],
        ['Frames', 'effective_frames'],
      ];
      const root = document.getElementById('metricStrip');
      root.innerHTML = '';
      metrics.forEach(([label, key]) => {{
        const div = document.createElement('div');
        div.className = 'metric';
        const delta = pair.delta[key];
        div.innerHTML = `<b>${{label}}</b><span>${{fmt(pair.vitpose.metrics[key])}}</span><small class="${{delta >= 0 ? 'pos' : 'neg'}}">delta ${{fmt(delta)}}</small>`;
        root.appendChild(div);
      }});
    }}
    function renderTable(pair) {{
      const labels = {{
        mean_keypoint_score: 'Mean keypoint score',
        wrist_score: 'Wrist score',
        temporal_jitter: 'Temporal jitter',
        pose_coverage: 'Pose coverage',
        missing_ratio: 'Missing ratio',
        effective_frames: 'Effective frames'
      }};
      const body = document.getElementById('metricRows');
      body.innerHTML = '';
      Object.entries(labels).forEach(([key, label]) => {{
        const delta = pair.delta[key];
        const tr = document.createElement('tr');
        tr.innerHTML = `<td>${{label}}</td><td>${{fmt(pair.existing.metrics[key])}}</td><td>${{fmt(pair.vitpose.metrics[key])}}</td><td class="${{delta >= 0 ? 'pos' : 'neg'}}">${{fmt(delta)}}</td>`;
        body.appendChild(tr);
      }});
    }}
    function frameBounds(pair, frame) {{
      const points = [...pair.existing.keypoints[frame], ...pair.vitpose.keypoints[frame]].filter(pt => pt[2] > 0.05);
      let xs = points.map(pt => pt[0]);
      let ys = points.map(pt => pt[1]);
      if (!xs.length) {{ xs = [0, 1]; ys = [0, 1]; }}
      let minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
      const padX = Math.max((maxX - minX) * 0.15, 0.05);
      const padY = Math.max((maxY - minY) * 0.15, 0.05);
      return {{ minX: minX - padX, maxX: maxX + padX, minY: minY - padY, maxY: maxY + padY }};
    }}
    function drawPose(canvas, points, bounds, color) {{
      const ratio = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      canvas.width = Math.max(1, Math.floor(rect.width * ratio));
      canvas.height = Math.max(1, Math.floor(rect.height * ratio));
      const ctx = canvas.getContext('2d');
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      ctx.clearRect(0, 0, rect.width, rect.height);
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      const map = pt => {{
        const x = (pt[0] - bounds.minX) / Math.max(bounds.maxX - bounds.minX, 0.0001);
        const y = (pt[1] - bounds.minY) / Math.max(bounds.maxY - bounds.minY, 0.0001);
        return [x * rect.width, y * rect.height];
      }};
      ctx.strokeStyle = '#e0ddd5';
      ctx.lineWidth = 1;
      for (let i = 1; i < 4; i++) {{
        const x = rect.width * i / 4;
        ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, rect.height); ctx.stroke();
      }}
      for (let i = 1; i < 4; i++) {{
        const y = rect.height * i / 4;
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(rect.width, y); ctx.stroke();
      }}
      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      edges.forEach(([a, b]) => {{
        if (!points[a] || !points[b] || points[a][2] <= 0.05 || points[b][2] <= 0.05) return;
        const [x1, y1] = map(points[a]);
        const [x2, y2] = map(points[b]);
        ctx.globalAlpha = Math.max(0.2, Math.min(points[a][2], points[b][2], 1));
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      }});
      ctx.globalAlpha = 1;
      points.forEach(pt => {{
        if (pt[2] <= 0.05) return;
        const [x, y] = map(pt);
        ctx.fillStyle = color;
        ctx.globalAlpha = Math.max(0.25, Math.min(pt[2], 1));
        ctx.beginPath(); ctx.arc(x, y, 4.5, 0, Math.PI * 2); ctx.fill();
        ctx.globalAlpha = 1;
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }});
    }}
    initFilters();
    refreshSamples();
    splitFilter.addEventListener('change', refreshSamples);
    labelFilter.addEventListener('change', refreshSamples);
    sampleSelect.addEventListener('change', () => {{ frameRange.value = '0'; render(); }});
    frameRange.addEventListener('input', render);
    window.addEventListener('resize', render);
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())

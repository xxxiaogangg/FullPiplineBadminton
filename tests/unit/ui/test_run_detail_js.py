from __future__ import annotations

import json
import subprocess
from pathlib import Path


def test_shot_feed_reveals_cards_from_playhead_state() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    script_path = repo_root / "src" / "badminton_platform" / "ui" / "static" / "js" / "run_detail.js"
    node_source = f"""
const assert = require("assert");
const fs = require("fs");
const vm = require("vm");

class FakeClassList {{
  constructor() {{
    this.names = new Set();
  }}
  add(...names) {{
    names.forEach((name) => this.names.add(name));
  }}
  remove(...names) {{
    names.forEach((name) => this.names.delete(name));
  }}
  toggle(name, force) {{
    const shouldAdd = force === undefined ? !this.names.has(name) : Boolean(force);
    if (shouldAdd) {{
      this.names.add(name);
    }} else {{
      this.names.delete(name);
    }}
    return shouldAdd;
  }}
  contains(name) {{
    return this.names.has(name);
  }}
}}

class FakeElement {{
  constructor(attrs = {{}}) {{
    this.attrs = {{ ...attrs }};
    this.classList = new FakeClassList();
    this.hidden = false;
    this.style = {{}};
    this.textContent = "";
  }}
  addEventListener() {{}}
  focus() {{}}
  getAttribute(name) {{
    return this.attrs[name] ?? null;
  }}
  setAttribute(name, value) {{
    this.attrs[name] = String(value);
  }}
  querySelector() {{
    return null;
  }}
}}

const rows = [
  new FakeElement({{
    "data-shot-id": "shot_001",
    "data-hit-frame": "0",
    "data-seek-time": "0",
    "data-hitter-role": "top",
    "data-shot-speed": "100 px/s",
    "data-shot-confidence": "80%",
  }}),
  new FakeElement({{
    "data-shot-id": "shot_002",
    "data-hit-frame": "38",
    "data-seek-time": "1.5",
    "data-hitter-role": "bottom",
    "data-shot-speed": "120 px/s",
    "data-shot-confidence": "70%",
  }}),
];
rows.forEach((row) => {{
  row.hidden = true;
  row.setAttribute("aria-hidden", "true");
}});

const timelineMarkers = rows.map((row) => new FakeElement({{
  "data-shot-id": row.getAttribute("data-shot-id"),
  "data-hit-frame": row.getAttribute("data-hit-frame"),
  "data-seek-time": row.getAttribute("data-seek-time"),
}}));
const fishMarkers = rows.map((row) => new FakeElement({{
  "data-shot-id": row.getAttribute("data-shot-id"),
  "data-hit-frame": row.getAttribute("data-hit-frame"),
  "data-seek-time": row.getAttribute("data-seek-time"),
}}));
const landingPoints = rows.map((row) => new FakeElement({{
  "data-shot-id": row.getAttribute("data-shot-id"),
  "data-hit-frame": row.getAttribute("data-hit-frame"),
  "data-seek-time": row.getAttribute("data-seek-time"),
}}));
const empty = new FakeElement();
const metricSpeed = new FakeElement();
const metricConfidence = new FakeElement();
const videoShell = new FakeElement({{
  "data-fps": "25",
  "data-video-duration": "2",
  "data-shuttle-observation-tolerance-frames": "1",
  "data-overlay-window-before-frames": "60",
  "data-overlay-window-after-frames": "60",
  "data-shuttle-trail-window-frames": "18",
  "data-replay-mode": "false",
  "data-playback-segments": "[]",
}});

const document = {{
  addEventListener() {{}},
  getElementById(id) {{
    return {{
      "metric-speed": metricSpeed,
      "metric-confidence": metricConfidence,
    }}[id] ?? null;
  }},
  querySelector(selector) {{
    if (selector === ".video-shell") {{
      return videoShell;
    }}
    if (selector === "[data-shot-empty]") {{
      return empty;
    }}
    return null;
  }},
  querySelectorAll(selector) {{
    if (selector === ".shot-row") {{
      return rows;
    }}
    if (selector === ".timeline-marker[data-shot-id]" || selector === ".timeline-marker") {{
      return timelineMarkers;
    }}
    if (selector === ".fish-marker[data-shot-id]") {{
      return fishMarkers;
    }}
    if (selector === "[data-landing-point]") {{
      return landingPoints;
    }}
    return [];
  }},
}};

const context = {{
  assert,
  document,
  empty,
  fishMarkers,
  landingPoints,
  metricConfidence,
  metricSpeed,
  rows,
  timelineMarkers,
  window: {{ addEventListener() {{}}, devicePixelRatio: 1, location: {{ href: "http://test.local/" }} }},
  setInterval() {{}},
  console,
  URL,
}};

const source = fs.readFileSync({json.dumps(str(script_path))}, "utf8");
vm.runInNewContext(source + `
updatePlayheadState(0);
assert.strictEqual(empty.hidden, false);
assert.strictEqual(rows[0].hidden, true);
assert.strictEqual(rows[1].hidden, true);
assert.strictEqual(metricSpeed.textContent, "--");
assert.strictEqual(metricConfidence.textContent, "置信度 --");
assert.strictEqual(timelineMarkers[0].classList.contains("is-current"), false);
assert.strictEqual(landingPoints[0].element.classList.contains("is-visible"), false);

updatePlayheadState(0.01);
assert.strictEqual(empty.hidden, true);
assert.strictEqual(rows[0].hidden, false);
assert.strictEqual(rows[1].hidden, true);
assert.strictEqual(rows[0].classList.contains("is-current"), true);
assert.strictEqual(rows[0].style.order, "0");
assert.strictEqual(rows[0].style.opacity, "1");
assert.strictEqual(metricSpeed.textContent, "100 px/s");
assert.strictEqual(metricConfidence.textContent, "置信度 80%");
assert.strictEqual(timelineMarkers[0].classList.contains("is-current"), true);
assert.strictEqual(fishMarkers[0].classList.contains("is-current"), true);
assert.strictEqual(landingPoints[0].element.classList.contains("is-visible"), true);
assert.strictEqual(landingPoints[0].element.classList.contains("is-current"), true);

updatePlayheadState(0.5);
assert.strictEqual(rows[0].hidden, false);
assert.strictEqual(rows[1].hidden, true);
assert.strictEqual(rows[0].classList.contains("is-current"), true);

updatePlayheadState(1.5);
assert.strictEqual(rows[0].hidden, false);
assert.strictEqual(rows[1].hidden, false);
assert.strictEqual(rows[0].classList.contains("is-past"), true);
assert.strictEqual(rows[1].classList.contains("is-current"), true);
assert.strictEqual(rows[1].style.order, "0");
assert.strictEqual(rows[0].style.order, "1");
assert.strictEqual(rows[0].style.opacity, "0.88");
assert.strictEqual(metricSpeed.textContent, "120 px/s");
assert.strictEqual(metricConfidence.textContent, "置信度 70%");
assert.strictEqual(landingPoints[0].element.classList.contains("is-current"), false);
assert.strictEqual(landingPoints[1].element.classList.contains("is-current"), true);
`, context);
"""

    result = subprocess.run(
        ["node"],
        input=node_source,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_playback_segments_continue_across_ten_rallies_and_resume_after_ended() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    script_path = repo_root / "src" / "badminton_platform" / "ui" / "static" / "js" / "run_detail.js"
    segments = [{"start_s": index, "end_s": index + 1} for index in range(10)]
    node_source = f"""
const assert = require("assert");
const fs = require("fs");
const vm = require("vm");

class FakeClassList {{
  constructor() {{
    this.names = new Set();
  }}
  add(...names) {{
    names.forEach((name) => this.names.add(name));
  }}
  remove(...names) {{
    names.forEach((name) => this.names.delete(name));
  }}
  toggle(name, force) {{
    const shouldAdd = force === undefined ? !this.names.has(name) : Boolean(force);
    if (shouldAdd) {{
      this.names.add(name);
    }} else {{
      this.names.delete(name);
    }}
    return shouldAdd;
  }}
  contains(name) {{
    return this.names.has(name);
  }}
}}

function resolvedMediaPromise() {{
  return {{
    then(callback) {{
      callback();
      return {{ catch() {{}} }};
    }},
    catch() {{}},
  }};
}}

class FakeElement {{
  constructor(attrs = {{}}) {{
    this.attrs = {{ ...attrs }};
    this.classList = new FakeClassList();
    this.hidden = false;
    this.style = {{}};
    this.textContent = "";
  }}
  addEventListener() {{}}
  focus() {{}}
  getAttribute(name) {{
    return this.attrs[name] ?? null;
  }}
  setAttribute(name, value) {{
    this.attrs[name] = String(value);
  }}
  querySelector() {{
    return null;
  }}
}}

class FakeMedia extends FakeElement {{
  constructor(attrs = {{}}) {{
    super(attrs);
    this.controls = false;
    this.currentTime = 0;
    this.duration = 10;
    this.ended = false;
    this.listeners = {{}};
    this.muted = false;
    this.paused = true;
    this.pauseCalls = 0;
    this.playbackRate = 1;
    this.playCalls = 0;
  }}
  addEventListener(name, callback) {{
    this.listeners[name] = this.listeners[name] || [];
    this.listeners[name].push(callback);
  }}
  emit(name) {{
    (this.listeners[name] || []).forEach((callback) => callback());
  }}
  pause() {{
    this.pauseCalls += 1;
    this.paused = true;
  }}
  play() {{
    this.playCalls += 1;
    this.paused = false;
    this.ended = false;
    return resolvedMediaPromise();
  }}
}}

const aiVideo = new FakeMedia();
const rawVideo = new FakeMedia();
const videoShell = new FakeElement({{
  "data-fps": "25",
  "data-video-duration": "10",
  "data-shuttle-observation-tolerance-frames": "1",
  "data-overlay-window-before-frames": "60",
  "data-overlay-window-after-frames": "60",
  "data-shuttle-trail-window-frames": "18",
  "data-replay-mode": "true",
  "data-playback-segments": {json.dumps(json.dumps(segments))},
}});

const document = {{
  addEventListener() {{}},
  getElementById(id) {{
    return {{
      "ai-video": aiVideo,
      "raw-video": rawVideo,
    }}[id] ?? null;
  }},
  querySelector(selector) {{
    if (selector === ".video-shell") {{
      return videoShell;
    }}
    return null;
  }},
  querySelectorAll() {{
    return [];
  }},
}};

const context = {{
  aiVideo,
  assert,
  document,
  rawVideo,
  window: {{ addEventListener() {{}}, devicePixelRatio: 1, location: {{ href: "http://test.local/" }} }},
  setInterval() {{}},
  console,
  URL,
}};

const source = fs.readFileSync({json.dumps(str(script_path))}, "utf8");
vm.runInNewContext(source + `
assert.strictEqual(playbackSegments.length, 10);

aiVideo.currentTime = 0.97;
assert.strictEqual(enforcePlaybackSegments(aiVideo, false), true);
assert.strictEqual(aiVideo.currentTime, 1);

aiVideo.currentTime = 1.02;
assert.strictEqual(enforcePlaybackSegments(aiVideo, false), false);
assert.strictEqual(aiVideo.currentTime, 1.02);

for (let index = 0; index < 10; index += 1) {{
  aiVideo.currentTime = index + 0.97;
  assert.strictEqual(enforcePlaybackSegments(aiVideo, false), true);
  assert.strictEqual(aiVideo.currentTime, (index + 1) % 10);
}}

aiVideo.currentTime = 10;
rawVideo.currentTime = 10;
aiVideo.paused = true;
rawVideo.paused = true;
aiVideo.ended = true;
aiVideo.emit("ended");
assert.strictEqual(aiVideo.currentTime, 0);
assert.strictEqual(rawVideo.currentTime, 0);
assert.strictEqual(aiVideo.paused, false);
assert.strictEqual(rawVideo.paused, false);
assert.strictEqual(aiVideo.playCalls > 0, true);

const playCallsAfterEndedEvent = aiVideo.playCalls;
aiVideo.currentTime = 10;
rawVideo.currentTime = 10;
aiVideo.paused = true;
rawVideo.paused = true;
aiVideo.ended = true;
resumePlayback(aiVideo);
assert.strictEqual(aiVideo.currentTime, 0);
assert.strictEqual(rawVideo.currentTime, 0);
assert.strictEqual(aiVideo.paused, false);
assert.strictEqual(rawVideo.paused, false);
assert.strictEqual(aiVideo.playCalls, playCallsAfterEndedEvent + 1);
`, context);
"""

    result = subprocess.run(
        ["node"],
        input=node_source,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_shuttle_trail_does_not_connect_different_trajectory_segments() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    script_path = repo_root / "src" / "badminton_platform" / "ui" / "static" / "js" / "run_detail.js"
    node_source = f"""
const assert = require("assert");
const fs = require("fs");
const vm = require("vm");

class FakeElement {{
  constructor(attrs = {{}}) {{
    this.attrs = {{ ...attrs }};
    this.classList = {{ add() {{}}, remove() {{}}, toggle() {{}} }};
    this.hidden = false;
    this.style = {{}};
    this.textContent = "";
  }}
  addEventListener() {{}}
  getAttribute(name) {{
    return this.attrs[name] ?? null;
  }}
  setAttribute(name, value) {{
    this.attrs[name] = String(value);
  }}
  querySelector() {{
    return null;
  }}
}}

const videoShell = new FakeElement({{
  "data-fps": "25",
  "data-video-duration": "2",
  "data-shuttle-observation-tolerance-frames": "1",
  "data-overlay-window-before-frames": "60",
  "data-overlay-window-after-frames": "60",
  "data-shuttle-trail-window-frames": "18",
  "data-replay-mode": "true",
  "data-playback-segments": "[]",
}});

const document = {{
  addEventListener() {{}},
  getElementById() {{
    return null;
  }},
  querySelector(selector) {{
    return selector === ".video-shell" ? videoShell : null;
  }},
  querySelectorAll() {{
    return [];
  }},
}};

const context = {{
  assert,
  document,
  window: {{ addEventListener() {{}}, devicePixelRatio: 1, location: {{ href: "http://test.local/" }} }},
  setInterval() {{}},
  console,
  URL,
}};

const drawContext = {{
  lines: [],
  current: null,
  beginPath() {{ this.current = []; }},
  moveTo(x, y) {{ this.current.push([x, y]); }},
  lineTo(x, y) {{ this.current.push([x, y]); }},
  stroke() {{
    if (this.current && this.current.length >= 2) {{
      this.lines.push(this.current.slice(0, 2));
    }}
  }},
  arc() {{}},
  fill() {{}},
  restore() {{}},
  save() {{}},
  setLineDash() {{}},
}};

const source = fs.readFileSync({json.dumps(str(script_path))}, "utf8");
vm.runInNewContext(source + `
overlayCache.shuttleObservations = [
  {{ frame_index: 10, x: 10, y: 10, visible: true, trajectory_segment_id: 1 }},
  {{ frame_index: 11, x: 20, y: 20, visible: true, trajectory_segment_id: 1 }},
  {{ frame_index: 12, x: 70, y: 70, visible: true, trajectory_segment_id: 2 }},
  {{ frame_index: 13, x: 80, y: 80, visible: true, trajectory_segment_id: 2 }},
];
drawShuttleTrail(drawContext, 13, {{ width: 100, height: 100 }}, {{ width: 100, height: 100 }});
assert.strictEqual(JSON.stringify(drawContext.lines), JSON.stringify([
  [[10, 10], [20, 20]],
  [[70, 70], [80, 80]],
]));
`, {{ ...context, drawContext }});
"""

    result = subprocess.run(
        ["node"],
        input=node_source,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_landing_marker_prefers_landing_event_before_shuttle_fallback() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    script_path = repo_root / "src" / "badminton_platform" / "ui" / "static" / "js" / "run_detail.js"
    node_source = f"""
const assert = require("assert");
const fs = require("fs");
const vm = require("vm");

class FakeElement {{
  constructor(attrs = {{}}) {{
    this.attrs = {{ ...attrs }};
    this.classList = {{ add() {{}}, remove() {{}}, toggle() {{}} }};
    this.hidden = false;
    this.style = {{}};
    this.textContent = "";
  }}
  addEventListener() {{}}
  getAttribute(name) {{
    return this.attrs[name] ?? null;
  }}
  setAttribute(name, value) {{
    this.attrs[name] = String(value);
  }}
  querySelector() {{
    return null;
  }}
}}

const videoShell = new FakeElement({{
  "data-fps": "25",
  "data-video-duration": "2",
  "data-shuttle-observation-tolerance-frames": "1",
  "data-overlay-window-before-frames": "60",
  "data-overlay-window-after-frames": "60",
  "data-shuttle-trail-window-frames": "18",
  "data-replay-mode": "true",
  "data-playback-segments": "[]",
}});

const document = {{
  addEventListener() {{}},
  getElementById() {{
    return null;
  }},
  querySelector(selector) {{
    return selector === ".video-shell" ? videoShell : null;
  }},
  querySelectorAll() {{
    return [];
  }},
}};

const context = {{
  assert,
  document,
  window: {{ addEventListener() {{}}, devicePixelRatio: 1, location: {{ href: "http://test.local/" }} }},
  setInterval() {{}},
  console,
  URL,
}};

const drawContext = {{
  arcs: [],
  beginPath() {{}},
  arc(x, y, radius) {{ this.arcs.push([x, y, radius]); }},
  restore() {{}},
  save() {{}},
  stroke() {{}},
}};

const source = fs.readFileSync({json.dumps(str(script_path))}, "utf8");
vm.runInNewContext(source + `
overlayCache.landingEvents = [
  {{ frame_index: 10, hit_frame: 10, x: 1, y: 1, source: "landing_proxy" }},
];
overlayCache.shuttleByFrame = new Map([
  [12, {{ frame_index: 12, x: 5, y: 5, visible: true }}],
]);
drawLandingMarker(drawContext, 12, {{ width: 200, height: 200 }}, {{ width: 100, height: 100 }});
assert.strictEqual(JSON.stringify(drawContext.arcs[0]), JSON.stringify([2, 2, 20]));

drawContext.arcs = [];
overlayCache.landingEvents = [];
drawLandingMarker(drawContext, 12, {{ width: 200, height: 200 }}, {{ width: 100, height: 100 }});
assert.strictEqual(JSON.stringify(drawContext.arcs[0]), JSON.stringify([10, 10, 20]));
`, {{ ...context, drawContext }});
"""

    result = subprocess.run(
        ["node"],
        input=node_source,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr

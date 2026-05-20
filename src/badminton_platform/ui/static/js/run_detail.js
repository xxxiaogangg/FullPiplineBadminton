const video = document.getElementById("ai-video");
const rawVideo = document.getElementById("raw-video");
const canvas = document.getElementById("shuttle-overlay");
const videoShell = document.querySelector(".video-shell");
const fps = Number(videoShell?.getAttribute("data-fps")) || 0;
const observationToleranceFrames = readFrameAttribute(
  "data-shuttle-observation-tolerance-frames",
  1,
);
const overlayEndpoint = videoShell?.getAttribute("data-overlay-endpoint") || "";
const overlayWindowBeforeFrames = readFrameAttribute("data-overlay-window-before-frames", 60);
const overlayWindowAfterFrames = readFrameAttribute("data-overlay-window-after-frames", 60);
const trailWindowFrames = readFrameAttribute("data-shuttle-trail-window-frames", 18);
const declaredDuration = Number(videoShell?.getAttribute("data-video-duration")) || 0;
const replayMode = videoShell?.getAttribute("data-replay-mode") === "true";
const overlayRuntimeEnabled = Boolean(video && canvas && !replayMode);
const syncToleranceSeconds = 0.16;
const playbackSegmentTolerance = 0.05;
const playToggle = document.getElementById("play-toggle");
const speedToggle = document.getElementById("speed-toggle");
const currentTimecode = document.getElementById("current-timecode");
const totalTimecode = document.getElementById("total-timecode");
const timelineTrack = document.getElementById("timeline-track");
const timelineFill = document.getElementById("timeline-fill");
const settingsToggle = document.getElementById("settings-toggle");
const settingsPopover = document.getElementById("settings-popover");
const shotEmpty = document.querySelector("[data-shot-empty]");
const metricSpeed = document.getElementById("metric-speed");
const metricConfidence = document.getElementById("metric-confidence");
const speedSteps = [1, 1.25, 1.5, 2, 0.5];
const playbackSegments = parsePlaybackSegments(
  videoShell?.getAttribute("data-playback-segments") || "[]",
);

const coco17Links = [
  [0, 1],
  [0, 2],
  [1, 3],
  [2, 4],
  [5, 6],
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [5, 11],
  [6, 12],
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
];
const roleColors = {
  top: videoShell?.getAttribute("data-top-color") || "#f2c94c",
  bottom: videoShell?.getAttribute("data-bottom-color") || "#e85d7a",
  middle: "#94a3b8",
  unknown: "#cbd5e1",
};
const shotMarkers = Array.from(document.querySelectorAll(".shot-row")).map((row) => ({
  row,
  shotId: row.getAttribute("data-shot-id") || "",
  frame: Number(row.getAttribute("data-hit-frame")),
  seekTime: readTimedElementSeconds(row),
  role: normalizeRole(row.getAttribute("data-hitter-role")) || "unknown",
  speed: row.getAttribute("data-shot-speed") || "--",
  confidence: row.getAttribute("data-shot-confidence") || "--",
}));
const orderedShotMarkers = shotMarkers
  .filter((marker) => Number.isFinite(marker.seekTime))
  .sort((left, right) => left.seekTime - right.seekTime);
const timelineShotMarkers = Array.from(
  document.querySelectorAll(".timeline-marker[data-shot-id]"),
);
const fishMarkers = Array.from(document.querySelectorAll(".fish-marker[data-shot-id]"));
const landingPoints = Array.from(document.querySelectorAll("[data-landing-point]")).map(
  (element) => ({
    element,
    shotId: element.getAttribute("data-shot-id") || "",
    seekTime: readTimedElementSeconds(element),
  }),
);
const playerCenters = Array.from(document.querySelectorAll("[data-player-center]")).map(
  (element) => ({
    element,
    timeline: parsePointTimeline(element.getAttribute("data-timeline") || "[]"),
  }),
);

let highlightedRole = null;
let selectedShotId = "";
let activeMode = "compare";
let pendingOverlayKey = "";
let syncInProgress = false;
let speedIndex = 0;
let overlayCache = {
  startFrame: null,
  endFrame: null,
  courtReference: null,
  courtObservations: [],
  eventProposals: [],
  landingEvents: [],
  shuttleObservations: [],
  poseObservations: [],
  courtByFrame: new Map(),
  shuttleByFrame: new Map(),
  poseByFrame: new Map(),
};

document.querySelectorAll("[data-video-mode]").forEach((button) => {
  button.addEventListener("click", () => {
    setVideoMode(button.getAttribute("data-video-mode") || "compare");
  });
});

if (settingsToggle && settingsPopover) {
  settingsToggle.addEventListener("click", (event) => {
    event.stopPropagation();
    setSettingsOpen(settingsPopover.hidden);
  });
  settingsPopover.addEventListener("click", (event) => {
    event.stopPropagation();
  });
  document.addEventListener("click", () => {
    setSettingsOpen(false);
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      setSettingsOpen(false);
    }
  });
}

if (overlayRuntimeEnabled) {
  document.querySelectorAll("[data-layer-toggle]").forEach((button) => {
    button.addEventListener("click", () => {
      if (button.disabled) {
        return;
      }
      const isOn = button.getAttribute("aria-pressed") === "true";
      setLayerState(button, !isOn);
      refreshOverlays();
    });
  });
}

shotMarkers.forEach((marker) => {
  marker.row.addEventListener("click", () => {
    selectShot(marker);
  });
});

document.querySelectorAll(".timeline-marker").forEach((markerButton) => {
  markerButton.addEventListener("click", (event) => {
    event.stopPropagation();
    const seekTime = readTimedElementSeconds(markerButton);
    if (Number.isFinite(seekTime)) {
      seekActiveVideo(seekTime);
    }
  });
});

if (timelineTrack) {
  timelineTrack.addEventListener("click", (event) => {
    const duration = playbackDuration();
    if (!duration) {
      return;
    }
    const rect = timelineTrack.getBoundingClientRect();
    const ratio = (event.clientX - rect.left) / rect.width;
    seekActiveVideo(Math.max(0, Math.min(duration, ratio * duration)));
  });
}

if (playToggle) {
  playToggle.addEventListener("click", () => {
    const active = activePlaybackVideo();
    if (!active) {
      return;
    }
    if (active.paused) {
      resumePlayback(active);
    } else {
      active.pause();
    }
  });
}

if (speedToggle) {
  speedToggle.addEventListener("click", () => {
    speedIndex = (speedIndex + 1) % speedSteps.length;
    const speed = speedSteps[speedIndex];
    mediaElements().forEach((element) => {
      element.playbackRate = speed;
    });
    speedToggle.textContent = `${speed.toFixed(speed % 1 === 0 ? 1 : 2)}x`;
  });
}

mediaElements().forEach((element) => {
  ["loadedmetadata", "durationchange", "timeupdate", "seeked", "play", "pause", "ratechange", "ended"].forEach(
    (eventName) => {
      element.addEventListener(eventName, () => {
        if (element !== activePlaybackVideo()) {
          return;
        }
        if (eventName === "ended") {
          handlePlaybackEnded(element);
          return;
        }
        const loopAdjusted = enforcePlaybackSegments(element, eventName === "loadedmetadata");
        syncMediaFromController(element);
        updateTransport();
        refreshOverlays();
        if (loopAdjusted) {
          syncMediaFromController(element, true);
        }
      });
    },
  );
});

if (overlayRuntimeEnabled) {
  window.addEventListener("resize", refreshOverlays);
}
setVideoMode("compare");
updateLiveClock();
setInterval(updateLiveClock, 1000);
updateTransport();
refreshOverlays();

function readFrameAttribute(name, fallback) {
  const value = Number(videoShell?.getAttribute(name));
  return Number.isFinite(value) && value >= 0 ? Math.round(value) : fallback;
}

function readTimedElementSeconds(element) {
  const seekTime = Number(element?.getAttribute("data-seek-time"));
  if (Number.isFinite(seekTime)) {
    return seekTime;
  }
  const frame = Number(element?.getAttribute("data-hit-frame"));
  if (Number.isFinite(frame) && fps > 0) {
    return frame / fps;
  }
  return NaN;
}

function parsePlaybackSegments(rawValue) {
  let rows = [];
  try {
    rows = JSON.parse(rawValue);
  } catch {
    rows = [];
  }
  if (!Array.isArray(rows)) {
    return [];
  }
  return rows
    .map((row) => ({
      start: Number(row.start_s),
      end: Number(row.end_s),
    }))
    .filter((row) => Number.isFinite(row.start) && Number.isFinite(row.end) && row.end > row.start)
    .sort((left, right) => left.start - right.start);
}

function parsePointTimeline(rawValue) {
  let rows = [];
  try {
    rows = JSON.parse(rawValue);
  } catch {
    rows = [];
  }
  if (!Array.isArray(rows)) {
    return [];
  }
  return rows
    .map((row) => ({
      time: Number(row.time_s),
      x: Number(row.x),
      y: Number(row.y),
    }))
    .filter(
      (row) =>
        Number.isFinite(row.time) &&
        Number.isFinite(row.x) &&
        Number.isFinite(row.y),
    )
    .sort((left, right) => left.time - right.time);
}

function setSettingsOpen(isOpen) {
  if (!settingsToggle || !settingsPopover) {
    return;
  }
  settingsPopover.hidden = !isOpen;
  settingsToggle.setAttribute("aria-expanded", String(isOpen));
}

function mediaElements() {
  return [video, rawVideo].filter(Boolean);
}

function activePlaybackVideo() {
  return controllerForMode(activeMode);
}

function controllerForMode(mode) {
  if (replayMode) {
    return video || rawVideo;
  }
  if (mode === "raw" && rawVideo) {
    return rawVideo;
  }
  return video || rawVideo;
}

function setVideoMode(mode) {
  const previousController = activePlaybackVideo();
  const snapshot = playbackSnapshot(previousController);
  activeMode = mode;
  if (videoShell) {
    videoShell.classList.remove("mode-raw", "mode-overlay", "mode-compare");
    videoShell.classList.add(`mode-${mode}`);
  }
  document.querySelectorAll("[data-video-mode]").forEach((button) => {
    const isActive = button.getAttribute("data-video-mode") === mode;
    button.classList.toggle("is-active", isActive);
    button.setAttribute("aria-pressed", String(isActive));
  });
  if (rawVideo) {
    rawVideo.controls = !replayMode && mode === "raw";
    rawVideo.muted = replayMode || mode !== "raw";
  }
  if (video) {
    video.controls = mode !== "raw";
  }
  const controller = activePlaybackVideo();
  applyPlaybackSnapshot(controller, snapshot);
  enforcePlaybackSegments(controller, true);
  syncMediaFromController(controller, true);
  refreshOverlays();
}

function setLayerState(button, isOn) {
  button.classList.toggle("is-on", isOn);
  button.classList.toggle("is-off", !isOn);
  button.setAttribute("aria-pressed", String(isOn));
  const state = button.querySelector(".layer-state");
  if (state) {
    state.textContent = isOn ? "ON" : "OFF";
  }
}

function selectShot(marker) {
  highlightedRole = marker.role;
  selectedShotId = marker.shotId;
  shotMarkers.forEach((item) => {
    item.row.classList.toggle("is-selected", item.shotId === marker.shotId);
  });
  if (Number.isFinite(marker.seekTime)) {
    seekActiveVideo(marker.seekTime);
  }
  refreshOverlays();
}

function seekActiveVideo(time) {
  const active = activePlaybackVideo();
  if (!active) {
    return;
  }
  setMediaTime(active, time);
  enforcePlaybackSegments(active, false);
  syncMediaFromController(active, true);
  active.focus();
  updateTransport();
  refreshOverlays();
}

function resumePlayback(source) {
  const adjusted = source.ended ? advancePlaybackSegment(source) : enforcePlaybackSegments(source, false);
  if (adjusted) {
    syncMediaFromController(source, true);
  }
  source
    .play()
    .then(() => {
      syncMediaFromController(source, true);
      updateTransport();
      refreshOverlays();
    })
    .catch(() => {});
  updateTransport();
  refreshOverlays();
}

function handlePlaybackEnded(source) {
  const adjusted = advancePlaybackSegment(source);
  syncMediaFromController(source, true);
  updateTransport();
  refreshOverlays();
  if (!adjusted) {
    return;
  }
  source
    .play()
    .then(() => {
      syncMediaFromController(source, true);
      updateTransport();
      refreshOverlays();
    })
    .catch(() => {});
}

function advancePlaybackSegment(source) {
  if (!source || !Number.isFinite(source.currentTime)) {
    return false;
  }
  if (playbackSegments.length === 0) {
    const duration = Number.isFinite(source.duration) ? source.duration : declaredDuration;
    if (source.ended || (duration > 0 && source.currentTime >= duration - playbackSegmentTolerance)) {
      setMediaTime(source, 0);
      return true;
    }
    return false;
  }

  const currentIndex = playbackSegmentIndexForTime(source.currentTime);
  if (currentIndex === -1) {
    const next = playbackSegments.find((segment) => source.currentTime < segment.start);
    setMediaTime(source, (next || playbackSegments[0]).start);
    return true;
  }
  const next = playbackSegments[(currentIndex + 1) % playbackSegments.length];
  setMediaTime(source, next.start);
  return true;
}

function enforcePlaybackSegments(source, initialize = false) {
  if (!source || playbackSegments.length === 0 || !Number.isFinite(source.currentTime)) {
    return false;
  }
  const current = source.currentTime;
  const first = playbackSegments[0];
  const last = playbackSegments[playbackSegments.length - 1];

  if (
    initialize &&
    (current < first.start - playbackSegmentTolerance || current > last.end + playbackSegmentTolerance)
  ) {
    setMediaTime(source, first.start);
    return true;
  }

  const currentIndex = playbackSegmentIndexForTime(current);
  if (currentIndex === -1) {
    const next = playbackSegments.find((segment) => current < segment.start);
    setMediaTime(source, (next || first).start);
    return true;
  }

  const segment = playbackSegments[currentIndex];
  if (current >= segment.end - playbackSegmentTolerance) {
    const next = playbackSegments[(currentIndex + 1) % playbackSegments.length];
    setMediaTime(source, next.start);
    return true;
  }
  return false;
}

function playbackSegmentIndexForTime(current) {
  const epsilon = 0.0001;
  let currentIndex = -1;
  playbackSegments.forEach((segment, index) => {
    if (current + epsilon >= segment.start && current <= segment.end + playbackSegmentTolerance) {
      currentIndex = index;
    }
  });
  return currentIndex;
}

function syncMediaFromController(source, force = false) {
  if (!source || source !== activePlaybackVideo() || syncInProgress) {
    return;
  }
  syncInProgress = true;
  mediaElements().forEach((target) => {
    if (target === source) {
      return;
    }
    if (force || Math.abs(target.currentTime - source.currentTime) > syncToleranceSeconds) {
      setMediaTime(target, source.currentTime);
    }
    if (target.playbackRate !== source.playbackRate) {
      target.playbackRate = source.playbackRate;
    }
    if (source.paused && !target.paused) {
      target.pause();
    }
    if (!source.paused && target.paused) {
      target.play().catch(() => {});
    }
  });
  syncInProgress = false;
}

function playbackSnapshot(source) {
  if (!source) {
    return { currentTime: 0, playbackRate: 1, paused: true };
  }
  return {
    currentTime: Number.isFinite(source.currentTime) ? source.currentTime : 0,
    playbackRate: Number.isFinite(source.playbackRate) ? source.playbackRate : 1,
    paused: source.paused,
  };
}

function applyPlaybackSnapshot(target, snapshot) {
  if (!target) {
    return;
  }
  if (Number.isFinite(snapshot.currentTime)) {
    setMediaTime(target, snapshot.currentTime);
  }
  target.playbackRate = snapshot.playbackRate || 1;
  if (snapshot.paused) {
    target.pause();
  } else {
    target.play().catch(() => {});
  }
}

function setMediaTime(target, time) {
  if (!target || !Number.isFinite(time)) {
    return;
  }
  try {
    target.currentTime = time;
  } catch {
    target.addEventListener(
      "loadedmetadata",
      () => {
        target.currentTime = time;
      },
      { once: true },
    );
  }
}

function updateTransport() {
  const active = activePlaybackVideo();
  if (!active) {
    return;
  }
  const duration = playbackDuration();
  const current = Number.isFinite(active.currentTime) ? active.currentTime : 0;
  if (currentTimecode) {
    currentTimecode.textContent = formatTimecode(current);
  }
  if (totalTimecode) {
    totalTimecode.textContent = formatTimecode(duration);
  }
  if (timelineFill) {
    const percent = duration > 0 ? Math.max(0, Math.min(100, (current / duration) * 100)) : 0;
    timelineFill.style.width = `${percent}%`;
  }
  if (playToggle) {
    playToggle.textContent = active.paused ? "▶" : "Ⅱ";
  }
  updatePlayheadState(current);
}

function updatePlayheadState(currentTime) {
  const visibleShots = visibleShotMarkersForTime(currentTime);
  const activeShot = visibleShots[0] || null;
  const activeShotId = activeShot?.shotId || "";
  const visibleShotIds = new Set(visibleShots.map((shot) => shot.shotId));
  if (activeShot) {
    highlightedRole = activeShot.role;
  } else {
    highlightedRole = null;
  }

  if (shotEmpty) {
    shotEmpty.hidden = visibleShots.length > 0;
  }

  shotMarkers.forEach((marker) => {
    const visibleIndex = visibleShots.indexOf(marker);
    const isVisible = visibleIndex !== -1;
    const isCurrent = isVisible && marker.shotId === activeShotId;
    marker.row.hidden = !isVisible;
    marker.row.setAttribute("aria-hidden", String(!isVisible));
    marker.row.classList.toggle("is-current", isCurrent);
    marker.row.classList.toggle("is-past", isVisible && !isCurrent);
    marker.row.classList.toggle("is-selected", isVisible && selectedShotId === marker.shotId);
    marker.row.style.order = isVisible ? String(visibleIndex) : "";
    marker.row.style.opacity = isVisible ? String(shotFeedOpacity(visibleIndex)) : "";
  });
  timelineShotMarkers.forEach((marker) => {
    marker.classList.toggle("is-current", marker.getAttribute("data-shot-id") === activeShotId);
  });
  fishMarkers.forEach((marker) => {
    marker.classList.toggle("is-current", marker.getAttribute("data-shot-id") === activeShotId);
  });
  landingPoints.forEach((point) => {
    const isVisible = visibleShotIds.has(point.shotId);
    point.element.classList.toggle("is-visible", isVisible);
    point.element.classList.toggle("is-current", isVisible && point.shotId === activeShotId);
  });
  updateShotMetrics(activeShot);
  updatePlayerCenters(currentTime);
}

function visibleShotMarkersForTime(currentTime) {
  return orderedShotMarkers
    .filter((marker) => isShotVisibleAtTime(marker, currentTime))
    .sort((left, right) => right.seekTime - left.seekTime);
}

function isShotVisibleAtTime(marker, currentTime) {
  if (!Number.isFinite(marker.seekTime) || !Number.isFinite(currentTime)) {
    return false;
  }
  const epsilon = 0.0001;
  if (marker.seekTime <= epsilon) {
    return currentTime > epsilon;
  }
  return marker.seekTime <= currentTime + epsilon;
}

function shotFeedOpacity(visibleIndex) {
  return Math.max(0.36, 1 - visibleIndex * 0.12);
}

function updateShotMetrics(activeShot) {
  if (metricSpeed) {
    metricSpeed.textContent = activeShot ? activeShot.speed : "--";
  }
  if (metricConfidence) {
    metricConfidence.textContent = `置信度 ${activeShot ? activeShot.confidence : "--"}`;
  }
}

function updatePlayerCenters(currentTime) {
  playerCenters.forEach((center) => {
    const point = interpolatedPoint(center.timeline, currentTime);
    if (!point) {
      center.element.classList.remove("is-visible");
      return;
    }
    center.element.style.left = `${point.x}%`;
    center.element.style.top = `${point.y}%`;
    center.element.classList.add("is-visible");
  });
}

function interpolatedPoint(timeline, currentTime) {
  if (!timeline.length) {
    return null;
  }
  let previous = null;
  let next = null;
  for (const point of timeline) {
    if (point.time <= currentTime) {
      previous = point;
      continue;
    }
    next = point;
    break;
  }
  if (!previous) {
    const first = timeline[0];
    return Math.abs(first.time - currentTime) <= 0.5 ? first : null;
  }
  if (!next || next.time === previous.time || next.time - previous.time > 1.2) {
    return previous;
  }
  const ratio = Math.max(0, Math.min(1, (currentTime - previous.time) / (next.time - previous.time)));
  return {
    x: previous.x + (next.x - previous.x) * ratio,
    y: previous.y + (next.y - previous.y) * ratio,
  };
}

function playbackDuration() {
  const active = activePlaybackVideo();
  if (active && Number.isFinite(active.duration) && active.duration > 0) {
    return active.duration;
  }
  return declaredDuration;
}

function updateLiveClock() {
  const clock = document.getElementById("live-clock");
  if (!clock) {
    return;
  }
  clock.textContent = new Date().toLocaleTimeString("zh-CN", {
    hour12: false,
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function refreshOverlays() {
  if (overlayRuntimeEnabled) {
    drawOverlays();
  }
}

function drawOverlays() {
  if (!overlayRuntimeEnabled) {
    return;
  }

  if (activeMode === "raw") {
    clearCanvas();
    return;
  }

  const rect = video.getBoundingClientRect();
  if (rect.width === 0 || rect.height === 0) {
    clearCanvas();
    return;
  }

  const context = resizeCanvas(rect);
  context.clearRect(0, 0, rect.width, rect.height);
  if (!fps) {
    return;
  }

  const targetFrame = Math.round(video.currentTime * fps);
  if (!ensureOverlayWindow(targetFrame)) {
    return;
  }

  const sourceSize = readSourceSize(rect);
  if (overlayEnabled("court")) {
    drawCourtGrid(context, targetFrame, rect, sourceSize);
  }
  if (overlayEnabled("lines")) {
    drawCourtLines(context, targetFrame, rect, sourceSize);
  }
  if (overlayEnabled("trail")) {
    drawShuttleTrail(context, targetFrame, rect, sourceSize);
    drawCurrentShuttle(context, targetFrame, rect, sourceSize);
  }
  if (overlayEnabled("skeleton")) {
    drawSkeleton(context, targetFrame, rect, sourceSize);
  }
  if (overlayEnabled("hit")) {
    drawHitMarkers(context, targetFrame, rect, sourceSize);
  }
  if (overlayEnabled("landing")) {
    drawLandingMarker(context, targetFrame, rect, sourceSize);
  }
}

function ensureOverlayWindow(targetFrame) {
  if (!overlayEndpoint) {
    return true;
  }
  if (
    overlayCache.startFrame !== null &&
    targetFrame >= overlayCache.startFrame &&
    targetFrame <= overlayCache.endFrame
  ) {
    return true;
  }

  const startFrame = Math.max(0, targetFrame - overlayWindowBeforeFrames);
  const endFrame = targetFrame + overlayWindowAfterFrames;
  const requestKey = `${startFrame}:${endFrame}`;
  if (pendingOverlayKey !== requestKey) {
    pendingOverlayKey = requestKey;
    fetchOverlayWindow(startFrame, endFrame, requestKey);
  }
  return false;
}

function fetchOverlayWindow(startFrame, endFrame, requestKey) {
  const url = new URL(overlayEndpoint, window.location.href);
  url.searchParams.set("start_frame", String(startFrame));
  url.searchParams.set("end_frame", String(endFrame));

  fetch(url.toString(), { headers: { Accept: "application/json" } })
    .then((response) => {
      if (!response.ok) {
        throw new Error(`overlay data request failed: ${response.status}`);
      }
      return response.json();
    })
    .then((payload) => {
      if (pendingOverlayKey !== requestKey) {
        return;
      }
      const shuttleObservations = sortFrameRows(payload.shuttle_observations);
      const poseObservations = sortFrameRows(payload.pose_observations);
      const courtObservations = sortFrameRows(payload.court_observations);
      const eventProposals = sortFrameRows(payload.event_proposals);
      const landingEvents = sortFrameRows(payload.landing_events);
      overlayCache = {
        startFrame,
        endFrame,
        courtReference: payload.court || null,
        courtObservations,
        eventProposals,
        landingEvents,
        shuttleObservations,
        poseObservations,
        courtByFrame: buildFrameMap(courtObservations),
        shuttleByFrame: buildFrameMap(shuttleObservations),
        poseByFrame: buildFrameMap(poseObservations),
      };
    })
    .catch(() => {
      if (pendingOverlayKey !== requestKey) {
        return;
      }
      overlayCache = {
        startFrame,
        endFrame,
        courtReference: null,
        courtObservations: [],
        eventProposals: [],
        landingEvents: [],
        shuttleObservations: [],
        poseObservations: [],
        courtByFrame: new Map(),
        shuttleByFrame: new Map(),
        poseByFrame: new Map(),
      };
    })
    .finally(() => {
      if (pendingOverlayKey === requestKey) {
        pendingOverlayKey = "";
      }
      refreshOverlays();
    });
}

function sortFrameRows(rows) {
  if (!Array.isArray(rows)) {
    return [];
  }
  return rows
    .filter((row) => Number.isFinite(Number(row.frame_index)))
    .sort((left, right) => Number(left.frame_index) - Number(right.frame_index));
}

function buildFrameMap(rows) {
  const map = new Map();
  rows.forEach((row) => {
    map.set(Number(row.frame_index), row);
  });
  return map;
}

function resizeCanvas(rect) {
  const deviceRatio = window.devicePixelRatio || 1;
  const targetWidth = Math.round(rect.width * deviceRatio);
  const targetHeight = Math.round(rect.height * deviceRatio);
  canvas.style.width = `${rect.width}px`;
  canvas.style.height = `${rect.height}px`;
  if (canvas.width !== targetWidth || canvas.height !== targetHeight) {
    canvas.width = targetWidth;
    canvas.height = targetHeight;
  }

  const context = canvas.getContext("2d");
  context.setTransform(deviceRatio, 0, 0, deviceRatio, 0, 0);
  return context;
}

function readSourceSize(rect) {
  return {
    width: video.videoWidth || Number(videoShell?.getAttribute("data-video-width")) || rect.width,
    height: video.videoHeight || Number(videoShell?.getAttribute("data-video-height")) || rect.height,
  };
}

function sourceSizeForPose(observation, fallbackSize) {
  const shape = observation?.image_shape;
  if (!Array.isArray(shape) || shape.length < 2) {
    return fallbackSize;
  }
  const height = Number(shape[0]);
  const width = Number(shape[1]);
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    return fallbackSize;
  }
  return { width, height };
}

function overlayEnabled(name) {
  const button = document.querySelector(`[data-layer-toggle="${name}"]`);
  return !button || button.getAttribute("aria-pressed") === "true";
}

function drawCourtGrid(context, targetFrame, rect, sourceSize) {
  const court = currentCourt(targetFrame);
  if (!court) {
    return;
  }
  const gridLines = normalizeLineList(court.grid_lines, rect, sourceSize);
  if (gridLines.length) {
    context.save();
    context.strokeStyle = "rgb(77 208 225 / 0.24)";
    context.lineWidth = 1;
    gridLines.forEach((line) => {
      drawPolyline(context, line);
    });
    context.restore();
    return;
  }
  const corners = courtCorners(court, rect, sourceSize);
  if (corners.length < 4) {
    return;
  }

  context.save();
  context.strokeStyle = "rgb(77 208 225 / 0.24)";
  context.lineWidth = 1;
  for (let index = 1; index < 4; index += 1) {
    const ratio = index / 4;
    const top = lerpPoint(corners[0], corners[1], ratio);
    const bottom = lerpPoint(corners[3], corners[2], ratio);
    drawPolyline(context, [top, bottom]);
  }
  for (let index = 1; index < 5; index += 1) {
    const ratio = index / 5;
    const left = lerpPoint(corners[0], corners[3], ratio);
    const right = lerpPoint(corners[1], corners[2], ratio);
    drawPolyline(context, [left, right]);
  }
  context.restore();
}

function drawCourtLines(context, targetFrame, rect, sourceSize) {
  const court = currentCourt(targetFrame);
  if (!court) {
    return;
  }
  const corners = courtCorners(court, rect, sourceSize);
  const lines = normalizeLineList(court.lines || court.court_lines || court.boundaries, rect, sourceSize);
  const net = normalizeLine(court.net || court.net_line || court.net_points, rect, sourceSize);

  context.save();
  context.strokeStyle = "rgb(255 255 255 / 0.52)";
  context.lineWidth = 2;
  if (corners.length >= 4) {
    drawPolyline(context, [corners[0], corners[1], corners[2], corners[3], corners[0]]);
  }
  lines.forEach((line) => {
    drawPolyline(context, line);
  });
  if (net) {
    context.setLineDash([8, 7]);
    context.strokeStyle = "rgb(77 208 225 / 0.72)";
    drawPolyline(context, net);
  }
  context.restore();
}

function currentCourt(targetFrame) {
  const tolerance = Math.max(1, overlayWindowBeforeFrames + overlayWindowAfterFrames);
  const observed = nearestCachedObservation(overlayCache.courtByFrame, targetFrame, tolerance);
  const court = observed || overlayCache.courtReference;
  return court && Object.keys(court).length ? court : null;
}

function courtCorners(court, rect, sourceSize) {
  return normalizePointList(
    court.corners || court.court_corners || court.points || court.keypoints,
    rect,
    sourceSize,
  ).slice(0, 4);
}

function normalizePointList(value, rect, sourceSize) {
  const rawPoints = Array.isArray(value) ? value : Object.values(value || {});
  return rawPoints
    .map((point) => canvasPoint(point, rect, sourceSize))
    .filter(Boolean);
}

function normalizeLineList(value, rect, sourceSize) {
  const rawLines = Array.isArray(value) ? value : Object.values(value || {});
  return rawLines
    .map((line) => normalizeLine(line, rect, sourceSize))
    .filter(Boolean);
}

function normalizeLine(value, rect, sourceSize) {
  if (!value) {
    return null;
  }
  if (Array.isArray(value)) {
    if (value.length >= 4 && value.every((item) => Number.isFinite(Number(item)))) {
      const start = canvasPoint([value[0], value[1]], rect, sourceSize);
      const end = canvasPoint([value[2], value[3]], rect, sourceSize);
      return start && end ? [start, end] : null;
    }
    const points = normalizePointList(value, rect, sourceSize);
    return points.length >= 2 ? points : null;
  }
  if (typeof value === "object") {
    if (Array.isArray(value.points)) {
      const points = normalizePointList(value.points, rect, sourceSize);
      return points.length >= 2 ? points : null;
    }
    if (Number.isFinite(Number(value.x1)) && Number.isFinite(Number(value.y1))) {
      const start = canvasPoint([value.x1, value.y1], rect, sourceSize);
      const end = canvasPoint([value.x2, value.y2], rect, sourceSize);
      return start && end ? [start, end] : null;
    }
    const start = canvasPoint(value.start || value.from || value.p1, rect, sourceSize);
    const end = canvasPoint(value.end || value.to || value.p2, rect, sourceSize);
    return start && end ? [start, end] : null;
  }
  return null;
}

function canvasPoint(value, rect, sourceSize) {
  if (!value) {
    return null;
  }
  let rawPoint = value;
  if (!Array.isArray(rawPoint) && typeof rawPoint === "object") {
    rawPoint =
      rawPoint.xy ||
      rawPoint.point ||
      (Number.isFinite(Number(rawPoint.x)) && Number.isFinite(Number(rawPoint.y))
        ? [rawPoint.x, rawPoint.y]
        : null);
  }
  if (!Array.isArray(rawPoint) || rawPoint.length < 2) {
    return null;
  }
  const x = Number(rawPoint[0]);
  const y = Number(rawPoint[1]);
  if (!Number.isFinite(x) || !Number.isFinite(y)) {
    return null;
  }
  if (Math.abs(x) <= 1.5 && Math.abs(y) <= 1.5) {
    return { x: x * rect.width, y: y * rect.height };
  }
  return mapPoint([x, y], rect, sourceSize);
}

function drawPolyline(context, points) {
  if (!Array.isArray(points) || points.length < 2) {
    return;
  }
  context.beginPath();
  context.moveTo(points[0].x, points[0].y);
  points.slice(1).forEach((point) => {
    context.lineTo(point.x, point.y);
  });
  context.stroke();
}

function lerpPoint(start, end, ratio) {
  return {
    x: start.x + (end.x - start.x) * ratio,
    y: start.y + (end.y - start.y) * ratio,
  };
}

function drawCurrentShuttle(context, targetFrame, rect, sourceSize) {
  const observation = nearestCachedObservation(
    overlayCache.shuttleByFrame,
    targetFrame,
    observationToleranceFrames,
  );
  if (!isVisibleShuttle(observation)) {
    return;
  }

  const point = mapPoint([observation.x, observation.y], rect, sourceSize);
  if (!point) {
    return;
  }

  context.beginPath();
  context.arc(point.x, point.y, 7, 0, Math.PI * 2);
  context.fillStyle = "#f2c94c";
  context.fill();
  context.lineWidth = 2;
  context.strokeStyle = "#111827";
  context.stroke();
}

function drawShuttleTrail(context, targetFrame, rect, sourceSize) {
  const startFrame = targetFrame - trailWindowFrames;
  const points = [];
  for (const observation of overlayCache.shuttleObservations) {
    const frameIndex = Number(observation.frame_index);
    if (frameIndex < startFrame) {
      continue;
    }
    if (frameIndex > targetFrame) {
      break;
    }
    if (!isVisibleShuttle(observation)) {
      continue;
    }
    const point = mapPoint([observation.x, observation.y], rect, sourceSize);
    if (point) {
      points.push({
        frameIndex,
        point,
        segmentId: normalizedSegmentId(observation.trajectory_segment_id),
      });
    }
  }

  context.save();
  context.setLineDash([7, 6]);
  for (let index = 1; index < points.length; index += 1) {
    const previous = points[index - 1];
    const current = points[index];
    if (!sameTrajectorySegment(previous, current)) {
      continue;
    }
    const alpha = trailAlpha(targetFrame, current.frameIndex, 0.18, 0.76);
    context.beginPath();
    context.moveTo(previous.point.x, previous.point.y);
    context.lineTo(current.point.x, current.point.y);
    context.lineWidth = 3;
    context.strokeStyle = `rgb(242 201 76 / ${alpha})`;
    context.stroke();
  }
  context.restore();

  points.forEach(({ frameIndex, point }) => {
    const alpha = trailAlpha(targetFrame, frameIndex, 0.22, 0.85);
    const radius = 2.5 + 2.5 * (alpha / 0.85);
    context.beginPath();
    context.arc(point.x, point.y, radius, 0, Math.PI * 2);
    context.fillStyle = `rgb(242 201 76 / ${alpha})`;
    context.fill();
  });
}

function normalizedSegmentId(value) {
  if (value === null || value === undefined || value === "") {
    return "";
  }
  const number = Number(value);
  return Number.isFinite(number) ? String(value) : "";
}

function sameTrajectorySegment(previous, current) {
  return !previous.segmentId || !current.segmentId || previous.segmentId === current.segmentId;
}

function drawHitMarkers(context, targetFrame, rect, sourceSize) {
  shotMarkers.forEach((marker) => {
    if (!Number.isFinite(marker.frame) || Math.abs(marker.frame - targetFrame) > 8) {
      return;
    }
    const point = shuttlePointAtFrame(marker.frame, rect, sourceSize, 6) || {
      x: rect.width / 2,
      y: rect.height / 2,
    };
    if (!point) {
      return;
    }
    const color = roleColors[marker.role] || roleColors.unknown;
    context.save();
    context.strokeStyle = withAlpha(color, 0.92);
    context.lineWidth = 3;
    context.beginPath();
    context.arc(point.x, point.y, 16, 0, Math.PI * 2);
    context.stroke();
    context.beginPath();
    context.arc(point.x, point.y, 24, 0, Math.PI * 2);
    context.strokeStyle = withAlpha(color, 0.34);
    context.stroke();
    context.restore();
  });

  overlayCache.eventProposals.forEach((event) => {
    const eventFrame = Number(event.frame_index);
    if (!Number.isFinite(eventFrame) || Math.abs(eventFrame - targetFrame) > 8) {
      return;
    }
    const point =
      eventPoint(event, rect, sourceSize) ||
      shuttlePointAtFrame(eventFrame, rect, sourceSize, 8);
    if (!point) {
      return;
    }
    context.save();
    context.translate(point.x, point.y);
    context.rotate(Math.PI / 4);
    context.strokeStyle = "rgb(77 208 225 / 0.94)";
    context.fillStyle = "rgb(77 208 225 / 0.16)";
    context.lineWidth = 2;
    context.beginPath();
    context.rect(-8, -8, 16, 16);
    context.fill();
    context.stroke();
    context.restore();
  });
}

function eventPoint(event, rect, sourceSize) {
  const x = Number(event.x);
  const y = Number(event.y);
  if (!Number.isFinite(x) || !Number.isFinite(y)) {
    return null;
  }
  return canvasPoint([x, y], rect, sourceSize);
}

function shuttlePointAtFrame(frame, rect, sourceSize, toleranceFrames) {
  const observation = nearestCachedObservation(overlayCache.shuttleByFrame, frame, toleranceFrames);
  if (!isVisibleShuttle(observation)) {
    return null;
  }
  return mapPoint([observation.x, observation.y], rect, sourceSize);
}

function drawLandingMarker(context, targetFrame, rect, sourceSize) {
  const event = currentLandingEvent(targetFrame);
  const point = event
    ? landingEventPoint(event, rect, sourceSize)
    : fallbackLandingPoint(targetFrame, rect, sourceSize);
  if (!point) {
    return;
  }
  context.save();
  context.strokeStyle = "rgb(77 208 225 / 0.74)";
  context.lineWidth = 3;
  context.beginPath();
  context.arc(point.x, point.y, 20, 0, Math.PI * 2);
  context.stroke();
  context.restore();
}

function currentLandingEvent(targetFrame) {
  const toleranceFrames = Math.max(12, overlayWindowBeforeFrames + overlayWindowAfterFrames);
  let selected = null;
  let selectedFrame = -Infinity;
  overlayCache.landingEvents.forEach((event) => {
    const frameIndex = Number(event.frame_index ?? event.hit_frame);
    if (!Number.isFinite(frameIndex) || frameIndex > targetFrame) {
      return;
    }
    if (targetFrame - frameIndex > toleranceFrames || frameIndex < selectedFrame) {
      return;
    }
    selected = event;
    selectedFrame = frameIndex;
  });
  return selected;
}

function landingEventPoint(event, rect, sourceSize) {
  const x = Number(event.x);
  const y = Number(event.y);
  if (!Number.isFinite(x) || !Number.isFinite(y)) {
    return null;
  }
  return mapPoint([x, y], rect, sourceSize);
}

function fallbackLandingPoint(targetFrame, rect, sourceSize) {
  const observation = nearestCachedObservation(overlayCache.shuttleByFrame, targetFrame, 12);
  if (!isVisibleShuttle(observation)) {
    return null;
  }
  return mapPoint([observation.x, observation.y], rect, sourceSize);
}

function drawSkeleton(context, targetFrame, rect, fallbackSourceSize) {
  const observation = nearestCachedObservation(
    overlayCache.poseByFrame,
    targetFrame,
    Math.max(1, observationToleranceFrames),
  );
  if (!observation || !Array.isArray(observation.instances)) {
    return;
  }

  const poseSourceSize = sourceSizeForPose(observation, fallbackSourceSize);
  observation.instances.forEach((instance) => {
    drawSkeletonInstance(context, instance, rect, poseSourceSize);
  });
}

function drawSkeletonInstance(context, instance, rect, sourceSize) {
  if (!Array.isArray(instance.keypoints) || !Array.isArray(instance.scores)) {
    return;
  }

  const role = normalizeRole(instance.role) || "unknown";
  const color = roleColors[role] || roleColors.unknown;
  const isHighlighted = role && role === highlightedRole;
  const points = instance.keypoints.map((keypoint, index) => {
    if (Number(instance.scores[index]) <= 0.05) {
      return null;
    }
    return mapPoint(keypoint, rect, sourceSize);
  });

  if (isHighlighted) {
    drawSkeletonLinks(context, points, "#ffffff", 6, 0.6);
    drawPoseBbox(context, instance.bbox, rect, sourceSize, color);
  }
  drawSkeletonLinks(context, points, color, isHighlighted ? 3 : 2, isHighlighted ? 1 : 0.78);
  drawSkeletonPoints(context, points, color, isHighlighted);
}

function drawSkeletonLinks(context, points, color, lineWidth, alpha) {
  context.lineCap = "round";
  context.lineJoin = "round";
  coco17Links.forEach(([start, end]) => {
    const startPoint = points[start];
    const endPoint = points[end];
    if (!startPoint || !endPoint) {
      return;
    }
    context.beginPath();
    context.moveTo(startPoint.x, startPoint.y);
    context.lineTo(endPoint.x, endPoint.y);
    context.lineWidth = lineWidth;
    context.strokeStyle = withAlpha(color, alpha);
    context.stroke();
  });
}

function drawSkeletonPoints(context, points, color, isHighlighted) {
  points.forEach((point) => {
    if (!point) {
      return;
    }
    context.beginPath();
    context.arc(point.x, point.y, isHighlighted ? 4.5 : 3.2, 0, Math.PI * 2);
    context.fillStyle = color;
    context.fill();
    context.lineWidth = isHighlighted ? 2 : 1;
    context.strokeStyle = isHighlighted ? "#ffffff" : "#111827";
    context.stroke();
  });
}

function drawPoseBbox(context, bbox, rect, sourceSize, color) {
  if (!Array.isArray(bbox) || bbox.length < 4) {
    return;
  }
  const topLeft = mapPoint([bbox[0], bbox[1]], rect, sourceSize);
  const bottomRight = mapPoint([bbox[2], bbox[3]], rect, sourceSize);
  if (!topLeft || !bottomRight) {
    return;
  }
  context.save();
  context.setLineDash([6, 4]);
  context.lineWidth = 2;
  context.strokeStyle = withAlpha(color, 0.92);
  context.strokeRect(topLeft.x, topLeft.y, bottomRight.x - topLeft.x, bottomRight.y - topLeft.y);
  context.restore();
}

function nearestCachedObservation(frameMap, frameIndex, toleranceFrames) {
  for (let offset = 0; offset <= toleranceFrames; offset += 1) {
    const previous = frameMap.get(frameIndex - offset);
    if (previous) {
      return previous;
    }
    if (offset > 0) {
      const next = frameMap.get(frameIndex + offset);
      if (next) {
        return next;
      }
    }
  }
  return null;
}

function isVisibleShuttle(observation) {
  return Boolean(
    observation &&
      observation.visible &&
      Number.isFinite(Number(observation.x)) &&
      Number.isFinite(Number(observation.y)),
  );
}

function mapPoint(point, rect, sourceSize) {
  if (!Array.isArray(point) || point.length < 2 || !sourceSize.width || !sourceSize.height) {
    return null;
  }
  const sourceX = Number(point[0]);
  const sourceY = Number(point[1]);
  if (!Number.isFinite(sourceX) || !Number.isFinite(sourceY)) {
    return null;
  }
  return {
    x: (sourceX / sourceSize.width) * rect.width,
    y: (sourceY / sourceSize.height) * rect.height,
  };
}

function trailAlpha(targetFrame, frameIndex, minAlpha, maxAlpha) {
  const age = Math.max(0, targetFrame - frameIndex);
  const freshness = Math.max(0, 1 - age / trailWindowFrames);
  return minAlpha + (maxAlpha - minAlpha) * freshness;
}

function normalizeRole(value) {
  const role = String(value || "").toLowerCase();
  return role === "top" || role === "bottom" || role === "middle" ? role : null;
}

function withAlpha(hexColor, alpha) {
  const normalized = hexColor.replace("#", "");
  const red = parseInt(normalized.slice(0, 2), 16);
  const green = parseInt(normalized.slice(2, 4), 16);
  const blue = parseInt(normalized.slice(4, 6), 16);
  return `rgb(${red} ${green} ${blue} / ${alpha})`;
}

function formatTimecode(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) {
    return "00:00";
  }
  const total = Math.floor(seconds);
  const minutes = Math.floor(total / 60);
  const rest = total % 60;
  return `${String(minutes).padStart(2, "0")}:${String(rest).padStart(2, "0")}`;
}

function clearCanvas() {
  if (!canvas) {
    return;
  }
  const context = canvas.getContext("2d");
  context.clearRect(0, 0, canvas.width, canvas.height);
}

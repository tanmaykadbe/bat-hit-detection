let selectedFile = null;
let currentShots = [];
let currentTrackedShots = [];
let activeTrackedShot = null;
let activeFps = 30;
let calibMode = false;
let calibKind = "stumps"; // "stumps" | "pitch4"
let calibPoints = [];
const CALIB_LABELS = ["Far-L", "Far-R", "Near-R", "Near-L"];
const STUMP_CALIB_LABELS = ["Far Stumps Top-L", "Far Stumps Bottom-R", "Near Stumps Top-L (opt.)", "Near Stumps Bottom-R (opt.)"];

const el = {
  dropzone: document.getElementById("dropzone"),
  dropzoneContent: document.getElementById("dropzoneContent"),
  videoFileInput: document.getElementById("videoFileInput"),
  browseBtn: document.getElementById("browseBtn"),
  filePreviewBanner: document.getElementById("filePreviewBanner"),
  fileNameLabel: document.getElementById("fileNameLabel"),
  clearFileBtn: document.getElementById("clearFileBtn"),
  sampleSelect: document.getElementById("sampleSelect"),
  detectShotsBtn: document.getElementById("detectShotsBtn"),
  detectProgressContainer: document.getElementById("detectProgressContainer"),
  detectProgressBar: document.getElementById("detectProgressBar"),
  detectProgressStatus: document.getElementById("detectProgressStatus"),
  sportErrorBanner: document.getElementById("sportErrorBanner"),
  detectedSportBanner: document.getElementById("detectedSportBanner"),
  detectedSportTitle: document.getElementById("detectedSportTitle"),
  detectedSportBadge: document.getElementById("detectedSportBadge"),
  detectedSportDesc: document.getElementById("detectedSportDesc"),
  shotsCard: document.getElementById("shotsCard"),
  shotsCountBadge: document.getElementById("shotsCountBadge"),
  showPoseToggle: document.getElementById("showPoseToggle"),
  pitchLengthInput: document.getElementById("pitchLengthInput"),
  selectAllShotsBtn: document.getElementById("selectAllShotsBtn"),
  deselectAllShotsBtn: document.getElementById("deselectAllShotsBtn"),
  shotsListContainer: document.getElementById("shotsListContainer"),
  trackSelectedBtn: document.getElementById("trackSelectedBtn"),
  trackAllBtn: document.getElementById("trackAllBtn"),
  trackProgressContainer: document.getElementById("trackProgressContainer"),
  trackProgressBar: document.getElementById("trackProgressBar"),
  trackProgressStatus: document.getElementById("trackProgressStatus"),
  videoTitleLabel: document.getElementById("videoTitleLabel"),
  shotPhaseBadge: document.getElementById("shotPhaseBadge"),
  shotTabsContainer: document.getElementById("shotTabsContainer"),
  mainVideo: document.getElementById("mainVideo"),
  calibOverlay: document.getElementById("calibOverlay"),
  videoPlaceholder: document.getElementById("videoPlaceholder"),
  calibratePitchBtn: document.getElementById("calibratePitchBtn"),
  alignStumpsBtn: document.getElementById("alignStumpsBtn"),
  clearCalibBtn: document.getElementById("clearCalibBtn"),
  calibStatusText: document.getElementById("calibStatusText"),
  timelineSlider: document.getElementById("timelineSlider"),
  timelineCheckpoints: document.getElementById("timelineCheckpoints"),
  playPauseBtn: document.getElementById("playPauseBtn"),
  prevFrameBtn: document.getElementById("prevFrameBtn"),
  nextFrameBtn: document.getElementById("nextFrameBtn"),
  loopToggle: document.getElementById("loopToggle"),
  timeReadout: document.getElementById("timeReadout"),
  speedSlider: document.getElementById("speedSlider"),
  speedLabel: document.getElementById("speedLabel"),
  speedChips: document.getElementById("speedChips"),
  downloadVideoBtn: document.getElementById("downloadVideoBtn"),
  retrimBar: document.getElementById("retrimBar"),
  trimStartInput: document.getElementById("trimStartInput"),
  trimEndInput: document.getElementById("trimEndInput"),
  applyRetrimBtn: document.getElementById("applyRetrimBtn"),
  retrimHint: document.getElementById("retrimHint"),
  deliveryTypeBadge: document.getElementById("deliveryTypeBadge"),
  metricSpeedCategory: document.getElementById("metricSpeedCategory"),
  metricSpeed: document.getElementById("metricSpeed"),
  metricSpeedMph: document.getElementById("metricSpeedMph"),
  metricSpeedBar: document.getElementById("metricSpeedBar"),
  metricLength: document.getElementById("metricLength"),
  metricBounceDist: document.getElementById("metricBounceDist"),
  metricLine: document.getElementById("metricLine"),
  metricBatterAction: document.getElementById("metricBatterAction"),
  metricDeviation: document.getElementById("metricDeviation"),
  metricFlightTime: document.getElementById("metricFlightTime"),
  pitchRadarCanvas: document.getElementById("pitchRadarCanvas"),
  beehiveCanvas: document.getElementById("beehiveCanvas"),
  beehiveVerdictBadge: document.getElementById("beehiveVerdictBadge"),
  pitchDimensionsLabel: document.getElementById("pitchDimensionsLabel"),
  pitchMapCoordBadge: document.getElementById("pitchMapCoordBadge"),
  pitchSurfaceText: document.getElementById("pitchSurfaceText"),
  pitchMapSpotText: document.getElementById("pitchMapSpotText"),
  pitchBounceBehaviorText: document.getElementById("pitchBounceBehaviorText"),
  pitchMapMoveText: document.getElementById("pitchMapMoveText"),
  pitchRecLine: document.getElementById("pitchRecLine"),
  multiShotBestCard: document.getElementById("multiShotBestCard"),
  bestOverallTitle: document.getElementById("bestOverallTitle"),
  bestOverallWhy: document.getElementById("bestOverallWhy"),
  bestBowlerShotLabel: document.getElementById("bestBowlerShotLabel"),
  bestBowlerWhy: document.getElementById("bestBowlerWhy"),
  bestBatsmanShotLabel: document.getElementById("bestBatsmanShotLabel"),
  bestBatsmanWhy: document.getElementById("bestBatsmanWhy"),
  watchBestShotBtn: document.getElementById("watchBestShotBtn"),
  insightWhatWasShot: document.getElementById("insightWhatWasShot"),
  insightBowlerTag: document.getElementById("insightBowlerTag"),
  bowlerPoseGrid: document.getElementById("bowlerPoseGrid"),
  insightBowlerWhat: document.getElementById("insightBowlerWhat"),
  insightBowlerBetter: document.getElementById("insightBowlerBetter"),
  insightBowlerTips: document.getElementById("insightBowlerTips"),
  insightBatsmanTag: document.getElementById("insightBatsmanTag"),
  batsmanPoseGrid: document.getElementById("batsmanPoseGrid"),
  insightBatsmanWhat: document.getElementById("insightBatsmanWhat"),
  insightBatsmanBetter: document.getElementById("insightBatsmanBetter"),
  insightBatsmanTips: document.getElementById("insightBatsmanTips"),
  openHistoryBtn: document.getElementById("openHistoryBtn"),
  historyCountBadge: document.getElementById("historyCountBadge"),
  historyModal: document.getElementById("historyModal"),
  closeHistoryModalBtn: document.getElementById("closeHistoryModalBtn"),
  clearAllHistoryBtn: document.getElementById("clearAllHistoryBtn"),
  historyListContainer: document.getElementById("historyListContainer"),
};

async function init() {
  await loadSamples();
  await refreshHistoryCount();
  renderPitchRadar(null);
}

async function loadSamples() {
  const res = await fetch("/api/samples");
  const data = await res.json();
  (data.samples || []).forEach((s) => {
    const opt = document.createElement("option");
    opt.value = s.name;
    opt.textContent = `${s.name} (${s.size_mb} MB)`;
    el.sampleSelect.appendChild(opt);
  });
}

async function refreshHistoryCount() {
  const res = await fetch("/api/history");
  const data = await res.json();
  el.historyCountBadge.textContent = String(data.count || 0);
}

function setFile(file) {
  selectedFile = file;
  el.sampleSelect.value = "";
  el.fileNameLabel.textContent = file.name;
  el.filePreviewBanner.classList.remove("hidden");
  el.dropzoneContent.classList.add("hidden");
}

function clearFile() {
  selectedFile = null;
  el.videoFileInput.value = "";
  el.filePreviewBanner.classList.add("hidden");
  el.dropzoneContent.classList.remove("hidden");
}

el.browseBtn.addEventListener("click", (e) => { e.stopPropagation(); el.videoFileInput.click(); });
el.dropzone.addEventListener("click", () => el.videoFileInput.click());
el.videoFileInput.addEventListener("change", () => { if (el.videoFileInput.files?.[0]) setFile(el.videoFileInput.files[0]); });
el.clearFileBtn.addEventListener("click", (e) => { e.stopPropagation(); clearFile(); });
el.dropzone.addEventListener("dragover", (e) => { e.preventDefault(); el.dropzone.classList.add("dragover"); });
el.dropzone.addEventListener("dragleave", () => el.dropzone.classList.remove("dragover"));
el.dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  el.dropzone.classList.remove("dragover");
  if (e.dataTransfer.files?.[0]) setFile(e.dataTransfer.files[0]);
});
el.sampleSelect.addEventListener("change", () => { if (el.sampleSelect.value) clearFile(); });

el.detectShotsBtn.addEventListener("click", async () => {
  const sampleName = el.sampleSelect.value;
  if (!selectedFile && !sampleName) {
    showErrorBanner("Please upload a video or choose a sample first.");
    return;
  }

  el.sportErrorBanner.classList.add("hidden");
  el.detectedSportBanner.classList.add("hidden");
  el.shotsCard.classList.add("hidden");
  el.detectProgressContainer.classList.remove("hidden");
  el.detectProgressBar.style.width = "35%";
  el.detectProgressStatus.textContent = "Verifying sport & segregating deliveries...";
  el.detectShotsBtn.disabled = true;

  try {
    let res;
    if (selectedFile) {
      const form = new FormData();
      form.append("file", selectedFile);
      res = await fetch("/api/shots/detect", { method: "POST", body: form });
    } else {
      res = await fetch("/api/shots/detect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sample_name: sampleName }),
      });
    }
    const data = await res.json();
    el.detectProgressBar.style.width = "100%";

    if (!res.ok || !data.success) {
      throw new Error(data.error || "Video rejected.");
    }

    el.detectedSportBanner.classList.remove("hidden");
    el.detectedSportTitle.textContent = `Detected Sport: ${data.detected_sport}`;
    el.detectedSportDesc.textContent = data.video_summary || data.sport_message || "";

    if (!data.is_cricket_video) {
      el.detectedSportBadge.textContent = "Cricket Tracking Disabled";
      return;
    }

    el.detectedSportBadge.textContent = `${data.shots_count} Delivery Segregated`;
    currentShots = data.shots || [];
    renderSegregatedShots(currentShots);
    await refreshHistoryCount();
    if (currentShots[0]) loadShotPreview(currentShots[0]);
  } catch (err) {
    showErrorBanner(err.message);
  } finally {
    el.detectShotsBtn.disabled = false;
    setTimeout(() => el.detectProgressContainer.classList.add("hidden"), 600);
  }
});

function showErrorBanner(msg) {
  el.sportErrorBanner.textContent = msg;
  el.sportErrorBanner.classList.remove("hidden");
}

function renderSegregatedShots(shots) {
  el.shotsListContainer.innerHTML = "";
  el.shotsCountBadge.textContent = `${shots.length} Detected`;
  el.shotsCard.classList.remove("hidden");

  shots.forEach((shot) => {
    const item = document.createElement("div");
    item.className = "shot-item";
    const ts = shot.trimmed_timestamps || {};
    item.innerHTML = `
      <input type="checkbox" class="shot-chk" data-id="${shot.shot_id}" ${shot.selected ? "checked" : ""} />
      <img class="shot-thumb" src="${shot.thumbnail_url || ""}" alt="thumb" />
      <div>
        <div class="shot-meta-title">${shot.title}</div>
        <div class="shot-meta-sub">Rel: ${ts.rel_release_sec ?? "--"}s · Bnc: ${ts.rel_bounce_sec ?? "--"}s · End: ${ts.rel_end_sec ?? "--"}s</div>
      </div>
    `;
    const chk = item.querySelector(".shot-chk");
    chk.addEventListener("click", (e) => { e.stopPropagation(); shot.selected = chk.checked; });
    item.addEventListener("click", () => loadShotPreview(shot));
    el.shotsListContainer.appendChild(item);
  });
}

el.selectAllShotsBtn.addEventListener("click", () => {
  currentShots.forEach((s) => (s.selected = true));
  document.querySelectorAll(".shot-chk").forEach((c) => (c.checked = true));
});
el.deselectAllShotsBtn.addEventListener("click", () => {
  currentShots.forEach((s) => (s.selected = false));
  document.querySelectorAll(".shot-chk").forEach((c) => (c.checked = false));
});

function populateTrimBar(shotId) {
  const srcShot = currentShots.find((s) => s.shot_id === shotId);
  if (!srcShot || !srcShot.source_video_path) {
    el.retrimBar.classList.add("hidden");
    return;
  }
  const ts = srcShot.trimmed_timestamps || {};
  const orig = srcShot.original_timestamps || {};
  const s0 = ts.trim_start ?? orig.start_sec ?? 0;
  const s1 = ts.trim_end ?? orig.end_sec ?? 2.5;
  el.trimStartInput.value = Number(s0).toFixed(2);
  el.trimEndInput.value = Number(s1).toFixed(2);
  el.retrimHint.textContent = srcShot.source_duration_sec ? `Source clip: 0.00s – ${srcShot.source_duration_sec}s` : "";
  el.retrimBar.dataset.shotId = shotId;
  el.retrimBar.classList.remove("hidden");
}

function loadShotPreview(shot) {
  el.videoPlaceholder.classList.add("hidden");
  el.mainVideo.src = shot.video_url;
  el.mainVideo.loop = el.loopToggle.checked;
  el.videoTitleLabel.textContent = shot.title;
  el.shotPhaseBadge.textContent = "Trimmed Preview";
  el.downloadVideoBtn.classList.add("hidden");
  populateTrimBar(shot.shot_id);
  setPlaybackSpeed(parseFloat(el.speedSlider.value));
}

function getCalibrationPayload() {
  if (calibKind === "stumps" && calibPoints.length >= 2) {
    const far_stumps = [...calibPoints[0], ...calibPoints[1]];
    const near_stumps = calibPoints.length === 4 ? [...calibPoints[2], ...calibPoints[3]] : null;
    return { pitch_calibration: null, stump_calibration: { far_stumps, near_stumps } };
  }
  if (calibKind === "pitch4" && calibPoints.length === 4) {
    return { pitch_calibration: calibPoints, stump_calibration: null };
  }
  return { pitch_calibration: null, stump_calibration: null };
}

async function runTracking(shotIds) {
  if (!shotIds.length) return;
  el.trackSelectedBtn.disabled = true;
  el.trackAllBtn.disabled = true;
  el.trackProgressContainer.classList.remove("hidden");
  el.trackProgressBar.style.width = "40%";
  el.trackProgressStatus.textContent = `Tracking ball path & player pose for ${shotIds.length} delivery(s)...`;

  const pitchLengthM = Math.max(10, Math.min(24, parseFloat(el.pitchLengthInput?.value) || 20.12));
  const calPay = getCalibrationPayload();

  try {
    const res = await fetch("/api/shots/track", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        shot_ids: shotIds,
        shots: currentShots,
        show_pose: el.showPoseToggle.checked,
        pitch_length_m: pitchLengthM,
        ...calPay,
      }),
    });
    const data = await res.json();
    if (!res.ok || !data.success) throw new Error(data.error || "Tracking failed");
    el.trackProgressBar.style.width = "100%";

    currentTrackedShots = data.tracked_shots || [];
    setupTrackedShotsUI(currentTrackedShots, data.multishot_best_insight);
    await refreshHistoryCount();
  } catch (err) {
    showErrorBanner(err.message);
  } finally {
    el.trackSelectedBtn.disabled = false;
    el.trackAllBtn.disabled = false;
    setTimeout(() => el.trackProgressContainer.classList.add("hidden"), 600);
  }
}

el.trackSelectedBtn.addEventListener("click", () => {
  const ids = currentShots.filter((s) => s.selected).map((s) => s.shot_id);
  runTracking(ids);
});
el.trackAllBtn.addEventListener("click", () => {
  runTracking(currentShots.map((s) => s.shot_id));
});

el.applyRetrimBtn.addEventListener("click", async () => {
  const shotId = el.retrimBar.dataset.shotId;
  if (!shotId) return;
  const srcShot = currentShots.find((s) => s.shot_id === shotId);
  if (!srcShot) return;

  el.applyRetrimBtn.disabled = true;
  el.retrimHint.textContent = "Re-trimming and re-tracking...";
  const pitchLengthM = Math.max(10, Math.min(24, parseFloat(el.pitchLengthInput?.value) || 20.12));
  const calPay = getCalibrationPayload();
  try {
    const res = await fetch("/api/shots/retrim", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        shot_id: shotId,
        shot: srcShot,
        start_sec: parseFloat(el.trimStartInput.value),
        end_sec: parseFloat(el.trimEndInput.value),
        show_pose: el.showPoseToggle.checked,
        pitch_length_m: pitchLengthM,
        ...calPay,
      }),
    });
    const data = await res.json();
    if (!res.ok || !data.success) throw new Error(data.detail || data.error || "Re-trim failed");

    const shotIdx = currentShots.findIndex((s) => s.shot_id === shotId);
    if (shotIdx >= 0) currentShots[shotIdx] = data.shot;
    renderSegregatedShots(currentShots);

    const trIdx = currentTrackedShots.findIndex((s) => s.shot_id === shotId);
    if (trIdx >= 0) currentTrackedShots[trIdx] = data.tracked_shot;
    else currentTrackedShots = [data.tracked_shot];
    setupTrackedShotsUI(currentTrackedShots, null);
    displayTrackedShot(data.tracked_shot);
    el.retrimHint.textContent = "Updated trim & tracked!";
  } catch (err) {
    showErrorBanner(err.message);
    el.retrimHint.textContent = "Re-trim failed";
  } finally {
    el.applyRetrimBtn.disabled = false;
  }
});

function setupTrackedShotsUI(trackedShots, multiBest) {
  if (!trackedShots.length) return;
  el.shotTabsContainer.innerHTML = "";
  if (trackedShots.length > 1) {
    el.shotTabsContainer.classList.remove("hidden");
    trackedShots.forEach((shot, i) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "shot-tab" + (i === 0 ? " active" : "");
      btn.textContent = `Shot ${i + 1}`;
      btn.addEventListener("click", () => {
        el.shotTabsContainer.querySelectorAll(".shot-tab").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        displayTrackedShot(shot);
      });
      el.shotTabsContainer.appendChild(btn);
    });
  } else {
    el.shotTabsContainer.classList.add("hidden");
  }

  renderMultiShotBest(trackedShots, multiBest);
  displayTrackedShot(trackedShots[0]);
}

function displayTrackedShot(shot) {
  activeTrackedShot = shot;
  activeFps = shot.fps || 30;
  const t = shot.telemetry || {};

  el.videoPlaceholder.classList.add("hidden");
  el.mainVideo.src = `${shot.video_url}?t=${Date.now()}`;
  el.mainVideo.loop = el.loopToggle.checked;
  el.videoTitleLabel.textContent = shot.title || "Tracked Delivery";
  el.shotPhaseBadge.textContent = (t.quality_status || "tracked").toUpperCase();
  el.downloadVideoBtn.href = shot.download_url || shot.video_url;
  el.downloadVideoBtn.classList.remove("hidden");
  populateTrimBar(shot.shot_id);

  setPlaybackSpeed(parseFloat(el.speedSlider.value));

  el.deliveryTypeBadge.textContent = shot.delivery_type || "Delivery";
  const isGated = Boolean(t.honest_gated || t.speed_kmh == null);
  el.metricSpeedCategory.textContent = t.speed_category || "--";
  if (isGated) {
    el.metricSpeed.innerHTML = `<span class="unit">Not measured</span>`;
    el.metricSpeedMph.textContent = t.measurement_method || "Insufficient ball detections";
    el.metricSpeedBar.style.width = "0%";
  } else {
    el.metricSpeed.innerHTML = `${t.speed_kmh} <span class="unit">km/h</span>`;
    const methodShort = String(t.measurement_method || "").startsWith("3D") ? "3D PnP" : "2D Est.";
    const offTxt = t.off_pitch_speed_kmh != null ? ` · Off-pitch ${t.off_pitch_speed_kmh} km/h` : "";
    el.metricSpeedMph.textContent = `${t.speed_mph} mph · ${methodShort}${offTxt}`;
    const pct = Math.min(100, Math.max(10, ((t.speed_kmh - 60) / 95) * 100));
    el.metricSpeedBar.style.width = `${pct}%`;
  }

  el.metricLength.textContent = t.pitch_zone || "--";
  const relMeta = t.release_height_m != null ? ` · Rel ${t.release_height_m}m high` : "";
  el.metricBounceDist.textContent = isGated
    ? "Distance: Not measured"
    : t.bounce_distance_m != null
      ? `Distance: ${t.bounce_distance_m}m from stumps${relMeta}`
      : `Full Toss (No Bounce)${relMeta}`;
  el.metricLine.textContent = t.line || "--";
  const audioInfo = t.audio_contact || {};
  const audioSuffix = audioInfo.contact_detected ? " · Bat Hit (Audio)" : "";
  el.metricBatterAction.textContent = `Batter Action: ${t.batter_action || "--"}${audioSuffix}`;
  el.metricDeviation.textContent = isGated ? "Not measured" : `${t.deviation_degrees ?? 0}°`;
  el.metricFlightTime.textContent = `Flight: ${t.flight_time_ms ?? "--"} ms`;

  renderCheckpoints(t);
  renderPitchRadar(t);
  renderStumpsBeehive(t);
  renderInsightsAndPose(shot, t);
}

function renderCheckpoints(t) {
  el.timelineCheckpoints.innerHTML = "";
  const dur = Number.isFinite(el.mainVideo.duration) && el.mainVideo.duration > 0 ? el.mainVideo.duration : 2.5;
  const totalF = Math.max(t.end_frame || 1, Math.round(dur * activeFps));
  const addTag = (frame, label) => {
    if (frame == null) return;
    const pct = Math.max(4, Math.min(96, (frame / totalF) * 100));
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "checkpoint-tag";
    btn.style.left = `${pct}%`;
    btn.textContent = label;
    btn.title = `Jump to ${label}`;
    btn.addEventListener("click", () => {
      el.mainVideo.pause();
      el.mainVideo.currentTime = Math.max(0, Math.min(dur, frame / activeFps));
    });
    el.timelineCheckpoints.appendChild(btn);
  };
  addTag(t.release_frame, "Release");
  addTag(t.bounce_frame, "Bounce");
  addTag(t.end_frame, "Impact");
}

function mapDistanceMetersToPitchY(distM, pitchZone, batCreaseY, bowlCreaseY, pitchLen = 20.12) {
  const activeH = batCreaseY - bowlCreaseY;
  if (distM == null || pitchZone === "Full Toss") return batCreaseY - 0.04 * activeH;
  const s = (pitchLen || 20.12) / 20.12;
  const d = Math.max(0, Number(distM)) / s;
  let frac = 0.45;
  if (d < 2.0) frac = (d / 2.0) * 0.15;
  else if (d < 4.0) frac = 0.15 + ((d - 2.0) / 2.0) * 0.18;
  else if (d < 7.0) frac = 0.33 + ((d - 4.0) / 3.0) * 0.27;
  else if (d < 9.5) frac = 0.60 + ((d - 7.0) / 2.5) * 0.20;
  else frac = 0.80 + Math.min(0.16, ((d - 9.5) / 6.0) * 0.16);
  return batCreaseY - frac * activeH;
}

function renderPitchRadar(telemetry) {
  const pitchLen = Number(telemetry?.pitch_map?.pitch_length_m || telemetry?.pitch_length_m || el.pitchLengthInput?.value || 20.12);
  if (el.pitchDimensionsLabel) {
    el.pitchDimensionsLabel.textContent = `2D Pitch Landing Map (${pitchLen.toFixed(2)}m × 3.05m)`;
  }
  const ctx = el.pitchRadarCanvas.getContext("2d");
  const W = el.pitchRadarCanvas.width;
  const H = el.pitchRadarCanvas.height;
  ctx.clearRect(0, 0, W, H);

  const pitchW = 190;
  const pitchH = H - 40;
  const pitchX = Math.round((W - pitchW) / 2) - 38;
  const pitchY = 22;
  const bowlCreaseY = pitchY + 12;
  const batCreaseY = pitchY + pitchH - 12;
  const activeH = batCreaseY - bowlCreaseY;

  ctx.fillStyle = "#0c0e12";
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = "#141820";
  ctx.fillRect(pitchX, pitchY, pitchW, pitchH);
  ctx.strokeStyle = "rgba(255,255,255,0.16)";
  ctx.lineWidth = 1;
  ctx.strokeRect(pitchX, pitchY, pitchW, pitchH);

  // Subtle stump guide line down the center
  ctx.strokeStyle = "rgba(255,255,255,0.06)";
  ctx.setLineDash([3, 4]);
  ctx.beginPath();
  ctx.moveTo(pitchX + pitchW / 2, pitchY);
  ctx.lineTo(pitchX + pitchW / 2, pitchY + pitchH);
  ctx.stroke();
  ctx.setLineDash([]);

  const zones = [
    { name: "YORKER (0-2m)", ratio: 0.15, color: "rgba(16,185,129,0.08)", textCol: "#6ee7b7" },
    { name: "FULL (2-4m)", ratio: 0.18, color: "rgba(56,189,248,0.07)", textCol: "#93c5fd" },
    { name: "GOOD LENGTH (4-7m)", ratio: 0.27, color: "rgba(251,191,36,0.07)", textCol: "#fcd34d" },
    { name: "SHORT (7-9.5m)", ratio: 0.20, color: "rgba(251,146,60,0.07)", textCol: "#fdba74" },
    { name: "BOUNCER (9.5m+)", ratio: 0.20, color: "rgba(248,113,113,0.07)", textCol: "#fca5a5" },
  ];
  let curY = batCreaseY;
  zones.forEach((z) => {
    const zh = activeH * z.ratio;
    const zTop = curY - zh;
    ctx.fillStyle = z.color;
    ctx.fillRect(pitchX, zTop, pitchW, zh);
    ctx.strokeStyle = "rgba(255,255,255,0.05)";
    ctx.beginPath();
    ctx.moveTo(pitchX, zTop);
    ctx.lineTo(pitchX + pitchW, zTop);
    ctx.stroke();
    ctx.fillStyle = z.textCol;
    ctx.font = "500 10px Inter, -apple-system, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(z.name, pitchX + pitchW + 14, zTop + zh / 2 + 3.5);
    curY = zTop;
  });

  ctx.strokeStyle = "rgba(243,244,246,0.55)";
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(pitchX - 6, bowlCreaseY); ctx.lineTo(pitchX + pitchW + 6, bowlCreaseY);
  ctx.moveTo(pitchX - 6, batCreaseY); ctx.lineTo(pitchX + pitchW + 6, batCreaseY);
  ctx.stroke();

  if (telemetry && telemetry.radar_coordinates && !telemetry.honest_gated) {
    const rx = telemetry.radar_coordinates.x ?? 0.5;
    const distM = telemetry.bounce_distance_m;
    const pZone = telemetry.pitch_zone || "Good Length";
    const pMap = telemetry.pitch_map || {};
    const spotX = pitchX + rx * pitchW;
    const spotY = mapDistanceMetersToPitchY(distM, pZone, batCreaseY, bowlCreaseY, pitchLen);
    const relX = pitchX + (pMap.release_x_norm ?? 0.4) * pitchW;
    const impX = pitchX + (pMap.impact_x_norm ?? rx) * pitchW;

    ctx.strokeStyle = "rgba(229,231,235,0.65)";
    ctx.lineWidth = 1.8;
    ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(relX, bowlCreaseY); ctx.lineTo(spotX, spotY); ctx.stroke();
    ctx.setLineDash([]);

    ctx.strokeStyle = "rgba(16,185,129,0.9)";
    ctx.lineWidth = 1.8;
    ctx.beginPath(); ctx.moveTo(spotX, spotY); ctx.lineTo(impX, batCreaseY); ctx.stroke();

    ctx.fillStyle = "rgba(16,185,129,0.22)";
    ctx.beginPath(); ctx.arc(spotX, spotY, 11, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#10b981";
    ctx.beginPath(); ctx.arc(spotX, spotY, 5.5, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#f9fafb";
    ctx.beginPath(); ctx.arc(spotX, spotY, 2.2, 0, Math.PI * 2); ctx.fill();

    const pa = telemetry.pitch_analysis || {};
    el.pitchMapCoordBadge.textContent = distM != null ? `Landed ${distM}m from Stumps • ${telemetry.line}` : `Full Toss • ${telemetry.line}`;
    el.pitchSurfaceText.textContent = pa.surface_type || "--";
    el.pitchMapSpotText.textContent = distM != null ? `${pZone} (${distM}m)` : "Full Toss";
    el.pitchBounceBehaviorText.textContent = pa.bounce_behavior || "--";
    el.pitchMapMoveText.textContent = pa.seam_turn_rating || `${telemetry.deviation_degrees ?? 0}°`;
    el.pitchRecLine.textContent = `Pitch Insight: ${pa.recommended_length || ""}`;
  } else {
    el.pitchMapCoordBadge.textContent = "Awaiting Ball Track";
    el.pitchSurfaceText.textContent = "--";
    el.pitchMapSpotText.textContent = "--";
    el.pitchBounceBehaviorText.textContent = "--";
    el.pitchMapMoveText.textContent = "--";
  }
}

function renderStumpsBeehive(telemetry) {
  const canvas = el.beehiveCanvas;
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#0c0e12";
  ctx.fillRect(0, 0, W, H);

  // World range at stumps: X in [-0.65m .. +0.65m], Z in [0.0m .. 1.35m]
  const gndY = H - 24;
  const topY = 18;
  const spanZ = 1.35;
  const spanX = 0.65;
  const toX = (xm) => W / 2 + (xm / spanX) * (W * 0.44);
  const toY = (zm) => gndY - (Math.max(0, Math.min(spanZ, zm)) / spanZ) * (gndY - topY);

  // Crease ground line
  ctx.strokeStyle = "rgba(255,255,255,0.22)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(18, gndY);
  ctx.lineTo(W - 18, gndY);
  ctx.stroke();

  // 3 ICC stumps (0.2286m total width -> +/- 0.1143m, 0.7112m high) + bails
  const sx = [-0.1143, 0.0, 0.1143];
  const stumpTopY = toY(0.7112);
  ctx.strokeStyle = "#f59e0b";
  ctx.lineWidth = 4;
  sx.forEach((xm) => {
    const px = toX(xm);
    ctx.beginPath();
    ctx.moveTo(px, gndY);
    ctx.lineTo(px, stumpTopY);
    ctx.stroke();
  });
  ctx.strokeStyle = "#fde68a";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(toX(-0.1143) - 2, stumpTopY);
  ctx.lineTo(toX(0.1143) + 2, stumpTopY);
  ctx.stroke();

  const arr = telemetry?.stumps_arrival;
  if (!arr || telemetry?.honest_gated) {
    if (el.beehiveVerdictBadge) el.beehiveVerdictBadge.textContent = telemetry?.honest_gated ? "Not measured" : "--";
    return;
  }

  const bx = toX(arr.x_m ?? 0);
  const by = toY(arr.z_m ?? 0.4);
  const hit = Boolean(arr.hitting_stumps);
  ctx.fillStyle = hit ? "rgba(239,68,68,0.28)" : "rgba(56,189,248,0.25)";
  ctx.beginPath(); ctx.arc(bx, by, 13, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = hit ? "#ef4444" : "#38bdf8";
  ctx.beginPath(); ctx.arc(bx, by, 6, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = "#f9fafb";
  ctx.beginPath(); ctx.arc(bx, by, 2.2, 0, Math.PI * 2); ctx.fill();

  if (el.beehiveVerdictBadge) {
    const estSuffix = arr.estimated ? " (Est.)" : "";
    el.beehiveVerdictBadge.textContent = `${arr.verdict || "Tracked"}${estSuffix}`;
    el.beehiveVerdictBadge.style.color = hit ? "#fca5a5" : "#93c5fd";
  }
}

function renderPosePills(container, items) {
  container.innerHTML = "";
  items.forEach(([k, v]) => {
    const d = document.createElement("div");
    d.className = "pose-pill";
    d.innerHTML = `<span class="k">${k}</span><span class="v">${v}</span>`;
    container.appendChild(d);
  });
}

function renderInsightsAndPose(shot, telemetry) {
  const ins = shot.shot_insights || telemetry.shot_insights || {};
  const pose = shot.pose_summary || telemetry.pose_summary || {};
  const bp = pose.bowler || {};
  const batp = pose.batsman || {};

  el.insightWhatWasShot.textContent = ins.summary?.what_was_the_shot || "--";
  el.insightBowlerTag.textContent = `${telemetry.bowler_arm || "Bowler"} Pose`;
  el.insightBatsmanTag.textContent = telemetry.batter_action || "Batsman Pose";

  renderPosePills(el.bowlerPoseGrid, [
    ["Bowling Elbow (Max)", bp.elbow_angle?.max != null ? `${bp.elbow_angle.max}°` : "--"],
    ["Front Knee Brace", bp.front_knee_angle?.max != null ? `${bp.front_knee_angle.max}°` : "--"],
    ["Trunk Tilt (Max)", bp.trunk_tilt?.max != null ? `${bp.trunk_tilt.max}°` : "--"],
    ["Detected Arm", (bp.detected_arm || "--").toUpperCase()],
  ]);

  renderPosePills(el.batsmanPoseGrid, [
    ["Front Elbow (Avg)", batp.front_elbow_angle?.avg != null ? `${batp.front_elbow_angle.avg}°` : "--"],
    ["Back Elbow (Avg)", batp.back_elbow_angle?.avg != null ? `${batp.back_elbow_angle.avg}°` : "--"],
    ["Front Knee (Min)", batp.front_knee_angle?.min != null ? `${batp.front_knee_angle.min}°` : "--"],
    ["Spine Tilt (Max)", batp.spine_tilt?.max != null ? `${batp.spine_tilt.max}°` : "--"],
  ]);

  el.insightBowlerWhat.textContent = ins.bowler?.what_was_bowled || "--";
  el.insightBowlerBetter.textContent = ins.bowler?.how_it_could_be_better || "--";
  el.insightBowlerTips.innerHTML = "";
  (ins.bowler?.tips_and_tricks || []).forEach((tip) => {
    const li = document.createElement("li"); li.textContent = tip; el.insightBowlerTips.appendChild(li);
  });

  el.insightBatsmanWhat.textContent = ins.batsman?.what_was_the_shot || "--";
  el.insightBatsmanBetter.textContent = ins.batsman?.how_it_could_be_better || "--";
  el.insightBatsmanTips.innerHTML = "";
  (ins.batsman?.tips_and_tricks || []).forEach((tip) => {
    const li = document.createElement("li"); li.textContent = tip; el.insightBatsmanTips.appendChild(li);
  });
}

function renderMultiShotBest(trackedShots, multiBest) {
  if (!multiBest || trackedShots.length <= 1) {
    el.multiShotBestCard.classList.add("hidden");
    return;
  }
  el.multiShotBestCard.classList.remove("hidden");
  el.bestOverallTitle.textContent = `Best Shot: ${multiBest.best_overall_shot?.title || "Shot 1"}`;
  el.bestOverallWhy.textContent = multiBest.best_overall_shot?.why || "";
  el.bestBowlerShotLabel.textContent = `Best Bowler: Shot ${multiBest.best_bowler_delivery?.shot_index}`;
  el.bestBowlerWhy.textContent = multiBest.best_bowler_delivery?.why || "";
  el.bestBatsmanShotLabel.textContent = `Best Batsman: Shot ${multiBest.best_batsman_shot?.shot_index}`;
  el.bestBatsmanWhy.textContent = multiBest.best_batsman_shot?.why || "";

  el.watchBestShotBtn.onclick = () => {
    const idx = trackedShots.findIndex((s) => s.shot_id === multiBest.best_overall_shot?.shot_id);
    if (idx >= 0) {
      el.shotTabsContainer.querySelectorAll(".shot-tab").forEach((b, i) => b.classList.toggle("active", i === idx));
      displayTrackedShot(trackedShots[idx]);
    }
  };
}

// Playback speed & transport controls
function setPlaybackSpeed(rate) {
  const r = Math.max(0.1, Math.min(2.0, rate));
  el.mainVideo.playbackRate = r;
  el.speedSlider.value = r.toFixed(2);
  el.speedLabel.textContent = `${r.toFixed(2)}x`;
  el.speedChips.querySelectorAll(".btn-speed").forEach((b) => {
    b.classList.toggle("active", Math.abs(parseFloat(b.dataset.speed) - r) < 0.01);
  });
}

el.speedSlider.addEventListener("input", () => setPlaybackSpeed(parseFloat(el.speedSlider.value)));
el.speedChips.querySelectorAll(".btn-speed").forEach((b) => b.addEventListener("click", () => setPlaybackSpeed(parseFloat(b.dataset.speed))));

el.playPauseBtn.addEventListener("click", () => (el.mainVideo.paused ? el.mainVideo.play() : el.mainVideo.pause()));
el.mainVideo.addEventListener("play", () => (el.playPauseBtn.textContent = "Pause"));
el.mainVideo.addEventListener("pause", () => (el.playPauseBtn.textContent = "Play"));
el.loopToggle.addEventListener("change", () => (el.mainVideo.loop = el.loopToggle.checked));

// 4-Point Pitch Calibration Overlay (Normalized to active rendered video area)
function getVideoDrawRect(canvasEl, videoEl) {
  const cw = canvasEl.width;
  const ch = canvasEl.height;
  const vw = videoEl.videoWidth || cw;
  const vh = videoEl.videoHeight || ch;
  if (!vw || !vh) return { x: 0, y: 0, w: cw, h: ch };
  const scale = Math.min(cw / vw, ch / vh);
  const w = vw * scale;
  const h = vh * scale;
  return { x: (cw - w) / 2, y: (ch - h) / 2, w, h };
}

function drawCalibrationOverlay() {
  const canvas = el.calibOverlay;
  if (!canvas || (!calibMode && calibPoints.length === 0)) return;
  const rect = canvas.getBoundingClientRect();
  if (rect.width > 0 && rect.height > 0) {
    canvas.width = Math.round(rect.width);
    canvas.height = Math.round(rect.height);
  }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!calibMode && calibPoints.length === 0) return;

  const box = getVideoDrawRect(canvas, el.mainVideo);
  const pxPts = calibPoints.map(([nx, ny]) => [box.x + nx * box.w, box.y + ny * box.h]);

  if (calibKind === "stumps") {
    const drawStumpBox = (p0, p1, color) => {
      const x0 = Math.min(p0[0], p1[0]), x1 = Math.max(p0[0], p1[0]);
      const y0 = Math.min(p0[1], p1[1]), y1 = Math.max(p0[1], p1[1]);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      // Draw 3 virtual stumps inside box
      [0.12, 0.50, 0.88].forEach((f) => {
        const sx = x0 + f * (x1 - x0);
        ctx.beginPath(); ctx.moveTo(sx, y0); ctx.lineTo(sx, y1); ctx.stroke();
      });
    };
    if (pxPts.length >= 2) drawStumpBox(pxPts[0], pxPts[1], "#10b981");
    if (pxPts.length === 4) drawStumpBox(pxPts[2], pxPts[3], "#38bdf8");
    pxPts.forEach(([px, py], i) => {
      ctx.fillStyle = i < 2 ? "#10b981" : "#38bdf8";
      ctx.beginPath(); ctx.arc(px, py, 5, 0, Math.PI * 2); ctx.fill();
    });
    return;
  }

  if (pxPts.length >= 2) {
    ctx.strokeStyle = "#10b981";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(pxPts[0][0], pxPts[0][1]);
    for (let i = 1; i < pxPts.length; i++) ctx.lineTo(pxPts[i][0], pxPts[i][1]);
    if (pxPts.length === 4) ctx.closePath();
    ctx.stroke();
  }
  pxPts.forEach(([px, py], i) => {
    ctx.fillStyle = "#10b981";
    ctx.beginPath();
    ctx.arc(px, py, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#f9fafb";
    ctx.font = "600 11px Inter, sans-serif";
    ctx.fillText(`${i + 1}: ${CALIB_LABELS[i]}`, px + 8, py - 6);
  });
}

function updateCalibStatus() {
  if (calibKind === "stumps") {
    if (calibMode) {
      const lbl = STUMP_CALIB_LABELS[calibPoints.length] || "Done";
      el.calibStatusText.textContent = calibPoints.length < 4
        ? `Click ${lbl} (${calibPoints.length}/4 — click Done after 2 pts for Far Stumps only)`
        : "Virtual Stumps aligned (Far + Near). Ready to Track.";
    } else if (calibPoints.length >= 2) {
      const tag = calibPoints.length === 4 ? "Far + Near Virtual Stumps" : "Far Virtual Stumps";
      el.calibStatusText.textContent = `FullTrack 3D Active (${tag} aligned).`;
    } else {
      el.calibStatusText.textContent = "Uncalibrated (2D mode). Align Far/Near Stumps or 4 crease corners for 3D gravity physics.";
    }
  } else {
    if (calibMode) {
      const nextLbl = CALIB_LABELS[calibPoints.length] || "Done";
      el.calibStatusText.textContent = calibPoints.length < 4
        ? `Click ${nextLbl} crease corner on video (${calibPoints.length}/4)`
        : "4/4 corners placed — click Track Selected / Re-Track or Done.";
    } else if (calibPoints.length === 4) {
      el.calibStatusText.textContent = "3D Pitch Calibrated (4/4 pts ready for next Track).";
    } else {
      el.calibStatusText.textContent = "Uncalibrated (2D mode). Align Far/Near Stumps or 4 crease corners for 3D gravity physics.";
    }
  }
  el.clearCalibBtn.classList.toggle("hidden", calibPoints.length === 0);
  el.calibOverlay.classList.toggle("hidden", !calibMode);
  if (el.alignStumpsBtn) {
    el.alignStumpsBtn.classList.toggle("active", calibMode && calibKind === "stumps");
    el.alignStumpsBtn.textContent = (calibMode && calibKind === "stumps") ? "Done Stumps" : "Align Stumps";
  }
  el.calibratePitchBtn.classList.toggle("active", calibMode && calibKind === "pitch4");
  el.calibratePitchBtn.textContent = (calibMode && calibKind === "pitch4") ? "Done 4-pt" : "Pitch 4-pt";
  drawCalibrationOverlay();
}

if (el.alignStumpsBtn) {
  el.alignStumpsBtn.addEventListener("click", () => {
    if (!el.mainVideo.src) {
      showErrorBanner("Load or select a delivery first so you can align the Virtual Stumps.");
      return;
    }
    el.mainVideo.pause();
    if (!calibMode || calibKind !== "stumps") {
      if (calibKind !== "stumps") calibPoints = [];
      calibKind = "stumps";
      calibMode = true;
    } else {
      calibMode = false;
    }
    updateCalibStatus();
  });
}

el.calibratePitchBtn.addEventListener("click", () => {
  if (!el.mainVideo.src) {
    showErrorBanner("Load or select a delivery first so you can click the 4 crease corners on the video.");
    return;
  }
  el.mainVideo.pause();
  if (!calibMode || calibKind !== "pitch4") {
    if (calibKind !== "pitch4") calibPoints = [];
    calibKind = "pitch4";
    calibMode = true;
  } else {
    calibMode = false;
  }
  updateCalibStatus();
});

el.clearCalibBtn.addEventListener("click", () => {
  calibPoints = [];
  calibMode = false;
  updateCalibStatus();
});

el.calibOverlay.addEventListener("click", (e) => {
  if (!calibMode) return;
  const rect = el.calibOverlay.getBoundingClientRect();
  el.calibOverlay.width = Math.round(rect.width);
  el.calibOverlay.height = Math.round(rect.height);
  const box = getVideoDrawRect(el.calibOverlay, el.mainVideo);
  const cx = e.clientX - rect.left;
  const cy = e.clientY - rect.top;
  const nx = Math.max(0.0, Math.min(1.0, (cx - box.x) / Math.max(1, box.w)));
  const ny = Math.max(0.0, Math.min(1.0, (cy - box.y) / Math.max(1, box.h)));
  if (calibPoints.length >= 4) calibPoints = [];
  calibPoints.push([Number(nx.toFixed(4)), Number(ny.toFixed(4))]);
  if (calibPoints.length === 4) {
    calibMode = false;
  }
  updateCalibStatus();
});

window.addEventListener("resize", () => {
  if (calibMode) drawCalibrationOverlay();
});

function stepFrame(delta) {
  el.mainVideo.pause();
  const dur = Number.isFinite(el.mainVideo.duration) ? el.mainVideo.duration : 0;
  el.mainVideo.currentTime = Math.max(0, Math.min(dur, el.mainVideo.currentTime + delta / activeFps));
}
el.prevFrameBtn.addEventListener("click", () => stepFrame(-1));
el.nextFrameBtn.addEventListener("click", () => stepFrame(1));

el.timelineSlider.addEventListener("input", () => {
  el.mainVideo.pause();
  el.mainVideo.currentTime = parseFloat(el.timelineSlider.value);
});

el.mainVideo.addEventListener("loadedmetadata", () => {
  if (Number.isFinite(el.mainVideo.duration)) {
    el.timelineSlider.max = el.mainVideo.duration.toFixed(3);
  }
  if (activeTrackedShot?.telemetry) renderCheckpoints(activeTrackedShot.telemetry);
});
el.mainVideo.addEventListener("timeupdate", () => {
  const cur = el.mainVideo.currentTime || 0;
  const dur = Number.isFinite(el.mainVideo.duration) ? el.mainVideo.duration : 0;
  el.timelineSlider.value = cur.toFixed(3);
  el.timeReadout.textContent = `${cur.toFixed(2)}s / ${dur.toFixed(2)}s`;
});

// History Modal
el.openHistoryBtn.addEventListener("click", async () => {
  el.historyModal.classList.remove("hidden");
  const res = await fetch("/api/history");
  const data = await res.json();
  el.historyListContainer.innerHTML = "";
  (data.history || []).forEach((item) => {
    const card = document.createElement("div");
    card.className = "history-card";
    card.innerHTML = `
      <div class="history-card-info">
        <h4>${item.original_name}</h4>
        <p>${item.formatted_date} · ${item.shots_count || 0} shot(s) · ${item.status}</p>
      </div>
      <button type="button" class="ctrl-btn primary">Load</button>
    `;
    card.querySelector("button").addEventListener("click", () => {
      el.historyModal.classList.add("hidden");
      if (item.shots?.length) {
        currentShots = item.shots;
        renderSegregatedShots(currentShots);
      }
      if (item.tracked_shots?.length) {
        currentTrackedShots = item.tracked_shots;
        setupTrackedShotsUI(currentTrackedShots, item.multishot_best_insight);
      }
    });
    el.historyListContainer.appendChild(card);
  });
});

el.closeHistoryModalBtn.addEventListener("click", () => el.historyModal.classList.add("hidden"));
el.clearAllHistoryBtn.addEventListener("click", async () => {
  await fetch("/api/history/clear", { method: "POST" });
  el.historyListContainer.innerHTML = "";
  await refreshHistoryCount();
});

init();

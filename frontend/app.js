let selectedFile = null;
let currentShots = [];
let currentTrackedShots = [];
let activeTrackedShot = null;
let activeFps = 30;
let manualRelFrame = null;
let manualArrFrame = null;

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
  videoPlaceholder: document.getElementById("videoPlaceholder"),
  timingBar: document.getElementById("timingBar"),
  markReleaseBtn: document.getElementById("markReleaseBtn"),
  markArrivalBtn: document.getElementById("markArrivalBtn"),
  resetTimingBtn: document.getElementById("resetTimingBtn"),
  timingStatusText: document.getElementById("timingStatusText"),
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
  metricBatVerdictBadge: document.getElementById("metricBatVerdictBadge"),
  metricBatContactMain: document.getElementById("metricBatContactMain"),
  metricBatContactConf: document.getElementById("metricBatContactConf"),
  jumpImpactBtn: document.getElementById("jumpImpactBtn"),
  metricSpeedCategory: document.getElementById("metricSpeedCategory"),
  metricSpeed: document.getElementById("metricSpeed"),
  metricSpeedMph: document.getElementById("metricSpeedMph"),
  metricSpeedBar: document.getElementById("metricSpeedBar"),
  metricBowlerArm: document.getElementById("metricBowlerArm"),
  metricReleaseTime: document.getElementById("metricReleaseTime"),
  metricBatterAction: document.getElementById("metricBatterAction"),
  metricFlightTime: document.getElementById("metricFlightTime"),
  batEvidenceMeta: document.getElementById("batEvidenceMeta"),
  batSignalsList: document.getElementById("batSignalsList"),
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
  return {};
}

async function runTracking(shotIds) {
  if (!shotIds.length) return;
  el.trackSelectedBtn.disabled = true;
  el.trackAllBtn.disabled = true;
  el.trackProgressContainer.classList.remove("hidden");
  el.trackProgressBar.style.width = "40%";
  el.trackProgressStatus.textContent = `Analyzing bat contact, speed & player pose for ${shotIds.length} delivery(s)...`;

  const pitchLengthM = Math.max(10, Math.min(24, parseFloat(el.pitchLengthInput?.value) || 20.12));

  try {
    const res = await fetch("/api/shots/track", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        shot_ids: shotIds,
        shots: currentShots,
        show_pose: el.showPoseToggle.checked,
        pitch_length_m: pitchLengthM,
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
  const bc = t.bat_contact || {};

  el.videoPlaceholder.classList.add("hidden");
  el.mainVideo.src = `${shot.video_url}?t=${Date.now()}`;
  el.mainVideo.loop = el.loopToggle.checked;
  el.videoTitleLabel.textContent = shot.title || "Tracked Delivery";
  el.shotPhaseBadge.textContent = (bc.verdict || t.quality_status || "analyzed").toUpperCase();
  el.downloadVideoBtn.href = shot.download_url || shot.video_url;
  el.downloadVideoBtn.classList.remove("hidden");
  populateTrimBar(shot.shot_id);

  manualRelFrame = t.release_frame ?? null;
  manualArrFrame = bc.impact_frame ?? t.end_frame ?? null;
  el.timingBar.classList.remove("hidden");
  el.timingStatusText.textContent = `Auto timing: Release F${manualRelFrame ?? "-"} -> Impact F${manualArrFrame ?? "-"}`;

  setPlaybackSpeed(parseFloat(el.speedSlider.value));

  el.deliveryTypeBadge.textContent = shot.delivery_type || "Delivery";

  // Bat Contact Verdict Card
  const verdict = String(bc.verdict || "UNCERTAIN");
  const cls = verdict === "HIT BAT" ? "hit" : verdict === "NO BAT HIT" ? "miss" : "uncertain";
  el.metricBatVerdictBadge.className = `bat-verdict-pill ${cls}`;
  el.metricBatVerdictBadge.textContent = verdict;
  el.metricBatContactMain.textContent = verdict === "HIT BAT" ? "Ball Hit Bat" : verdict === "NO BAT HIT" ? "Missed / No Hit" : "Uncertain";
  el.metricBatContactConf.textContent = bc.confidence_pct != null ? `${bc.confidence_pct}% confidence @ ${bc.impact_time_sec ?? "--"}s` : "Confidence: --";
  if (bc.impact_frame != null) {
    el.jumpImpactBtn.classList.remove("hidden");
    el.jumpImpactBtn.onclick = () => {
      el.mainVideo.pause();
      const dur = Number.isFinite(el.mainVideo.duration) ? el.mainVideo.duration : 2.5;
      el.mainVideo.currentTime = Math.max(0, Math.min(dur, bc.impact_frame / activeFps));
    };
  } else {
    el.jumpImpactBtn.classList.add("hidden");
  }

  // Bat Contact Visual Evidence Pills
  el.batSignalsList.innerHTML = "";
  const pills = [...(bc.signals || [])];
  if (bc.bat_detected_frames != null) pills.push(`Bat frames: ${bc.bat_detected_frames}`);
  if (bc.ball_roi_frames != null) pills.push(`Crease ball detections: ${bc.ball_roi_frames}`);
  if (!pills.length) pills.push("No clear crease signals found");
  pills.forEach((txt) => {
    const sp = document.createElement("span");
    sp.className = "signal-pill";
    sp.textContent = txt;
    el.batSignalsList.appendChild(sp);
  });

  // Ball Speed Tile
  const isGated = Boolean(t.honest_gated || t.speed_kmh == null);
  el.metricSpeedCategory.textContent = t.speed_category || "--";
  if (isGated) {
    el.metricSpeed.innerHTML = `<span class="unit">Not measured</span>`;
    el.metricSpeedMph.textContent = "Use Mark Release / Arrival below";
    el.metricSpeedBar.style.width = "0%";
  } else {
    el.metricSpeed.innerHTML = `${t.speed_kmh} <span class="unit">km/h</span>`;
    el.metricSpeedMph.textContent = `${t.speed_mph} mph · Silent Timing`;
    const pct = Math.min(100, Math.max(10, ((t.speed_kmh - 60) / 95) * 100));
    el.metricSpeedBar.style.width = `${pct}%`;
  }

  // Bowling Arm & Batter Action Tiles
  el.metricBowlerArm.textContent = t.bowler_arm || "--";
  el.metricReleaseTime.textContent = t.release_frame != null ? `Release: ${(t.release_frame / activeFps).toFixed(2)}s (F${t.release_frame})` : "Release: --";
  el.metricBatterAction.textContent = t.batter_action || "--";
  el.metricFlightTime.textContent = `Flight: ${t.flight_time_ms ?? "--"} ms`;

  renderCheckpoints(t);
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
  const impF = t.bat_contact?.impact_frame ?? t.end_frame;
  addTag(impF, t.bat_contact?.hit_bat ? "Bat Hit" : "Impact");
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

// 2-Tap Manual Speed Timing (Mark Release / Mark Arrival)
async function applyManualSpeedTiming() {
  if (manualRelFrame == null || manualArrFrame == null || manualArrFrame <= manualRelFrame) {
    el.timingStatusText.textContent = `Marked Release F${manualRelFrame ?? "-"} -> Arrival F${manualArrFrame ?? "-"} (need Arrival > Release)`;
    return;
  }
  const pitchLengthM = Math.max(10, Math.min(24, parseFloat(el.pitchLengthInput?.value) || 20.12));
  const res = await fetch("/api/shots/recompute-speed", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      release_frame: manualRelFrame,
      arrival_frame: manualArrFrame,
      fps: activeFps,
      pitch_length_m: pitchLengthM,
    }),
  });
  const data = await res.json();
  if (!res.ok || !data.success) return;

  el.timingStatusText.textContent = `Manual 2-Tap: Release F${manualRelFrame} -> Arrival F${manualArrFrame} (${pitchLengthM}m)`;
  if (data.speed_kmh != null) {
    el.metricSpeedCategory.textContent = data.speed_category;
    el.metricSpeed.innerHTML = `${data.speed_kmh} <span class="unit">km/h</span>`;
    el.metricSpeedMph.textContent = `${data.speed_mph} mph · Manual 2-Tap`;
    el.metricSpeedBar.style.width = `${Math.min(100, Math.max(10, ((data.speed_kmh - 60) / 95) * 100))}%`;
    el.metricFlightTime.textContent = `Flight: ${data.flight_time_ms} ms`;
    el.metricReleaseTime.textContent = `Release: ${(manualRelFrame / activeFps).toFixed(2)}s (F${manualRelFrame})`;
  }
}

el.markReleaseBtn.addEventListener("click", () => {
  if (!activeTrackedShot) return;
  el.mainVideo.pause();
  manualRelFrame = Math.round((el.mainVideo.currentTime || 0) * activeFps);
  applyManualSpeedTiming();
});

el.markArrivalBtn.addEventListener("click", () => {
  if (!activeTrackedShot) return;
  el.mainVideo.pause();
  manualArrFrame = Math.round((el.mainVideo.currentTime || 0) * activeFps);
  applyManualSpeedTiming();
});

el.resetTimingBtn.addEventListener("click", () => {
  if (!activeTrackedShot) return;
  const t = activeTrackedShot.telemetry || {};
  const bc = t.bat_contact || {};
  manualRelFrame = t.release_frame ?? null;
  manualArrFrame = bc.impact_frame ?? t.end_frame ?? null;
  el.timingStatusText.textContent = `Auto timing: Release F${manualRelFrame ?? "-"} -> Impact F${manualArrFrame ?? "-"}`;
  const isGated = Boolean(t.honest_gated || t.speed_kmh == null);
  el.metricSpeedCategory.textContent = t.speed_category || "--";
  if (isGated) {
    el.metricSpeed.innerHTML = `<span class="unit">Not measured</span>`;
    el.metricSpeedMph.textContent = "Use Mark Release / Arrival below";
    el.metricSpeedBar.style.width = "0%";
  } else {
    el.metricSpeed.innerHTML = `${t.speed_kmh} <span class="unit">km/h</span>`;
    el.metricSpeedMph.textContent = `${t.speed_mph} mph · Silent Timing`;
    el.metricSpeedBar.style.width = `${Math.min(100, Math.max(10, ((t.speed_kmh - 60) / 95) * 100))}%`;
  }
  el.metricReleaseTime.textContent = t.release_frame != null ? `Release: ${(t.release_frame / activeFps).toFixed(2)}s (F${t.release_frame})` : "Release: --";
  el.metricFlightTime.textContent = `Flight: ${t.flight_time_ms ?? "--"} ms`;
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

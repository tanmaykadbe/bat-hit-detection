from __future__ import annotations

import datetime
import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .cricket_engine import LocalCricketEngine
from .vision_classifier import preload_classifier

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
MODELS_DIR = BASE_DIR / "models"
SAMPLES_DIR = BASE_DIR / "samples"
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
OUTPUT_DIR = BASE_DIR / "data" / "outputs"
HISTORY_FILE = OUTPUT_DIR / "history.json"
POSE_MODEL_PATH = MODELS_DIR / "pose_landmarker_full.task"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".webm", ".avi", ".mkv"}

app = FastAPI(title="Cricket AI Local Analyzer (Zero Cost)", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

engine = LocalCricketEngine(model_path=POSE_MODEL_PATH)
SHOTS_STORE: dict[str, dict[str, Any]] = {}


@app.on_event("startup")
def _warm_models() -> None:
    try:
        preload_classifier()
    except Exception:
        pass


def load_history() -> list[dict[str, Any]]:
    if not HISTORY_FILE.exists():
        return []
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_history(items: list[dict[str, Any]]) -> None:
    tmp = OUTPUT_DIR / "history.json.tmp"
    tmp.write_text(json.dumps(items[:100], indent=2), encoding="utf-8")
    tmp.replace(HISTORY_FILE)


def record_history_detect(original_name: str, shots: list[dict[str, Any]]) -> str:
    history = load_history()
    now = datetime.datetime.now()
    hid = f"hist_{uuid.uuid4().hex[:8]}"
    history.insert(0, {
        "id": hid,
        "created_at": now.isoformat(),
        "formatted_date": now.strftime("%b %d, %Y • %I:%M %p"),
        "original_name": original_name,
        "status": "autotrimmed",
        "shots_count": len(shots),
        "thumbnail_url": shots[0].get("thumbnail_url") if shots else None,
        "shots": shots,
        "tracked_shots": [],
    })
    save_history(history)
    return hid


def record_history_track(tracked_shots: list[dict[str, Any]]) -> None:
    history = load_history()
    tracked_ids = {ts.get("shot_id") for ts in tracked_shots if "shot_id" in ts}
    updated = False
    for entry in history:
        entry_ids = {s.get("shot_id") for s in entry.get("shots", [])}
        if entry_ids.intersection(tracked_ids):
            entry["status"] = tracked_shots[0].get("quality_status", "tracked")
            existing = {ts["shot_id"]: ts for ts in entry.get("tracked_shots", []) if "shot_id" in ts}
            for ts in tracked_shots:
                existing[ts["shot_id"]] = ts
            entry["tracked_shots"] = list(existing.values())
            for s_item in entry.get("shots", []):
                if s_item.get("shot_id") in existing:
                    ts_m = existing[s_item["shot_id"]]
                    s_item["delivery_type"] = ts_m.get("delivery_type", s_item.get("delivery_type"))
                    s_item["title"] = ts_m.get("title", s_item.get("title"))
            if len(entry["tracked_shots"]) > 1:
                entry["multishot_best_insight"] = engine.evaluate_multishot_best(entry["tracked_shots"])
            updated = True
            break

    if not updated and tracked_shots:
        now = datetime.datetime.now()
        t0 = tracked_shots[0]
        history.insert(0, {
            "id": f"hist_{uuid.uuid4().hex[:8]}",
            "created_at": now.isoformat(),
            "formatted_date": now.strftime("%b %d, %Y • %I:%M %p"),
            "original_name": t0.get("title", "Tracked Delivery"),
            "status": t0.get("quality_status", "tracked"),
            "shots_count": len(tracked_shots),
            "thumbnail_url": t0.get("thumbnail_url") or t0.get("video_url"),
            "shots": [],
            "tracked_shots": tracked_shots,
            "multishot_best_insight": engine.evaluate_multishot_best(tracked_shots) if len(tracked_shots) > 1 else None,
        })
    save_history(history)


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "healthy",
        "engine": "Local Free Cricket AI (OpenCLIP + OpenCV + MediaPipe)",
        "cost": "$0 (100% Local)",
        "pose_model_ready": POSE_MODEL_PATH.exists(),
    }


@app.get("/api/samples")
def get_samples() -> dict[str, Any]:
    samples = []
    for p in sorted(SAMPLES_DIR.iterdir(), key=lambda x: x.name.lower()):
        if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS:
            samples.append({
                "name": p.name,
                "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
            })
    return {"samples": samples, "count": len(samples)}


@app.post("/api/shots/detect")
async def detect_shots(
    request: Request,
    file: UploadFile | None = File(None),
    sample_name: str | None = Form(None),
) -> JSONResponse:
    video_path: Path | None = None
    original_filename = "video.mp4"
    is_temp_upload = False

    if request.headers.get("content-type", "").startswith("application/json"):
        payload = await request.json()
        sample_name = payload.get("sample_name")

    if sample_name:
        target = SAMPLES_DIR / Path(sample_name).name
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Sample '{sample_name}' not found")
        video_path = target
        original_filename = target.name
    elif file is not None:
        suffix = Path(file.filename or "clip.mp4").suffix.lower() or ".mp4"
        if suffix not in ALLOWED_EXTENSIONS:
            raise HTTPException(status_code=400, detail=f"Unsupported video format: {suffix}")
        original_filename = file.filename or "upload.mp4"
        video_path = UPLOAD_DIR / f"upload_{uuid.uuid4().hex[:8]}{suffix}"
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Uploaded video file is empty")
        video_path.write_bytes(contents)
        is_temp_upload = True
    else:
        raise HTTPException(status_code=400, detail="No video file uploaded and no sample selected")

    try:
        shots = engine.detect_and_segregate_shots(str(video_path), OUTPUT_DIR)
        meta = engine.last_detection_meta or {}
        if not meta.get("is_cricket_video", True):
            if is_temp_upload and video_path.exists():
                video_path.unlink(missing_ok=True)
            det_sport = meta.get("detected_sport", "Unknown Sport")
            return JSONResponse({
                "success": True,
                "original_name": original_filename,
                "is_sports_video": True,
                "is_cricket_video": False,
                "detected_sport": det_sport,
                "video_summary": meta.get("video_summary", ""),
                "sport_message": f"Detected Sport: {det_sport} — Cricket Auto-Trim & 2D Ball Tracking are only enabled for Cricket videos.",
                "shots_count": 0,
                "shots": [],
            })

        for shot in shots:
            SHOTS_STORE[shot["shot_id"]] = shot
        while len(SHOTS_STORE) > 500:
            SHOTS_STORE.pop(next(iter(SHOTS_STORE)), None)

        history_id = record_history_detect(original_filename, shots)
        return JSONResponse({
            "success": True,
            "original_name": original_filename,
            "is_sports_video": True,
            "is_cricket_video": True,
            "detected_sport": "Cricket",
            "video_summary": meta.get("video_summary", ""),
            "sport_message": f"Detected Sport: Cricket — {len(shots)} delivery/deliveries segregated from release to end.",
            "history_id": history_id,
            "shots_count": len(shots),
            "shots": shots,
        })
    except ValueError as ve:
        if is_temp_upload and video_path and video_path.exists():
            video_path.unlink(missing_ok=True)
        return JSONResponse({"success": False, "error": str(ve)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"success": False, "error": str(exc)}, status_code=500)


@app.post("/api/shots/track")
async def track_shots(request: Request) -> JSONResponse:
    payload = await request.json()
    selected_ids = payload.get("shot_ids", [])
    show_pose = bool(payload.get("show_pose", True))
    pitch_length_m = float(payload.get("pitch_length_m") or 20.12)
    pitch_calibration = payload.get("pitch_calibration")
    stump_calibration = payload.get("stump_calibration")
    if not selected_ids:
        raise HTTPException(status_code=400, detail="No shots selected for tracking")

    for cand in payload.get("shots", []):
        if isinstance(cand, dict) and "shot_id" in cand:
            SHOTS_STORE[cand["shot_id"]] = cand

    tracked_results = []
    errors = []
    for sid in selected_ids:
        shot_data = SHOTS_STORE.get(sid)
        if not shot_data:
            for entry in load_history():
                for s in entry.get("shots", []):
                    if s.get("shot_id") == sid:
                        shot_data = s
                        break
                if shot_data:
                    break
        if not shot_data:
            errors.append(f"Shot '{sid}' not found")
            continue

        raw_fp = shot_data.get("file_path")
        if raw_fp and not Path(raw_fp).exists():
            fname = Path(raw_fp).name
            if (OUTPUT_DIR / fname).exists():
                shot_data["file_path"] = str((OUTPUT_DIR / fname).resolve())
            elif (UPLOAD_DIR / fname).exists():
                shot_data["file_path"] = str((UPLOAD_DIR / fname).resolve())

        try:
            res = engine.track_and_annotate_shot(
                shot_data,
                OUTPUT_DIR,
                show_pose=show_pose,
                pitch_length_m=pitch_length_m,
                pitch_calibration=pitch_calibration,
                stump_calibration=stump_calibration,
            )
            tracked_results.append(res)
        except Exception as exc:
            errors.append(f"Error in {sid}: {exc}")

    if tracked_results:
        record_history_track(tracked_results)

    if not tracked_results and errors:
        return JSONResponse({"success": False, "error": "; ".join(errors)}, status_code=500)

    return JSONResponse({
        "success": True,
        "tracked_count": len(tracked_results),
        "tracked_shots": tracked_results,
        "multishot_best_insight": engine.evaluate_multishot_best(tracked_results) if len(tracked_results) > 1 else None,
        "errors": errors or None,
    })


@app.post("/api/shots/retrim")
async def retrim_shot(request: Request) -> JSONResponse:
    payload = await request.json()
    shot_id = payload.get("shot_id")
    if not shot_id:
        raise HTTPException(status_code=400, detail="shot_id is required")

    shot_data = payload.get("shot") or SHOTS_STORE.get(shot_id)
    if not shot_data:
        raise HTTPException(status_code=404, detail=f"Shot '{shot_id}' not found")

    src_path = shot_data.get("source_video_path")
    if not src_path or not Path(src_path).exists():
        raise HTTPException(status_code=400, detail="Original source video unavailable for re-trimming")

    try:
        start_sec = max(0.0, float(payload.get("start_sec", 0.0)))
        end_sec = float(payload.get("end_sec", start_sec + 2.0))
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="Invalid trim timestamps")

    src_dur = float(shot_data.get("source_duration_sec") or 0.0)
    if src_dur > 0:
        end_sec = min(src_dur, end_sec)
        start_sec = min(start_sec, max(0.0, end_sec - 0.6))
    if end_sec - start_sec < 0.6:
        raise HTTPException(status_code=400, detail="Trim window must be at least 0.6s")

    dur_sec = round(end_sec - start_sec, 2)
    trimmed_name = f"{shot_id}_trimmed.mp4"
    trimmed_path = OUTPUT_DIR / trimmed_name
    if not engine._ffmpeg_trim(str(src_path), trimmed_path, start_sec, dur_sec):
        raise HTTPException(status_code=500, detail="Failed to re-trim video segment")

    updated = dict(shot_data)
    updated["file_path"] = str(trimmed_path)
    updated["video_url"] = f"/api/video/{trimmed_name}?t={uuid.uuid4().hex[:6]}"
    updated["trimmed_timestamps"] = {
        **(shot_data.get("trimmed_timestamps") or {}),
        "trim_start": round(start_sec, 2),
        "trim_end": round(end_sec, 2),
        "duration": dur_sec,
        "rel_release_sec": round(min(dur_sec * 0.45, max(0.25, dur_sec * 0.35)), 2),
        "rel_bounce_sec": None,
        "rel_end_sec": round(max(0.5, dur_sec - 0.35), 2),
    }
    updated["original_timestamps"] = {
        **(shot_data.get("original_timestamps") or {}),
        "start_sec": round(start_sec, 2),
        "end_sec": round(end_sec, 2),
    }
    SHOTS_STORE[shot_id] = updated

    show_pose = bool(payload.get("show_pose", True))
    pitch_length_m = float(payload.get("pitch_length_m") or 20.12)
    pitch_calibration = payload.get("pitch_calibration")
    stump_calibration = payload.get("stump_calibration")
    tracked = engine.track_and_annotate_shot(
        updated,
        OUTPUT_DIR,
        show_pose=show_pose,
        pitch_length_m=pitch_length_m,
        pitch_calibration=pitch_calibration,
        stump_calibration=stump_calibration,
    )
    record_history_track([tracked])

    return JSONResponse({
        "success": True,
        "shot": updated,
        "tracked_shot": tracked,
    })


@app.post("/api/shots/recompute-speed")
async def recompute_speed(request: Request) -> JSONResponse:
    payload = await request.json()
    rel_f = int(payload.get("release_frame") or 0)
    arr_f = int(payload.get("arrival_frame") or 0)
    fps = float(payload.get("fps") or 30.0)
    pitch_len = float(payload.get("pitch_length_m") or 20.12)
    res = engine.compute_manual_speed(rel_f, arr_f, fps, pitch_len)
    return JSONResponse({"success": True, **res})


@app.get("/api/history")
def get_history() -> JSONResponse:
    history = load_history()
    return JSONResponse({"success": True, "count": len(history), "history": history})


@app.delete("/api/history/{history_id}")
def delete_history(history_id: str) -> JSONResponse:
    history = [h for h in load_history() if h.get("id") != history_id]
    save_history(history)
    return JSONResponse({"success": True, "count": len(history)})


@app.post("/api/history/clear")
def clear_history() -> JSONResponse:
    save_history([])
    return JSONResponse({"success": True, "count": 0})


@app.get("/api/video/{filename}")
def get_video(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    path = OUTPUT_DIR / safe_name
    if not path.exists():
        path = UPLOAD_DIR / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    ext = path.suffix.lower()
    media = "image/jpeg" if ext in (".jpg", ".jpeg") else ("image/png" if ext == ".png" else "video/mp4")
    return FileResponse(path, media_type=media)


@app.get("/api/download/{filename}")
def download_video(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    path = OUTPUT_DIR / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path, media_type="video/mp4", filename=safe_name)

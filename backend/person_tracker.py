"""YOLOv8 + ByteTrack multi-person tracker with per-player cropped MediaPipe Pose.

Upgrades Cricket Studio beyond MediaPipe's full-frame `num_poses` cap by:
  1. Detecting & tracking ALL people on screen with persistent ByteTrack IDs.
  2. Running single-person MediaPipe Pose INSIDE each cropped bounding box
     so skeletons never swap between bowler, umpire, non-striker, and striker.
  3. Selecting the active bowler track using true overhead wrist elevation +
     real run-up/delivery motion (rejecting stationary umpires & non-strikers).
  4. Automatically upgrading to a custom fine-tuned `models/cricket_yolo.pt`
     whenever present (supporting `ball`, `bowler`, `batsman`, `umpire`, `stumps`).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision

_YOLO_MODEL: Any = None
_YOLO_IS_CUSTOM = False
_BALL_YOLO_MODEL: Any = None

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
CUSTOM_CRICKET_WEIGHTS = MODELS_DIR / "cricket_yolo.pt"
DEFAULT_COCO_WEIGHTS = MODELS_DIR / "yolov8n.pt"


def is_yolo_available() -> bool:
    """Return True if ultralytics and local weights are available."""
    try:
        import ultralytics  # noqa: F401
    except Exception:
        return False
    return CUSTOM_CRICKET_WEIGHTS.exists() or DEFAULT_COCO_WEIGHTS.exists()


def _load_yolo():
    """Lazy-load custom cricket YOLO weights if available, else local COCO yolov8n.pt."""
    global _YOLO_MODEL, _YOLO_IS_CUSTOM
    if _YOLO_MODEL is not None:
        return _YOLO_MODEL, _YOLO_IS_CUSTOM
    from ultralytics import YOLO

    if CUSTOM_CRICKET_WEIGHTS.exists():
        _YOLO_MODEL = YOLO(str(CUSTOM_CRICKET_WEIGHTS))
        _YOLO_IS_CUSTOM = True
    else:
        _YOLO_MODEL = YOLO(str(DEFAULT_COCO_WEIGHTS))
        _YOLO_IS_CUSTOM = False
    return _YOLO_MODEL, _YOLO_IS_CUSTOM


def preload_yolo() -> bool:
    """Warm-load YOLO weights once at startup if available."""
    if not is_yolo_available():
        return False
    try:
        _load_yolo()
        return True
    except Exception:
        return False


def _crop_with_pad(
    frame: np.ndarray, x0: float, y0: float, x1: float, y1: float, pad_ratio: float = 0.14
) -> tuple[np.ndarray, int, int, int, int]:
    """Crop bbox with padding clamped to image bounds."""
    h, w = frame.shape[:2]
    bw = max(4.0, x1 - x0)
    bh = max(4.0, y1 - y0)
    px0 = max(0, int(round(x0 - bw * pad_ratio)))
    py0 = max(0, int(round(y0 - bh * pad_ratio)))
    px1 = min(w, int(round(x1 + bw * pad_ratio)))
    py1 = min(h, int(round(y1 + bh * pad_ratio)))
    if px1 - px0 < 8 or py1 - py0 < 8:
        return frame[0:1, 0:1], 0, 0, 1, 1
    return frame[py0:py1, px0:px1], px0, py0, px1, py1


def _score_bowler_track(tr: dict[str, Any], h: int, w: int) -> float:
    """Score a persistent ByteTrack person track for being the active bowler."""
    boxes = tr["boxes"]  # list of (frame_idx, x0, y0, x1, y1)
    if len(boxes) < 4:
        return -1e9
    # Compute total displacement & average per-frame speed in normalized units
    cxs = [0.5 * (b[1] + b[3]) / w for b in boxes]
    cys = [0.5 * (b[2] + b[4]) / h for b in boxes]
    bhs = [(b[4] - b[2]) / h for b in boxes]
    avg_bh = sum(bhs) / len(bhs)
    avg_cy = sum(cys) / len(cys)

    spread = math.hypot(max(cxs) - min(cxs), max(cys) - min(cys))
    step_speeds = []
    for i in range(1, len(boxes)):
        df = max(1, boxes[i][0] - boxes[i - 1][0])
        step_speeds.append(math.hypot(cxs[i] - cxs[i - 1], cys[i] - cys[i - 1]) / df)
    avg_speed = (sum(step_speeds) / len(step_speeds)) if step_speeds else 0.0

    # Custom model class bonus (when `cricket_yolo.pt` explicitly labels `bowler` vs `umpire`)
    cls_counts: dict[str, int] = tr.get("cls_counts", {})
    if cls_counts.get("umpire", 0) > cls_counts.get("bowler", 0) and cls_counts.get("umpire", 0) >= 3:
        return -100.0
    custom_bonus = 3.0 if cls_counts.get("bowler", 0) >= 3 else 0.0

    # Pose overhead wrist elevation bonus (biggest non-custom separator vs umpire/non-striker)
    max_elev = float(tr.get("max_elev", -1.0))
    arm_score = max(0.0, max_elev) * 6.0

    # Motion bonus (stationary umpires & non-strikers have very low spread/speed)
    motion_score = min(0.45, spread) * 2.2 + min(0.03, avg_speed) * 30.0

    # Bowler is foreground/midground, not tiny far-crease batsman or bottom-edge artifact
    size_score = avg_bh * 0.45 if (0.14 <= avg_bh <= 0.85 and avg_cy <= 0.88) else -0.5

    return custom_bonus + arm_score + motion_score + size_score


def _score_batsman_track(
    tr: dict[str, Any], h: int, w: int, is_portrait: bool, bowler_tid: int | None
) -> float:
    """Score a persistent ByteTrack person track for being the far-crease striker/batsman."""
    if tr["tid"] == bowler_tid:
        return -1e9
    boxes = tr["boxes"]
    if len(boxes) < 4:
        return -1e9
    cls_counts: dict[str, int] = tr.get("cls_counts", {})
    if cls_counts.get("batsman", 0) >= 3:
        return 100.0 + len(boxes) * 0.1
    if cls_counts.get("umpire", 0) >= 3 or cls_counts.get("bowler", 0) >= 3:
        return -100.0

    cxs = [0.5 * (b[1] + b[3]) / w for b in boxes]
    cys = [0.5 * (b[2] + b[4]) / h for b in boxes]
    bhs = [(b[4] - b[2]) / h for b in boxes]
    avg_cx = sum(cxs) / len(cxs)
    avg_cy = sum(cys) / len(cys)
    avg_bh = sum(bhs) / len(bhs)

    x_lo, x_hi = (0.28, 0.72) if is_portrait else (0.35, 0.65)
    y_lo, y_hi = (0.14, 0.56) if is_portrait else (0.16, 0.56)
    if not (x_lo <= avg_cx <= x_hi and y_lo <= avg_cy <= y_hi and 0.04 <= avg_bh <= 0.28):
        return -1e9
    # Prefer the most central, persistent compact track in the far-crease corridor
    center_dist = abs(avg_cx - 0.50)
    return len(boxes) * 0.05 - center_dist * 2.0 - avg_bh * 0.5


def run_yolo_bytetrack_pose(
    frames: list[np.ndarray],
    fps: float,
    pose_model_path: Path,
    pose_joint_cls: type,
    highest_wrist_fn,
) -> dict[str, Any]:
    """Track all people with YOLOv8 + ByteTrack, then run single-person MediaPipe inside each crop."""
    h, w = frames[0].shape[:2]
    is_portrait = h > w
    model, is_custom = _load_yolo()
    names = model.names or {}

    # 1. Run YOLOv8 + ByteTrack across all frames to get persistent person tracks
    tracks: dict[int, dict[str, Any]] = {}
    imgsz = 640 if max(h, w) >= 640 else 480
    # Use fresh predictor tracker state per shot so track IDs don't leak between shots
    if hasattr(model, "predictor") and model.predictor is not None:
        model.predictor = None

    for idx, frame in enumerate(frames):
        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=imgsz,
            conf=0.25,
            iou=0.45,
            verbose=False,
        )
        if not results:
            continue
        boxes = results[0].boxes
        if boxes is None or boxes.id is None or len(boxes) == 0:
            continue
        xyxy = boxes.xyxy.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int)
        clss = boxes.cls.cpu().numpy().astype(int)
        for box, tid, cls_id in zip(xyxy, ids, clss):
            cls_name = str(names.get(int(cls_id), "")).lower()
            if not is_custom and cls_name != "person":
                continue
            if is_custom and cls_name not in ("bowler", "batsman", "umpire", "person"):
                continue
            x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            bw, bh = (x1 - x0) / w, (y1 - y0) / h
            cx, cy = 0.5 * (x0 + x1) / w, 0.5 * (y0 + y1) / h
            # Filter tiny distant spectators and flat frame-edge noise
            if bh < 0.045 or bw < 0.015:
                continue
            if cy > 0.90 and bh < 0.16:
                continue
            tr = tracks.setdefault(
                int(tid),
                {"tid": int(tid), "boxes": [], "cls_counts": {}, "poses": {}, "max_elev": -1.0},
            )
            tr["boxes"].append((idx, x0, y0, x1, y1))
            tr["cls_counts"][cls_name] = tr["cls_counts"].get(cls_name, 0) + 1

    if not tracks:
        return {"ok": False, "reason": "no_tracks"}

    # 2. Run single-person MediaPipe Pose inside foreground candidate crops (to measure true wrist elevation!)
    opts_single = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(pose_model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.22,
    )

    fg_candidates = [
        tr for tr in tracks.values()
        if len(tr["boxes"]) >= 4
        and (sum((b[4] - b[2]) / h for b in tr["boxes"]) / len(tr["boxes"])) >= 0.14
    ]
    with vision.PoseLandmarker.create_from_options(opts_single) as lm_single:
        for tr in fg_candidates:
            # Sample every frame if <= 45 frames, else every 2nd frame for fast scoring
            boxes = tr["boxes"]
            step = 1 if len(boxes) <= 45 else 2
            for f_idx, x0, y0, x1, y1 in boxes[::step]:
                crop, cx0, cy0, cx1, cy1 = _crop_with_pad(frames[f_idx], x0, y0, x1, y1, pad_ratio=0.16)
                if crop.shape[0] < 16 or crop.shape[1] < 16:
                    continue
                cw, ch = float(cx1 - cx0), float(cy1 - cy0)
                resized = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LINEAR)
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                res = lm_single.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                if not res.pose_landmarks:
                    continue
                mapped = [
                    pose_joint_cls(
                        x=(cx0 + float(lm.x) * cw) / float(w),
                        y=(cy0 + float(lm.y) * ch) / float(h),
                        visibility=float(getattr(lm, "visibility", 1.0) or 1.0),
                    )
                    for lm in res.pose_landmarks[0]
                ]
                tr["poses"][f_idx] = mapped
                _side, elev = highest_wrist_fn(mapped)
                if elev > tr["max_elev"]:
                    tr["max_elev"] = float(elev)

        # 3. Pick the single winning BOWLER track & single winning BATSMAN track
        bowler_tr = max(tracks.values(), key=lambda tr: _score_bowler_track(tr, h, w))
        bowler_tid = bowler_tr["tid"] if _score_bowler_track(bowler_tr, h, w) > -50.0 else None

        # Fill any skipped even/odd frames for the winning bowler track so overlay is smooth every frame
        bowler_poses: dict[int, list[Any]] = {}
        if bowler_tid is not None:
            for f_idx, x0, y0, x1, y1 in bowler_tr["boxes"]:
                if f_idx in bowler_tr["poses"]:
                    bowler_poses[f_idx] = bowler_tr["poses"][f_idx]
                    continue
                crop, cx0, cy0, cx1, cy1 = _crop_with_pad(frames[f_idx], x0, y0, x1, y1, pad_ratio=0.16)
                if crop.shape[0] < 16 or crop.shape[1] < 16:
                    continue
                cw, ch = float(cx1 - cx0), float(cy1 - cy0)
                resized = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LINEAR)
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                res = lm_single.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                if res.pose_landmarks:
                    bowler_poses[f_idx] = [
                        pose_joint_cls(
                            x=(cx0 + float(lm.x) * cw) / float(w),
                            y=(cy0 + float(lm.y) * ch) / float(h),
                            visibility=float(getattr(lm, "visibility", 1.0) or 1.0),
                        )
                        for lm in res.pose_landmarks[0]
                    ]

        # Pick winning far-crease BATSMAN track
        bat_scored = sorted(
            tracks.values(),
            key=lambda tr: _score_batsman_track(tr, h, w, is_portrait, bowler_tid),
            reverse=True,
        )
        batsman_poses: dict[int, list[Any]] = {}
        if bat_scored and _score_batsman_track(bat_scored[0], h, w, is_portrait, bowler_tid) > -50.0:
            for f_idx, x0, y0, x1, y1 in bat_scored[0]["boxes"]:
                crop, cx0, cy0, cx1, cy1 = _crop_with_pad(frames[f_idx], x0, y0, x1, y1, pad_ratio=0.20)
                if crop.shape[0] < 12 or crop.shape[1] < 12:
                    continue
                cw, ch = float(cx1 - cx0), float(cy1 - cy0)
                resized = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_CUBIC)
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                res = lm_single.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                if res.pose_landmarks:
                    batsman_poses[f_idx] = [
                        pose_joint_cls(
                            x=(cx0 + float(lm.x) * cw) / float(w),
                            y=(cy0 + float(lm.y) * ch) / float(h),
                            visibility=float(getattr(lm, "visibility", 1.0) or 1.0),
                        )
                        for lm in res.pose_landmarks[0]
                    ]

    return {
        "ok": bool(bowler_poses or batsman_poses),
        "mode": "custom_cricket_yolo" if is_custom else "yolov8_bytetrack_cropped_mp",
        "bowler_poses": bowler_poses,
        "batsman_poses": batsman_poses,
        "bowler_track_id": bowler_tid,
        "total_tracks": len(tracks),
    }


def _load_ball_yolo():
    """Lazy-load custom behind-the-bowler `models/cricket_yolo.pt` weights when present."""
    global _BALL_YOLO_MODEL
    if _BALL_YOLO_MODEL is not None:
        return _BALL_YOLO_MODEL
    from ultralytics import YOLO

    if CUSTOM_CRICKET_WEIGHTS.exists():
        _BALL_YOLO_MODEL = YOLO(str(CUSTOM_CRICKET_WEIGHTS))
    return _BALL_YOLO_MODEL


def detect_cricket_ball_and_stumps(
    frames_orig: list[np.ndarray],
    coord_scale: float = 1.0,
    f_start: int = 0,
    f_end: int | None = None,
) -> tuple[dict[int, list[tuple[float, float, int, float]]], dict[int, tuple[float, float, float, float]]]:
    """Detect neural `ball` candidates & `stumps` boxes on the active window [f_start..f_end], suppressing static clutter."""
    if not CUSTOM_CRICKET_WEIGHTS.exists() or not frames_orig:
        return {}, {}
    try:
        model = _load_ball_yolo()
    except Exception:
        return {}, {}
    if model is None:
        return {}, {}

    names = model.names or {}
    h0, w0 = frames_orig[0].shape[:2]
    i0 = max(0, int(f_start))
    i1 = min(len(frames_orig) - 1, int(f_end) if f_end is not None else len(frames_orig) - 1)
    if i1 < i0:
        return {}, {}

    subset = frames_orig[i0 : i1 + 1]
    imgsz = 640
    results_list = model.predict(subset, imgsz=imgsz, conf=0.18, iou=0.45, batch=min(16, len(subset)), verbose=False)

    raw_ball: dict[int, list[tuple[float, float, int, float]]] = {}
    stump_boxes: dict[int, tuple[float, float, float, float]] = {}

    for rel_i, results in enumerate(results_list):
        f_idx = i0 + rel_i
        boxes = results.boxes
        if boxes is None or len(boxes) == 0:
            continue
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        cands_f: list[tuple[float, float, int, float]] = []
        best_stump: tuple[float, tuple[float, float, float, float]] | None = None
        for box, conf, cls_id in zip(xyxy, confs, clss):
            cls_name = str(names.get(int(cls_id), "")).lower()
            x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            bw, bh = x1 - x0, y1 - y0
            if cls_name == "ball":
                if bh > 0.07 * h0 or bw > 0.07 * w0:
                    continue
                cx = 0.5 * (x0 + x1) * coord_scale
                cy = 0.5 * (y0 + y1) * coord_scale
                area = max(4, int(round(bw * bh * coord_scale * coord_scale)))
                cands_f.append((cx, cy, area, float(conf) * 90.0))
            elif cls_name == "stumps":
                if best_stump is None or float(conf) > best_stump[0]:
                    best_stump = (float(conf), (x0 * coord_scale, y0 * coord_scale, x1 * coord_scale, y1 * coord_scale))
        if cands_f:
            cands_f.sort(key=lambda x: x[3], reverse=True)
            raw_ball[f_idx] = cands_f[:8]
        if best_stump is not None:
            stump_boxes[f_idx] = best_stump[1]

    # Suppress stationary false positives (e.g. shoes, pads, markers sitting at exact same spot across frames)
    ball_cands: dict[int, list[tuple[float, float, int, float]]] = {}
    for f_idx, cands in raw_ball.items():
        moving = []
        for cx, cy, area, score in cands:
            static_hits = 0
            for other_f, other_cands in raw_ball.items():
                if abs(other_f - f_idx) >= 3:
                    if any(abs(cx - oc[0]) <= 5.0 and abs(cy - oc[1]) <= 5.0 for oc in other_cands):
                        static_hits += 1
                        if static_hits >= 4:
                            break
            if static_hits < 4:
                moving.append((cx, cy, area, score))
        if moving:
            ball_cands[f_idx] = moving[:6]

    return ball_cands, stump_boxes

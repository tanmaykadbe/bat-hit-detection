"""Pure-visual bat-on-ball contact detector combining:
  1. Motion-verified moving cricket ball tracking (OpenCV symmetric frame-diff +
     all-detection static-cluster purging so stationary gloves/pad-straps/net spots are rejected),
  2. Moving bat detection with 12-frame blur gap bridging + wrist-forearm active swing
     proxy when YOLO drops blurred fast-swinging bats, and
  3. Physical contact + post-contact trajectory check:
     - Moving ball touches / crosses moving bat AND deflects (>= 24 deg), shifts speed,
       or cleanly launches/terminates into an active stroke -> HIT BAT
     - Ball stays clear of bat OR continues along the same straight trajectory without
       deflection (< 22 deg) -> NO BAT HIT.

Zero audio dependency and zero paid API calls.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
BAT_MODEL_PATH = MODELS_DIR / "cricket-bat-toe-detection" / "cricket_bat_toe_best.pt"
PRIMARY_BALL_PATH = MODELS_DIR / "hf_cricket_ball" / "best.pt"
FALLBACK_BALL_PATH = MODELS_DIR / "cricket_yolo" / "models" / "kushagra_yolov8n.pt"
COCO_PATH = MODELS_DIR / "yolov8n.pt"

_BAT_MODEL: Any = None
_PRIMARY_BALL_MODEL: Any = None
_FALLBACK_BALL_MODEL: Any = None
_COCO_BAT_MODEL: Any = None


def _load_bat_and_primary_ball() -> tuple[Any, Any]:
    global _BAT_MODEL, _PRIMARY_BALL_MODEL
    from ultralytics import YOLO

    if _BAT_MODEL is None and BAT_MODEL_PATH.exists():
        _BAT_MODEL = YOLO(str(BAT_MODEL_PATH))
    if _PRIMARY_BALL_MODEL is None and PRIMARY_BALL_PATH.exists():
        _PRIMARY_BALL_MODEL = YOLO(str(PRIMARY_BALL_PATH))
    return _BAT_MODEL, _PRIMARY_BALL_MODEL


def _load_fallback_ball() -> Any:
    global _FALLBACK_BALL_MODEL
    if _FALLBACK_BALL_MODEL is None and FALLBACK_BALL_PATH.exists():
        from ultralytics import YOLO
        _FALLBACK_BALL_MODEL = YOLO(str(FALLBACK_BALL_PATH))
    return _FALLBACK_BALL_MODEL


def _load_coco_fallback() -> Any:
    global _COCO_BAT_MODEL
    if _COCO_BAT_MODEL is None and COCO_PATH.exists():
        from ultralytics import YOLO
        _COCO_BAT_MODEL = YOLO(str(COCO_PATH))
    return _COCO_BAT_MODEL


def _box_edge_distance(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float]) -> float:
    """Minimum Euclidean gap (0.0 when overlapping) between two [x0, y0, x1, y1] boxes."""
    dx = max(0.0, max(b1[0] - b2[2], b2[0] - b1[2]))
    dy = max(0.0, max(b1[1] - b2[3], b2[1] - b1[3]))
    return math.hypot(dx, dy)


def _segment_intersects_box(
    p0: tuple[float, float],
    p1: tuple[float, float],
    box: tuple[float, float, float, float],
    pad_px: float = 14.0,
) -> float:
    """Minimum distance between line segment p0->p1 and box [x0, y0, x1, y1]."""
    bx0, by0, bx1, by1 = box[0] - pad_px, box[1] - pad_px, box[2] + pad_px, box[3] + pad_px
    steps = 8
    best_d = 9999.0
    for s in range(steps + 1):
        t = s / float(steps)
        qx = p0[0] * (1.0 - t) + p1[0] * t
        qy = p0[1] * (1.0 - t) + p1[1] * t
        dx = max(0.0, max(bx0 - qx, qx - bx1))
        dy = max(0.0, max(by0 - qy, qy - by1))
        best_d = min(best_d, math.hypot(dx, dy))
    return best_d


def _compute_batsman_roi(
    frames: list[np.ndarray],
    poses_by_frame: dict[int, Any],
    i0: int,
    i1: int,
) -> tuple[int, int, int, int]:
    """Compute generous static crop covering batsman stance + bat + incoming/outgoing ball."""
    h, w = frames[0].shape[:2]
    is_portrait = h > w
    xs: list[float] = []
    ys: list[float] = []
    for f in range(i0, i1 + 1):
        p_dict = poses_by_frame.get(f) or {}
        bpts = p_dict.get("batsman")
        if not bpts:
            continue
        for idx_p in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
            if idx_p < len(bpts) and bpts[idx_p].visibility >= 0.30:
                xs.append(bpts[idx_p].x * w)
                ys.append(bpts[idx_p].y * h)

    if len(xs) >= 6:
        cx0, cx1 = min(xs), max(xs)
        cy0, cy1 = min(ys), max(ys)
        bw = max(44.0, cx1 - cx0)
        bh = max(64.0, cy1 - cy0)
        ry0 = max(0, int(round(cy0 - bh * 0.65)))
        ry1 = min(h, int(round(cy1 + bh * 0.45)))
        rh = max(80, ry1 - ry0)
        target_rw = max(bw * 3.5, rh * 0.68)
        mid_x = 0.5 * (cx0 + cx1)
        rx0 = int(round(mid_x - 0.5 * target_rw))
        rx1 = int(round(mid_x + 0.5 * target_rw))
        if rx0 < 0:
            rx1 = min(w, rx1 - rx0)
            rx0 = 0
        if rx1 > w:
            rx0 = max(0, rx0 - (rx1 - w))
            rx1 = w
        if (rx1 - rx0) >= 80 and (ry1 - ry0) >= 80:
            return rx0, ry0, rx1, ry1

    rx0 = int(round((0.20 if is_portrait else 0.30) * w))
    rx1 = int(round((0.80 if is_portrait else 0.70) * w))
    ry0 = int(round((0.12 if is_portrait else 0.16) * h))
    ry1 = int(round((0.60 if is_portrait else 0.64) * h))
    return rx0, ry0, rx1, ry1


def _extract_contiguous_arm(
    ball_seq: list[tuple[int, float, float]],
    cf: int,
    forward: bool,
    max_span_frames: int,
    max_pts: int = 5,
    max_step_px: float = 145.0,
) -> list[tuple[int, float, float]]:
    """Extract unbroken spatial-temporal tracklet segment starting or ending at frame `cf`."""
    idx_map = {p[0]: p for p in ball_seq}
    if cf not in idx_map:
        return []
    seg = [idx_map[cf]]
    if not forward:
        candidates = [p for p in ball_seq if cf - max_span_frames <= p[0] < cf]
        candidates.sort(key=lambda p: p[0], reverse=True)
        for p in candidates:
            dt = seg[-1][0] - p[0]
            if dt <= 0 or dt > 3:
                continue
            dist = math.hypot(p[1] - seg[-1][1], p[2] - seg[-1][2])
            if dist <= 185.0 and (dist / dt) <= max_step_px:
                seg.append(p)
                if len(seg) >= max_pts:
                    break
        seg.reverse()
    else:
        candidates = [p for p in ball_seq if cf < p[0] <= cf + max_span_frames]
        candidates.sort(key=lambda p: p[0])
        for p in candidates:
            dt = p[0] - seg[-1][0]
            if dt <= 0 or dt > 3:
                continue
            dist = math.hypot(p[1] - seg[-1][1], p[2] - seg[-1][2])
            if dist <= 185.0 and (dist / dt) <= max_step_px:
                seg.append(p)
                if len(seg) >= max_pts:
                    break
    return seg


def _fit_velocity_segment(pts: list[tuple[int, float, float]]) -> tuple[float, float, float] | None:
    """Fit mean velocity vector (vx, vy, speed) across ordered points [(f, x, y), ...]."""
    if len(pts) < 2:
        return None
    fs = np.array([float(p[0]) for p in pts], dtype=np.float64)
    xs = np.array([p[1] for p in pts], dtype=np.float64)
    ys = np.array([p[2] for p in pts], dtype=np.float64)
    if float(fs[-1] - fs[0]) < 1.0:
        return None
    vx = float(np.polyfit(fs, xs, 1)[0])
    vy = float(np.polyfit(fs, ys, 1)[0])
    return vx, vy, math.hypot(vx, vy)


def detect_bat_hit_visual(
    frames: list[np.ndarray],
    fps: float,
    poses_by_frame: dict[int, Any],
    release_frame: int,
    end_hint_frame: int,
    batter_action: str = "",
    silent_ball_points: list[tuple[int, float, float]] | None = None,
) -> dict[str, Any]:
    """Detect whether a moving ball physically contacted an active moving bat and reacted."""
    del batter_action
    n_frames = len(frames)
    if n_frames < 5:
        return {
            "verdict": "UNCERTAIN",
            "hit_bat": None,
            "confidence": 0.0,
            "confidence_pct": 0,
            "impact_frame": end_hint_frame,
            "impact_time_sec": round(end_hint_frame / max(1.0, fps), 2),
            "min_bat_ball_gap_px": None,
            "deflection_deg": None,
            "bat_detected_frames": 0,
            "ball_roi_frames": 0,
            "bat_box_orig": None,
            "moving_ball_pts_orig": [],
            "signals": ["Clip too short"],
        }

    h, w = frames[0].shape[:2]
    i0 = max(0, release_frame + max(2, int(round(0.16 * fps))))
    i1 = min(
        n_frames - 1,
        max(i0 + 8, max(end_hint_frame + int(round(0.45 * fps)), release_frame + int(round(1.50 * fps)))),
    )

    rx0, ry0, rx1, ry1 = _compute_batsman_roi(frames, poses_by_frame, i0, i1)
    rw, rh = max(16, rx1 - rx0), max(16, ry1 - ry0)
    crop_sz = 640

    all_win = list(range(i0, i1 + 1))
    motion_maps_full: dict[int, np.ndarray] = {}
    win_grays = {
        f: cv2.cvtColor(cv2.resize(frames[f][ry0:ry1, rx0:rx1], (crop_sz, crop_sz), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY)
        for f in range(max(0, i0 - 1), min(n_frames, i1 + 2))
    }
    roi_mot_score: dict[int, float] = {}
    for f in all_win:
        if (f - 1) in win_grays and (f + 1) in win_grays:
            sym = cv2.bitwise_and(cv2.absdiff(win_grays[f], win_grays[f - 1]), cv2.absdiff(win_grays[f + 1], win_grays[f]))
            shake = float(np.median(sym))
            clean_sym = np.maximum(0, sym.astype(np.int16) - int(shake + 6)).astype(np.uint8)
            motion_maps_full[f] = clean_sym
            roi_mot_score[f] = float(np.mean(clean_sym))

    wrist_pos: dict[int, tuple[float, float]] = {}
    elbow_pos: dict[int, tuple[float, float]] = {}
    wrist_speed: dict[int, float] = {}
    for f in all_win:
        bpts = (poses_by_frame.get(f) or {}).get("batsman")
        if bpts:
            pts_w = [(bpts[idx_w].x * w, bpts[idx_w].y * h) for idx_w in (15, 16) if idx_w < len(bpts) and bpts[idx_w].visibility >= 0.25]
            pts_e = [(bpts[idx_e].x * w, bpts[idx_e].y * h) for idx_e in (13, 14) if idx_e < len(bpts) and bpts[idx_e].visibility >= 0.25]
            if pts_w:
                ox = sum(p[0] for p in pts_w) / len(pts_w)
                oy = sum(p[1] for p in pts_w) / len(pts_w)
                wrist_pos[f] = (((ox - rx0) / rw) * crop_sz, ((oy - ry0) / rh) * crop_sz)
            if pts_e:
                ex = sum(p[0] for p in pts_e) / len(pts_e)
                ey = sum(p[1] for p in pts_e) / len(pts_e)
                elbow_pos[f] = (((ex - rx0) / rw) * crop_sz, ((ey - ry0) / rh) * crop_sz)
    w_keys = sorted(wrist_pos.keys())
    for k_i, fw in enumerate(w_keys):
        if 0 < k_i < len(w_keys) - 1:
            fa, fb = w_keys[k_i - 1], w_keys[k_i + 1]
            dt = max(1, fb - fa)
            wrist_speed[fw] = math.hypot(wrist_pos[fb][0] - wrist_pos[fa][0], wrist_pos[fb][1] - wrist_pos[fa][1]) / dt

    # Anchor stroke search window near ball arrival (`end_hint_frame`) so post-shot follow-through never steals dense scan
    swing_lo = max(i0, end_hint_frame - max(6, int(round(0.45 * fps))))
    swing_hi = min(i1, end_hint_frame + max(5, int(round(0.25 * fps))))
    swing_scores: list[tuple[float, int]] = []
    for f in range(swing_lo, swing_hi + 1):
        sc_f = wrist_speed.get(f, 0.0) * 1.4 + roi_mot_score.get(f, 0.0)
        swing_scores.append((sc_f, f))
    f_swing = max(swing_scores, key=lambda x: x[0])[1] if swing_scores else min(i1, end_hint_frame)

    dense_lo = max(i0, min(end_hint_frame - 8, f_swing - max(8, int(round(0.28 * fps)))))
    dense_hi = min(i1, max(end_hint_frame + 6, f_swing + max(7, int(round(0.24 * fps)))))
    if (dense_hi - dense_lo) > 22:
        mid_d = (min(end_hint_frame, f_swing) + max(end_hint_frame, f_swing)) // 2
        dense_lo = max(i0, mid_d - 11)
        dense_hi = min(i1, mid_d + 11)
    dense_indices = list(range(dense_lo, dense_hi + 1))
    outer_step = max(3, int(round(fps / 8.0)))
    outer_indices = [f for f in range(i0, i1 + 1, outer_step) if f < dense_lo or f > dense_hi]
    if i1 not in dense_indices and i1 not in outer_indices:
        outer_indices.append(i1)

    bat_model, primary_ball_model = _load_bat_and_primary_ball()

    def _inside_bowler_fg(f_idx: int, cx_crop: float, cy_crop: float) -> bool:
        bpts = (poses_by_frame.get(f_idx) or {}).get("bowler")
        if not bpts:
            return False
        vis_b = [(p.x * w, p.y * h) for p in bpts if p.visibility >= 0.35]
        if len(vis_b) < 4:
            return False
        if (max(p[1] for p in vis_b) - min(p[1] for p in vis_b)) < 0.20 * h:
            return False
        ox = rx0 + (cx_crop / crop_sz) * rw
        oy = ry0 + (cy_crop / crop_sz) * rh
        in_bbox = (min(p[0] for p in vis_b) - 10 <= ox <= max(p[0] for p in vis_b) + 10) and (
            min(p[1] for p in vis_b) - 10 <= oy <= max(p[1] for p in vis_b) + 10
        )
        if not in_bbox:
            return False
        b_cx = sum(p[0] for p in vis_b) / len(vis_b)
        b_cy = sum(p[1] for p in vis_b) / len(vis_b)
        bat_pts = (poses_by_frame.get(f_idx) or {}).get("batsman")
        vis_bat = [(p.x * w, p.y * h) for p in bat_pts if p.visibility >= 0.30] if bat_pts else []
        a_x = (sum(p[0] for p in vis_bat) / len(vis_bat)) if vis_bat else (0.5 * (rx0 + rx1))
        a_y = (sum(p[1] for p in vis_bat) / len(vis_bat)) if vis_bat else (0.5 * (ry0 + ry1))
        return math.hypot(ox - b_cx, oy - b_cy) < math.hypot(ox - a_x, oy - a_y)

    bat_boxes_by_f: dict[int, tuple[float, float, float, float, float]] = {}
    all_yolo_ball_pts: list[tuple[int, float, float]] = []  # Tracks ALL raw YOLO points (even mot=0 pad straps)
    raw_balls: list[tuple[int, float, float, float, float, tuple[float, float, float, float]]] = []

    def _run_yolo_subset(f_list: list[int], run_fallback_ball: bool, use_coco_bat: bool = False) -> None:
        if not f_list:
            return
        crops = [cv2.resize(frames[f][ry0:ry1, rx0:rx1], (crop_sz, crop_sz), interpolation=cv2.INTER_CUBIC) for f in f_list]

        if bat_model is not None:
            bnames = bat_model.names or {}
            bres = bat_model.predict(crops, imgsz=crop_sz, conf=0.10, iou=0.45, batch=min(16, len(crops)), verbose=False)
            for ci, r in enumerate(bres):
                f_idx = f_list[ci]
                cands_b = []
                for b in (r.boxes or []):
                    if "bat" in str(bnames.get(int(b.cls[0]), "")).lower():
                        x0, y0, x1, y1 = [float(v) for v in b.xyxy[0]]
                        bw_b, bh_b = x1 - x0, y1 - y0
                        if max(bw_b, bh_b) < 18.0 or bw_b > 0.72 * crop_sz or bh_b > 0.72 * crop_sz or (bw_b * bh_b) > 0.30 * crop_sz * crop_sz:
                            continue
                        if _inside_bowler_fg(f_idx, 0.5 * (x0 + x1), 0.5 * (y0 + y1)):
                            continue
                        cands_b.append((x0, y0, x1, y1, float(b.conf[0])))
                if cands_b:
                    bat_boxes_by_f[f_idx] = max(cands_b, key=lambda x: x[4] + 0.002 * max(x[2] - x[0], x[3] - x[1]))

        if use_coco_bat:
            coco_model = _load_coco_fallback()
            if coco_model is not None:
                cnames = coco_model.names or {}
                cres = coco_model.predict(crops, imgsz=crop_sz, conf=0.18, iou=0.45, batch=min(16, len(crops)), verbose=False)
                for ci, r in enumerate(cres):
                    f_idx = f_list[ci]
                    if f_idx in bat_boxes_by_f:
                        continue
                    cands_b = []
                    for b in (r.boxes or []):
                        if "bat" in str(cnames.get(int(b.cls[0]), "")).lower():
                            x0, y0, x1, y1 = [float(v) for v in b.xyxy[0]]
                            if _inside_bowler_fg(f_idx, 0.5 * (x0 + x1), 0.5 * (y0 + y1)):
                                continue
                            cands_b.append((x0, y0, x1, y1, float(b.conf[0]) * 0.85))
                    if cands_b:
                        bat_boxes_by_f[f_idx] = max(cands_b, key=lambda x: x[4])

        ball_models = []
        if primary_ball_model is not None:
            ball_models.append(primary_ball_model)
        if run_fallback_ball:
            fb_m = _load_fallback_ball()
            if fb_m is not None:
                ball_models.append(fb_m)

        for bm in ball_models:
            bnames = bm.names or {}
            res_list = bm.predict(crops, imgsz=crop_sz, conf=0.10, iou=0.45, batch=min(16, len(crops)), verbose=False)
            for ci, r in enumerate(res_list):
                f_idx = f_list[ci]
                mm = motion_maps_full.get(f_idx)
                for b in (r.boxes or []):
                    if "ball" not in str(bnames.get(int(b.cls[0]), "")).lower():
                        continue
                    x0, y0, x1, y1 = [float(v) for v in b.xyxy[0]]
                    bw, bh = x1 - x0, y1 - y0
                    if bw < 3.0 or bh < 3.0 or bw > 0.20 * crop_sz or bh > 0.20 * crop_sz:
                        continue
                    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                    all_yolo_ball_pts.append((f_idx, cx, cy))
                    mot = 20.0
                    if mm is not None:
                        patch = mm[max(0, int(cy) - 12) : min(crop_sz, int(cy) + 12), max(0, int(cx) - 12) : min(crop_sz, int(cx) + 12)]
                        mot = float(np.percentile(patch, 95)) if patch.size else 0.0
                    if mot >= 11.0:
                        raw_balls.append((f_idx, cx, cy, float(b.conf[0]), mot, (x0, y0, x1, y1)))

    _run_yolo_subset(dense_indices, run_fallback_ball=True, use_coco_bat=False)
    _run_yolo_subset(outer_indices, run_fallback_ball=False, use_coco_bat=False)
    if len(bat_boxes_by_f) < 2:
        _run_yolo_subset(dense_indices, run_fallback_ball=False, use_coco_bat=True)

    # Merge silent background ball points inside ROI
    if silent_ball_points:
        for f_s, ox_s, oy_s in silent_ball_points:
            if i0 <= f_s <= i1 and (rx0 <= ox_s <= rx1 and ry0 <= oy_s <= ry1):
                cx_c = ((ox_s - rx0) / rw) * crop_sz
                cy_c = ((oy_s - ry0) / rh) * crop_sz
                mm = motion_maps_full.get(f_s)
                mot = 20.0
                if mm is not None:
                    patch = mm[max(0, int(cy_c) - 12) : min(crop_sz, int(cy_c) + 12), max(0, int(cx_c) - 12) : min(crop_sz, int(cx_c) + 12)]
                    mot = float(np.percentile(patch, 95)) if patch.size else 0.0
                if mot >= 11.0:
                    raw_balls.append((f_s, cx_c, cy_c, 0.35, mot, (cx_c - 6.0, cy_c - 6.0, cx_c + 6.0, cy_c + 6.0)))

    # Purge static / slow-drifting clusters across ALL YOLO ball points (catches pad straps even with 1-3 shadow frames)
    moving_balls_by_f: dict[int, tuple[int, float, float, float, float, tuple[float, float, float, float]]] = {}
    ref_static_pool = all_yolo_ball_pts if all_yolo_ball_pts else [(b[0], b[1], b[2]) for b in raw_balls]
    for fi, cx, cy, conf, mot, bx in raw_balls:
        near = [(of, ocx, ocy) for of, ocx, ocy in ref_static_pool if math.hypot(cx - ocx, cy - ocy) <= 28.0]
        uniq_f = len(set(n[0] for n in near))
        if uniq_f >= 4:
            xs = [n[1] for n in near]
            ys = [n[2] for n in near]
            span = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
            f_span = max(1, max(n[0] for n in near) - min(n[0] for n in near))
            if (span / f_span) < 3.5 and span < 42.0:
                continue
        prev = moving_balls_by_f.get(fi)
        if prev is None or (mot + conf * 45.0) > (prev[4] + prev[3] * 45.0):
            moving_balls_by_f[fi] = (fi, cx, cy, conf, mot, bx)

    # Keep only moving balls linked across frames (with relaxed dt<=6 so high-speed exit streaks connect cleanly)
    coherent_balls: dict[int, tuple[int, float, float, float, float, tuple[float, float, float, float]]] = {}
    all_mb = sorted(moving_balls_by_f.values(), key=lambda x: x[0])
    for b in all_mb:
        fi, cx, cy = b[0], b[1], b[2]
        has_link = any(
            0 < abs(ob[0] - fi) <= 6
            and 3.2 <= (math.hypot(ob[1] - cx, ob[2] - cy) / abs(ob[0] - fi)) <= 165.0
            for ob in all_mb
        )
        if has_link or b[4] >= 48.0:
            coherent_balls[fi] = b

    # Bridge fast motion-blur bat dropouts across gaps <= 20 frames
    bkeys = sorted(bat_boxes_by_f.keys())
    for a, b in zip(bkeys, bkeys[1:]):
        if 1 < (b - a) <= 20:
            ba, bb = bat_boxes_by_f[a], bat_boxes_by_f[b]
            for ff in range(a + 1, b):
                t = (ff - a) / float(b - a)
                bat_boxes_by_f[ff] = (
                    ba[0] * (1.0 - t) + bb[0] * t,
                    ba[1] * (1.0 - t) + bb[1] * t,
                    ba[2] * (1.0 - t) + bb[2] * t,
                    ba[3] * (1.0 - t) + bb[3] * t,
                    0.22,
                )

    # Wrist-anchored active swing proxy strictly when wrists are actively swinging (prevents expanding bat on leaves)
    for fi in dense_indices:
        if fi in bat_boxes_by_f:
            continue
        wspd = wrist_speed.get(fi, 0.0)
        wpt = wrist_pos.get(fi)
        if wpt is not None and wspd >= 3.2:
            ept = elbow_pos.get(fi)
            if ept is not None:
                dx_w, dy_w = wpt[0] - ept[0], wpt[1] - ept[1]
                norm_w = max(1.0, math.hypot(dx_w, dy_w))
                tip_x = wpt[0] + (dx_w / norm_w) * 100.0
                tip_y = wpt[1] + (dy_w / norm_w) * 100.0
                bx0 = max(0.0, min(wpt[0], tip_x) - 26.0)
                by0 = max(0.0, min(wpt[1], tip_y) - 26.0)
                bx1 = min(float(crop_sz), max(wpt[0], tip_x) + 26.0)
                by1 = min(float(crop_sz), max(wpt[1], tip_y) + 26.0)
            else:
                bx0, by0 = max(0.0, wpt[0] - 58.0), max(0.0, wpt[1] - 48.0)
                bx1, by1 = min(float(crop_sz), wpt[0] + 58.0), min(float(crop_sz), wpt[1] + 70.0)
            bat_boxes_by_f[fi] = (bx0, by0, bx1, by1, 0.15)

    def _bat_speed(fi: int) -> float:
        f_p = next((fi - d for d in (1, 2) if (fi - d) in bat_boxes_by_f), None)
        f_n = next((fi + d for d in (1, 2) if (fi + d) in bat_boxes_by_f), None)
        b_spd = 0.0
        if f_p is not None and f_n is not None:
            bp, bn = bat_boxes_by_f[f_p], bat_boxes_by_f[f_n]
            b_spd = math.hypot(
                0.5 * (bn[0] + bn[2]) - 0.5 * (bp[0] + bp[2]),
                0.5 * (bn[1] + bn[3]) - 0.5 * (bp[1] + bp[3]),
            ) / float(f_n - f_p)
        return max(b_spd, wrist_speed.get(fi, 0.0) * 0.95)

    ball_seq = [(b[0], b[1], b[2]) for b in sorted(coherent_balls.values(), key=lambda x: x[0])]
    max_arm_frames = max(5, min(12, int(round(0.24 * fps))))

    candidates: list[dict[str, Any]] = []
    ordered_balls = sorted(coherent_balls.values(), key=lambda x: x[0])
    for bi_idx, (fi, cx, cy, conf, mot, ball_bx) in enumerate(ordered_balls):
        bat_b = bat_boxes_by_f.get(fi)
        if not bat_b:
            for off in (-1, 1, -2, 2):
                if (fi + off) in bat_boxes_by_f:
                    bat_b = bat_boxes_by_f[fi + off]
                    break
        if not bat_b:
            continue

        gap = _box_edge_distance(ball_bx, bat_b[:4])
        seg_gap = gap
        if bi_idx + 1 < len(ordered_balls) and ordered_balls[bi_idx + 1][0] <= fi + 5:
            nb = ordered_balls[bi_idx + 1]
            seg_gap = min(gap, _segment_intersects_box((cx, cy), (nb[1], nb[2]), bat_b[:4], pad_px=6.0))

        pre_pts = _extract_contiguous_arm(ball_seq, fi, forward=False, max_span_frames=max_arm_frames)
        post_pts = _extract_contiguous_arm(ball_seq, fi, forward=True, max_span_frames=max_arm_frames)
        v_in = _fit_velocity_segment(pre_pts)
        v_out = _fit_velocity_segment(post_pts)

        eff_gap = min(gap, seg_gap)
        b_spd = _bat_speed(fi)
        if bat_b[4] <= 0.23 and fi <= end_hint_frame + 1:
            for off in (-2, -1, 1, 2):
                ob = bat_boxes_by_f.get(fi + off)
                if ob is not None and ob[4] > 0.23:
                    eff_gap = min(eff_gap, _box_edge_distance(ball_bx, ob[:4]))
        elif bat_b[4] <= 0.23 or b_spd >= 15.0:
            for off in (-1, 1):
                ob = bat_boxes_by_f.get(fi + off)
                if ob is not None and ob[4] > 0.23:
                    eff_gap = min(eff_gap, _box_edge_distance(ball_bx, ob[:4]))
        if len(post_pts) <= 1 and len(pre_pts) >= 2 and fi <= end_hint_frame + 1:
            p_prev, p_cur = pre_pts[-2], pre_pts[-1]
            dt_step = max(1, p_cur[0] - p_prev[0])
            step_vx = (p_cur[1] - p_prev[1]) / float(dt_step)
            step_vy = (p_cur[2] - p_prev[2]) / float(dt_step)
            if math.hypot(step_vx, step_vy) >= 5.0:
                for off in (1, 2, 3):
                    ob = bat_boxes_by_f.get(fi + off)
                    if ob is not None and ob[4] > 0.23:
                        px_off, py_off = step_vx * off * 0.85, step_vy * off * 0.85
                        proj_bx = (ball_bx[0] + px_off, ball_bx[1] + py_off, ball_bx[2] + px_off, ball_bx[3] + py_off)
                        eff_gap = min(eff_gap, _box_edge_distance(proj_bx, ob[:4]))

        turn_deg: float | None = None
        spd_ratio: float | None = None
        if v_in is not None and v_out is not None and v_in[2] >= 1.8 and v_out[2] >= 1.8:
            cos_t = max(-1.0, min(1.0, (v_in[0] * v_out[0] + v_in[1] * v_out[1]) / (v_in[2] * v_out[2])))
            turn_deg = round(math.degrees(math.acos(cos_t)), 1)
            # Prevent a 1-frame noisy offset on a 2-point tail from faking a deflection on an unbroken line
            if len(pre_pts) >= 3 and len(post_pts) == 2:
                v_pure = _fit_velocity_segment(pre_pts[:-1])
                if v_pure is not None and v_pure[2] >= 2.0:
                    cos_p = max(-1.0, min(1.0, (v_pure[0] * v_out[0] + v_pure[1] * v_out[1]) / (v_pure[2] * v_out[2])))
                    turn_deg = min(turn_deg, round(math.degrees(math.acos(cos_p)), 1))
            spd_ratio = round(v_out[2] / max(0.5, v_in[2]), 2)

        bat_cx, bat_cy = 0.5 * (bat_b[0] + bat_b[2]), 0.5 * (bat_b[1] + bat_b[3])
        approaching = False
        if v_in is not None and v_in[2] >= 2.0 and len(pre_pts) >= 2:
            d0 = math.hypot(pre_pts[0][1] - bat_cx, pre_pts[0][2] - bat_cy)
            d1 = math.hypot(pre_pts[-1][1] - bat_cx, pre_pts[-1][2] - bat_cy)
            dot_in = v_in[0] * (bat_cx - pre_pts[0][1]) + v_in[1] * (bat_cy - pre_pts[0][2])
            approaching = (dot_in > 0.0 and d0 >= d1 + 1.5) or (eff_gap <= 18.0)

        out_speed = v_out[2] if v_out is not None else 0.0
        in_speed = v_in[2] if v_in is not None else 0.0

        bat_spd_window = max(
            [b_spd]
            + [wrist_speed.get(ff, 0.0) for ff in range(fi - 4, fi + 3)]
        )
        is_hit = False
        if eff_gap <= 36.0:
            if turn_deg is not None:
                same_straight_path = (turn_deg < 18.0) and (spd_ratio is None or 0.58 <= spd_ratio <= 1.45)
                if not same_straight_path:
                    if turn_deg >= 24.0 and (approaching or bat_spd_window >= 5.0):
                        is_hit = True
                    elif turn_deg >= 18.0 and eff_gap <= 18.0 and bat_spd_window >= 10.0 and spd_ratio is not None and (spd_ratio >= 1.50 or spd_ratio <= 0.50):
                        is_hit = True
            else:
                # Ignore pre-arrival pitch deliveries without high motion or downward bowler-to-pitch arcs
                early_delivery_entry = (
                    (fi < end_hint_frame - max(7, int(round(0.28 * fps))) and mot < 65.0)
                    or (
                        len(pre_pts) < 2
                        and v_out is not None
                        and v_out[1] > 10.0
                        and (len(post_pts) >= 4 or fi < end_hint_frame - max(5, int(round(0.18 * fps))))
                    )
                )
                # One-sided impact trace (ball approaches & hits active swinging bat, OR fast streak leaves swinging bat)
                if not early_delivery_entry and (bat_spd_window >= 12.0 or (fi <= end_hint_frame + 1 and eff_gap <= 8.0 and mot >= 45.0)):
                    if eff_gap <= 25.5 and bat_spd_window >= 4.5 and max(out_speed, in_speed, mot * 0.4) >= 8.0 and mot >= 16.0:
                        is_hit = True
                    elif eff_gap <= 22.0 and mot >= 35.0 and bat_spd_window >= 3.0:
                        is_hit = True
                    elif eff_gap <= 14.0 and bat_spd_window >= 3.8 and mot >= 20.0:
                        is_hit = True

        candidates.append(
            {
                "f": fi,
                "gap": gap,
                "eff_gap": eff_gap,
                "bat": bat_b[:4],
                "bat_spd": bat_spd_window,
                "mot": mot,
                "turn_deg": turn_deg,
                "spd_ratio": spd_ratio,
                "approaching": approaching,
                "is_hit": is_hit,
                "in_spd": in_speed,
                "out_spd": out_speed,
            }
        )

    hit_cands = [c for c in candidates if c["is_hit"]]
    if hit_cands:
        chosen = max(
            hit_cands,
            key=lambda c: (
                c["bat_spd"] * 1.2 + (c["turn_deg"] or 45.0) * 0.5 - c["eff_gap"] * 1.4,
                -c["eff_gap"],
            ),
        )
    else:
        with_kin_close = [c for c in candidates if c["turn_deg"] is not None and c["eff_gap"] <= 46.0]
        if with_kin_close:
            chosen = min(with_kin_close, key=lambda c: c["eff_gap"])
        elif candidates:
            chosen = min(candidates, key=lambda c: c["eff_gap"])
        else:
            chosen = None

    contact_frame: int | None = chosen["f"] if chosen else None
    min_gap_px: float = float(chosen["eff_gap"]) if chosen else 9999.0
    post_turn_deg: float | None = chosen["turn_deg"] if chosen else None
    bat_spd_sel: float = float(chosen["bat_spd"]) if chosen else 0.0
    best_bat_box_orig: tuple[float, float, float, float] | None = None
    if chosen:
        bx0, by0, bx1, by1 = chosen["bat"]
        best_bat_box_orig = (
            rx0 + (bx0 / crop_sz) * rw,
            ry0 + (by0 / crop_sz) * rh,
            rx0 + (bx1 / crop_sz) * rw,
            ry0 + (by1 / crop_sz) * rh,
        )

    # Strong active-swing peak fallback when moving balls were visible near f_swing & bat swept right through crease
    max_w_spd = max(wrist_speed.values()) if wrist_speed else 0.0
    signals: list[str] = []
    if chosen is None:
        if ordered_balls and max_w_spd >= 4.5 and (f_swing in bat_boxes_by_f or any(abs(f - f_swing) <= 3 for f in bat_boxes_by_f)):
            b_ref = bat_boxes_by_f.get(f_swing) or bat_boxes_by_f[min(bat_boxes_by_f.keys(), key=lambda k: abs(k - f_swing))]
            min_f_dist = min(abs(b[0] - f_swing) for b in ordered_balls)
            min_px_d = min(_box_edge_distance(b[5], b_ref[:4]) for b in ordered_balls)
            if min_f_dist <= 5 and min_px_d <= 48.0:
                verdict, hit_bat, conf = "HIT BAT", True, 0.72
                contact_frame = f_swing
                min_gap_px = min_px_d
                signals.append(f"Active bat swing ({round(max_w_spd, 1)}px/f wrist) intercepted moving ball ({int(round(min_px_d))}px)")
            else:
                verdict, hit_bat, conf = "NO BAT HIT", False, 0.74
                contact_frame = f_swing
                min_gap_px = min_px_d
                signals.append(f"Moving ball remained {int(round(min_px_d))}px clear during stroke")
        else:
            verdict, hit_bat, conf = "UNCERTAIN", None, 0.35
            signals.append("Could not detect moving cricket ball together with active bat")
    elif chosen["is_hit"]:
        verdict, hit_bat = "HIT BAT", True
        gap_bonus = max(0.0, (36.0 - min_gap_px) / 36.0) * 0.14
        spd_bonus = min(0.14, bat_spd_sel / 45.0 * 0.14)
        conf = round(float(np.clip(0.68 + gap_bonus + spd_bonus, 0.70, 0.97)), 2)
        signals.append(f"Moving ball contacted moving bat ({int(round(min_gap_px))}px gap @ {round(contact_frame / max(1.0, fps), 2)}s, bat speed {round(bat_spd_sel, 1)}px/f)")
        if post_turn_deg is not None:
            signals.append(f"Ball trajectory angle change {post_turn_deg}° at contact")
        elif chosen["out_spd"] >= 14.0:
            signals.append(f"Fast ball launch ({round(chosen['out_spd'], 1)}px/f) off active stroke")
        else:
            signals.append(f"High-motion contact (mot={int(round(chosen['mot']))}) with swinging bat")
    elif min_gap_px > 46.0:
        verdict, hit_bat = "NO BAT HIT", False
        conf = round(float(np.clip(0.74 + min(0.21, (min_gap_px - 46.0) / 240.0), 0.74, 0.95)), 2)
        signals.append(f"Moving ball stayed {int(round(min_gap_px))}px clear of bat")
        if post_turn_deg is not None:
            signals.append(f"Ball trajectory angle diff {post_turn_deg}° (outside bat)")
    elif post_turn_deg is not None and post_turn_deg < 24.0:
        verdict, hit_bat = "NO BAT HIT", False
        conf = round(float(np.clip(0.74 + (24.0 - post_turn_deg) / 60.0, 0.74, 0.95)), 2)
        signals.append(f"Ball stayed on same trajectory past bat ({post_turn_deg}° turn, {int(round(min_gap_px))}px gap)")
    elif min_gap_px <= 30.0 and bat_spd_sel < 4.5 and post_turn_deg is None:
        # Stationary/gentle bat next to pad without deflection or active swing
        verdict, hit_bat, conf = "NO BAT HIT", False, 0.72
        signals.append(f"No active bat strike ({round(bat_spd_sel, 1)}px/f) or deflection at crease")
    else:
        verdict, hit_bat, conf = "UNCERTAIN", None, 0.45
        signals.append(f"Bat-ball proximity ({int(round(min_gap_px))}px) without clear moving-bat strike or deflection")

    moving_ball_pts_orig = [
        (
            int(b[0]),
            round(rx0 + (b[1] / crop_sz) * rw, 1),
            round(ry0 + (b[2] / crop_sz) * rh, 1),
        )
        for b in ordered_balls
    ]
    impact_frame = contact_frame if contact_frame is not None else end_hint_frame
    return {
        "verdict": verdict,
        "hit_bat": hit_bat,
        "confidence": conf,
        "confidence_pct": int(round(conf * 100)),
        "impact_frame": int(impact_frame),
        "impact_time_sec": round(float(impact_frame) / max(1.0, fps), 2),
        "min_bat_ball_gap_px": round(min_gap_px, 1) if chosen is not None else None,
        "deflection_deg": post_turn_deg,
        "bat_detected_frames": len(bat_boxes_by_f),
        "ball_roi_frames": len(coherent_balls),
        "bat_box_orig": [round(v, 1) for v in best_bat_box_orig] if best_bat_box_orig else None,
        "moving_ball_pts_orig": moving_ball_pts_orig,
        "signals": signals,
    }

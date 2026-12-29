"""MediaPipe PoseLandmarker engine for simultaneous bowler & batsman pose estimation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision

LM = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}

POSE_CONNECTIONS = [
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (23, 25), (25, 27), (24, 26), (26, 28),
]

MIN_VIS = 0.35


@dataclass
class PoseJoint:
    x: float
    y: float
    visibility: float


def _angle(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float | None:
    ba = (a[0] - b[0], a[1] - b[1])
    bc = (c[0] - b[0], c[1] - b[1])
    mag = math.hypot(*ba) * math.hypot(*bc)
    if mag < 1e-6:
        return None
    cos_v = max(-1.0, min(1.0, (ba[0] * bc[0] + ba[1] * bc[1]) / mag))
    return round(math.degrees(math.acos(cos_v)), 1)


def _vert_tilt(bottom: tuple[float, float], top: tuple[float, float]) -> float | None:
    dx = top[0] - bottom[0]
    dy = bottom[1] - top[1]
    if dy <= 2.0:
        return None
    mag = math.hypot(dx, dy)
    if mag < 1e-6:
        return None
    return round(math.degrees(math.acos(max(-1.0, min(1.0, dy / mag)))), 1)


def _vis(pts: list[PoseJoint], *idxs: int) -> bool:
    return all(0 <= i < len(pts) and pts[i].visibility >= MIN_VIS for i in idxs)


def _px(pt: PoseJoint, w: int, h: int) -> tuple[int, int]:
    return int(round(pt.x * w)), int(round(pt.y * h))


def _person_bbox_height(pts: list[PoseJoint]) -> float:
    ys = [p.y for p in pts if p.visibility >= MIN_VIS]
    return (max(ys) - min(ys)) if len(ys) >= 4 else 0.0


def _person_bbox_width(pts: list[PoseJoint]) -> float:
    xs = [p.x for p in pts if p.visibility >= MIN_VIS]
    return (max(xs) - min(xs)) if len(xs) >= 4 else 0.0


def _person_center(pts: list[PoseJoint]) -> tuple[float, float]:
    xs = [p.x for p in pts if p.visibility >= MIN_VIS]
    ys = [p.y for p in pts if p.visibility >= MIN_VIS]
    if not xs:
        return 0.5, 0.5
    return sum(xs) / len(xs), sum(ys) / len(ys)


def _highest_wrist_above_shoulder(pts: list[PoseJoint]) -> tuple[str, float]:
    """Return ('right'|'left', elevation above shoulder) for arm-raise/release detection."""
    best_side = "right"
    best_elev = -999.0
    for side in ("right", "left"):
        w_idx = LM[f"{side}_wrist"]
        s_idx = LM[f"{side}_shoulder"]
        if _vis(pts, w_idx, s_idx):
            elev = pts[s_idx].y - pts[w_idx].y
            if elev > best_elev:
                best_elev = elev
                best_side = side
    return best_side, best_elev


def _is_far_crease_candidate(pts: list[PoseJoint]) -> bool:
    """True when pose sits in the upper-center batting crease zone and is smaller than foreground bowler."""
    cx, cy = _person_center(pts)
    bh = _person_bbox_height(pts)
    bw = _person_bbox_width(pts)
    return (0.28 <= cx <= 0.72) and (0.14 <= cy <= 0.62) and (0.04 <= bh <= 0.34) and (bw >= 0.018)


def _select_foreground_bowler(
    candidates: list[list[PoseJoint]],
    prev_centers: list[tuple[float, float]],
    last_bowler_center: tuple[float, float] | None,
) -> list[PoseJoint]:
    """Pick the active bowler over a stationary foreground umpire using overhead arm + motion + size tie-break."""
    if len(candidates) == 1:
        return candidates[0]

    best_p = candidates[0]
    best_score = -1e9
    for p in candidates:
        cx, cy = _person_center(p)
        bh = _person_bbox_height(p)
        _side, elev = _highest_wrist_above_shoulder(p)
        arm_bonus = max(0.0, elev) * 2.5
        if prev_centers:
            move_dist = min(math.hypot(cx - pc[0], cy - pc[1]) for pc in prev_centers)
            # Ignore huge one-frame teleport jumps (> 0.25) when estimating motion
            motion_bonus = min(0.18, move_dist) * 3.0 if move_dist < 0.25 else 0.0
        else:
            motion_bonus = 0.0
        track_bonus = 0.0
        if last_bowler_center is not None:
            d_last = math.hypot(cx - last_bowler_center[0], cy - last_bowler_center[1])
            if d_last < 0.16:
                track_bonus = 0.18 * (1.0 - d_last / 0.16)
        size_tiebreak = bh * 0.30 + cy * 0.12
        score = arm_bonus + motion_bonus + track_bonus + size_tiebreak
        if score > best_score:
            best_score = score
            best_p = p
    return best_p


def detect_release_peaks_by_pose(
    frames: list[np.ndarray],
    fps: float,
    model_path: Path,
    min_separation_sec: float = 2.0,
) -> list[dict[str, Any]]:
    """Scan subsampled video frames with PoseLandmarker to find genuine bowler overhead release peaks."""
    if not frames or not model_path.exists():
        return []
    h, w = frames[0].shape[:2]
    step = max(1, int(round(fps / 15.0)))
    sc = 480.0 / float(max(h, w)) if max(h, w) > 480 else 1.0
    rw, rh = int(round(w * sc)), int(round(h * sc))

    opts = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=4,
        min_pose_detection_confidence=0.35,
        min_pose_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )

    candidates: list[dict[str, Any]] = []
    last_ts = -1
    with vision.PoseLandmarker.create_from_options(opts) as landmarker:
        for idx in range(0, len(frames), step):
            fr = cv2.resize(frames[idx], (rw, rh), interpolation=cv2.INTER_AREA) if sc < 1.0 else frames[idx]
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            ts_ms = int(round((idx * 1000.0) / max(1.0, fps)))
            if ts_ms <= last_ts:
                ts_ms = last_ts + 1
            last_ts = ts_ms

            res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)
            for person in res.pose_landmarks:
                pts = [PoseJoint(float(lm.x), float(lm.y), float(getattr(lm, "visibility", 1.0) or 1.0)) for lm in person]
                # Require substantial bowler foreground pose (not tiny background figure)
                if _person_bbox_height(pts) < 0.16:
                    continue
                side, elev = _highest_wrist_above_shoulder(pts)
                if elev >= 0.11:
                    w_lm = pts[LM[f"{side}_wrist"]]
                    candidates.append({
                        "frame": idx,
                        "time_sec": round(idx / fps, 2),
                        "arm": side,
                        "elev": float(elev),
                        "wrist_norm": (float(w_lm.x), float(w_lm.y)),
                    })

    if not candidates:
        return []

    # Non-maximum suppression across min_separation_sec windows
    candidates.sort(key=lambda c: c["elev"], reverse=True)
    selected: list[dict[str, Any]] = []
    for cand in candidates:
        if all(abs(cand["time_sec"] - s["time_sec"]) >= min_separation_sec for s in selected):
            selected.append(cand)
    selected.sort(key=lambda c: c["time_sec"])
    return selected


def _select_bowler_track_id(tracks: list[dict[str, Any]]) -> int | None:
    """Pick the single best bowler track across the whole shot (overhead arm + motion spread, ignoring umpires/edge noise)."""
    best_id = None
    best_score = -1e9
    for tid, tr in enumerate(tracks):
        items = tr["items"]
        if len(items) < 4:
            continue
        xs = [it[1] for it in items]
        ys = [it[2] for it in items]
        bhs = [it[3] for it in items]
        max_elev = max(it[4] for it in items)
        spread = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
        avg_bh = sum(bhs) / len(bhs)
        arm_score = max(0.0, max_elev) * 4.0
        motion_score = min(0.35, spread) * 1.2
        size_score = avg_bh * 0.25
        score = arm_score + motion_score + size_score
        if score > best_score:
            best_score = score
            best_id = tid
    return best_id


def _select_release_peak(
    candidates: list[tuple[int, float, tuple[float, float] | None, str]],
    fps: float,
    release_hint_frame: int | None,
) -> tuple[int, float, tuple[float, float] | None, str] | None:
    """Pick the true bowling-arm release peak, preferring the later overhead whip if a front-arm coil peaked just before."""
    elevated = [c for c in candidates if c[1] > 0.08]
    if not elevated:
        elevated = [c for c in candidates if c[1] > 0.06]
    if not elevated:
        return None

    if release_hint_frame is not None:
        near_hint = [c for c in elevated if abs(c[0] - release_hint_frame) <= int(round(0.48 * fps))]
        pool = near_hint or [c for c in elevated if abs(c[0] - release_hint_frame) <= int(round(0.95 * fps))] or elevated
    else:
        pool = elevated

    best_rel = max(pool, key=lambda c: c[1])
    # If the opposite arm peaks overhead 0.12s..0.55s AFTER an initial high front-arm coil,
    # the later overhead whip is the true bowling release arm (fixes right/left coil flips).
    min_dt = max(3, int(round(0.12 * fps)))
    max_dt = max(8, int(round(0.55 * fps)))
    later_opp = [
        c for c in elevated
        if c[3] != best_rel[3] and min_dt <= (c[0] - best_rel[0]) <= max_dt and c[1] >= max(0.11, best_rel[1] * 0.68)
    ]
    if later_opp:
        return max(later_opp, key=lambda c: c[1])
    return best_rel


def _finalize_pose_roles(
    poses_by_frame: dict[int, dict[str, list[PoseJoint]]],
    w: int,
    h: int,
    fps: float,
    release_hint_frame: int | None,
    tracker_mode: str,
) -> dict[str, Any]:
    """Compute bowler/batsman joint metrics, peak release frame, and bowling arm from resolved per-frame roles."""
    bowler_metrics_list: list[dict[str, Any]] = []
    batsman_metrics_list: list[dict[str, Any]] = []
    arm_votes: list[str] = []
    peak_release_candidates: list[tuple[int, float, tuple[float, float] | None, str]] = []

    for idx in sorted(poses_by_frame.keys()):
        frame_roles = poses_by_frame[idx]
        if "bowler" in frame_roles:
            b_pts = frame_roles["bowler"]
            side, elev = _highest_wrist_above_shoulder(b_pts)
            if elev > 0.05:
                arm_votes.append(side)
            w_idx = LM[f"{side}_wrist"]
            wrist_px = (b_pts[w_idx].x * w, b_pts[w_idx].y * h) if _vis(b_pts, w_idx) else None
            peak_release_candidates.append((idx, elev, wrist_px, side))
            b_elb = _joint_angle(b_pts, side, "shoulder", "elbow", "wrist", w, h)
            front_side = "left" if side == "right" else "right"
            b_knee = _joint_angle(b_pts, front_side, "hip", "knee", "ankle", w, h)
            b_trunk = _torso_tilt(b_pts, w, h)
            bowler_metrics_list.append({
                "frame": idx,
                "arm": side,
                "wrist_elev": elev,
                "elbow_angle": b_elb,
                "front_knee_angle": b_knee,
                "trunk_tilt": b_trunk,
                "wrist_px": wrist_px,
            })
        if "batsman" in frame_roles:
            bat_pts = frame_roles["batsman"]
            f_elb = _joint_angle(bat_pts, "left", "shoulder", "elbow", "wrist", w, h)
            b_elb = _joint_angle(bat_pts, "right", "shoulder", "elbow", "wrist", w, h)
            f_knee = _joint_angle(bat_pts, "left", "hip", "knee", "ankle", w, h)
            spine = _torso_tilt(bat_pts, w, h)
            batsman_metrics_list.append({
                "frame": idx,
                "front_elbow_angle": f_elb,
                "back_elbow_angle": b_elb,
                "front_knee_angle": f_knee,
                "spine_tilt": spine,
            })

    best_rel = _select_release_peak(peak_release_candidates, fps, release_hint_frame)
    pose_release_frame = best_rel[0] if best_rel else None
    pose_release_wrist = best_rel[2] if best_rel else None
    release_arm = best_rel[3] if best_rel else None

    detected_arm = release_arm if release_arm is not None else (
        max(("right", "left"), key=lambda s: arm_votes.count(s)) if arm_votes else "right"
    )
    bowler_summary = _summarize_pose_list(
        bowler_metrics_list,
        ["elbow_angle", "front_knee_angle", "trunk_tilt"],
        extra={
            "detected_frames": len(bowler_metrics_list),
            "detected_arm": detected_arm,
            "pose_release_frame": pose_release_frame,
            "pose_release_wrist": pose_release_wrist,
            "tracker_mode": tracker_mode,
        },
    )
    batsman_summary = _summarize_pose_list(
        batsman_metrics_list,
        ["front_elbow_angle", "back_elbow_angle", "front_knee_angle", "spine_tilt"],
        extra={"detected_frames": len(batsman_metrics_list)},
    )
    return {
        "poses_by_frame": poses_by_frame,
        "bowler": bowler_summary,
        "batsman": batsman_summary,
        "detected_arm": detected_arm,
        "pose_release_frame": pose_release_frame,
        "pose_release_wrist": pose_release_wrist,
        "tracker_mode": tracker_mode,
    }


def analyze_poses_in_frames(
    frames: list[np.ndarray],
    fps: float,
    model_path: Path,
    release_hint_frame: int | None = None,
) -> dict[str, Any]:
    """Run YOLOv8 + ByteTrack + cropped single-person MediaPipe Pose (with full-frame fallback)."""
    if not frames or not model_path.exists():
        return {"poses_by_frame": {}, "bowler": {}, "batsman": {}, "detected_arm": "right"}

    h, w = frames[0].shape[:2]

    # Primary high-accuracy path: YOLOv8 + ByteTrack for bowler; run zoomed Stage-B ROI whenever batsman wasn't set
    is_portrait = h > w
    roi_x0 = int(round((0.39 if not is_portrait else 0.24) * w))
    roi_x1 = int(round((0.61 if not is_portrait else 0.76) * w))
    roi_y0 = int(round((0.25 if not is_portrait else 0.16) * h))
    roi_y1 = int(round((0.54 if not is_portrait else 0.48) * h))
    roi_w = max(16, roi_x1 - roi_x0)
    roi_h = max(16, roi_y1 - roi_y0)

    try:
        from .person_tracker import is_yolo_available, run_yolo_bytetrack_pose

        if is_yolo_available():
            yt = run_yolo_bytetrack_pose(frames, fps, model_path, PoseJoint, _highest_wrist_above_shoulder)
            if yt.get("ok"):
                poses_by_frame_yt: dict[int, dict[str, list[PoseJoint]]] = {}
                for f_idx, pts in (yt.get("bowler_poses") or {}).items():
                    poses_by_frame_yt.setdefault(f_idx, {})["bowler"] = pts
                bat_poses_yt = yt.get("batsman_poses") or {}
                for f_idx, pts in bat_poses_yt.items():
                    poses_by_frame_yt.setdefault(f_idx, {})["batsman"] = pts

                # If far-crease batsman wasn't tracked via YOLO (too compact/small), use proven 384x384 Stage-B ROI in VIDEO mode
                if not bat_poses_yt:
                    opts_bat_roi = vision.PoseLandmarkerOptions(
                        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                        running_mode=vision.RunningMode.VIDEO,
                        num_poses=2,
                        min_pose_detection_confidence=0.18,
                        min_pose_presence_confidence=0.18,
                        min_tracking_confidence=0.18,
                    )
                    bowler_boxes = yt.get("bowler_boxes_by_frame") or {}
                    last_roi_ts = -1
                    with vision.PoseLandmarker.create_from_options(opts_bat_roi) as lm_bat_roi:
                        for f_idx, fr in enumerate(frames):
                            crop = cv2.resize(fr[roi_y0:roi_y1, roi_x0:roi_x1], (384, 384), interpolation=cv2.INTER_CUBIC)
                            rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                            ts_b = max(last_roi_ts + 1, int(round((f_idx * 1000.0) / max(1.0, fps))))
                            last_roi_ts = ts_b
                            res_bat = lm_bat_roi.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_crop), ts_b)
                            b_box = bowler_boxes.get(f_idx)
                            best_bat = None
                            best_vis = -1
                            for bat_person in res_bat.pose_landmarks:
                                mapped_bat = [
                                    PoseJoint(
                                        x=(roi_x0 + float(lm.x) * roi_w) / float(w),
                                        y=(roi_y0 + float(lm.y) * roi_h) / float(h),
                                        visibility=float(getattr(lm, "visibility", 1.0) or 1.0),
                                    )
                                    for lm in bat_person
                                ]
                                t_h = _person_bbox_height(mapped_bat)
                                t_w = _person_bbox_width(mapped_bat)
                                tx_c, ty_c = _person_center(mapped_bat)
                                if not (0.04 <= t_h <= 0.22 and t_w >= 0.018 and 0.36 <= tx_c <= 0.64 and 0.16 <= ty_c <= 0.56):
                                    continue
                                if b_box is not None and (b_box[2] - b_box[0]) < 0.6 and (b_box[3] - b_box[1]) > 0.22:
                                    if (b_box[0] - 0.03) <= tx_c <= (b_box[2] + 0.03) and (b_box[1] - 0.03) <= ty_c <= (b_box[3] + 0.03):
                                        continue
                                vs = sum(1 for p in mapped_bat if p.visibility >= MIN_VIS)
                                if vs > best_vis:
                                    best_vis = vs
                                    best_bat = mapped_bat
                            if best_bat is not None:
                                poses_by_frame_yt.setdefault(f_idx, {})["batsman"] = best_bat

                if poses_by_frame_yt:
                    out_yt = _finalize_pose_roles(
                        poses_by_frame_yt, w, h, fps, release_hint_frame, yt.get("mode", "yolov8_bytetrack_cropped_mp")
                    )
                    out_yt["person_boxes_by_frame"] = yt.get("person_boxes_by_frame", {})
                    return out_yt
    except Exception:
        pass

    opts_full = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=4,
        min_pose_detection_confidence=0.35,
        min_pose_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )
    opts_bat = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=2,
        min_pose_detection_confidence=0.20,
    )

    poses_by_frame: dict[int, dict[str, list[PoseJoint]]] = {}
    bowler_metrics_list: list[dict[str, Any]] = []
    batsman_metrics_list: list[dict[str, Any]] = []
    arm_votes: list[str] = []
    last_bowler_box: tuple[float, float, float, float] | None = None
    last_bowler_idx = -999
    peak_release_candidates: list[tuple[int, float, tuple[float, float] | None, str]] = []

    max_pose_dim = 640
    last_ts_ms = -1
    # Pass 1: collect all full-frame detections and build persistent foreground tracks
    all_detections_by_frame: dict[int, list[list[PoseJoint]]] = {}
    fg_tracks: list[dict[str, Any]] = []
    bowler_by_frame: dict[int, list[PoseJoint]] = {}

    with vision.PoseLandmarker.create_from_options(opts_full) as lm_full, \
         vision.PoseLandmarker.create_from_options(opts_bat) as lm_bat:
        for idx, frame in enumerate(frames):
            ts_ms = int(round((idx * 1000.0) / max(1.0, fps)))
            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms

            if max(h, w) > max_pose_dim:
                sc = max_pose_dim / float(max(h, w))
                pose_frame = cv2.resize(frame, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
            else:
                pose_frame = frame

            rgb_full = cv2.cvtColor(pose_frame, cv2.COLOR_BGR2RGB)
            res_full = lm_full.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_full), ts_ms)

            detected_people: list[list[PoseJoint]] = [
                [
                    PoseJoint(float(lm.x), float(lm.y), float(getattr(lm, "visibility", 1.0) or 1.0))
                    for lm in person
                ]
                for person in res_full.pose_landmarks
            ]
            if not detected_people:
                continue
            all_detections_by_frame[idx] = detected_people

            for p in detected_people:
                cx, cy = _person_center(p)
                bh = _person_bbox_height(p)
                # Filter out degenerate bottom/side frame-edge artifacts
                if cy > 0.88 and bh < 0.16:
                    continue
                if cx < 0.04 or cx > 0.96:
                    continue
                if not (bh >= 0.16 or cy >= 0.45):
                    continue
                _side, elev = _highest_wrist_above_shoulder(p)
                best_t, best_d = None, 0.15
                for tr in fg_tracks:
                    if idx - tr["last_f"] <= 15:
                        d = math.hypot(cx - tr["last_c"][0], cy - tr["last_c"][1])
                        if d < best_d:
                            best_d, best_t = d, tr
                if best_t is None:
                    best_t = {"items": [], "by_frame": {}, "last_f": idx, "last_c": (cx, cy)}
                    fg_tracks.append(best_t)
                best_t["items"].append((idx, cx, cy, bh, elev))
                best_t["by_frame"][idx] = p
                best_t["last_f"] = idx
                best_t["last_c"] = (cx, cy)

        # Pick the single winning bowler track across the whole delivery
        win_tid = _select_bowler_track_id(fg_tracks)
        if win_tid is not None:
            bowler_by_frame = fg_tracks[win_tid]["by_frame"]

        # Pass 2: assign bowler from winning track + batsman from far-crease candidates / zoomed ROI
        for idx, frame in enumerate(frames):
            frame_roles: dict[str, list[PoseJoint]] = {}
            if idx in bowler_by_frame:
                frame_roles["bowler"] = bowler_by_frame[idx]
            for other in all_detections_by_frame.get(idx, []):
                if other is frame_roles.get("bowler"):
                    continue
                if _is_far_crease_candidate(other) and "batsman" not in frame_roles:
                    frame_roles["batsman"] = other
                    break

            # Stage B: Zoomed far-crease crop (RunningMode.IMAGE) for batsman whenever full-frame missed
            if "batsman" not in frame_roles:
                crop = cv2.resize(frame[roi_y0:roi_y1, roi_x0:roi_x1], (384, 384), interpolation=cv2.INTER_CUBIC)
                rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                res_bat = lm_bat.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_crop))
                bowler_pts = frame_roles.get("bowler")
                b_box = None
                b_h = 0.0
                if bowler_pts:
                    b_xs = [p.x for p in bowler_pts if p.visibility >= MIN_VIS]
                    b_ys = [p.y for p in bowler_pts if p.visibility >= MIN_VIS]
                    if b_xs and b_ys:
                        b_box = (min(b_xs) - 0.03, min(b_ys) - 0.03, max(b_xs) + 0.03, max(b_ys) + 0.03)
                        b_h = _person_bbox_height(bowler_pts)
                        if b_h > 0.22:
                            last_bowler_box = b_box
                            last_bowler_idx = idx
                elif last_bowler_box is not None and (idx - last_bowler_idx) <= 25:
                    b_box = last_bowler_box
                    b_h = 0.35

                best_bat = None
                best_bat_score = -1.0
                for bat_person in res_bat.pose_landmarks:
                    mapped_bat = [
                        PoseJoint(
                            x=(roi_x0 + float(lm.x) * roi_w) / float(w),
                            y=(roi_y0 + float(lm.y) * roi_h) / float(h),
                            visibility=float(getattr(lm, "visibility", 1.0) or 1.0),
                        )
                        for lm in bat_person
                    ]
                    t_h = _person_bbox_height(mapped_bat)
                    t_w = _person_bbox_width(mapped_bat)
                    tx_c, ty_c = _person_center(mapped_bat)
                    # Far-crease batsman is compact (<= 22% of frame height) and centered in pitch corridor
                    if not (0.04 <= t_h <= 0.22 and t_w >= 0.018 and 0.36 <= tx_c <= 0.64 and 0.16 <= ty_c <= 0.56):
                        continue
                    if b_box is not None and b_h > 0.22:
                        if b_box[0] <= tx_c <= b_box[2] and b_box[1] <= ty_c <= b_box[3]:
                            continue
                    vis_score = sum(1 for p in mapped_bat if p.visibility >= MIN_VIS)
                    if vis_score > best_bat_score:
                        best_bat_score = vis_score
                        best_bat = mapped_bat

                if best_bat is not None:
                    frame_roles["batsman"] = best_bat

            if not frame_roles:
                continue
            poses_by_frame[idx] = frame_roles

            if "bowler" in frame_roles:
                b_pts = frame_roles["bowler"]
                side, elev = _highest_wrist_above_shoulder(b_pts)
                if elev > 0.05:
                    arm_votes.append(side)
                w_idx = LM[f"{side}_wrist"]
                wrist_px = (b_pts[w_idx].x * w, b_pts[w_idx].y * h) if _vis(b_pts, w_idx) else None
                peak_release_candidates.append((idx, elev, wrist_px, side))

                b_elb = _joint_angle(b_pts, side, "shoulder", "elbow", "wrist", w, h)
                front_side = "left" if side == "right" else "right"
                b_knee = _joint_angle(b_pts, front_side, "hip", "knee", "ankle", w, h)
                b_trunk = _torso_tilt(b_pts, w, h)
                bowler_metrics_list.append({
                    "frame": idx,
                    "arm": side,
                    "wrist_elev": elev,
                    "elbow_angle": b_elb,
                    "front_knee_angle": b_knee,
                    "trunk_tilt": b_trunk,
                    "wrist_px": wrist_px,
                })

            if "batsman" in frame_roles:
                bat_pts = frame_roles["batsman"]
                f_elb = _joint_angle(bat_pts, "left", "shoulder", "elbow", "wrist", w, h)
                b_elb = _joint_angle(bat_pts, "right", "shoulder", "elbow", "wrist", w, h)
                f_knee = _joint_angle(bat_pts, "left", "hip", "knee", "ankle", w, h)
                spine = _torso_tilt(bat_pts, w, h)
                batsman_metrics_list.append({
                    "frame": idx,
                    "front_elbow_angle": f_elb,
                    "back_elbow_angle": b_elb,
                    "front_knee_angle": f_knee,
                    "spine_tilt": spine,
                })

    # Estimate pose release frame from peak wrist elevation
    pose_release_frame = None
    pose_release_wrist = None
    release_arm = None
    elevated = [c for c in peak_release_candidates if c[1] > 0.06]
    if elevated:
        if release_hint_frame is not None:
            near_hint = [c for c in elevated if abs(c[0] - release_hint_frame) <= int(round(0.48 * fps))]
            pool = near_hint or [c for c in elevated if abs(c[0] - release_hint_frame) <= int(round(0.95 * fps))] or elevated
        else:
            pool = elevated
        best_rel = max(pool, key=lambda c: c[1])
        pose_release_frame = best_rel[0]
        pose_release_wrist = best_rel[2]
        # Classify bowling arm directly from the raised arm at peak release (not front-arm run-up frames)
        release_arm = best_rel[3]

    detected_arm = release_arm if release_arm is not None else (
        max(("right", "left"), key=lambda s: arm_votes.count(s)) if arm_votes else "right"
    )

    bowler_summary = _summarize_pose_list(
        bowler_metrics_list,
        ["elbow_angle", "front_knee_angle", "trunk_tilt"],
        extra={
            "detected_frames": len(bowler_metrics_list),
            "detected_arm": detected_arm,
            "pose_release_frame": pose_release_frame,
            "pose_release_wrist": pose_release_wrist,
        },
    )
    batsman_summary = _summarize_pose_list(
        batsman_metrics_list,
        ["front_elbow_angle", "back_elbow_angle", "front_knee_angle", "spine_tilt"],
        extra={"detected_frames": len(batsman_metrics_list)},
    )

    return {
        "poses_by_frame": poses_by_frame,
        "bowler": bowler_summary,
        "batsman": batsman_summary,
        "detected_arm": detected_arm,
        "pose_release_frame": pose_release_frame,
        "pose_release_wrist": pose_release_wrist,
    }


def _joint_angle(
    pts: list[PoseJoint], side: str, a: str, b: str, c: str, w: int, h: int
) -> float | None:
    ia, ib, ic = LM[f"{side}_{a}"], LM[f"{side}_{b}"], LM[f"{side}_{c}"]
    if not _vis(pts, ia, ib, ic):
        return None
    return _angle(_px(pts[ia], w, h), _px(pts[ib], w, h), _px(pts[ic], w, h))


def _torso_tilt(pts: list[PoseJoint], w: int, h: int) -> float | None:
    if not _vis(pts, LM["left_shoulder"], LM["right_shoulder"], LM["left_hip"], LM["right_hip"]):
        return None
    ls, rs = _px(pts[LM["left_shoulder"]], w, h), _px(pts[LM["right_shoulder"]], w, h)
    lh, rh = _px(pts[LM["left_hip"]], w, h), _px(pts[LM["right_hip"]], w, h)
    ms = ((ls[0] + rs[0]) / 2.0, (ls[1] + rs[1]) / 2.0)
    mh = ((lh[0] + rh[0]) / 2.0, (lh[1] + rh[1]) / 2.0)
    return _vert_tilt(mh, ms)


def _summarize_pose_list(
    records: list[dict[str, Any]], keys: list[str], extra: dict[str, Any]
) -> dict[str, Any]:
    summary: dict[str, Any] = dict(extra)
    for k in keys:
        vals = [r[k] for r in records if r.get(k) is not None]
        if vals:
            summary[k] = {
                "min": round(min(vals), 1),
                "avg": round(sum(vals) / len(vals), 1),
                "max": round(max(vals), 1),
            }
        else:
            summary[k] = {"min": None, "avg": None, "max": None}
    return summary


def draw_poses_on_frame(
    frame: np.ndarray,
    frame_roles: dict[str, list[PoseJoint]] | None,
) -> None:
    """Draw compact pose skeletons for bowler (green) and batsman (amber) onto frame in-place."""
    if not frame_roles:
        return
    h, w = frame.shape[:2]
    role_colors = {
        "bowler": (80, 240, 130),   # BGR green
        "batsman": (0, 200, 255),   # BGR amber-gold
    }
    for role, pts in frame_roles.items():
        col = role_colors.get(role, (220, 220, 220))
        for a, b in POSE_CONNECTIONS:
            if _vis(pts, a, b):
                cv2.line(frame, _px(pts[a], w, h), _px(pts[b], w, h), col, 2, cv2.LINE_AA)
        for idx in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
            if _vis(pts, idx):
                p = _px(pts[idx], w, h)
                cv2.circle(frame, p, 3, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, p, 3, col, 1, cv2.LINE_AA)
        if _vis(pts, LM["left_shoulder"], LM["right_shoulder"]):
            ls = _px(pts[LM["left_shoulder"]], w, h)
            rs = _px(pts[LM["right_shoulder"]], w, h)
            tx = max(6, min(w - 90, int((ls[0] + rs[0]) / 2) - 24))
            ty = max(18, min(ls[1], rs[1]) - 16)
            cv2.putText(frame, role.upper(), (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)

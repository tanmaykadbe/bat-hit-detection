from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np

from .audio_contact import detect_bat_contact_audio
from .physics_3d import calibrate_pitch_pnp, calibrate_stumps_pnp, fit_3d_gravity_trajectory
from .pose_biomechanics import analyze_poses_in_frames, detect_release_peaks_by_pose, draw_poses_on_frame
from .vision_classifier import classify_delivery_scene, classify_video_sport


class LocalCricketEngine:

    def __init__(self, model_path: Path):
        self.model_path = Path(model_path)
        self.ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        self.last_detection_meta: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Active Content ROI (strips black letterbox/pillarbox bars)
    # ------------------------------------------------------------------
    @staticmethod
    def _detect_active_content_roi(frames: list[np.ndarray]) -> tuple[int, int, int, int]:
        if not frames:
            return 0, 0, 0, 0
        h, w = frames[0].shape[:2]
        sample = frames[:: max(1, len(frames) // 10)][:10]
        acc = np.zeros((h, w), dtype=np.float32)
        for f in sample:
            acc += np.max(f, axis=2).astype(np.float32)
        acc /= float(len(sample))

        col_m = np.mean(acc, axis=0)
        row_m = np.mean(acc, axis=1)
        x_act = np.where(col_m > 12.0)[0]
        y_act = np.where(row_m > 12.0)[0]
        if len(x_act) == 0 or len(y_act) == 0:
            return 0, 0, w, h

        x0, x1 = int(x_act[0]), int(x_act[-1]) + 1
        y0, y1 = int(y_act[0]), int(y_act[-1]) + 1
        if (x1 - x0) < 0.30 * w or (y1 - y0) < 0.30 * h:
            return 0, 0, w, h
        if x0 < 12 and (w - x1) < 12 and y0 < 12 and (h - y1) < 12:
            return 0, 0, w, h
        return x0, y0, x1, y1

    # ------------------------------------------------------------------
    # Scene Cut & Action Peak Detection (OpenCV)
    # ------------------------------------------------------------------
    @staticmethod
    def _detect_scene_cuts_and_action_peaks(
        video_path: str, fps: float, total_frames: int
    ) -> tuple[list[float], dict[tuple[float, float], float], list[float]]:
        duration = total_frames / fps if fps > 0 else 0.0
        if total_frames < int(fps * 2) or duration <= 0:
            return [0.0, round(duration, 2)], {}, []

        step = 2 if fps >= 45.0 else 1
        eff_fps = fps / float(step)
        cap = cv2.VideoCapture(video_path)
        small_frames: list[np.ndarray] = []
        frame_idx = 0
        while True:
            if frame_idx % step == 0:
                ret, frame = cap.read()
                if not ret:
                    break
                small_frames.append(cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY))
            else:
                if not cap.grab():
                    break
            frame_idx += 1
        cap.release()

        n = len(small_frames)
        if n < 15:
            return [0.0, round(duration, 2)], {}, []

        diffs = np.zeros(n, dtype=np.float32)
        corr_motion = np.zeros(n, dtype=np.float32)
        for i in range(1, n):
            d_full = cv2.absdiff(small_frames[i], small_frames[i - 1])
            full_d = float(np.mean(d_full))
            center_d = float(np.mean(d_full[:, 48:112]))
            diffs[i] = max(full_d, center_d)
            base_m = float(np.percentile(d_full, 50))
            cd_sub = d_full[8:64, 44:116]
            corr_motion[i] = max(0.0, float(np.percentile(cd_sub, 94)) - base_m)

        w_rad = max(6, int(round(0.35 * eff_fps)))
        p_step = max(2, int(round(0.06 * eff_fps)))
        raw_candidates: list[tuple[int, float, float, float]] = []
        for i in range(p_step * 2, n - p_step * 2):
            d = float(diffs[i])
            if d < 8.5:
                continue
            win = np.concatenate([diffs[max(1, i - w_rad) : i - 1], diffs[i + 2 : min(n, i + w_rad + 1)]])
            win_nz = win[win > 0.2]
            loc_p90 = float(np.percentile(win_nz, 90)) if len(win_nz) > 0 else 1.0
            loc_med = float(np.median(win_nz)) if len(win_nz) > 0 else 1.0
            ratio_p90 = d / max(loc_p90, 1.2)
            ratio_med = d / max(loc_med, 1.5)

            f_plus = small_frames[min(n - 1, i + p_step)]
            f_minus = small_frames[max(0, i - p_step)]
            persist = max(
                float(np.mean(cv2.absdiff(f_plus, f_minus))),
                float(np.mean(cv2.absdiff(f_plus[:, 48:112], f_minus[:, 48:112]))),
            )
            f_m2 = small_frames[max(0, i - 2 * p_step)]
            f_p2 = small_frames[min(n - 1, i + 2 * p_step)]
            pre_step = max(
                float(np.mean(cv2.absdiff(f_minus, f_m2))),
                float(np.mean(cv2.absdiff(f_minus[:, 48:112], f_m2[:, 48:112]))),
            )
            post_step = max(
                float(np.mean(cv2.absdiff(f_p2, f_plus))),
                float(np.mean(cv2.absdiff(f_p2[:, 48:112], f_plus[:, 48:112]))),
            )
            surr_step = max(pre_step, post_step, 1.5)
            persist_ratio = persist / surr_step

            cond_p90 = ratio_p90 >= 3.0 and persist >= 13.0 and persist_ratio >= 2.0
            cond_med = d >= 18.0 and ratio_med >= 2.7 and persist >= 19.0 and persist_ratio >= 1.65
            if (cond_p90 or cond_med) and d >= float(np.max(diffs[max(1, i - 2) : min(n, i + 3)])):
                # Reject mid-delivery false cuts when tone histogram stays consistent and motion was already active
                h_prev = cv2.calcHist([f_minus], [0], None, [32], [0, 256])
                h_next = cv2.calcHist([f_plus], [0], None, [32], [0, 256])
                cv2.normalize(h_prev, h_prev)
                cv2.normalize(h_next, h_next)
                hist_corr = float(cv2.compareHist(h_prev, h_next, cv2.HISTCMP_CORREL))
                if hist_corr >= 0.88 and pre_step >= 5.0:
                    continue
                raw_candidates.append((i, d, max(ratio_p90, ratio_med), persist_ratio))

        min_gap_s = 1.15 if duration <= 55.0 else 3.0
        min_gap_frames = int(round(min_gap_s * eff_fps))
        filtered: list[tuple[int, float, float, float]] = []
        for cand in raw_candidates:
            if not filtered or (cand[0] - filtered[-1][0]) >= min_gap_frames:
                filtered.append(cand)
            elif (cand[2] * cand[3]) > (filtered[-1][2] * filtered[-1][3]):
                filtered[-1] = cand

        min_edge = 1.1 if duration <= 55.0 else 1.8
        cuts = [0.0]
        for idx_f, _, _, _ in filtered:
            t_cut = round((idx_f * step) / fps, 2)
            if t_cut >= min_edge and (duration - t_cut) >= min_edge:
                cuts.append(t_cut)
        cuts.append(round(duration, 2))

        w_act = max(3, int(round(0.28 * eff_fps)))
        smooth_m = np.convolve(corr_motion, np.ones(w_act, dtype=np.float32) / float(w_act), mode="same")
        clip_action_peaks: dict[tuple[float, float], float] = {}
        all_peaks: list[float] = []

        for ci in range(len(cuts) - 1):
            cs, ce = cuts[ci], cuts[ci + 1]
            dur_c = ce - cs
            if dur_c < 0.8:
                continue
            pad_s = min(0.55, 0.10 * dur_c)
            pad_e = max(0.45, 0.12 * dur_c) if dur_c >= 4.0 else min(0.30, 0.12 * dur_c)
            i0 = max(1, int(round((cs + pad_s) * eff_fps)))
            i1 = min(n - 2, int(round((ce - pad_e) * eff_fps)))
            if i1 <= i0:
                i0 = max(1, int(round(cs * eff_fps)) + 1)
                i1 = min(n - 2, int(round(ce * eff_fps)) - 1)
            seg = smooth_m[i0 : i1 + 1]
            if len(seg) > 0:
                pk_idx = i0 + int(np.argmax(seg))
                pk_t = (pk_idx * step) / fps
                sug_rel = round(max(cs + 0.18, min(ce - 0.45, pk_t - 0.30)), 2)
                clip_action_peaks[(cs, ce)] = sug_rel

                # If a single continuous clip is long (>= 5.5s), find distinct local motion peaks (>= 2.5s apart)
                if dur_c >= 5.5:
                    med_m = float(np.median(seg))
                    p80_m = float(np.percentile(seg, 80))
                    thresh_m = max(med_m * 1.45, p80_m * 0.85, 2.5)
                    min_sep_f = max(1, int(round(2.5 * eff_fps)))
                    local_pks: list[int] = []
                    for j in range(i0 + 2, i1 - 1):
                        if smooth_m[j] >= thresh_m and smooth_m[j] == float(np.max(smooth_m[j - 4 : j + 5])):
                            if not local_pks or (j - local_pks[-1]) >= min_sep_f:
                                local_pks.append(j)
                            elif smooth_m[j] > smooth_m[local_pks[-1]]:
                                local_pks[-1] = j
                    for lp in local_pks:
                        all_peaks.append(round(max(cs + 0.2, min(ce - 0.5, (lp * step) / fps - 0.30)), 2))
                else:
                    all_peaks.append(sug_rel)

        return cuts, clip_action_peaks, all_peaks

    # ------------------------------------------------------------------
    # Stage 1: Free Sport Gate & Release-to-End Shot Segregation
    # ------------------------------------------------------------------
    def _ffmpeg_trim(self, src_path: str, dst_path: Path, start_s: float, dur_s: float) -> bool:
        base_cmd = [
            self.ffmpeg_exe,
            "-y",
            "-loglevel", "error",
            "-ss", f"{start_s:.3f}",
            "-t", f"{dur_s:.3f}",
            "-i", src_path,
            "-vf", "scale='min(720,iw)':-2",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
        ]
        # Preserve audio for bat-contact transient detection; fall back to -an if needed
        for audio_flags in (["-c:a", "aac", "-b:a", "96k"], ["-an"]):
            try:
                subprocess.run(
                    [*base_cmd, *audio_flags, str(dst_path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True,
                    timeout=45,
                )
                if dst_path.exists() and dst_path.stat().st_size > 500:
                    return True
            except Exception:
                continue
        return False

    def detect_and_segregate_shots(self, video_path: str, output_dir: Path) -> list[dict[str, Any]]:
        """Verify sports video locally, segregate deliveries from release to end, and trim MP4 clips."""
        video_path = str(Path(video_path).resolve())
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(exist_ok=True, parents=True)

        # 1.OpenCLIP Sport Gate
        sport_meta = classify_video_sport(video_path)
        self.last_detection_meta = sport_meta
        if not sport_meta["is_sports_video"]:
            raise ValueError(
                f"Only sports videos are allowed. ({sport_meta['video_summary']})"
            )
        if not sport_meta["is_cricket_video"]:
            return []

        # 2. Read metadata & detect scene cuts + motion peaks
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if fps <= 1.0 or fps > 240.0:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = total_frames / fps if fps > 0 and total_frames > 0 else 5.0
        cap.release()

        cuts, clip_action_peaks, multi_peaks = self._detect_scene_cuts_and_action_peaks(video_path, fps, total_frames)
        scene_clips = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if (cuts[i + 1] - cuts[i]) >= 1.2]

        # Build candidate intervals (each corresponds to one delivery)
        candidate_windows: list[tuple[float, float, float, dict[str, Any] | None]] = []
        if len(scene_clips) >= 2:
            for cs, ce in scene_clips:
                # Only sub-split a long continuous scene if genuine bowler overhead releases exist inside it
                if (ce - cs) >= 6.0:
                    cap_sub = cv2.VideoCapture(video_path)
                    f_cs = max(0, int(round(cs * fps)))
                    f_ce = min(total_frames, int(round(ce * fps)))
                    cap_sub.set(cv2.CAP_PROP_POS_FRAMES, f_cs)
                    sub_small: list[np.ndarray] = []
                    for _ in range(max(0, f_ce - f_cs)):
                        ret_s, fr_s = cap_sub.read()
                        if not ret_s:
                            break
                        fh_s, fw_s = fr_s.shape[:2]
                        if max(fh_s, fw_s) > 480:
                            sc_s = 480.0 / float(max(fh_s, fw_s))
                            fr_s = cv2.resize(
                                fr_s, (int(round(fw_s * sc_s)) & ~1, int(round(fh_s * sc_s)) & ~1), interpolation=cv2.INTER_AREA
                            )
                        sub_small.append(fr_s)
                    cap_sub.release()
                    sub_pose_pks = detect_release_peaks_by_pose(sub_small, fps, self.model_path, min_separation_sec=2.5)
                    if len(sub_pose_pks) >= 2:
                        for k, pk_info in enumerate(sub_pose_pks):
                            pk_t = round(cs + float(pk_info["time_sec"]), 2)
                            w0 = cs if k == 0 else round(max(cs, 0.5 * ((cs + sub_pose_pks[k - 1]["time_sec"]) + pk_t)), 2)
                            w1 = ce if k + 1 == len(sub_pose_pks) else round(min(ce, 0.5 * (pk_t + (cs + sub_pose_pks[k + 1]["time_sec"]))), 2)
                            candidate_windows.append((w0, w1, pk_t, pk_info))
                        continue
                    elif len(sub_pose_pks) == 1:
                        pk_t = round(cs + float(sub_pose_pks[0]["time_sec"]), 2)
                        candidate_windows.append((cs, ce, pk_t, sub_pose_pks[0]))
                        continue
                pk = clip_action_peaks.get((cs, ce), round(cs + 0.32 * (ce - cs), 2))
                candidate_windows.append((cs, ce, pk, None))
        else:
            # Continuous clip: prefer MediaPipe Pose overhead release peaks over generic walk-back motion
            cap_pose = cv2.VideoCapture(video_path)
            all_small: list[np.ndarray] = []
            while True:
                ret, fr = cap_pose.read()
                if not ret:
                    break
                fh, fw = fr.shape[:2]
                if max(fh, fw) > 480:
                    sc = 480.0 / float(max(fh, fw))
                    fr = cv2.resize(fr, (int(round(fw * sc)) & ~1, int(round(fh * sc)) & ~1), interpolation=cv2.INTER_AREA)
                all_small.append(fr)
            cap_pose.release()

            pose_peaks = detect_release_peaks_by_pose(all_small, fps, self.model_path, min_separation_sec=2.0)
            if pose_peaks:
                for k, pk_info in enumerate(pose_peaks):
                    pk_t = float(pk_info["time_sec"])
                    w_prev = 0.0 if k == 0 else round(0.5 * (pose_peaks[k - 1]["time_sec"] + pk_t), 2)
                    w_next = duration if k + 1 == len(pose_peaks) else round(0.5 * (pk_t + pose_peaks[k + 1]["time_sec"]), 2)
                    w0 = round(max(w_prev, pk_t - 1.25), 2)
                    w1 = round(min(w_next, pk_t + 1.50), 2)
                    candidate_windows.append((w0, w1, pk_t, pk_info))
            elif len(multi_peaks) >= 2:
                for k, pk in enumerate(multi_peaks):
                    w0 = 0.0 if k == 0 else round(0.5 * (multi_peaks[k - 1] + pk), 2)
                    w1 = duration if k + 1 == len(multi_peaks) else round(0.5 * (pk + multi_peaks[k + 1]), 2)
                    candidate_windows.append((w0, w1, pk, None))
            else:
                pk = clip_action_peaks.get((cuts[0], cuts[-1]), round(min(duration * 0.35, max(0.3, duration - 1.0)), 2))
                candidate_windows.append((0.0, duration, pk, None))

        # 3. Refine release/bounce/end inside each window using CV tracker + Pose release detector
        segregated_shots: list[dict[str, Any]] = []
        cap_r = cv2.VideoCapture(video_path)
        try:
            for idx, (w_start, w_end, pk_hint, pose_hint) in enumerate(candidate_windows):
                f0 = max(0, int(round(w_start * fps)))
                f1 = min(max(1, total_frames), int(round(w_end * fps)))
                if f1 - f0 < 8:
                    continue

                cap_r.set(cv2.CAP_PROP_POS_FRAMES, f0)
                win_frames: list[np.ndarray] = []
                for _ in range(f1 - f0):
                    ret, fr = cap_r.read()
                    if not ret:
                        break
                    fh, fw = fr.shape[:2]
                    if max(fh, fw) > 720:
                        sc = 720.0 / float(max(fh, fw))
                        fr = cv2.resize(fr, (int(round(fw * sc)) & ~1, int(round(fh * sc)) & ~1), interpolation=cv2.INTER_AREA)
                    win_frames.append(fr)
                if len(win_frames) < 8:
                    continue

                ax0, ay0, ax1, ay1 = self._detect_active_content_roi(win_frames)
                has_roi_crop = ax0 > 0 or ay0 > 0 or ax1 < win_frames[0].shape[1] or ay1 < win_frames[0].shape[0]
                work = [f[ay0:ay1, ax0:ax1] for f in win_frames] if has_roi_crop else win_frames
                wh_work, ww_work = work[0].shape[:2]

                rel_hint_local = max(0.20, pk_hint - w_start)
                pose_rel_f_local = int(round(rel_hint_local * fps)) if pose_hint else None
                pose_wrist_local = None
                if pose_hint and pose_hint.get("wrist_norm"):
                    wnx, wny = pose_hint["wrist_norm"]
                    px_f = wnx * win_frames[0].shape[1] - (ax0 if has_roi_crop else 0)
                    py_f = wny * win_frames[0].shape[0] - (ay0 if has_roi_crop else 0)
                    if 0 <= px_f <= ww_work and 0 <= py_f <= wh_work:
                        pose_wrist_local = (px_f, py_f)

                cv_traj, f_rel_cv, f_bnc_cv, f_end_cv, cv_dets, _ = self._extract_ball_trajectory_cv(
                    frames=work,
                    fps=fps,
                    rel_release_sec=rel_hint_local,
                    rel_end_sec=min((len(win_frames) - 2) / fps, rel_hint_local + 0.90),
                    has_bounce=True,
                    pose_release_frame=pose_rel_f_local,
                    pose_release_wrist=pose_wrist_local,
                    enable_yolo_ball=False,
                )

                if f_rel_cv is not None and f_end_cv is not None:
                    rel_sec = round(w_start + f_rel_cv / fps, 2)
                    bnc_sec = round(w_start + f_bnc_cv / fps, 2) if f_bnc_cv is not None else None
                    end_sec = round(w_start + f_end_cv / fps, 2)
                    conf = round(min(0.96, 0.72 + 0.02 * len(cv_dets)), 2)
                    is_est = len(cv_dets) < 5
                elif pose_hint is not None:
                    rel_sec = round(pk_hint, 2)
                    bnc_sec = round(min(w_end - 0.25, rel_sec + 0.40), 2)
                    end_sec = round(min(w_end - 0.05, rel_sec + 0.65), 2)
                    conf = 0.80
                    is_est = True
                else:
                    # Fast Pose release wrist peak around pk_hint (~1.4s window at 10fps)
                    sub_step = max(1, int(round(fps / 10.0)))
                    win_lo = max(0, int(round((rel_hint_local - 0.6) * fps)))
                    win_hi = min(len(work), int(round((rel_hint_local + 0.8) * fps)))
                    pose_slice = work[win_lo:win_hi:sub_step] or work[::sub_step]
                    pose_scan = analyze_poses_in_frames(pose_slice, fps / sub_step, self.model_path)
                    p_rel_sub = pose_scan.get("pose_release_frame")
                    if p_rel_sub is not None:
                        rel_local = (win_lo + p_rel_sub * sub_step) / fps
                    else:
                        rel_local = rel_hint_local
                    rel_sec = round(max(w_start + 0.1, min(w_end - 0.55, w_start + rel_local)), 2)
                    bnc_sec = round(min(w_end - 0.25, rel_sec + 0.42), 2)
                    end_sec = round(min(w_end - 0.05, rel_sec + 0.75), 2)
                    conf = 0.72
                    is_est = True

                # Trim clip around the delivery with a minimum post-release tail so impact isn't clipped early
                trim_start = round(max(w_start, rel_sec - 1.0), 2)
                trim_end = round(min(w_end, max(end_sec + 1.15, rel_sec + 1.65)), 2)
                if trim_end - trim_start < 1.1:
                    trim_start = round(max(0.0, w_start), 2)
                    trim_end = round(min(duration, max(w_end, trim_start + 1.1)), 2)
                trim_dur = max(0.5, trim_end - trim_start)

                shot_id = f"shot_{uuid.uuid4().hex[:8]}"
                trimmed_filename = f"{shot_id}_trimmed.mp4"
                trimmed_path = output_dir / trimmed_filename
                thumb_filename = f"{shot_id}_thumb.jpg"
                thumb_path = output_dir / thumb_filename

                if not self._ffmpeg_trim(video_path, trimmed_path, trim_start, trim_dur):
                    trimmed_path = Path(video_path)
                    trimmed_filename = Path(video_path).name

                # Save thumbnail at release frame
                rel_local_idx = max(0, min(len(win_frames) - 1, int(round((rel_sec - w_start) * fps))))
                cv2.imwrite(str(thumb_path), win_frames[rel_local_idx], [int(cv2.IMWRITE_JPEG_QUALITY), 88])

                rel_release = round(max(0.05, rel_sec - trim_start), 2)
                rel_bounce = round(bnc_sec - trim_start, 2) if (bnc_sec is not None and bnc_sec > rel_sec) else None
                rel_end = round(max(rel_release + 0.25, end_sec - trim_start), 2)

                shot_idx = len(segregated_shots) + 1
                segregated_shots.append({
                    "shot_id": shot_id,
                    "shot_index": shot_idx,
                    "title": f"Shot {shot_idx}: Segregated Delivery",
                    "delivery_type": "Pace Delivery",
                    "batter_action": "In Play",
                    "bowler_arm": "right",
                    "has_bounce": bnc_sec is not None,
                    "estimated": is_est,
                    "confidence": conf,
                    "original_timestamps": {
                        "start_sec": trim_start,
                        "release_sec": rel_sec,
                        "bounce_sec": bnc_sec,
                        "end_sec": end_sec,
                    },
                    "trimmed_timestamps": {
                        "trim_start": trim_start,
                        "trim_end": trim_end,
                        "duration": round(trim_dur, 2),
                        "rel_release_sec": rel_release,
                        "rel_bounce_sec": rel_bounce,
                        "rel_end_sec": rel_end,
                    },
                    "video_url": f"/api/video/{trimmed_filename}",
                    "thumbnail_url": f"/api/video/{thumb_filename}",
                    "file_path": str(trimmed_path),
                    "source_video_path": video_path,
                    "source_duration_sec": round(duration, 2),
                    "selected": True,
                })
        finally:
            cap_r.release()

        if not segregated_shots:
            raise ValueError("No valid cricket deliveries detected in the uploaded video.")

        self.last_detection_meta["video_summary"] = (
            f"Cricket verified locally · Segregated {len(segregated_shots)} delivery/deliveries from release to end."
        )
        return segregated_shots

    # ------------------------------------------------------------------
    # Spatio-Temporal Ballistic CV Tracker (100% Free Local OpenCV)
    # ------------------------------------------------------------------
    @staticmethod
    def _search_ballistic_chain(
        candidates_by_frame: dict[int, list[tuple[float, float, int, float]]],
        Ww: int,
        Hw: int,
        fps: float,
        rel_release_sec: float,
        f_search_start: int,
        f_search_end: int,
        is_portrait: bool,
        corridor_x_bounds: tuple[float, float] | None = None,
        pose_release_frame: int | None = None,
        pose_release_wrist_scaled: tuple[float, float] | None = None,
    ) -> list[tuple[int, float, float, float]]:
        scale_fps = max(1.0, fps / 30.0)
        upper_seeds = []
        lower_targets = []
        low_x0, low_x1 = corridor_x_bounds if corridor_x_bounds is not None else ((0.38, 0.62) if not is_portrait else (0.25, 0.68))

        for f, cands in sorted(candidates_by_frame.items()):
            for cx, cy, area, pk in cands:
                if pose_release_frame is not None and (f - pose_release_frame) > int(round(0.32 * fps)):
                    pass
                else:
                    if not is_portrait:
                        if (
                            0.08 * Hw <= cy <= 0.44 * Hw
                            and not (0.455 * Ww < cx < 0.515 * Ww and cy >= 0.28 * Hw)
                            and pk >= 6.0
                            and abs(f / fps - rel_release_sec) <= 0.55
                        ):
                            upper_seeds.append((f, cx, cy, area, pk))
                    else:
                        in_batter_stance = 0.42 * Ww <= cx <= 0.54 * Ww and 0.22 * Hw <= cy <= 0.38 * Hw
                        if (
                            0.03 * Ww <= cx <= 0.86 * Ww
                            and 0.05 * Hw <= cy <= 0.44 * Hw
                            and not in_batter_stance
                            and pk >= 5.5
                            and abs(f / fps - rel_release_sec) <= 0.55
                        ):
                            upper_seeds.append((f, cx, cy, area, pk))

                if not is_portrait:
                    if low_x0 * Ww <= cx <= low_x1 * Ww and 0.40 * Hw <= cy <= 0.68 * Hw and pk >= 5.5:
                        lower_targets.append((f, cx, cy, area, pk))
                else:
                    if (
                        low_x0 * Ww <= cx <= low_x1 * Ww
                        and 0.25 * Hw <= cy <= 0.65 * Hw
                        and pk >= 5.5
                        and (rel_release_sec - 0.20) <= (f / fps) <= (rel_release_sec + 1.00)
                    ):
                        lower_targets.append((f, cx, cy, area, pk))

        min_dt = 5 if not is_portrait else max(4, int(round(0.14 * fps)))
        max_dt = int(0.55 * fps) if not is_portrait else max(18, int(round(0.85 * fps)))
        min_inliers = 5 if not is_portrait else 4

        # Cap seeds/targets prioritizing proximity to pose release wrist & peak intensity
        def _seed_priority(s: tuple[int, float, float, int, float]) -> float:
            prio = s[4]
            if pose_release_wrist_scaled is not None:
                d_w = math.hypot(s[1] - pose_release_wrist_scaled[0], s[2] - pose_release_wrist_scaled[1])
                prio += max(0.0, 45.0 - d_w * 0.45)
            if pose_release_frame is not None:
                prio -= abs(s[0] - pose_release_frame) * 2.5
            return prio

        if len(upper_seeds) > 28:
            upper_seeds.sort(key=_seed_priority, reverse=True)
            upper_seeds = upper_seeds[:28]
        if len(lower_targets) > 28:
            lower_targets.sort(key=lambda s: s[4], reverse=True)
            lower_targets = lower_targets[:28]

        best_chain: list[tuple[int, float, float, float]] = []
        best_score = -1e9

        for f1, x1, y1, _a1, _pk1 in upper_seeds:
            for f2, x2, y2, _a2, _pk2 in lower_targets:
                dt = f2 - f1
                if dt < min_dt or dt > max_dt:
                    continue
                dy = y2 - y1
                dx = x2 - x1
                if not is_portrait:
                    if dy < 0.07 * Hw or abs(dx) < 0.010 * Ww or np.hypot(dx, dy) < 0.11 * Hw:
                        continue
                    if x1 < 0.44 * Ww and dx < -0.01 * Ww:
                        continue
                    if x1 > 0.54 * Ww and dx > 0.01 * Ww:
                        continue
                else:
                    if dy < -0.01 * Hw or abs(dx) < 0.035 * Ww or abs(dx) > 0.42 * Ww or np.hypot(dx, max(0.0, dy)) < 0.06 * Hw:
                        continue
                    if x1 < 0.42 * Ww and dx <= 0:
                        continue
                    if x1 > 0.52 * Ww and dx >= 0:
                        continue

                vy = dy / dt
                vx = dx / dt
                vy_norm = (vy / Hw) * fps
                vx_norm = (abs(vx) / Ww) * fps
                if not ((-0.05 if is_portrait else 0.30) <= vy_norm <= 2.85):
                    continue
                if vx_norm > (1.45 if not is_portrait else 1.80):
                    continue

                inliers = []
                for f in range(f1, f2 + 1):
                    cands = candidates_by_frame.get(f, [])
                    if not cands:
                        continue
                    u = float(f - f1) / float(dt)
                    pred_x = x1 + vx * (f - f1)
                    pred_y = y1 + vy * (f - f1)
                    best_c = None
                    best_d = 10.0 if not is_portrait else 16.0
                    for c in cands:
                        loft_tol = 0.0 if not is_portrait else (0.095 * Hw * 4.0 * u * (1.0 - u))
                        if abs(c[0] - pred_x) <= (9.0 if not is_portrait else 12.5) and (pred_y - loft_tol - 10.5) <= c[1] <= (pred_y + 12.5):
                            dy_env = 0.0 if (pred_y - loft_tol <= c[1] <= pred_y) else min(abs(c[1] - pred_y), abs(c[1] - (pred_y - loft_tol)))
                            d = float(np.hypot(c[0] - pred_x, dy_env))
                            if d < best_d:
                                best_d = d
                                best_c = c
                    if best_c is not None:
                        if not is_portrait:
                            if not inliers or best_c[1] >= inliers[-1][2] - 2.0:
                                inliers.append((f, best_c[0], best_c[1], best_c[3]))
                        elif not inliers or (best_c[0] - inliers[-1][1]) * dx >= -2.5:
                            inliers.append((f, best_c[0], best_c[1], best_c[3]))

                if len(inliers) < min_inliers:
                    continue

                fs = np.array([pt[0] for pt in inliers], dtype=np.float64)
                xs = np.array([pt[1] for pt in inliers], dtype=np.float64)
                ys = np.array([pt[2] for pt in inliers], dtype=np.float64)
                if (fs[-1] - fs[0]) < min_dt:
                    continue

                try:
                    px = np.polyfit(fs, xs, 1)
                    py = np.polyfit(fs, ys, 2)
                except Exception:
                    continue

                if not (-0.16 <= py[0] <= (0.16 if not is_portrait else 0.55)):
                    continue

                refined = []
                f_start_ref = max(f_search_start, int(fs[0]) - 4)
                f_stop_ref = min(f_search_end, int(fs[-1]) + 5)
                for f in range(f_start_ref, f_stop_ref + 1):
                    cands = candidates_by_frame.get(f, [])
                    if not cands:
                        continue
                    slope_y = 2.0 * py[0] * f + py[1]
                    if not is_portrait and slope_y < 0.35 / scale_fps:
                        continue
                    px_f = float(np.polyval(px, f))
                    py_f = (py[0] * f + py[1]) * f + py[2]
                    best_c = None
                    best_d = 8.5 if not is_portrait else 11.0
                    for c in cands:
                        d = float(np.hypot(c[0] - px_f, c[1] - py_f))
                        if d < best_d:
                            best_d = d
                            best_c = c
                    if best_c is not None:
                        refined.append((f, best_c[0], best_c[1], best_c[3]))

                if len(refined) < min_inliers:
                    continue

                max_contig_gap = max(3, int(round(0.08 * fps))) if not is_portrait else 5
                mono = [refined[0]]
                for pt in refined[1:]:
                    if pt[2] >= mono[-1][2] - (2.0 if not is_portrait else 4.0):
                        mono.append(pt)
                    elif not is_portrait:
                        break

                segments = []
                cur_seg = [mono[0]]
                for pt in mono[1:]:
                    if (pt[0] - cur_seg[-1][0]) <= max_contig_gap:
                        cur_seg.append(pt)
                    else:
                        segments.append(cur_seg)
                        cur_seg = [pt]
                segments.append(cur_seg)
                trimmed = max(segments, key=len)
                if len(trimmed) < min_inliers:
                    continue

                y_span = max(pt[2] for pt in trimmed) - min(pt[2] for pt in trimmed)
                net_dy = trimmed[-1][2] - trimmed[0][2]
                x_span = abs(trimmed[-1][1] - trimmed[0][1])
                if y_span < 0.04 * Hw or net_dy < 0.025 * Hw or (x_span < 0.010 * Ww and y_span < 0.12 * Hw):
                    continue

                rel_diff = abs(trimmed[0][0] / fps - rel_release_sec)
                wrist_bonus = 0.0
                if pose_release_wrist_scaled is not None:
                    d_w = math.hypot(trimmed[0][1] - pose_release_wrist_scaled[0], trimmed[0][2] - pose_release_wrist_scaled[1])
                    if d_w <= 0.20 * max(Ww, Hw):
                        wrist_bonus = max(0.0, 55.0 - d_w * 0.4)
                pose_t_pen = 0.0
                if pose_release_frame is not None:
                    dt_pose = abs(trimmed[0][0] - pose_release_frame) / max(1.0, fps)
                    pose_t_pen = dt_pose * 60.0
                neural_hits = sum(1 for pt in trimmed if pt[3] >= 36.0)
                score = (
                    len(trimmed) * 18.0
                    + neural_hits * 22.0
                    + np.hypot(x_span, y_span) * 1.1
                    + sum(min(pt[3], 125.0) for pt in trimmed) * 0.55
                    + wrist_bonus
                    - rel_diff * 20.0
                    - pose_t_pen
                )
                if score > best_score:
                    best_score = score
                    best_chain = trimmed

        return best_chain

    def _extract_ball_trajectory_cv(
        self,
        frames: list[np.ndarray],
        fps: float,
        rel_release_sec: float = 1.0,
        rel_end_sec: float = 1.95,
        has_bounce: bool = True,
        pose_release_frame: int | None = None,
        pose_release_wrist: tuple[float, float] | None = None,
        poses_by_frame: dict[int, Any] | None = None,
        person_boxes_by_frame: dict[int, list[tuple[float, float, float, float]]] | None = None,
        pitch_roi_norm: tuple[float, float, float, float] | None = None,
        _allow_60fps_sub: bool = True,
        enable_yolo_ball: bool = True,
    ) -> tuple[
        dict[int, tuple[float, float]],
        int | None,
        int | None,
        int | None,
        list[tuple[int, float, float, float]],
        list[dict[str, Any]],
    ]:
        n_frames = len(frames)
        if n_frames < 5:
            return {}, None, None, None, [], []

        # Normalize 60fps clips to 30fps so inter-frame ball motion is crisp and duplicate frames don't break diffing
        if _allow_60fps_sub and fps >= 48.0 and n_frames >= 24:
            sub_poses = {k // 2: v for k, v in poses_by_frame.items() if k % 2 == 0} if poses_by_frame else None
            sub_pboxes = {k // 2: v for k, v in person_boxes_by_frame.items() if k % 2 == 0} if person_boxes_by_frame else None
            sub_rel_f = (pose_release_frame // 2) if pose_release_frame is not None else None
            sub_traj, sub_rel, sub_bnc, sub_end, sub_dets, sub_rej = self._extract_ball_trajectory_cv(
                frames=frames[::2],
                fps=fps / 2.0,
                rel_release_sec=rel_release_sec,
                rel_end_sec=rel_end_sec,
                has_bounce=has_bounce,
                pose_release_frame=sub_rel_f,
                pose_release_wrist=pose_release_wrist,
                poses_by_frame=sub_poses,
                person_boxes_by_frame=sub_pboxes,
                pitch_roi_norm=pitch_roi_norm,
                _allow_60fps_sub=False,
                enable_yolo_ball=enable_yolo_ball,
            )
            if sub_rel is not None and sub_end is not None and len(sub_dets) >= 4:
                mapped_traj: dict[int, tuple[float, float]] = {}
                sorted_sub = sorted(sub_traj.keys())
                for i_s, sf in enumerate(sorted_sub):
                    f60 = min(n_frames - 1, sf * 2)
                    mapped_traj[f60] = sub_traj[sf]
                    if i_s + 1 < len(sorted_sub) and sorted_sub[i_s + 1] == sf + 1 and (f60 + 1) < n_frames:
                        p0, p1 = sub_traj[sf], sub_traj[sf + 1]
                        mapped_traj[f60 + 1] = (round(0.5 * (p0[0] + p1[0]), 1), round(0.5 * (p0[1] + p1[1]), 1))
                return (
                    mapped_traj,
                    min(n_frames - 1, sub_rel * 2),
                    min(n_frames - 1, sub_bnc * 2) if sub_bnc is not None else None,
                    min(n_frames - 1, sub_end * 2),
                    [(min(n_frames - 1, int(d[0]) * 2), float(d[1]), float(d[2]), float(d[3])) for d in sub_dets],
                    sub_rej,
                )

        H0, W0 = frames[0].shape[:2]
        is_portrait = H0 > W0
        scale_fps = max(1.0, fps / 30.0)
        sc = 464.0 / float(min(W0, H0))
        Ww = int(round(W0 * sc))
        Hw = int(round(H0 * sc))
        inv_sc_x = float(W0) / float(Ww)
        inv_sc_y = float(H0) / float(Hw)
        wrist_scaled = (pose_release_wrist[0] * sc, pose_release_wrist[1] * sc) if pose_release_wrist is not None else None

        eff_rel_sec = (pose_release_frame / fps) if pose_release_frame is not None else rel_release_sec
        eff_end_sec = min(max(rel_end_sec, eff_rel_sec + 0.85), eff_rel_sec + 1.25)
        f_search_start = max(2, int(round((eff_rel_sec - 0.35) * fps)))
        f_search_end = min(n_frames - 3, int(round((eff_end_sec + 0.35) * fps)))
        if f_search_end <= f_search_start + 6:
            f_search_start = 2
            f_search_end = min(n_frames - 3, max(10, n_frames - 3))

        resized_bgr = [
            cv2.GaussianBlur(cv2.resize(f, (Ww, Hw)) if sc != 1.0 else f, (3, 3), 0)
            for f in frames
        ]
        grays_raw = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in resized_bgr]
        labs_a_raw = [cv2.cvtColor(f, cv2.COLOR_BGR2LAB)[:, :, 1] for f in resized_bgr]

        # Estimate ground horizon at batsman crease from visible batsman ankle landmarks (never lift horizon above turf)
        bat_foot_samples: list[float] = []
        if poses_by_frame:
            for p_dict in poses_by_frame.values():
                bat_pts = p_dict.get("batsman")
                if not bat_pts:
                    continue
                ank_ys = [bat_pts[i].y * Hw for i in (27, 28) if i < len(bat_pts) and bat_pts[i].visibility >= 0.35]
                if ank_ys:
                    bat_foot_samples.extend(ank_ys)
        bat_foot_y = float(np.median(bat_foot_samples)) if bat_foot_samples else None
        pitch_floor_min_y = (
            max(0.50 * Hw, min(0.60 * Hw, bat_foot_y + 0.015 * Hw))
            if (bat_foot_y is not None and not is_portrait)
            else ((0.515 * Hw) if not is_portrait else (0.45 * Hw))
        )
        pitch_floor_max_y = (
            min(0.68 * Hw, max(pitch_floor_min_y + 0.07 * Hw, bat_foot_y + 0.14 * Hw))
            if (bat_foot_y is not None and not is_portrait)
            else ((0.65 * Hw) if not is_portrait else (0.65 * Hw))
        )

        step_bg = max(1, len(grays_raw) // 25)
        bg_gray = np.median(np.array(grays_raw[::step_bg]), axis=0).astype(np.uint8)
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        k_dilate_bowler = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))

        max_blob_area = 150 if not is_portrait else 350
        max_blob_w = 24 if not is_portrait else 28
        max_blob_h = 24 if not is_portrait else 52

        def _extract_candidates(preserve_pitch_corridor: bool, include_red: bool) -> dict[int, list[tuple[float, float, int, float]]]:
            raw_by_frame: dict[int, list[tuple[float, float, int, float]]] = {}
            for f in range(f_search_start, f_search_end + 1):
                gf, gm1, gp1 = grays_raw[f], grays_raw[f - 1], grays_raw[f + 1]
                diff_1 = cv2.min(cv2.absdiff(gf, gm1), cv2.absdiff(gf, gp1))
                if include_red:
                    da = cv2.min(cv2.absdiff(labs_a_raw[f], labs_a_raw[f - 1]), cv2.absdiff(labs_a_raw[f], labs_a_raw[f + 1]))
                    diff_1 = cv2.max(diff_1, cv2.multiply(da, 2))
                if f >= 2 and f + 2 < n_frames:
                    diff = cv2.max(diff_1, cv2.min(cv2.absdiff(gf, grays_raw[f - 2]), cv2.absdiff(gf, grays_raw[f + 2])))
                else:
                    diff = diff_1

                fg = cv2.absdiff(gf, bg_gray)
                _, fg_bin = cv2.threshold(fg, 22, 255, cv2.THRESH_BINARY)
                fg_closed = cv2.morphologyEx(fg_bin, cv2.MORPH_CLOSE, k_close)
                num_l, labels, stats, _ = cv2.connectedComponentsWithStats(fg_closed)

                bowler_mask = np.zeros_like(fg_bin)
                for i in range(1, num_l):
                    area = int(stats[i, cv2.CC_STAT_AREA])
                    by_top = int(stats[i, cv2.CC_STAT_TOP])
                    bh_i = int(stats[i, cv2.CC_STAT_HEIGHT])
                    if area > 450 and (by_top + bh_i) > int(0.58 * Hw):
                        comp_mask = np.zeros_like(fg_bin)
                        comp_mask[labels == i] = 255
                        comp_dil = cv2.dilate(comp_mask, k_dilate_bowler)
                        if by_top < int(0.42 * Hw):
                            comp_dil[: max(0, by_top + 14), :] = 0
                        bowler_mask = cv2.bitwise_or(bowler_mask, comp_dil)

                if preserve_pitch_corridor:
                    bowler_mask[: int(0.62 * Hw), int(0.28 * Ww) : int(0.68 * Ww)] = 0

                # Keep bowler body & non-bowler lower-body silhouettes masked during CV blob search (neural YOLO detections bypass this)
                if person_boxes_by_frame and f in person_boxes_by_frame:
                    for nx0, ny0, nx1, ny1 in person_boxes_by_frame[f]:
                        px0, py0 = max(0, int(round(nx0 * Ww))), max(0, int(round(ny0 * Hw)))
                        px1, py1 = min(Ww, int(round(nx1 * Ww))), min(Hw, int(round(ny1 * Hw)))
                        pbh = py1 - py0
                        if pbh > 0.08 * Hw:
                            # Mask middle/lower body (legs, pads, shoes) while leaving top release/arm head zone clear
                            trim_top = int(round(pbh * (0.28 if pbh < 0.28 * Hw else 0.35)))
                            if py1 > py0 + trim_top and px1 > px0:
                                bowler_mask[py0 + trim_top : py1, px0:px1] = 255
                if poses_by_frame and f in poses_by_frame and "bowler" in poses_by_frame[f]:
                    b_pts = poses_by_frame[f]["bowler"]
                    vis_pts = [(int(round(p.x * Ww)), int(round(p.y * Hw))) for p in b_pts if p.visibility >= 0.35]
                    if len(vis_pts) >= 4:
                        xs_b = [p[0] for p in vis_pts]
                        ys_b = [p[1] for p in vis_pts]
                        bx0, bx1 = max(0, min(xs_b) - 8), min(Ww, max(xs_b) + 8)
                        top_trim = 0 if (pose_release_frame is None or abs(f - pose_release_frame) > 4) else 18
                        by0 = max(0, min(ys_b) + top_trim)
                        by1 = min(Hw, max(ys_b) + 8)
                        if by1 > by0 and bx1 > bx0:
                            bowler_mask[by0:by1, bx0:bx1] = 255

                clean_diff = diff.copy()
                clean_diff[bowler_mask > 0] = 0

                cands = []
                for thresh in (16, 6):
                    _, mask = cv2.threshold(clean_diff, thresh, 255, cv2.THRESH_BINARY)
                    num_c, _, c_stats, c_centroids = cv2.connectedComponentsWithStats(mask)
                    for i in range(1, num_c):
                        a = int(c_stats[i, cv2.CC_STAT_AREA])
                        bx, by = int(c_stats[i, cv2.CC_STAT_LEFT]), int(c_stats[i, cv2.CC_STAT_TOP])
                        bw, bh = int(c_stats[i, cv2.CC_STAT_WIDTH]), int(c_stats[i, cv2.CC_STAT_HEIGHT])
                        if 1 <= a <= max_blob_area and bw <= max_blob_w and bh <= max_blob_h:
                            if max(bw, bh) >= 5 and (max(bw, bh) / max(1, min(bw, bh))) > (3.5 if not is_portrait else 5.5):
                                continue
                            cx, cy = float(c_centroids[i, 0]), float(c_centroids[i, 1])
                            if not ((0.03 if is_portrait else 0.14) * Ww <= cx <= 0.88 * Ww and 0.04 * Hw <= cy <= 0.72 * Hw):
                                continue
                            peak = float(np.max(clean_diff[by : by + bh, bx : bx + bw]))
                            if peak >= 5.5 and not any(abs(cx - ec[0]) <= 5.0 and abs(cy - ec[1]) <= 5.0 for ec in cands):
                                cands.append((cx, cy, a, peak))
                cands.sort(key=lambda x: x[3], reverse=True)
                raw_by_frame[f] = cands[:16]
            if not is_portrait:
                return raw_by_frame
            cleaned: dict[int, list[tuple[float, float, int, float]]] = {}
            for f, cands in raw_by_frame.items():
                keep = []
                for cx, cy, a, pk in cands:
                    rep = 0
                    for t, tcands in raw_by_frame.items():
                        if abs(t - f) >= 4 and any(abs(cx - tx) <= 9.0 and abs(cy - ty) <= 9.0 for tx, ty, _, _ in tcands):
                            rep += 1
                            if rep >= 3:
                                break
                    if rep < 3:
                        keep.append((cx, cy, a, pk))
                cleaned[f] = keep[:12]
            return cleaned

        candidates_by_frame = _extract_candidates(preserve_pitch_corridor=False, include_red=False)

        # Upgrade ball candidates with trained/HF cricket-ball YOLO detections on [f_search_start..f_search_end]
        yolo_ball_cands, stump_boxes = ({}, {})
        if enable_yolo_ball:
            from .person_tracker import detect_cricket_ball_and_stumps

            yolo_ball_cands, stump_boxes = detect_cricket_ball_and_stumps(
                frames, coord_scale=sc, f_start=f_search_start, f_end=f_search_end, pitch_roi_norm=pitch_roi_norm
            )
            if yolo_ball_cands:
                for f_y, y_cands in yolo_ball_cands.items():
                    if f_search_start <= f_y <= f_search_end:
                        merged = list(y_cands) + list(candidates_by_frame.get(f_y, []))
                        candidates_by_frame[f_y] = merged[:18]

        best_chain = self._search_ballistic_chain(
            candidates_by_frame, Ww, Hw, fps, eff_rel_sec, f_search_start, f_search_end, is_portrait,
            pose_release_frame=pose_release_frame, pose_release_wrist_scaled=wrist_scaled,
        )

        if len(best_chain) < 6:
            cands2 = _extract_candidates(preserve_pitch_corridor=True, include_red=True)
            if yolo_ball_cands:
                for f_y, y_cands in yolo_ball_cands.items():
                    if f_search_start <= f_y <= f_search_end:
                        cands2[f_y] = (list(y_cands) + list(cands2.get(f_y, [])))[:18]
            chain2 = self._search_ballistic_chain(
                cands2, Ww, Hw, fps, eff_rel_sec, f_search_start, f_search_end, is_portrait,
                pose_release_frame=pose_release_frame, pose_release_wrist_scaled=wrist_scaled,
            )
            if len(chain2) > len(best_chain):
                best_chain = chain2
                candidates_by_frame = cands2

        # Build chromatic + pitch-corridor candidate map ONLY for forward post-chain bounce extension,
        # while strictly masking out the bowler's lower body/legs/shoes (prevents follow-through leg hijacks).
        def _extract_pitch_extension_cands() -> dict[int, list[tuple[float, float, int, float]]]:
            out: dict[int, list[tuple[float, float, int, float]]] = {}
            x0, x1 = int(0.26 * Ww), int(0.70 * Ww)
            y0, y1 = int(0.32 * Hw), int(0.66 * Hw)
            for f in range(f_search_start, f_search_end + 1):
                dg = cv2.min(cv2.absdiff(grays_raw[f], grays_raw[f - 1]), cv2.absdiff(grays_raw[f], grays_raw[f + 1]))
                da = cv2.min(cv2.absdiff(labs_a_raw[f], labs_a_raw[f - 1]), cv2.absdiff(labs_a_raw[f], labs_a_raw[f + 1]))
                comb = cv2.max(dg, cv2.multiply(da, 2))
                # Mask bowler body silhouette using nearest MediaPipe bowler pose (or fg silhouette)
                b_pts = None
                if poses_by_frame:
                    for off in (0, -1, 1, -2, 2, -3, 3):
                        if (f + off) in poses_by_frame and "bowler" in poses_by_frame[f + off]:
                            b_pts = poses_by_frame[f + off]["bowler"]
                            break
                if b_pts is not None:
                    body_pts = [
                        (int(round(b_pts[idx_p].x * Ww)), int(round(b_pts[idx_p].y * Hw)))
                        for idx_p in (11, 12, 23, 24, 25, 26, 27, 28)
                        if idx_p < len(b_pts) and b_pts[idx_p].visibility >= 0.35
                    ]
                    if len(body_pts) >= 3:
                        bx_lo = max(0, min(p[0] for p in body_pts) - 16)
                        bx_hi = min(Ww, max(p[0] for p in body_pts) + 16)
                        by_lo = max(0, min(p[1] for p in body_pts) - 10)
                        by_hi = min(Hw, max(p[1] for p in body_pts) + 16)
                        if by_hi > by_lo and bx_hi > bx_lo:
                            comb[by_lo:by_hi, bx_lo:bx_hi] = 0
                else:
                    fg = cv2.absdiff(grays_raw[f], bg_gray)
                    _, fg_bin = cv2.threshold(fg, 22, 255, cv2.THRESH_BINARY)
                    fg_closed = cv2.morphologyEx(fg_bin, cv2.MORPH_CLOSE, k_close)
                    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(fg_closed)
                    for i_c in range(1, num_l):
                        if int(stats[i_c, cv2.CC_STAT_AREA]) > 420 and int(stats[i_c, cv2.CC_STAT_TOP] + stats[i_c, cv2.CC_STAT_HEIGHT]) > int(0.56 * Hw):
                            comp_m = np.zeros_like(fg_bin)
                            comp_m[labels == i_c] = 255
                            comb[cv2.dilate(comp_m, k_dilate_bowler) > 0] = 0
                roi = comb[y0:y1, x0:x1]
                _, m = cv2.threshold(roi, 10, 255, cv2.THRESH_BINARY)
                num_c, _, stats, cents = cv2.connectedComponentsWithStats(m)
                pts = []
                for i in range(1, num_c):
                    a = int(stats[i, cv2.CC_STAT_AREA])
                    bw, bh = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
                    if 1 <= a <= max_blob_area and bw <= max_blob_w and bh <= max_blob_h:
                        cx = float(cents[i, 0] + x0)
                        cy = float(cents[i, 1] + y0)
                        bx, by = int(stats[i, 0]), int(stats[i, 1])
                        pk = float(np.max(roi[by : by + bh, bx : bx + bw]))
                        if pk >= 10.0:
                            pts.append((cx, cy, a, pk))
                pts.sort(key=lambda x: x[3], reverse=True)
                out[f] = pts[:16]
            return out

        pitch_cands = _extract_pitch_extension_cands() if has_bounce else candidates_by_frame

        if not best_chain:
            return {}, None, None, None, [], []

        fs_pre = np.array([pt[0] for pt in best_chain], dtype=np.float64)
        xs_pre = np.array([pt[1] for pt in best_chain], dtype=np.float64)
        ys_pre = np.array([pt[2] for pt in best_chain], dtype=np.float64)
        vx_chain_avg = float((xs_pre[-1] - xs_pre[0]) / max(1.0, fs_pre[-1] - fs_pre[0]))
        vy_chain_avg = float((ys_pre[-1] - ys_pre[0]) / max(1.0, fs_pre[-1] - fs_pre[0]))
        py_pre = np.polyfit(fs_pre, ys_pre, min(2, len(fs_pre) - 1))
        px_pre = np.polyfit(fs_pre, xs_pre, 1)

        # Search forward from best_chain[-1] down onto calibrated batsman-foot pitch horizon
        if has_bounce and best_chain[-1][2] < pitch_floor_max_y:
            # Trim any trailing flat/pad/reversed-x points at end of best_chain that stopped moving toward pitch
            clean_desc = [best_chain[0]]
            early_vx = float((best_chain[min(4, len(best_chain) - 1)][1] - best_chain[0][1]) / max(1.0, best_chain[min(4, len(best_chain) - 1)][0] - best_chain[0][0]))
            for pt in best_chain[1:]:
                dx_step = pt[1] - clean_desc[-1][1]
                dy_step = pt[2] - clean_desc[-1][2]
                dt_step = max(1.0, pt[0] - clean_desc[-1][0])
                if dy_step < 0.8:
                    break
                if abs(early_vx) >= 1.5 / scale_fps and (dx_step / dt_step) * early_vx < -0.8 * abs(early_vx):
                    break
                clean_desc.append(pt)
            if len(clean_desc) >= 4:
                best_chain = clean_desc
                fs_pre = np.array([pt[0] for pt in best_chain], dtype=np.float64)
                xs_pre = np.array([pt[1] for pt in best_chain], dtype=np.float64)
                ys_pre = np.array([pt[2] for pt in best_chain], dtype=np.float64)
                vx_chain_avg = float((xs_pre[-1] - xs_pre[0]) / max(1.0, fs_pre[-1] - fs_pre[0]))
                vy_chain_avg = float((ys_pre[-1] - ys_pre[0]) / max(1.0, fs_pre[-1] - fs_pre[0]))
                py_pre = np.polyfit(fs_pre, ys_pre, min(2, len(fs_pre) - 1))
                px_pre = np.polyfit(fs_pre, xs_pre, 1)

            f_last = int(best_chain[-1][0])
            x_last = float(best_chain[-1][1])
            y_last = float(best_chain[-1][2])
            vx_end = vx_chain_avg
            vy_end = max(vy_chain_avg, (0.008 * Hw) / scale_fps)

            max_fwd = max(6, int(round(0.32 * fps)))
            fwd_found: list[tuple[int, float, float, float]] = []
            cur_f, cur_x, cur_y = f_last, x_last, y_last
            for f_ext in range(f_last + 1, min(f_search_end, f_last + max_fwd) + 1):
                dt_c = f_ext - cur_f
                if dt_c > max(4, int(round(0.14 * fps))):
                    break
                # Once inside the pitch floor zone, stop expanding if no genuinely lower ball point appears within 2 frames
                if cur_y >= pitch_floor_min_y and dt_c >= 3:
                    break
                damp = max(0.45, 1.0 - 0.04 * (f_ext - f_last))
                pred_x = cur_x + vx_end * dt_c * 0.85
                pred_y = cur_y + vy_end * dt_c * damp
                best_c = None
                best_d = 16.0
                for c in pitch_cands.get(f_ext, []):
                    if c[1] < cur_y - 0.5 or c[1] > pitch_floor_max_y + 4.0:
                        continue
                    # While ball is still descending above the pitch floor, reject hovering batsman pads/gloves (< 2px/frame descent)
                    if cur_y < pitch_floor_min_y and (c[1] - cur_y) < (1.8 * dt_c / scale_fps):
                        continue
                    if cur_y >= pitch_floor_min_y and (c[1] - cur_y) < 1.5:
                        continue
                    # Reject hovering batsman pad/leg blobs that make near-zero motion from last descent point
                    if abs(c[0] - x_last) < 2.0 and abs(c[1] - y_last) < 3.0 and dt_c >= 2:
                        continue
                    d = float(np.hypot(c[0] - pred_x, (c[1] - pred_y) * 0.72))
                    if d < best_d:
                        best_d = d
                        best_c = c
                if best_c is not None:
                    fwd_found.append((f_ext, best_c[0], best_c[1], best_c[3]))
                    if len(fwd_found) >= 2:
                        vx_end = 0.5 * vx_end + 0.5 * ((best_c[0] - cur_x) / dt_c)
                        vy_end = 0.5 * vy_end + 0.5 * max(0.5, (best_c[1] - cur_y) / dt_c)
                    cur_f, cur_x, cur_y = f_ext, best_c[0], best_c[1]

            if fwd_found:
                best_chain.extend(fwd_found)
                candidates_by_frame = pitch_cands
            elif best_chain[-1][2] < pitch_floor_min_y and vy_chain_avg > 0:
                max_ext = max(4, int(round(0.22 * fps)))
                vy_floor = max((0.008 * Hw) / scale_fps, 0.72 * vy_chain_avg)
                for step_f in range(1, max_ext + 1):
                    f_ext = f_last + step_f
                    if f_ext > f_search_end:
                        break
                    ex = x_last + 0.72 * vx_chain_avg * step_f
                    ey = min(pitch_floor_max_y, y_last + vy_floor * step_f)
                    if ey > best_chain[-1][2] and 0.25 * Ww <= ex <= 0.72 * Ww:
                        best_chain.append((f_ext, ex, ey, 18.0))
                        if ey >= pitch_floor_min_y + 0.02 * Hw:
                            break

            fs_pre = np.array([pt[0] for pt in best_chain], dtype=np.float64)
            xs_pre = np.array([pt[1] for pt in best_chain], dtype=np.float64)
            ys_pre = np.array([pt[2] for pt in best_chain], dtype=np.float64)
            vx_chain_avg = float((xs_pre[-1] - xs_pre[0]) / max(1.0, fs_pre[-1] - fs_pre[0]))
            py_pre = np.polyfit(fs_pre, ys_pre, min(2, len(fs_pre) - 1))
            px_pre = np.polyfit(fs_pre, xs_pre, 1)

        f_rel = int(best_chain[0][0])
        # Anchor bounce frame at the deepest ground touch (max y) once in the pitch floor zone
        if has_bounce and best_chain[-1][2] >= pitch_floor_min_y:
            deep_idx = max(range(len(best_chain)), key=lambda idx_b: best_chain[idx_b][2])
            f_bnc = int(best_chain[deep_idx][0])
            x_bnc = float(best_chain[deep_idx][1])
            y_bnc = float(best_chain[deep_idx][2])
            best_chain = best_chain[: deep_idx + 1]
        else:
            f_bnc = int(best_chain[-1][0])
            x_bnc = float(np.polyval(px_pre, f_bnc))
            y_bnc = float(np.polyval(py_pre, f_bnc))

        # Post-bounce rebound search
        vx_pre = 0.75 * vx_chain_avg
        max_reb = int(round(0.28 * fps))
        best_reb_chain: list[tuple[int, float, float, float]] = []
        best_reb_score = -1e9
        xmin_reb, xmax_reb = (0.35 * Ww, 0.65 * Ww) if not is_portrait else (0.22 * Ww, 0.72 * Ww)
        ymin_reb = 0.20 * Hw

        if has_bounce:
            for f_after in range(f_bnc + 2, min(f_search_end, f_bnc + max_reb) + 1):
                dt_reb = f_after - f_bnc
                for c_end in candidates_by_frame.get(f_after, []):
                    vx_reb = (c_end[0] - x_bnc) / dt_reb
                    vy_reb = (c_end[1] - y_bnc) / dt_reb
                    if not (-14.0 / scale_fps <= vy_reb <= 0.5 / scale_fps):
                        continue
                    if abs(vx_reb) > 11.0 / scale_fps or abs(vx_reb - vx_pre) > 8.0 / scale_fps:
                        continue
                    if not (xmin_reb <= c_end[0] <= xmax_reb and ymin_reb <= c_end[1] <= y_bnc + 4.0):
                        continue
                    reb_inliers = []
                    for f in range(f_bnc + 1, f_after + 1):
                        pred_x = x_bnc + vx_reb * (f - f_bnc)
                        pred_y = y_bnc + vy_reb * (f - f_bnc)
                        best_c, best_d = None, 8.5
                        for c in candidates_by_frame.get(f, []):
                            d = float(np.hypot(c[0] - pred_x, c[1] - pred_y))
                            if d < best_d:
                                best_d, best_c = d, c
                        if best_c is not None:
                            reb_inliers.append((f, best_c[0], best_c[1], best_c[3]))
                    if len(reb_inliers) >= 2:
                        sc_r = len(reb_inliers) * 18.0 + dt_reb * 1.2 - abs(vx_reb - vx_pre) * 5.0
                        if sc_r > best_reb_score:
                            best_reb_score = sc_r
                            best_reb_chain = reb_inliers

        trajectory_dict: dict[int, tuple[float, float]] = {}
        for f in range(f_rel, f_bnc + 1):
            trajectory_dict[f] = (round(float(np.polyval(px_pre, f)) * inv_sc_x, 1), round(float(np.polyval(py_pre, f)) * inv_sc_y, 1))

        if not has_bounce:
            f_end = f_bnc
            f_bnc = None
        elif best_reb_chain:
            f_end = int(best_reb_chain[-1][0])
            fs_reb = np.array([f_bnc] + [pt[0] for pt in best_reb_chain], dtype=np.float64)
            xs_reb = np.array([x_bnc] + [pt[1] for pt in best_reb_chain], dtype=np.float64)
            ys_reb = np.array([y_bnc] + [pt[2] for pt in best_reb_chain], dtype=np.float64)
            px_reb = np.polyfit(fs_reb, xs_reb, 1)
            py_reb = np.polyfit(fs_reb, ys_reb, 2 if len(fs_reb) >= 4 else 1)
            for f in range(f_bnc + 1, f_end + 1):
                trajectory_dict[f] = (round(float(np.polyval(px_reb, f)) * inv_sc_x, 1), round(float(np.polyval(py_reb, f)) * inv_sc_y, 1))
        else:
            reb_frames = max(4, min(6, int(round(0.12 * fps))))
            f_end = min(n_frames - 1, f_bnc + reb_frames)
            vx_reb = float(np.clip(vx_pre * 0.50, -3.8 / scale_fps, 3.8 / scale_fps))
            vy_reb = -abs(float(2 * py_pre[0] * f_bnc + py_pre[1])) * 0.45
            for f in range(f_bnc + 1, f_end + 1):
                dt = f - f_bnc
                tx_w = float(np.clip(x_bnc + vx_reb * dt, xmin_reb, xmax_reb))
                ty_w = float(np.clip(y_bnc + vy_reb * dt + 0.06 * dt * dt, ymin_reb, y_bnc))
                trajectory_dict[f] = (round(tx_w * inv_sc_x, 1), round(ty_w * inv_sc_y, 1))
                if f == f_end:
                    best_reb_chain.append((f, tx_w, ty_w, 8.0))

        cv_detections: list[tuple[int, float, float, float]] = []
        seen_f = set()
        for f_id, cx_w, cy_w, pk in sorted(best_chain + best_reb_chain, key=lambda x: x[0]):
            if f_id not in seen_f:
                seen_f.add(f_id)
                conf = round(float(np.clip(0.70 + (pk / 40.0), 0.72, 0.98)), 2)
                cv_detections.append((int(f_id), round(float(cx_w * inv_sc_x), 1), round(float(cy_w * inv_sc_y), 1), conf))

        cv_detections.sort(key=lambda x: x[0])
        return trajectory_dict, f_rel, f_bnc, f_end, cv_detections, []

    # ------------------------------------------------------------------
    # Dual-Phase Trajectory Fitting & Bounce Localization
    # ------------------------------------------------------------------
    def _fit_trajectory_and_find_bounce(
        self,
        filtered_detections: list[tuple[int, float, float, float]],
        n_frames: int,
        fps: float,
        rel_release_sec: float,
        rel_bounce_sec: float | None,
        rel_end_sec: float,
        has_bounce_flag: bool,
    ) -> tuple[list[tuple[float, float] | None], int, int | None, int, dict[str, Any]]:
        trajectory: list[tuple[float, float] | None] = [None] * n_frames
        trajectory_sources: dict[int, str] = {}

        f_rel = max(0, min(n_frames - 5, int(round(rel_release_sec * fps))))
        f_end = min(n_frames - 1, max(f_rel + 4, int(round(rel_end_sec * fps))))
        f_bnc = int(round(rel_bounce_sec * fps)) if (rel_bounce_sec is not None and has_bounce_flag) else None

        flight_obs = sorted([pt for pt in filtered_detections if (f_rel - 2) <= pt[0] <= (f_end + 2)], key=lambda pt: pt[0])
        if flight_obs:
            f_rel = max(0, min(f_rel, int(flight_obs[0][0])))
            f_end = min(n_frames - 1, max(f_end, int(flight_obs[-1][0])))

        detected_bnc_fid = None
        if has_bounce_flag and len(flight_obs) >= 4:
            min_b = f_rel + max(2, int(0.30 * (f_end - f_rel)))
            interior = [pt for pt in flight_obs if min_b <= pt[0] <= (f_end - 1)]
            if interior:
                peak_pt = max(interior, key=lambda pt: pt[2])
                before_pts = [pt for pt in flight_obs if pt[0] < peak_pt[0]]
                after_pts = [pt for pt in flight_obs if pt[0] > peak_pt[0]]
                if before_pts and after_pts:
                    if (peak_pt[2] - min(p[2] for p in before_pts)) >= 8.0 and (peak_pt[2] - min(p[2] for p in after_pts)) >= 4.0:
                        detected_bnc_fid = int(peak_pt[0])

        if detected_bnc_fid is not None:
            f_bnc = detected_bnc_fid
        elif has_bounce_flag and (f_bnc is None or not (f_rel < f_bnc < f_end)):
            f_bnc = int(f_rel + 0.65 * (f_end - f_rel))
        if not has_bounce_flag:
            f_bnc = None

        fit_residuals: list[float] = []

        def _fit_phase(f0: int, f1: int, is_rebound: bool) -> None:
            pts = [pt for pt in flight_obs if f0 <= pt[0] <= f1]
            if len(pts) >= 3:
                fids = [float(p[0]) for p in pts]
                xs = [p[1] for p in pts]
                ys = [p[2] for p in pts]
                try:
                    px = np.polyfit(fids, xs, 1)
                    py = np.polyfit(fids, ys, 2)
                    obs_map = {int(p[0]): p for p in pts}
                    sorted_f = sorted(obs_map.keys())
                    for fo in sorted_f:
                        if f_bnc is not None and fo == f_bnc:
                            # Keep exact observed pitch-bounce contact pixel instead of quadratic overshoot/undershoot
                            xf, yf = obs_map[fo][1], obs_map[fo][2]
                        else:
                            xf, yf = float(np.polyval(px, fo)), float(np.polyval(py, fo))
                        trajectory[fo] = (round(xf, 1), round(yf, 1))
                        trajectory_sources[fo] = "observed"
                        fit_residuals.append(math.hypot(xf - obs_map[fo][1], yf - obs_map[fo][2]))
                    for i in range(len(sorted_f) - 1):
                        fa, fb = sorted_f[i], sorted_f[i + 1]
                        if 1 <= (fb - fa - 1) <= 6:
                            for gf in range(fa + 1, fb):
                                trajectory[gf] = (round(float(np.polyval(px, gf)), 1), round(float(np.polyval(py, gf)), 1))
                                trajectory_sources[gf] = "interpolated"
                    return
                except Exception:
                    pass
            for p in pts:
                trajectory[int(p[0])] = (round(p[1], 1), round(p[2], 1))
                trajectory_sources[int(p[0])] = "observed"

        if has_bounce_flag and f_bnc is not None and f_rel < f_bnc < f_end:
            _fit_phase(f_rel, f_bnc, False)
            _fit_phase(f_bnc, f_end, True)
        else:
            _fit_phase(f_rel, f_end, False)

        # Short-gap linear fill
        prev_idx = None
        for f in range(f_rel, min(n_frames, f_end + 1)):
            if trajectory[f] is not None:
                if prev_idx is not None and 1 <= (f - prev_idx - 1) <= 6:
                    p0, p1 = trajectory[prev_idx], trajectory[f]
                    for gf in range(prev_idx + 1, f):
                        if trajectory[gf] is None:
                            a = (gf - prev_idx) / float(f - prev_idx)
                            trajectory[gf] = (round(p0[0] + a * (p1[0] - p0[0]), 1), round(p0[1] + a * (p1[1] - p0[1]), 1))
                            trajectory_sources[gf] = "interpolated"
                prev_idx = f

        rmse = float(np.mean(fit_residuals)) if fit_residuals else 0.0
        stats = {
            "residuals_rmse": round(rmse, 2),
            "observed_count": sum(1 for s in trajectory_sources.values() if s == "observed"),
            "interpolated_count": sum(1 for s in trajectory_sources.values() if s == "interpolated"),
            "trajectory_sources": trajectory_sources,
        }
        return trajectory, f_rel, f_bnc, f_end, stats

    # ------------------------------------------------------------------
    # Telemetry, Pitch Analysis & Bowler/Batsman Insights
    # ------------------------------------------------------------------
    @staticmethod
    def _derive_delivery_heading(
        pitch_zone: str, line_str: str, speed_category: str, deviation_deg: float, diff_turn: float, bowler_arm: str
    ) -> str:
        is_left = str(bowler_arm).lower() == "left"
        arm_prefix = "Left-Arm" if is_left else "Right-Arm"
        is_spin = "Spin" in speed_category or "Slow" in speed_category
        if is_spin:
            if deviation_deg >= 2.2:
                spin_kind = ("Off-Break" if diff_turn > 0 else "Leg-Break") if not is_left else ("Left-Arm Orthodox" if diff_turn < 0 else "Chinaman")
            else:
                spin_kind = "Arm Ball"
            return f"{arm_prefix} {spin_kind} ({pitch_zone})"
        if deviation_deg >= 2.2:
            seam_kind = "Inswinger" if (diff_turn < 0 if not is_left else diff_turn > 0) else "Outswinger"
            return f"{arm_prefix} {seam_kind} ({pitch_zone})"
        if pitch_zone == "Yorker":
            return f"{arm_prefix} Pinpoint Yorker"
        if pitch_zone == "Bouncer":
            return f"{arm_prefix} Sharp Bouncer"
        return f"{arm_prefix} {speed_category} ({pitch_zone} • {line_str})"

    def _compute_shot_telemetry(
        self,
        full_trajectory: list[tuple[float, float] | None],
        fps: float,
        orig_w: int,
        orig_h: int,
        release_idx: int,
        bounce_idx: int | None,
        end_idx: int,
        batter_action: str,
        bowler_arm: str,
        pitch_surface_type: str,
        pose_data: dict[str, Any],
        quality_status: str,
        quality_score: float,
        is_estimated: bool,
        pitch_length_m: float = 20.12,
        physics_3d: dict[str, Any] | None = None,
        audio_contact: dict[str, Any] | None = None,
        obs_count: int = 0,
    ) -> dict[str, Any]:
        pitch_length_m = round(float(np.clip(pitch_length_m or 20.12, 8.0, 25.0)), 2)
        length_scale = pitch_length_m / 20.12
        flight_frames = max(1, end_idx - release_idx)
        flight_time_s = flight_frames / fps if fps > 0 else 0.50

        is_portrait = orig_h > orig_w
        y_bat_gnd, y_bowl_gnd = (0.42, 0.90) if is_portrait else (0.42, 0.88)
        y_bat_ground = y_bat_gnd * orig_h
        y_bowl_ground = y_bowl_gnd * orig_h

        # Use batsman's detected foot/knee/hip horizon to calibrate pitch depth at the far crease
        bat_pose_ankles: list[float] = []
        raw_poses = pose_data.get("poses_by_frame") or {}
        for p_dict in raw_poses.values():
            bpts = p_dict.get("batsman")
            if not bpts:
                continue
            anks = [bpts[i].y * orig_h for i in (27, 28) if i < len(bpts) and bpts[i].visibility >= 0.35]
            if anks:
                bat_pose_ankles.extend(anks)
            else:
                knees = [bpts[i].y * orig_h for i in (25, 26) if i < len(bpts) and bpts[i].visibility >= 0.35]
                if knees:
                    bat_pose_ankles.extend([ky + 0.04 * orig_h for ky in knees])
                else:
                    hips = [bpts[i].y * orig_h for i in (23, 24) if i < len(bpts) and bpts[i].visibility >= 0.35]
                    bat_pose_ankles.extend([hy + 0.085 * orig_h for hy in hips])
        if bat_pose_ankles:
            bat_foot_orig_y = float(np.median(bat_pose_ankles))
            y_bat_ground = max(0.32 * orig_h, min(0.60 * orig_h, bat_foot_orig_y - 0.015 * orig_h))

        rel_pt_obs = full_trajectory[release_idx] if 0 <= release_idx < len(full_trajectory) else None
        end_pt_obs = full_trajectory[end_idx] if 0 <= end_idx < len(full_trajectory) else None

        if bounce_idx is not None and 0 <= bounce_idx < len(full_trajectory) and full_trajectory[bounce_idx] is not None:
            bx, by = full_trajectory[bounce_idx]
            if by < y_bat_ground:
                top_y = min(by, end_pt_obs[1] if end_pt_obs else by)
                y_bat_ground = max(0.15 * orig_h, top_y - 0.03 * orig_h)
                y_bowl_ground = max(by + 0.18 * orig_h, y_bat_ground + 0.35 * orig_h)
            else:
                if not bat_pose_ankles and end_pt_obs is not None and end_pt_obs[1] < by:
                    est_bat_gnd = float(np.clip(end_pt_obs[1] + 0.04 * orig_h, 0.24 * orig_h, by - 0.015 * orig_h))
                    y_bat_ground = 0.72 * y_bat_ground + 0.28 * est_bat_gnd
                if rel_pt_obs is not None:
                    est_bowl_gnd = float(np.clip(rel_pt_obs[1] + 0.55 * orig_h, by + 0.14 * orig_h, 0.92 * orig_h))
                    y_bowl_ground = 0.72 * y_bowl_ground + 0.28 * est_bowl_gnd

            raw_ratio = float(np.clip((by - y_bat_ground) / max(1.0, y_bowl_ground - y_bat_ground), 0.01, 0.98))
            norm_depth = float(np.clip(raw_ratio ** 0.78, 0.02, 0.98))
            bounce_dist_m = round(norm_depth * pitch_length_m, 2)
        else:
            bounce_dist_m = None
            norm_depth = 0.05
            end_p = end_pt_obs or (orig_w * 0.5, orig_h * 0.45)
            bx, by = end_p[0], end_p[1]

        # Ball Speed & 3D Gravity PnP Physics override when camera is calibrated
        honest_gated = (quality_status == "tracking_failed") or (obs_count < 3)
        persp_scale = float(np.clip(((y_bowl_ground - y_bat_ground) / max(1.0, (y_bowl_gnd - y_bat_gnd) * orig_h)) ** 0.12, 0.94, 1.06)) * length_scale
        speed_kmh = None
        speed_mph = None
        measurement_method = (
            f"2D Fallback (3D calib failed: err {physics_3d.get('calib_err_px')}px)"
            if (physics_3d and physics_3d.get("calib_attempted") and not physics_3d.get("calib_valid"))
            else "2D Uncalibrated"
        )

        if honest_gated:
            bounce_dist_m = None
            measurement_method = "Not measured (insufficient ball detections)"
        elif physics_3d and physics_3d.get("valid"):
            speed_kmh = physics_3d.get("speed_kmh")
            speed_mph = physics_3d.get("speed_mph")
            if physics_3d.get("bounce_distance_m") is not None:
                bounce_dist_m = round(float(np.clip(physics_3d["bounce_distance_m"], 0.1, pitch_length_m - 0.5)), 2)
                norm_depth = float(np.clip(bounce_dist_m / max(1.0, pitch_length_m), 0.02, 0.98))
            err_px = physics_3d.get("calib_err_px")
            measurement_method = f"3D Gravity PnP (err {err_px}px)" if err_px is not None else "3D Gravity PnP"
        elif bounce_idx is not None and bounce_idx > release_idx and flight_time_s >= 0.15:
            pre_bounce_s = (bounce_idx - release_idx) / fps
            b_d = bounce_dist_m if bounce_dist_m is not None else (4.5 * length_scale)
            pre_dist_m = float(np.clip(((14.2 * length_scale) - 0.75 * b_d) * (persp_scale / max(0.3, length_scale)), 4.0, 14.5 * length_scale))
            if pre_bounce_s >= 0.08:
                raw_kmh = (pre_dist_m / pre_bounce_s) * 3.6
                speed_kmh = round(float(np.clip(raw_kmh, 55.0, 154.0)), 1)
                speed_mph = round(speed_kmh * 0.621371, 1)
        elif flight_time_s >= 0.16 and quality_status != "tracking_failed":
            raw_kmh = ((16.5 * persp_scale) / max(0.16, flight_time_s)) * 3.6
            speed_kmh = round(float(np.clip(raw_kmh, 55.0, 152.0)), 1)
            speed_mph = round(speed_kmh * 0.621371, 1)

        if honest_gated:
            pitch_zone, zone_color = "Not measured", "#8b92a3"
        elif bounce_dist_m is not None:
            if bounce_dist_m < 2.0 * length_scale:
                pitch_zone, zone_color = "Yorker", "#00FF88"
            elif bounce_dist_m < 4.0 * length_scale:
                pitch_zone, zone_color = "Full", "#00E5FF"
            elif bounce_dist_m < 7.0 * length_scale:
                pitch_zone, zone_color = "Good Length", "#FFD700"
            elif bounce_dist_m < 9.5 * length_scale:
                pitch_zone, zone_color = "Short / Back of Length", "#FF9100"
            else:
                pitch_zone, zone_color = "Bouncer", "#FF1744"
        else:
            pitch_zone, zone_color = "Full Toss", "#FF007F"

        if speed_kmh is not None and not honest_gated:
            if speed_kmh >= 140.0:
                speed_category = "Express Pace"
            elif speed_kmh >= 125.0:
                speed_category = "Fast-Medium"
            elif speed_kmh >= 105.0:
                speed_category = "Medium Pace"
            else:
                speed_category = "Slow / Spin"
        else:
            speed_category = "Not measured"

        # Line & lateral deviation
        center_x = orig_w * 0.49
        line_offset_norm = (bx - center_x) / (orig_w * 0.08)
        if honest_gated:
            line_str = "Not measured"
        elif line_offset_norm < -0.8:
            line_str = "Outside Off"
        elif line_offset_norm < -0.2:
            line_str = "Off Stump"
        elif line_offset_norm < 0.2:
            line_str = "Middle Stump"
        elif line_offset_norm < 0.8:
            line_str = "Leg Stump"
        else:
            line_str = "Down Leg Side"

        rel_pt = rel_pt_obs or (orig_w * 0.35, orig_h * 0.32)
        end_pt = end_pt_obs or (orig_w * 0.50, orig_h * 0.38)
        theta_in = math.atan2(bx - rel_pt[0], max(10.0, abs(by - rel_pt[1])))
        theta_out = math.atan2(end_pt[0] - bx, max(10.0, abs(end_pt[1] - by)))
        diff_turn = math.atan2(math.sin(theta_out - theta_in), math.cos(theta_out - theta_in))
        deviation_deg = round(min(14.0, abs(math.degrees(diff_turn))), 2) if (bounce_idx is not None and not honest_gated) else 0.0

        arm_label = "Left-arm" if str(bowler_arm).lower() == "left" else "Right-arm"
        delivery_type = (
            f"{arm_label} Delivery (Not Measured)"
            if honest_gated
            else self._derive_delivery_heading(pitch_zone, line_str, speed_category, deviation_deg, diff_turn, bowler_arm)
        )

        # Impact / Audio Confirmation
        if honest_gated:
            impact_label = "UNCERTAIN"
        elif audio_contact and audio_contact.get("contact_detected"):
            impact_label = "BAT HIT (AUDIO)"
        elif audio_contact and audio_contact.get("has_audio"):
            impact_label = "IMPACT (NO BAT AUDIO)"
        else:
            impact_label = "IMPACT"

        radar_x = round(float(np.clip(0.5 + (line_offset_norm * 0.25), 0.08, 0.92)), 2)
        radar_y = round(float(np.clip(norm_depth, 0.08, 0.92)), 2)
        rel_x_norm = round(float(np.clip(0.5 + ((rel_pt[0] - center_x) / (orig_w * 0.12)) * 0.22, 0.12, 0.88)), 2)
        imp_x_norm = round(float(np.clip(0.5 + ((end_pt[0] - center_x) / (orig_w * 0.08)) * 0.25, 0.08, 0.92)), 2)
        bounce_from_bowler_m = round(max(0.5, pitch_length_m - bounce_dist_m), 2) if bounce_dist_m is not None else None

        # Pitch Analysis breakdown
        if bounce_idx is not None and end_idx > bounce_idx and not honest_gated:
            reb_angle = round(math.degrees(math.atan2(max(1.0, by - end_pt[1]), max(1.0, abs(end_pt[0] - bx)))), 1)
        else:
            reb_angle = None

        bounce_behavior = (
            "Not measured" if honest_gated else (
                "Steep / High Bounce" if (reb_angle and reb_angle >= 55) else
                ("True / Even Bounce" if (reb_angle and reb_angle >= 35) else "Low / Skiddy Bounce")
            )
        )
        seam_rating = (
            "Not measured" if honest_gated else (
                f"Active Seam/Spin ({deviation_deg}°)" if deviation_deg >= 2.5 else
                (f"Subtle Movement ({deviation_deg}°)" if deviation_deg >= 1.0 else "True / Flat Carry")
            )
        )
        recommended_length = (
            "Re-trim or add 4-point pitch calibration so enough ball detections can be measured."
            if honest_gated else (
                "Target 4.5m–6.2m Good Length on top of off-stump to exploit lateral movement."
                if deviation_deg >= 2.0 else
                "Hit 5.0m–6.8m Good Length or mix in surprise yorkers/back-of-length balls."
            )
        )

        pitch_analysis = {
            "surface_type": pitch_surface_type,
            "landing_zone": pitch_zone,
            "bounce_distance_from_stumps_m": bounce_dist_m,
            "bounce_distance_from_bowler_m": bounce_from_bowler_m,
            "stump_line": line_str,
            "bounce_behavior": bounce_behavior,
            "rebound_angle_deg": reb_angle,
            "seam_turn_rating": seam_rating,
            "pace_carry": f"{speed_kmh} km/h ({speed_category})" if speed_kmh else speed_category,
            "recommended_length": recommended_length,
        }

        # FullTrack metrics: Off-pitch speed, release height/side, and Stumps Beehive arrival
        off_pitch_speed_kmh = None
        release_height_m = None
        release_lateral_m = None
        stumps_arrival: dict[str, Any] | None = None
        if not honest_gated and speed_kmh is not None:
            if physics_3d and physics_3d.get("valid"):
                off_pitch_speed_kmh = physics_3d.get("off_pitch_speed_kmh")
                release_height_m = physics_3d.get("release_height_m")
                release_lateral_m = physics_3d.get("release_lateral_m")
                stumps_arrival = physics_3d.get("stumps_arrival")
            else:
                off_pitch_speed_kmh = round(speed_kmh * (0.89 if bounce_idx is not None else 0.94), 1)
                x_est = round(float(np.clip(((end_pt[0] - center_x) / max(1.0, orig_w * 0.045)) * 0.1143, -0.45, 0.45)), 3)
                y_top_stump = max(0.08 * orig_h, y_bat_ground - 0.10 * orig_h)
                z_est = round(float(np.clip(((y_bat_ground - end_pt[1]) / max(8.0, y_bat_ground - y_top_stump)) * 0.7112, 0.04, 1.35)), 3)
                hit_s = abs(x_est) <= 0.15 and 0.0 <= z_est <= 0.73
                stumps_arrival = {
                    "x_m": x_est,
                    "z_m": z_est,
                    "hitting_stumps": hit_s,
                    "verdict": "Hitting Stumps" if hit_s else ("Going Over Stumps" if z_est > 0.73 else ("Missing Off" if x_est < -0.15 else "Missing Leg")),
                    "estimated": True,
                }

        telemetry = {
            "speed_kmh": speed_kmh,
            "speed_mph": speed_mph,
            "off_pitch_speed_kmh": off_pitch_speed_kmh,
            "release_height_m": release_height_m,
            "release_lateral_m": release_lateral_m,
            "stumps_arrival": stumps_arrival,
            "speed_category": speed_category,
            "flight_time_ms": int(flight_time_s * 1000),
            "pitch_zone": pitch_zone,
            "zone_color": zone_color,
            "bounce_distance_m": bounce_dist_m,
            "pitch_length_m": pitch_length_m,
            "line": line_str,
            "deviation_degrees": deviation_deg,
            "bowler_arm": arm_label,
            "delivery_type": delivery_type,
            "batter_action": batter_action,
            "impact_label": impact_label,
            "measurement_method": measurement_method,
            "honest_gated": honest_gated,
            "audio_contact": audio_contact or {"has_audio": False, "contact_detected": False, "reason": "not_run"},
            "physics_3d": physics_3d or {"valid": False},
            "release_frame": release_idx,
            "bounce_frame": bounce_idx,
            "end_frame": end_idx,
            "radar_coordinates": {"x": radar_x, "y": radar_y},
            "pitch_map": {
                "pitch_length_m": pitch_length_m,
                "pitch_width_m": 3.05,
                "bounce_distance_from_stumps_m": bounce_dist_m,
                "bounce_distance_from_bowler_m": bounce_from_bowler_m,
                "line_corridor": line_str,
                "length_zone": pitch_zone,
                "zone_color": zone_color,
                "release_x_norm": rel_x_norm,
                "landing_x_norm": radar_x,
                "landing_y_norm": radar_y,
                "impact_x_norm": imp_x_norm,
            },
            "pitch_analysis": pitch_analysis,
            "pose_summary": {
                "bowler": pose_data.get("bowler", {}),
                "batsman": pose_data.get("batsman", {}),
            },
            "estimated": is_estimated,
            "quality_status": quality_status,
            "quality_score": quality_score,
        }
        telemetry["shot_insights"] = self._generate_shot_insights(telemetry)
        return telemetry

    @staticmethod
    def _generate_shot_insights(telemetry: dict[str, Any]) -> dict[str, Any]:
        speed_kmh = telemetry.get("speed_kmh")
        speed_mph = telemetry.get("speed_mph")
        speed_cat = telemetry.get("speed_category") or "Medium Pace"
        zone = telemetry.get("pitch_zone") or "Good Length"
        dist_m = telemetry.get("bounce_distance_m")
        line = telemetry.get("line") or "Middle Stump"
        dev_deg = float(telemetry.get("deviation_degrees") or 0.0)
        arm = telemetry.get("bowler_arm") or "Right-arm"
        deliv_type = telemetry.get("delivery_type") or f"{zone} Delivery"
        bat_action = telemetry.get("batter_action") or "In Play"
        pitch_a = telemetry.get("pitch_analysis") or {}
        bowler_pose = (telemetry.get("pose_summary") or {}).get("bowler") or {}
        batsman_pose = (telemetry.get("pose_summary") or {}).get("batsman") or {}

        speed_txt = f"{speed_kmh} km/h ({speed_mph} mph)" if speed_kmh else "Pace delivery"
        dist_txt = f"{dist_m}m from batter's stumps" if dist_m is not None else "direct air flight (no bounce)"
        move_txt = (
            f"sharp {dev_deg}° lateral seam/spin movement"
            if dev_deg >= 3.0 else
            (f"subtle {dev_deg}° deviation off the pitch" if dev_deg >= 1.0 else "straight trajectory")
        )

        # Incorporate real MediaPipe pose biomechanics into bowler & batsman insights
        b_elb_max = (bowler_pose.get("elbow_angle") or {}).get("max")
        b_knee_max = (bowler_pose.get("front_knee_angle") or {}).get("max")
        bat_elb_avg = (batsman_pose.get("front_elbow_angle") or {}).get("avg")
        bat_knee_min = (batsman_pose.get("front_knee_angle") or {}).get("min")

        bowler_pose_note = ""
        if b_elb_max is not None:
            bowler_pose_note += f" Pose check: peak bowling elbow {b_elb_max}°"
            if b_knee_max is not None:
                bowler_pose_note += f", front knee brace {b_knee_max}°."
            else:
                bowler_pose_note += "."

        batsman_pose_note = ""
        if bat_elb_avg is not None:
            batsman_pose_note += f" Pose check: avg front elbow {bat_elb_avg}°"
            if bat_knee_min is not None:
                batsman_pose_note += f", min front knee flex {bat_knee_min}°."
            else:
                batsman_pose_note += "."

        bowler_what = f"{arm} {zone} delivery ({dist_txt}) on {line} at {speed_txt} with {move_txt}.{bowler_pose_note}"
        if zone == "Yorker":
            bowler_better = "Target the base of off/middle stump with late dip; avoid drifting onto the pads."
            bowler_tips = [
                "Release slightly later at the top of the delivery arc to keep the yorker flat.",
                "Maintain a braced front leg at release for consistent speed.",
            ]
        elif zone == "Full":
            bowler_better = "Pull length back 1m into the 4.5–6m Good Length corridor unless swinging late."
            bowler_tips = [
                "Keep the seam upright at release to encourage late swing.",
                "Attack the 4th-stump channel outside off to induce a false drive.",
            ]
        elif zone == "Good Length":
            bowler_better = (
                "Shift line 10–15 cm wider toward off-stump to challenge both bat edges."
                if line in ("Middle Stump", "Leg Stump", "Down Leg Side")
                else "Hold this 4.5–6.5m length and vary seam presentation slightly."
            )
            bowler_tips = [
                "Hit the top of off-stump consistently to force batter indecision.",
                "Snap the wrist firmly through release to maximize bounce and deviation.",
            ]
        elif "Short" in zone or zone == "Bouncer":
            bowler_better = "Direct short deliveries toward the body/helmet line rather than offering width outside off."
            bowler_tips = [
                "Brace the front knee at landing to transfer vertical force into steep bounce.",
                "Pair a short ball with a fuller nip-backer on the very next delivery.",
            ]
        else:
            bowler_better = "Release slightly earlier at the peak of the arm arc so the ball pitches in the yorker zone."
            bowler_tips = [
                "Relax the grip slightly at release to prevent full tosses.",
                "Drive the non-bowling arm down toward the hip during delivery.",
            ]

        batsman_what = f"Played '{bat_action}' against a {speed_txt} {zone} ball ({dist_txt}) on {line}.{batsman_pose_note}"
        act_l = bat_action.lower()
        if any(k in act_l for k in ("drive", "cover", "straight")):
            batsman_better = "Wait for the ball to arrive under the eyes and drive with full front-foot weight transfer."
            batsman_tips = [
                "Lead with the front shoulder and high front elbow toward the ball.",
                "Keep the head steady over the front knee through contact.",
            ]
        elif any(k in act_l for k in ("pull", "hook", "cut")):
            batsman_better = "Get back and across early and roll the wrists over the ball to keep the shot along the ground."
            batsman_tips = [
                "Pick the short length straight out of the bowler's hand.",
                "Pivot cleanly on the back leg while keeping eyes level.",
            ]
        else:
            batsman_better = "Commit decisively forward or back early and keep bat and front pad close together."
            batsman_tips = [
                "Play with soft hands under the eyes to control seam deviation.",
                "Watch the seam angle at release to anticipate inward or outward movement.",
            ]

        pitch_summary = (
            f"{pitch_a.get('surface_type', 'Cricket Pitch')} · {pitch_a.get('bounce_behavior', 'True Bounce')} · "
            f"{pitch_a.get('seam_turn_rating', 'Flat Carry')}. {pitch_a.get('recommended_length', '')}"
        )

        return {
            "summary": {
                "what_was_the_shot": (
                    f"{arm} delivered a {deliv_type} at {speed_txt} pitching {zone} ({dist_txt}) on {line}; "
                    f"batter played {bat_action}."
                ),
                "ball_speed": f"{speed_txt} • {speed_cat}",
                "pitch_landing": f"{zone} ({dist_txt}) • {line}",
                "pitch_summary": pitch_summary,
            },
            "bowler": {
                "what_was_bowled": bowler_what,
                "how_it_could_be_better": bowler_better,
                "tips_and_tricks": bowler_tips,
            },
            "batsman": {
                "what_was_the_shot": batsman_what,
                "how_it_could_be_better": batsman_better,
                "tips_and_tricks": batsman_tips,
            },
            "pitch": pitch_a,
        }

    def evaluate_multishot_best(self, tracked_shots: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not tracked_shots or len(tracked_shots) <= 1:
            return None
        zone_scores = {"Good Length": 38.0, "Yorker": 37.0, "Short / Back of Length": 28.0, "Full": 25.0, "Bouncer": 23.0, "Full Toss": 12.0}
        line_scores = {"Off Stump": 26.0, "Middle Stump": 25.0, "Outside Off": 20.0, "Leg Stump": 16.0, "Down Leg Side": 9.0}
        scored = []
        for idx, shot in enumerate(tracked_shots):
            t = shot.get("telemetry") or {}
            n = idx + 1
            zone = t.get("pitch_zone") or "Good Length"
            line = t.get("line") or "Middle Stump"
            speed = float(t.get("speed_kmh") or 115.0)
            dev = float(t.get("deviation_degrees") or 0.0)
            bat_act = str(t.get("batter_action") or "Shot played")
            b_score = round(min(99.0, zone_scores.get(zone, 26.0) + line_scores.get(line, 18.0) + min(20.0, max(5.0, (speed - 75.0) * 0.25)) + min(16.0, dev * 1.4)), 1)
            bat_base = 46.0 if any(k in bat_act.lower() for k in ("drive", "pull", "cut", "sweep")) else (18.0 if "beaten" in bat_act.lower() else 36.0)
            bat_score = round(min(99.0, bat_base + zone_scores.get(zone, 24.0) * 0.55 + min(15.0, max(3.0, (speed - 80.0) * 0.20))), 1)
            overall = round(0.52 * b_score + 0.48 * bat_score, 1)
            scored.append({
                "shot_index": n,
                "shot_id": shot.get("shot_id"),
                "title": shot.get("title") or f"Shot {n}",
                "overall_score": overall,
                "bowler_score": b_score,
                "batsman_score": bat_score,
                "bowler_why": f"Shot {n} pitched {zone} on {line} at {speed} km/h with {dev}° movement.",
                "batsman_why": f"Shot {n} executed '{bat_act}' against {speed} km/h {zone} on {line}.",
                "overall_why": f"Shot {n} scored highest overall ({overall}/100) across speed, length, and shot response.",
            })
        best_o = max(scored, key=lambda x: x["overall_score"])
        best_b = max(scored, key=lambda x: x["bowler_score"])
        best_bat = max(scored, key=lambda x: x["batsman_score"])
        return {
            "total_shots_compared": len(scored),
            "best_overall_shot": {"shot_index": best_o["shot_index"], "shot_id": best_o["shot_id"], "title": best_o["title"], "score": best_o["overall_score"], "why": best_o["overall_why"]},
            "best_bowler_delivery": {"shot_index": best_b["shot_index"], "shot_id": best_b["shot_id"], "title": best_b["title"], "score": best_b["bowler_score"], "why": best_b["bowler_why"]},
            "best_batsman_shot": {"shot_index": best_bat["shot_index"], "shot_id": best_bat["shot_id"], "title": best_bat["title"], "score": best_bat["batsman_score"], "why": best_bat["batsman_why"]},
        }

    # ------------------------------------------------------------------
    # Broadcast Rendering (2D Ball Path + Pose Skeletons + HUD + Mini-Radar)
    # ------------------------------------------------------------------
    def _render_broadcast_h264(
        self,
        frames: list[np.ndarray],
        trajectory: list[tuple[float, float] | None],
        trajectory_sources: dict[int, str],
        poses_by_frame: dict[int, Any],
        telemetry: dict[str, Any],
        fps: float,
        output_path: Path,
        show_pose: bool = True,
    ) -> None:
        h, w = frames[0].shape[:2]
        out_w = w - (w % 2)
        out_h = h - (h % 2)

        cmd = [
            self.ffmpeg_exe,
            "-y",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{out_w}x{out_h}",
            "-r", f"{fps:.4f}",
            "-i", "-",
            "-an",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "22",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(output_path),
        ]
        err_file = tempfile.TemporaryFile()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_file)

        rel_idx = telemetry["release_frame"]
        bnc_idx = telemetry.get("bounce_frame")
        end_idx = telemetry["end_frame"]
        status = telemetry.get("quality_status", "tracked")

        try:
            for idx, base_frame in enumerate(frames):
                frame = base_frame[:out_h, :out_w].copy()

                if show_pose and idx in poses_by_frame:
                    draw_poses_on_frame(frame, poses_by_frame[idx])

                # FullTrack Virtual Stumps Wireframe overlay (when PnP calibrated)
                v_stumps = (telemetry.get("physics_3d") or {}).get("virtual_stumps_px")
                if v_stumps:
                    for key_s, col_s in (("far", (0, 235, 190)), ("near", (80, 200, 255))):
                        s_info = v_stumps.get(key_s) or {}
                        for p0, p1 in s_info.get("stumps", []):
                            cv2.line(frame, (int(round(p0[0])), int(round(p0[1]))), (int(round(p1[0])), int(round(p1[1]))), col_s, 2, cv2.LINE_AA)
                        bail = s_info.get("bail")
                        if bail and len(bail) == 2:
                            cv2.line(frame, (int(round(bail[0][0])), int(round(bail[0][1]))), (int(round(bail[1][0])), int(round(bail[1][1]))), (255, 255, 255), 2, cv2.LINE_AA)

                self._render_hud_overlay(frame, telemetry)
                self._render_pitch_radar(frame, telemetry, bnc_idx is not None and idx >= bnc_idx)

                if idx >= rel_idx and status != "tracking_failed":
                    draw_up_to = min(idx, end_idx)
                    pts_draw = []
                    for p_idx in range(rel_idx, draw_up_to + 1):
                        pt = trajectory[p_idx]
                        if pt is not None:
                            pts_draw.append((int(round(pt[0])), int(round(pt[1])), p_idx, trajectory_sources.get(p_idx, "interpolated")))

                    uncertain_path = bool(telemetry.get("honest_gated") or telemetry.get("is_estimated") or status in ("estimated", "low_confidence"))
                    for i in range(len(pts_draw) - 1):
                        if uncertain_path and (i % 2 == 1):
                            continue
                        p1 = (pts_draw[i][0], pts_draw[i][1])
                        p2 = (pts_draw[i + 1][0], pts_draw[i + 1][1])
                        pf = pts_draw[i][2]
                        if bnc_idx is None or pf < bnc_idx:
                            glow_col, core_col = (255, 230, 0), (255, 255, 220)
                        else:
                            glow_col, core_col = (180, 0, 255), (235, 190, 255)
                        cv2.line(frame, p1, p2, glow_col, 4 if uncertain_path else 6, cv2.LINE_AA)
                        cv2.line(frame, p1, p2, core_col, 2, cv2.LINE_AA)

                    for px_i, py_i, pf, p_src in pts_draw:
                        if p_src == "observed":
                            cv2.circle(frame, (px_i, py_i), 2, (255, 255, 180) if (bnc_idx is None or pf < bnc_idx) else (240, 180, 255), -1, cv2.LINE_AA)

                    if trajectory[rel_idx] is not None:
                        rx, ry = int(round(trajectory[rel_idx][0])), int(round(trajectory[rel_idx][1]))
                        cv2.circle(frame, (rx, ry), 8, (0, 240, 255), 2, cv2.LINE_AA)
                        cv2.circle(frame, (rx, ry), 4, (0, 240, 255), -1, cv2.LINE_AA)
                        cv2.putText(frame, "RELEASE", (rx + 12, ry + 4), cv2.FONT_HERSHEY_DUPLEX, 0.42, (0, 240, 255), 1, cv2.LINE_AA)

                    if bnc_idx is not None and idx >= bnc_idx and trajectory[bnc_idx] is not None:
                        bx, by = int(round(trajectory[bnc_idx][0])), int(round(trajectory[bnc_idx][1]))
                        cv2.ellipse(frame, (bx, by), (16, 7), 0, 0, 360, (0, 255, 128), 2, cv2.LINE_AA)
                        cv2.circle(frame, (bx, by), 4, (255, 255, 255), -1, cv2.LINE_AA)
                        cv2.putText(frame, f"PITCH: {telemetry['pitch_zone'].upper()}", (bx + 18, by + 12), cv2.FONT_HERSHEY_DUPLEX, 0.42, (0, 255, 128), 1, cv2.LINE_AA)

                    if rel_idx <= idx <= end_idx and trajectory[idx] is not None:
                        cx, cy = int(round(trajectory[idx][0])), int(round(trajectory[idx][1]))
                        cv2.circle(frame, (cx, cy), 11, (255, 255, 255), 2, cv2.LINE_AA)
                        cv2.circle(frame, (cx, cy), 5, (0, 220, 255), -1, cv2.LINE_AA)

                    if idx >= end_idx and trajectory[end_idx] is not None:
                        ix, iy = int(round(trajectory[end_idx][0])), int(round(trajectory[end_idx][1]))
                        cv2.circle(frame, (ix, iy), 8, (0, 0, 255), 2, cv2.LINE_AA)
                        cv2.circle(frame, (ix, iy), 4, (255, 255, 255), -1, cv2.LINE_AA)
                        imp_txt = telemetry.get("impact_label", "IMPACT")
                        cv2.putText(frame, imp_txt, (ix + 14, iy - 6), cv2.FONT_HERSHEY_DUPLEX, 0.40, (0, 0, 255), 1, cv2.LINE_AA)
                        # FullTrack DRS Predicted Path forward to stumps
                        proj_pts = (telemetry.get("physics_3d") or {}).get("projected_to_stumps_px") or []
                        st_arr = telemetry.get("stumps_arrival") or {}
                        drs_col = (0, 255, 130) if st_arr.get("hitting_stumps") else (80, 140, 255)
                        for j in range(0, len(proj_pts) - 1, 2):
                            dp0 = (int(round(proj_pts[j][0])), int(round(proj_pts[j][1])))
                            dp1 = (int(round(proj_pts[j + 1][0])), int(round(proj_pts[j + 1][1])))
                            cv2.line(frame, dp0, dp1, drs_col, 2, cv2.LINE_AA)

                if proc.stdin is not None:
                    proc.stdin.write(frame.tobytes())
        finally:
            if proc.stdin is not None:
                proc.stdin.close()
            proc.wait()
            err_file.seek(0)
            stderr_txt = err_file.read().decode("utf-8", "ignore")
            err_file.close()
            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg encode failed: {stderr_txt[-500:]}")

    @staticmethod
    def _render_hud_overlay(frame: np.ndarray, telemetry: dict[str, Any]) -> None:
        hud_w, hud_h = 266, 108
        x1, y1 = 14, 14
        x2, y2 = x1 + hud_w, y1 + hud_h
        ov = frame.copy()
        cv2.rectangle(ov, (x1, y1), (x2, y2), (15, 18, 26), -1)
        cv2.addWeighted(ov, 0.78, frame, 0.22, 0, frame)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (45, 55, 78), 1)

        status = telemetry.get("quality_status", "tracked")
        is_3d = str(telemetry.get("measurement_method", "")).startswith("3D")
        mode_tag = "3D PNP + POSE" if is_3d else "2D + POSE"
        title_map = {
            "tracked": (f"LOCAL AI {mode_tag} [TRACKED]", (0, 240, 255)),
            "estimated": (f"LOCAL AI {mode_tag} [ESTIMATED]", (0, 185, 255)),
            "low_confidence": (f"LOCAL AI {mode_tag} [LOW CONF]", (0, 155, 255)),
            "needs_review": (f"LOCAL AI {mode_tag} [REVIEW]", (0, 130, 255)),
            "tracking_failed": ("LOCAL AI [POSE ONLY]", (80, 160, 255)),
        }
        hdr, col = title_map.get(status, ("LOCAL AI", (0, 240, 255)))
        cv2.putText(frame, hdr, (x1 + 10, y1 + 20), cv2.FONT_HERSHEY_DUPLEX, 0.36, col, 1, cv2.LINE_AA)

        spd = telemetry.get("speed_kmh")
        if telemetry.get("honest_gated") or spd is None:
            spd_str = "Speed: Not measured"
        else:
            spd_str = f"{spd} km/h ({telemetry.get('speed_mph')} mph)"
        cv2.putText(frame, spd_str, (x1 + 10, y1 + 44), cv2.FONT_HERSHEY_DUPLEX, 0.48, (255, 255, 220), 1, cv2.LINE_AA)
        cv2.putText(frame, f"{telemetry.get('bowler_arm')} | {telemetry.get('pitch_zone')}", (x1 + 10, y1 + 66), cv2.FONT_HERSHEY_DUPLEX, 0.37, (180, 200, 220), 1, cv2.LINE_AA)
        audio_info = telemetry.get("audio_contact") or {}
        audio_tag = " | BAT HIT" if audio_info.get("contact_detected") else ""
        cv2.putText(frame, f"{telemetry.get('line')} | DEV: {telemetry.get('deviation_degrees', 0.0)} deg{audio_tag}", (x1 + 10, y1 + 88), cv2.FONT_HERSHEY_DUPLEX, 0.35, (0, 255, 180), 1, cv2.LINE_AA)

    @staticmethod
    def _render_pitch_radar(frame: np.ndarray, telemetry: dict[str, Any], bounce_happened: bool) -> None:
        h, w = frame.shape[:2]
        rw, rh = 110, 160
        rx1, ry1 = w - rw - 16, h - rh - 16
        rx2, ry2 = rx1 + rw, ry1 + rh
        ov = frame.copy()
        cv2.rectangle(ov, (rx1, ry1), (rx2, ry2), (18, 22, 32), -1)
        cv2.addWeighted(ov, 0.82, frame, 0.18, 0, frame)
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (50, 60, 85), 1)

        pw = 44
        px1, px2 = rx1 + (rw - pw) // 2, rx1 + (rw + pw) // 2
        py1, py2 = ry1 + 20, ry2 - 20
        cv2.rectangle(frame, (px1, py1), (px2, py2), (35, 45, 60), -1)
        cv2.rectangle(frame, (px1, py1), (px2, py2), (70, 85, 115), 1)
        cv2.line(frame, (px1 - 5, py1 + 8), (px2 + 5, py1 + 8), (200, 200, 200), 1)
        cv2.line(frame, (px1 - 5, py2 - 8), (px2 + 5, py2 - 8), (200, 200, 200), 1)
        cv2.putText(frame, "PITCH RADAR", (rx1 + 14, ry1 + 13), cv2.FONT_HERSHEY_DUPLEX, 0.32, (0, 240, 255), 1, cv2.LINE_AA)

        if bounce_happened and telemetry.get("quality_status") != "tracking_failed":
            coords = telemetry.get("radar_coordinates", {"x": 0.5, "y": 0.6})
            bx = int(px1 + coords["x"] * pw)
            by = int(py1 + coords["y"] * (py2 - py1))
            cv2.circle(frame, (bx, by), 7, (0, 255, 128), 1, cv2.LINE_AA)
            cv2.circle(frame, (bx, by), 3, (0, 255, 255), -1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Stage 2: Full Local Tracking, Pose, Speed, Bounce, Pitch & Rendering
    # ------------------------------------------------------------------
    def track_and_annotate_shot(
        self,
        shot_data: dict[str, Any],
        output_dir: Path,
        show_pose: bool = True,
        pitch_length_m: float = 20.12,
        pitch_calibration: list[list[float]] | None = None,
        stump_calibration: dict[str, list[float]] | None = None,
    ) -> dict[str, Any]:
        pitch_length_m = round(float(np.clip(pitch_length_m or 20.12, 8.0, 25.0)), 2)
        shot_id = shot_data["shot_id"]
        shot_video_path = shot_data["file_path"]
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(exist_ok=True, parents=True)

        cap = cv2.VideoCapture(shot_video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if fps <= 1.0 or fps > 240.0:
            fps = 30.0
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        frames: list[np.ndarray] = []
        while True:
            ret, fr = cap.read()
            if not ret:
                break
            fh, fw = fr.shape[:2]
            if max(fh, fw) > 1280:
                sc = 1280.0 / float(max(fh, fw))
                fr = cv2.resize(fr, (int(round(fw * sc)) & ~1, int(round(fh * sc)) & ~1), interpolation=cv2.INTER_AREA)
            frames.append(fr)
        cap.release()

        if not frames:
            raise RuntimeError(f"No frames in {shot_video_path}")

        orig_h, orig_w = frames[0].shape[:2]

        n_frames = len(frames)
        trimmed_ts = shot_data.get("trimmed_timestamps", {})
        rel_release = float(trimmed_ts.get("rel_release_sec", 1.0))
        rel_bounce = trimmed_ts.get("rel_bounce_sec")
        rel_end = float(trimmed_ts.get("rel_end_sec", min(n_frames / fps - 0.1, rel_release + 0.85)))
        has_bounce_flag = bool(shot_data.get("has_bounce", True))

        ax0, ay0, ax1, ay1 = self._detect_active_content_roi(frames)
        has_crop = ax0 > 0 or ay0 > 0 or ax1 < orig_w or ay1 < orig_h
        work_frames = [f[ay0:ay1, ax0:ax1] for f in frames] if has_crop else frames
        work_w = ax1 - ax0 if has_crop else orig_w
        work_h = ay1 - ay0 if has_crop else orig_h

        # 1. Run MediaPipe Pose Estimation (Bowler & Zoomed Batsman)
        pose_data = analyze_poses_in_frames(
            frames, fps, self.model_path, release_hint_frame=int(round(rel_release * fps))
        )
        bowler_arm = pose_data.get("detected_arm") or shot_data.get("bowler_arm", "right")
        pose_rel_frame = pose_data.get("pose_release_frame")
        pose_rel_wrist = pose_data.get("pose_release_wrist")
        if pose_rel_wrist is not None and has_crop:
            pose_rel_wrist = (pose_rel_wrist[0] - ax0, pose_rel_wrist[1] - ay0)
        poses_work = pose_data.get("poses_by_frame", {})
        person_boxes = pose_data.get("person_boxes_by_frame", {})
        if has_crop and person_boxes:
            person_boxes = {
                k: [((b[0] * orig_w - ax0) / work_w, (b[1] * orig_h - ay0) / work_h, (b[2] * orig_w - ax0) / work_w, (b[3] * orig_h - ay0) / work_h) for b in v]
                for k, v in person_boxes.items()
            }

        # Derive tight pitch corridor ROI when Virtual Stumps or 4-pt pitch corners are provided
        pitch_roi_norm: tuple[float, float, float, float] | None = None
        if stump_calibration and stump_calibration.get("far_stumps"):
            fs = stump_calibration["far_stumps"]
            ns = stump_calibration.get("near_stumps") or fs
            x0_r = max(0.05, min(fs[0], ns[0], fs[2], ns[2]) - 0.16)
            x1_r = min(0.95, max(fs[0], ns[0], fs[2], ns[2]) + 0.16)
            y0_r = max(0.04, min(fs[1], ns[1], fs[3], ns[3]) - 0.18)
            y1_r = min(0.96, max(fs[1], ns[1], fs[3], ns[3]) + 0.08)
            if (x1_r - x0_r) >= 0.15 and (y1_r - y0_r) >= 0.15:
                pitch_roi_norm = (x0_r, y0_r, x1_r, y1_r)

        # 2. Run Spatio-Temporal Ballistic CV Tracker anchored by Pose + Zoomed Neural Cricket-Ball YOLO
        cv_traj, f_rel_cv, f_bnc_cv, f_end_cv, cv_detections, _ = self._extract_ball_trajectory_cv(
            frames=work_frames,
            fps=fps,
            rel_release_sec=rel_release,
            rel_end_sec=rel_end,
            has_bounce=has_bounce_flag,
            pose_release_frame=pose_rel_frame,
            pose_release_wrist=pose_rel_wrist,
            poses_by_frame=poses_work,
            person_boxes_by_frame=person_boxes,
            pitch_roi_norm=pitch_roi_norm,
        )

        # Fallback scan if initial window was short
        if len(cv_detections) < 5 and (n_frames / fps) >= 2.4:
            for cand_r in (0.6, 1.1, 1.6, 2.2, max(0.3, rel_release - 0.5), rel_release + 0.5):
                if cand_r >= (n_frames / fps) - 0.4:
                    continue
                alt_t, alt_r, alt_b, alt_e, alt_d, _ = self._extract_ball_trajectory_cv(
                    frames=work_frames, fps=fps, rel_release_sec=cand_r, rel_end_sec=cand_r + 0.9, has_bounce=has_bounce_flag,
                    pose_release_frame=pose_rel_frame, pose_release_wrist=pose_rel_wrist, poses_by_frame=poses_work,
                    person_boxes_by_frame=person_boxes, pitch_roi_norm=pitch_roi_norm,
                )
                if alt_r is not None and alt_e is not None and len(alt_d) > len(cv_detections):
                    cv_traj, f_rel_cv, f_bnc_cv, f_end_cv, cv_detections = alt_t, alt_r, alt_b, alt_e, alt_d
                    if len(cv_detections) >= 8:
                        break

        if f_rel_cv is not None and f_end_cv is not None:
            rel_eff = f_rel_cv / fps
            bnc_eff = (f_bnc_cv / fps) if f_bnc_cv is not None else None
            end_eff = f_end_cv / fps
            is_est_prior = len(cv_detections) < 5
        else:
            p_rel_f = pose_data.get("pose_release_frame")
            rel_eff = (p_rel_f / fps) if p_rel_f is not None else rel_release
            bnc_eff = rel_bounce if rel_bounce is not None else min((n_frames - 3) / fps, rel_eff + 0.42)
            end_eff = min((n_frames - 1) / fps, max(rel_eff + 0.65, rel_end))
            is_est_prior = True

        # 3. Trajectory Fitting & Bounce Localization
        full_traj, rel_idx, bnc_idx, end_idx, traj_stats = self._fit_trajectory_and_find_bounce(
            filtered_detections=cv_detections,
            n_frames=n_frames,
            fps=fps,
            rel_release_sec=rel_eff,
            rel_bounce_sec=bnc_eff,
            rel_end_sec=end_eff,
            has_bounce_flag=has_bounce_flag,
        )

        # Anchor pose wrist release if ball release had no observation
        if full_traj[rel_idx] is None and pose_data.get("pose_release_wrist") is not None:
            pw = pose_data["pose_release_wrist"]
            full_traj[rel_idx] = (round(pw[0] - (ax0 if has_crop else 0), 1), round(pw[1] - (ay0 if has_crop else 0), 1))

        # Quality assessment
        obs_count = traj_stats["observed_count"]
        obs_ratio = obs_count / float(max(1, end_idx - rel_idx + 1))
        if obs_count < 2 or obs_ratio < 0.15:
            quality_status, quality_score, is_est = "tracking_failed", 0.25, True
        elif (obs_ratio >= 0.30 or obs_count >= 6) and not is_est_prior:
            quality_status, quality_score, is_est = "tracked", round(min(0.98, 0.65 + 0.35 * obs_ratio), 2), False
        else:
            quality_status, quality_score, is_est = "estimated", round(min(0.80, 0.40 + 0.40 * obs_ratio), 2), True

        # 4. OpenCLIP Scene Classification + Audio Contact + Optional 3D PnP Physics
        scene_cls = classify_delivery_scene(frames, rel_idx, bnc_idx, end_idx)
        audio_contact = detect_bat_contact_audio(
            video_path=shot_video_path,
            ffmpeg_exe=self.ffmpeg_exe,
            fps=fps,
            search_start_sec=max(0.10, (rel_idx + 2) / fps),
            search_end_sec=min(n_frames / fps, (end_idx + 4) / fps),
        )

        # Shift trajectory coordinates back to full frame if cropped (also aligns with normalized 4-pt UI calibration)
        full_traj_orig = (
            [(round(pt[0] + ax0, 1), round(pt[1] + ay0, 1)) if pt is not None else None for pt in full_traj]
            if has_crop else full_traj
        )

        has_stump_cal = bool(stump_calibration and stump_calibration.get("far_stumps"))
        has_pitch_cal = bool(pitch_calibration and len(pitch_calibration) == 4)
        physics_3d: dict[str, Any] = {"valid": False, "calib_attempted": has_stump_cal or has_pitch_cal}
        if has_stump_cal or has_pitch_cal:
            calib = (
                calibrate_stumps_pnp(stump_calibration, orig_w, orig_h, pitch_length_m=pitch_length_m)
                if has_stump_cal
                else calibrate_pitch_pnp(pitch_calibration, orig_w, orig_h, pitch_length_m=pitch_length_m)
            )
            physics_3d["calib_valid"] = bool(calib.get("valid"))
            physics_3d["calib_err_px"] = calib.get("calib_err_px")
            physics_3d["calib_mode"] = calib.get("calib_mode")
            physics_3d["virtual_stumps_px"] = calib.get("virtual_stumps_px")
            if calib.get("valid"):
                obs_for_3d = [
                    (idx, float(full_traj_orig[idx][0]), float(full_traj_orig[idx][1]))
                    for idx in range(rel_idx, min(len(full_traj_orig), end_idx + 1))
                    if full_traj_orig[idx] is not None and traj_stats["trajectory_sources"].get(idx) == "observed"
                ]
                fit_res = fit_3d_gravity_trajectory(obs_for_3d, fps, rel_idx, bnc_idx, calib)
                physics_3d.update(fit_res)

        # 5. Calibrated Telemetry + Pitch Analysis + Pose Insights
        telemetry = self._compute_shot_telemetry(
            full_trajectory=full_traj,
            fps=fps,
            orig_w=work_w,
            orig_h=work_h,
            release_idx=rel_idx,
            bounce_idx=bnc_idx,
            end_idx=end_idx,
            batter_action=scene_cls["batter_action"],
            bowler_arm=bowler_arm,
            pitch_surface_type=scene_cls["pitch_surface_type"],
            pose_data=pose_data,
            quality_status=quality_status,
            quality_score=quality_score,
            is_estimated=is_est,
            pitch_length_m=pitch_length_m,
            physics_3d=physics_3d,
            audio_contact=audio_contact,
            obs_count=obs_count,
        )

        # Honest confidence check: flag tracks pinned to speed clamps or too few observations
        spd_val = telemetry.get("speed_kmh")
        speed_clamped = spd_val is not None and (spd_val <= 55.1 or spd_val >= 153.9) and not physics_3d.get("valid")
        if quality_status == "tracked" and (speed_clamped or obs_count < 4):
            quality_status = "low_confidence"
            quality_score = round(min(quality_score, 0.55), 2)
            is_est = True
            telemetry["quality_status"] = quality_status
            telemetry["quality_score"] = quality_score
            telemetry["is_estimated"] = is_est
            telemetry["estimated"] = is_est
        telemetry["speed_clamped"] = bool(speed_clamped)

        full_traj = full_traj_orig

        # 6. Render Browser-Playable H.264 MP4
        annotated_name = f"{shot_id}_annotated.mp4"
        annotated_path = output_dir / annotated_name
        self._render_broadcast_h264(
            frames=frames,
            trajectory=full_traj,
            trajectory_sources=traj_stats["trajectory_sources"],
            poses_by_frame=pose_data.get("poses_by_frame", {}),
            telemetry=telemetry,
            fps=fps,
            output_path=annotated_path,
            show_pose=show_pose,
        )

        shot_idx_num = shot_data.get("shot_index", 1)
        resolved_title = f"Shot {shot_idx_num}: {telemetry['delivery_type']}"

        return {
            "shot_id": shot_id,
            "title": resolved_title,
            "video_url": f"/api/video/{annotated_name}",
            "download_url": f"/api/download/{annotated_name}",
            "fps": round(fps, 2),
            "telemetry": telemetry,
            "pitch_map": telemetry["pitch_map"],
            "pitch_analysis": telemetry["pitch_analysis"],
            "pose_summary": telemetry["pose_summary"],
            "shot_insights": telemetry["shot_insights"],
            "delivery_type": telemetry["delivery_type"],
            "batter_action": telemetry["batter_action"],
            "has_bounce": bnc_idx is not None,
            "estimated": is_est,
            "status": quality_status,
            "quality_status": quality_status,
            "quality_score": quality_score,
            "trajectory_points_count": sum(1 for p in full_traj if p is not None),
        }

"""FullTrack-style 3D virtual-stumps / pitch camera calibration (cv2.solvePnP),
gravity-constrained trajectory solver (g = 9.81 m/s^2), and DRS / Stumps Beehive projection.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares

# ICC regulation dimensions
CREASE_HALF_WIDTH_M = 1.32   # 8 ft 8 in batting crease half-width
STUMP_HALF_WIDTH_M = 0.1143  # 9 in (22.86 cm) / 2
STUMP_HEIGHT_M = 0.7112      # 28 in (71.12 cm)
BALL_RADIUS_M = 0.036        # ~7.2 cm diameter
PITCH_WIDTH_M = 3.05
GRAVITY_MPS2 = 9.81


def _project_virtual_stumps(
    K: np.ndarray, rvec: np.ndarray, tvec: np.ndarray, pitch_length_m: float
) -> dict[str, Any]:
    """Project both ends' 3-stump wireframes + bails into 2D image coordinates."""
    out: dict[str, Any] = {}
    xs = (-STUMP_HALF_WIDTH_M, 0.0, STUMP_HALF_WIDTH_M)
    for key, y_m in (("far", pitch_length_m), ("near", 0.0)):
        pts3 = []
        for sx in xs:
            pts3.append([sx, y_m, 0.0])
            pts3.append([sx, y_m, STUMP_HEIGHT_M])
        arr = np.array(pts3, dtype=np.float64).reshape(-1, 1, 3)
        proj, _ = cv2.projectPoints(arr, rvec, tvec, K, None)
        uv = proj.reshape(-1, 2)
        out[key] = {
            "stumps": [
                [[round(float(uv[i * 2][0]), 1), round(float(uv[i * 2][1]), 1)],
                 [round(float(uv[i * 2 + 1][0]), 1), round(float(uv[i * 2 + 1][1]), 1)]]
                for i in range(3)
            ],
            "bail": [
                [round(float(uv[1][0]), 1), round(float(uv[1][1]), 1)],
                [round(float(uv[5][0]), 1), round(float(uv[5][1]), 1)],
            ],
        }
    return out


def calibrate_stumps_pnp(
    stump_calibration: dict[str, list[float]] | None,
    img_w: int,
    img_h: int,
    pitch_length_m: float = 20.12,
) -> dict[str, Any]:
    """FullTrack-style calibration from aligned Far & Near Stumps bounding boxes.

    Each box is normalized [x0, y0, x1, y1] framing the 3 stumps (0.2286m wide x 0.7112m tall).
    """
    if not stump_calibration or not isinstance(stump_calibration, dict):
        return {"valid": False, "calib_err_px": None, "reason": "missing_stump_boxes"}

    far_box = stump_calibration.get("far_stumps")
    near_box = stump_calibration.get("near_stumps")
    if not far_box or len(far_box) != 4:
        return {"valid": False, "calib_err_px": None, "reason": "missing_far_stumps"}

    L = float(np.clip(pitch_length_m, 10.0, 24.0))

    def _box_to_corners(box: list[float], y_m: float) -> tuple[list[list[float]], list[list[float]]]:
        x0, x1 = sorted((float(box[0]) * img_w, float(box[2]) * img_w))
        y0, y1 = sorted((float(box[1]) * img_h, float(box[3]) * img_h))
        # Clamp minimal box size so degenerate clicks fail cleanly
        obj = [
            [-STUMP_HALF_WIDTH_M, y_m, STUMP_HEIGHT_M],
            [STUMP_HALF_WIDTH_M, y_m, STUMP_HEIGHT_M],
            [STUMP_HALF_WIDTH_M, y_m, 0.0],
            [-STUMP_HALF_WIDTH_M, y_m, 0.0],
        ]
        # Note: in image coords top=y0 (Z=0.7112), bottom=y1 (Z=0)
        img = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        return obj, img

    far_obj, far_img = _box_to_corners(far_box, L)
    if (far_img[2][1] - far_img[0][1]) < 6.0 or (far_img[1][0] - far_img[0][0]) < 3.0:
        return {"valid": False, "calib_err_px": None, "reason": "far_stumps_too_small"}

    obj_list = list(far_obj)
    img_list = list(far_img)
    has_near = bool(near_box and len(near_box) == 4)
    if has_near:
        near_obj, near_img = _box_to_corners(near_box, 0.0)
        if (near_img[2][1] - near_img[0][1]) >= 8.0 and (near_img[1][0] - near_img[0][0]) >= 4.0:
            obj_list.extend(near_obj)
            img_list.extend(near_img)
        else:
            has_near = False

    obj_pts = np.array(obj_list, dtype=np.float64)
    img_pts = np.array(img_list, dtype=np.float64)

    best_calib: dict[str, Any] | None = None
    max_dim = float(max(img_w, img_h))
    pnp_flag = cv2.SOLVEPNP_EPNP if has_near else cv2.SOLVEPNP_IPPE
    for f_mult in (0.75, 0.90, 1.05, 1.25, 1.45, 1.70):
        f_px = max_dim * f_mult
        K = np.array(
            [
                [f_px, 0.0, img_w * 0.5],
                [0.0, f_px, img_h * 0.5],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        try:
            ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, None, flags=pnp_flag)
            if ok:
                ok, rvec, tvec = cv2.solvePnP(
                    obj_pts, img_pts, K, None, rvec=rvec, tvec=tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE
                )
        except Exception:
            continue
        if not ok:
            continue
        proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, None)
        proj_2d = proj.reshape(-1, 2)
        err_px = float(np.sqrt(np.mean(np.sum((proj_2d - img_pts) ** 2, axis=1))))
        if best_calib is None or err_px < best_calib["calib_err_px"]:
            best_calib = {
                "valid": err_px <= 18.0,
                "calib_mode": "virtual_stumps",
                "calib_err_px": round(err_px, 2),
                "K": K,
                "rvec": rvec,
                "tvec": tvec,
                "pitch_length_m": L,
                "focal_mult": f_mult,
                "has_near_stumps": has_near,
                "virtual_stumps_px": _project_virtual_stumps(K, rvec, tvec, L),
            }

    if best_calib is None:
        return {"valid": False, "calib_err_px": None, "reason": "stumps_solvePnP_failed"}
    return best_calib


def calibrate_pitch_pnp(
    pitch_points_norm: list[list[float]] | list[tuple[float, float]],
    img_w: int,
    img_h: int,
    pitch_length_m: float = 20.12,
) -> dict[str, Any]:
    """Calibrate camera pose P = K[R|t] from 4 pitch crease corners on the flat ground plane (Z=0)."""
    if not pitch_points_norm or len(pitch_points_norm) != 4:
        return {"valid": False, "calib_err_px": None, "reason": "Need exactly 4 pitch points"}

    L = float(np.clip(pitch_length_m, 10.0, 24.0))
    obj_pts = np.array(
        [
            [-CREASE_HALF_WIDTH_M, L, 0.0],
            [CREASE_HALF_WIDTH_M, L, 0.0],
            [CREASE_HALF_WIDTH_M, 0.0, 0.0],
            [-CREASE_HALF_WIDTH_M, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    img_pts = np.array(
        [[float(pt[0]) * img_w, float(pt[1]) * img_h] for pt in pitch_points_norm],
        dtype=np.float64,
    )

    best_calib: dict[str, Any] | None = None
    max_dim = float(max(img_w, img_h))
    for f_mult in (0.80, 1.00, 1.25, 1.60):
        f_px = max_dim * f_mult
        K = np.array(
            [
                [f_px, 0.0, img_w * 0.5],
                [0.0, f_px, img_h * 0.5],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        try:
            ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, None, flags=cv2.SOLVEPNP_IPPE)
        except Exception:
            continue
        if not ok:
            continue
        proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, None)
        proj_2d = proj.reshape(-1, 2)
        err_px = float(np.sqrt(np.mean(np.sum((proj_2d - img_pts) ** 2, axis=1))))
        if best_calib is None or err_px < best_calib["calib_err_px"]:
            best_calib = {
                "valid": err_px <= 18.0,
                "calib_mode": "pitch_4pt",
                "calib_err_px": round(err_px, 2),
                "K": K,
                "rvec": rvec,
                "tvec": tvec,
                "pitch_length_m": L,
                "focal_mult": f_mult,
                "virtual_stumps_px": _project_virtual_stumps(K, rvec, tvec, L),
            }

    if best_calib is None:
        return {"valid": False, "calib_err_px": None, "reason": "solvePnP failed"}
    return best_calib


def fit_3d_gravity_trajectory(
    observations: list[tuple[int, float, float]],
    fps: float,
    release_idx: int,
    bounce_idx: int | None,
    calib: dict[str, Any],
) -> dict[str, Any]:
    """Fit 3D FullTrack physics (g = 9.81 m/s^2, restitution ez, seam/spin dVx) & project through stumps."""
    if not calib or not calib.get("valid"):
        return {"valid": False, "reason": "uncalibrated"}
    if len(observations) < 5:
        return {"valid": False, "reason": f"insufficient_points ({len(observations)} < 5)"}

    L = float(calib["pitch_length_m"])
    K = calib["K"]
    rvec = calib["rvec"]
    tvec = calib["tvec"]

    obs_f = np.array([float(o[0]) for o in observations], dtype=np.float64)
    obs_uv = np.array([[float(o[1]), float(o[2])] for o in observations], dtype=np.float64)
    t_rel = (obs_f - float(release_idx)) / float(max(1.0, fps))
    has_bnc = bounce_idx is not None and bounce_idx > release_idx
    t_bnc = ((float(bounce_idx) - float(release_idx)) / float(max(1.0, fps))) if has_bnc else 99.0

    R, _ = cv2.Rodrigues(rvec)
    cam_pos = -R.T @ tvec.reshape(3)
    g_sign = -1.0 if cam_pos[2] >= 0 else 1.0
    z_ground_sign = -g_sign

    def _eval_3d_at(t_arr: np.ndarray, params: np.ndarray) -> np.ndarray:
        X0, Y0, Z0, Vx, Vy, Vz, ez, dvx = params
        Z0_s = Z0 * z_ground_sign
        Vz_s = Vz * z_ground_sign
        pts3 = np.zeros((len(t_arr), 3), dtype=np.float64)
        for i, t in enumerate(t_arr):
            if not has_bnc or t <= t_bnc:
                x = X0 + Vx * t
                y = Y0 + Vy * t
                z = Z0_s + Vz_s * t + 0.5 * g_sign * GRAVITY_MPS2 * (t ** 2)
            else:
                xb = X0 + Vx * t_bnc
                yb = Y0 + Vy * t_bnc
                zb = Z0_s + Vz_s * t_bnc + 0.5 * g_sign * GRAVITY_MPS2 * (t_bnc ** 2)
                vz_b = Vz_s + g_sign * GRAVITY_MPS2 * t_bnc
                dt_a = t - t_bnc
                x = xb + (Vx + dvx) * dt_a
                y = yb + Vy * dt_a
                vz_after = -ez * vz_b
                z = zb + vz_after * dt_a + 0.5 * g_sign * GRAVITY_MPS2 * (dt_a ** 2)
            pts3[i] = (x, y, z)
        return pts3

    def _residuals(params: np.ndarray) -> np.ndarray:
        pts3 = _eval_3d_at(t_rel, params)
        proj, _ = cv2.projectPoints(pts3.reshape(-1, 1, 3), rvec, tvec, K, None)
        res = (proj.reshape(-1, 2) - obs_uv).ravel()
        if has_bnc:
            Z0, Vz = params[2], params[5]
            zb_m = Z0 + Vz * t_bnc - 0.5 * GRAVITY_MPS2 * (t_bnc ** 2)
            res = np.append(res, zb_m * 18.0)
        return res

    y0_init = min(2.0, 0.10 * L)
    vy_init = L / max(0.35, float(np.max(t_rel)))
    p0 = np.array([0.0, y0_init, 1.95, 0.0, vy_init, -1.5, 0.65, 0.0], dtype=np.float64)
    lb = np.array([-2.2, 0.0, 1.35, -6.0, 12.0, -10.0, 0.30, -5.0], dtype=np.float64)
    ub = np.array([2.2, 4.5, 2.55, 6.0, 46.0, 4.0, 0.92, 5.0], dtype=np.float64)

    try:
        sol = least_squares(_residuals, p0, bounds=(lb, ub), max_nfev=140, loss="soft_l1", f_scale=4.0)
    except Exception as exc:
        return {"valid": False, "reason": f"fit_error: {exc}"}

    pts3_fit = _eval_3d_at(t_rel, sol.x)
    proj_fit, _ = cv2.projectPoints(pts3_fit.reshape(-1, 1, 3), rvec, tvec, K, None)
    uv_err = np.sqrt(np.sum((proj_fit.reshape(-1, 2) - obs_uv) ** 2, axis=1))
    fit_rmse_px = float(np.sqrt(np.mean(uv_err ** 2)))

    X0, Y0, Z0, Vx, Vy, Vz, ez, dvx = [float(v) for v in sol.x]
    speed_mps = math.sqrt(Vx * Vx + Vy * Vy + Vz * Vz)
    speed_kmh = round(speed_mps * 3.6, 1)
    speed_mph = round(speed_kmh * 0.621371, 1)

    # Speed off pitch (post-bounce 3D velocity with typical turf horizontal friction 0.91)
    if has_bnc:
        vz_b_mag = abs(Vz - GRAVITY_MPS2 * t_bnc)
        vx_post = Vx + dvx
        vy_post = Vy * 0.91
        vz_post = ez * vz_b_mag
        off_pitch_kmh = round(math.sqrt(vx_post * vx_post + vy_post * vy_post + vz_post * vz_post) * 3.6, 1)
    else:
        off_pitch_kmh = round(speed_kmh * 0.94, 1)

    bounce_dist_from_bat_m = None
    bounce_x_m = None
    if has_bnc:
        xb_m = X0 + Vx * t_bnc
        yb_m = Y0 + Vy * t_bnc
        bounce_dist_from_bat_m = round(float(np.clip(L - yb_m, 0.0, L)), 2)
        bounce_x_m = round(float(np.clip(xb_m, -PITCH_WIDTH_M * 0.5, PITCH_WIDTH_M * 0.5)), 2)

    # FullTrack DRS / Stumps Beehive Arrival at Y = L (far batting stumps)
    t_stump = max(float(np.max(t_rel)), (L - Y0) / max(1.0, Vy))
    stump_pt3 = _eval_3d_at(np.array([t_stump], dtype=np.float64), sol.x)[0]
    x_stump_m = float(stump_pt3[0])
    z_stump_m = max(0.0, float(stump_pt3[2] * z_ground_sign))
    hit_x = abs(x_stump_m) <= (STUMP_HALF_WIDTH_M + BALL_RADIUS_M)
    hit_z = 0.0 <= z_stump_m <= (STUMP_HEIGHT_M + BALL_RADIUS_M * 0.5)
    hitting_stumps = bool(hit_x and hit_z)
    if hitting_stumps:
        stump_verdict = "Hitting Stumps"
    elif z_stump_m > (STUMP_HEIGHT_M + BALL_RADIUS_M * 0.5):
        stump_verdict = "Going Over Stumps"
    elif x_stump_m < -(STUMP_HALF_WIDTH_M + BALL_RADIUS_M):
        stump_verdict = "Missing Off"
    else:
        stump_verdict = "Missing Leg"

    # Sample smooth DRS projection from last observed time -> t_stump for video overlay
    t_obs_max = float(np.max(t_rel))
    projected_to_stumps_px: list[list[float]] = []
    if t_stump > t_obs_max + 0.01:
        t_proj = np.linspace(t_obs_max, t_stump, 10)
        p3_proj = _eval_3d_at(t_proj, sol.x)
        uv_proj, _ = cv2.projectPoints(p3_proj.reshape(-1, 1, 3), rvec, tvec, K, None)
        projected_to_stumps_px = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in uv_proj.reshape(-1, 2)]

    valid = (fit_rmse_px <= 18.0) and (45.0 <= speed_kmh <= 165.0)
    return {
        "valid": valid,
        "calib_mode": calib.get("calib_mode", "pitch_4pt"),
        "calib_err_px": calib["calib_err_px"],
        "fit_rmse_px": round(fit_rmse_px, 2),
        "speed_kmh": speed_kmh,
        "speed_mph": speed_mph,
        "off_pitch_speed_kmh": off_pitch_kmh,
        "release_height_m": round(Z0, 2),
        "release_lateral_m": round(X0, 2),
        "bounce_distance_m": bounce_dist_from_bat_m,
        "bounce_x_m": bounce_x_m,
        "pitch_length_m": L,
        "seam_dvx_mps": round(dvx, 2),
        "stumps_arrival": {
            "x_m": round(x_stump_m, 3),
            "z_m": round(z_stump_m, 3),
            "hitting_stumps": hitting_stumps,
            "verdict": stump_verdict,
        },
        "virtual_stumps_px": calib.get("virtual_stumps_px"),
        "projected_to_stumps_px": projected_to_stumps_px,
    }

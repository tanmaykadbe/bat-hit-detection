"""Librosa high-frequency audio onset detector (2-8 kHz) for bat-on-ball impact confirmation."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


def detect_bat_contact_audio(
    video_path: str,
    ffmpeg_exe: str,
    fps: float,
    search_start_sec: float = 0.15,
    search_end_sec: float | None = None,
) -> dict[str, Any]:
    """Extract clip audio via FFmpeg and detect sharp 2-8 kHz bat-on-ball impact spikes via Librosa."""
    base_res = {
        "has_audio": False,
        "contact_detected": False,
        "contact_time_sec": None,
        "contact_frame": None,
        "snr_db": None,
        "reason": "unavailable",
    }
    try:
        import librosa
    except Exception:
        base_res["reason"] = "librosa_not_installed"
        return base_res

    vp = Path(video_path)
    if not vp.exists():
        base_res["reason"] = "missing_video"
        return base_res

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = Path(tf.name)

    try:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(vp),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "22050",
            str(wav_path),
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
        if not wav_path.exists() or wav_path.stat().st_size < 1024:
            base_res["reason"] = "no_audio_stream"
            return base_res

        y, sr = librosa.load(str(wav_path), sr=22050, mono=True)
        if len(y) < int(0.15 * sr):
            base_res["reason"] = "audio_too_short"
            return base_res

        base_res["has_audio"] = True
        n_fft = 1024
        hop = 128  # ~5.8 ms resolution
        S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        band_mask = (freqs >= 2000.0) & (freqs <= 8000.0)
        band_energy = np.sqrt(np.mean(S[band_mask, :] ** 2, axis=0))
        times = librosa.frames_to_time(np.arange(len(band_energy)), sr=sr, hop_length=hop)

        t0 = max(0.05, float(search_start_sec))
        t1 = float(search_end_sec) if search_end_sec is not None else float(times[-1])
        win_mask = (times >= t0) & (times <= t1)
        if not np.any(win_mask):
            base_res["reason"] = "empty_search_window"
            return base_res

        med_bg = float(np.median(band_energy)) + 1e-8
        win_indices = np.where(win_mask)[0]
        pk_local = int(np.argmax(band_energy[win_indices]))
        pk_idx = int(win_indices[pk_local])
        pk_val = float(band_energy[pk_idx])
        ratio = pk_val / med_bg
        snr_db = round(float(20.0 * np.log10(max(1e-3, ratio))), 1)

        if ratio >= 4.0 and snr_db >= 12.0 and pk_val > 1e-4:
            ct_sec = round(float(times[pk_idx]), 3)
            ct_frame = int(round(ct_sec * float(max(1.0, fps))))
            return {
                "has_audio": True,
                "contact_detected": True,
                "contact_time_sec": ct_sec,
                "contact_frame": ct_frame,
                "snr_db": snr_db,
                "reason": "high_freq_transient_2_8khz",
            }

        return {
            "has_audio": True,
            "contact_detected": False,
            "contact_time_sec": None,
            "contact_frame": None,
            "snr_db": snr_db,
            "reason": "no_bat_spike_above_noise",
        }
    except Exception as exc:
        base_res["reason"] = f"audio_error: {type(exc).__name__}"
        return base_res
    finally:
        wav_path.unlink(missing_ok=True)

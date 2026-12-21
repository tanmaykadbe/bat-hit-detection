from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

_MODEL_LOCK = threading.Lock()
_CLIP_CACHE: dict[str, Any] = {}

SPORT_LABELS = [
    ("Cricket", "a cricket match or cricket stadium pitch with batsmen, bowler, and wickets"),
    ("Cricket", "cricket bowling and batting practice inside a green astro-turf net or cricket ground"),
    ("Cricket", "a cricket bowler running in to bowl at a batsman wearing pads and helmet"),
    ("Football", "a football or soccer match with players kicking a soccer ball on a field"),
    ("Tennis", "a tennis match on a tennis court with tennis rackets and a low central tennis net"),
    ("Basketball", "a basketball game on an indoor court with players and a hoop"),
    ("Badminton", "a badminton match on an indoor court with badminton rackets and shuttlecock"),
    ("Baseball", "a baseball game with pitcher, batter, and baseball diamond field"),
    ("Golf", "a golfer swinging a golf club on a golf course"),
]

NON_SPORT_PROMPTS = [
    "people talking indoors in a room, office, meeting, or webcam vlog",
    "a cooking tutorial, food recipe, kitchen, or restaurant video",
    "city street traffic, cars, buildings, or nature scenery without sports",
    "a computer screen recording, software tutorial, code editor, or presentation slides",
    "animals, pets, cartoons, or movie dialogue scene without sports",
    "a music video, singing, dancing, or indoor portrait selfie",
]

PITCH_SURFACE_PROMPTS = [
    ("Turf Match Pitch", "natural green and brown grass cricket pitch in a cricket stadium"),
    ("Astro Turf Net", "green synthetic astro turf cricket practice net mat"),
    ("Indoor Net Mat", "indoor sports hall cricket net with artificial mat surface"),
    ("Dry / Dusty Pitch", "dry brown dusty cricket pitch with minimal grass"),
]

BATTER_ACTION_PROMPTS = [
    ("Cover Drive", "cricket batsman leaning forward playing an off-side cover drive shot"),
    ("Straight Drive", "cricket batsman playing a straight drive back down the pitch"),
    ("Pull / Hook Shot", "cricket batsman on the back foot playing a pull or hook shot"),
    ("Cut Shot", "cricket batsman playing a square cut shot off the back foot"),
    ("Sweep Shot", "cricket batsman kneeling or crouching to play a sweep shot"),
    ("Defensive Block", "cricket batsman playing a forward defensive block with a vertical bat"),
    ("Leave", "cricket batsman lifting the bat and leaving the ball alone"),
    ("Beaten / Bowled", "cricket batsman beaten by the ball or bowled out at the stumps"),
]

BALL_COLOUR_PROMPTS = [
    ("red", "a dark red leather cricket ball"),
    ("white", "a white cricket ball"),
    ("pink/yellow", "a bright pink or yellow tennis cricket ball"),
]


def _load_clip():
    """Lazy-load OpenCLIP ViT-B-32 weights once and cache text embeddings."""
    with _MODEL_LOCK:
        if "model" in _CLIP_CACHE:
            return _CLIP_CACHE

        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k", device="cpu"
        )
        model.eval()
        tokenizer = open_clip.get_tokenizer("ViT-B-32")

        all_sport_prompts = [p for _, p in SPORT_LABELS] + NON_SPORT_PROMPTS
        with torch.no_grad():
            sport_tok = tokenizer(all_sport_prompts)
            sport_txt = model.encode_text(sport_tok)
            sport_txt /= sport_txt.norm(dim=-1, keepdim=True)

            surf_tok = tokenizer([p for _, p in PITCH_SURFACE_PROMPTS])
            surf_txt = model.encode_text(surf_tok)
            surf_txt /= surf_txt.norm(dim=-1, keepdim=True)

            act_tok = tokenizer([p for _, p in BATTER_ACTION_PROMPTS])
            act_txt = model.encode_text(act_tok)
            act_txt /= act_txt.norm(dim=-1, keepdim=True)

            ball_tok = tokenizer([p for _, p in BALL_COLOUR_PROMPTS])
            ball_txt = model.encode_text(ball_tok)
            ball_txt /= ball_txt.norm(dim=-1, keepdim=True)

        _CLIP_CACHE.update({
            "model": model,
            "preprocess": preprocess,
            "sport_txt": sport_txt,
            "surf_txt": surf_txt,
            "act_txt": act_txt,
            "ball_txt": ball_txt,
        })
        return _CLIP_CACHE


def preload_classifier() -> None:
    """Eagerly download/load OpenCLIP weights so runtime requests are instant."""
    _load_clip()


def _encode_frames(frames_bgr: list[np.ndarray], cache: dict[str, Any]) -> torch.Tensor:
    imgs = [
        cache["preprocess"](Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
        for f in frames_bgr
    ]
    batch = torch.stack(imgs)
    with torch.no_grad():
        feats = cache["model"].encode_image(batch)
        feats /= feats.norm(dim=-1, keepdim=True)
    return feats


def _sample_video_frames(video_path: str, max_samples: int = 6) -> list[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {Path(video_path).name}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames: list[np.ndarray] = []
    try:
        if total <= 0:
            while len(frames) < max_samples:
                ret, f = cap.read()
                if not ret:
                    break
                frames.append(f)
        else:
            indices = np.linspace(max(0, int(total * 0.08)), max(0, int(total * 0.92)), num=min(max_samples, total), dtype=int)
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ret, f = cap.read()
                if ret and f is not None and float(np.mean(f)) > 5.0:
                    frames.append(f)
    finally:
        cap.release()
    return frames


def classify_video_sport(video_path: str) -> dict[str, Any]:
    """Verify whether a video is sports-related and identify the specific sport."""
    frames = _sample_video_frames(video_path, max_samples=6)
    if not frames:
        raise ValueError("Unable to read frames from the uploaded video.")

    cache = _load_clip()
    img_feats = _encode_frames(frames, cache)
    logits = (100.0 * img_feats @ cache["sport_txt"].T).softmax(dim=-1)
    mean_probs = logits.mean(dim=0).cpu().numpy()

    n_sports = len(SPORT_LABELS)
    sport_probs = mean_probs[:n_sports]
    non_sport_probs = mean_probs[n_sports:]

    total_sport_prob = float(sport_probs.sum())
    total_non_sport_prob = float(non_sport_probs.sum())

    # Aggregate probability mass per sport label (handles multi-prompt Cricket variants)
    per_sport: dict[str, float] = {}
    for idx_s, (s_name, _) in enumerate(SPORT_LABELS):
        per_sport[s_name] = per_sport.get(s_name, 0.0) + float(sport_probs[idx_s])

    best_sport_name = max(per_sport, key=lambda k: per_sport[k])
    best_sport_prob = float(per_sport[best_sport_name])
    cricket_prob = float(per_sport.get("Cricket", 0.0))

    # Require sports mass to clearly beat non-sports prompts
    is_sports = total_sport_prob >= 0.48 and (total_sport_prob >= total_non_sport_prob * 0.92)
    is_cricket = is_sports and (best_sport_name == "Cricket" or cricket_prob >= best_sport_prob * 0.72)

    if not is_sports:
        summary = (
            f"Rejected non-sports content (sports probability {total_sport_prob:.0%} vs "
            f"non-sports {total_non_sport_prob:.0%})."
        )
    elif is_cricket:
        summary = f"Cricket video verified locally via OpenCLIP ({cricket_prob:.0%} confidence)."
    else:
        summary = f"Detected non-cricket sport: {best_sport_name} ({best_sport_prob:.0%} confidence)."

    return {
        "is_sports_video": bool(is_sports),
        "is_cricket_video": bool(is_cricket),
        "detected_sport": "Cricket" if is_cricket else (best_sport_name if is_sports else "Non-Sport"),
        "sports_confidence": round(total_sport_prob, 3),
        "cricket_confidence": round(cricket_prob, 3),
        "video_summary": summary,
    }


def classify_delivery_scene(
    frames: list[np.ndarray],
    rel_idx: int,
    bnc_idx: int | None,
    end_idx: int,
) -> dict[str, str]:
    """Classify pitch surface, batter shot action, and ball colour locally with OpenCLIP."""
    if not frames:
        return {
            "pitch_surface_type": "Astro Turf / Match Pitch",
            "batter_action": "In Play",
            "ball_colour": "red",
        }

    n = len(frames)
    pick_ids = sorted({
        max(0, min(n - 1, rel_idx)),
        max(0, min(n - 1, bnc_idx if bnc_idx is not None else (rel_idx + end_idx) // 2)),
        max(0, min(n - 1, end_idx)),
        max(0, min(n - 1, min(n - 1, end_idx + 3))),
    })
    sample_frames = [frames[i] for i in pick_ids]

    cache = _load_clip()
    img_feats = _encode_frames(sample_frames, cache)

    # Pitch surface across sampled frames
    surf_probs = (100.0 * img_feats @ cache["surf_txt"].T).softmax(dim=-1).mean(dim=0)
    surf_label = PITCH_SURFACE_PROMPTS[int(torch.argmax(surf_probs))][0]

    # Batter action weighted toward end/impact frames
    end_feats = img_feats[-min(2, len(sample_frames)):]
    act_probs = (100.0 * end_feats @ cache["act_txt"].T).softmax(dim=-1).mean(dim=0)
    act_label = BATTER_ACTION_PROMPTS[int(torch.argmax(act_probs))][0]

    # Ball colour
    ball_probs = (100.0 * img_feats @ cache["ball_txt"].T).softmax(dim=-1).mean(dim=0)
    ball_label = BALL_COLOUR_PROMPTS[int(torch.argmax(ball_probs))][0]

    return {
        "pitch_surface_type": surf_label,
        "batter_action": act_label,
        "ball_colour": ball_label,
    }

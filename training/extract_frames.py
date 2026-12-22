"""Extract crisp starter frames from your Drive cricket clips for labeling in Roboflow/CVAT."""

from __future__ import annotations

from pathlib import Path
import cv2

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_DIRS = [
    PROJECT_DIR / "data" / "drive_inputs",
    PROJECT_DIR / "samples",
]
OUT_DIR = PROJECT_DIR / "training" / "starter_frames"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    videos: list[Path] = []
    seen = set()
    for d in INPUT_DIRS:
        if not d.exists():
            continue
        for vp in sorted(d.glob("*.mp4")):
            if vp.name not in seen:
                seen.add(vp.name)
                videos.append(vp)

    total_saved = 0
    max_per_video = 25
    for vp in videos:
        cap = cv2.VideoCapture(str(vp))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n <= 0:
            cap.release()
            continue
        step = max(3, n // max_per_video)
        saved = 0
        for idx in range(0, n, step):
            if saved >= max_per_video:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            out_file = OUT_DIR / f"{vp.stem}_f{idx:05d}.jpg"
            cv2.imwrite(str(out_file), fr, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
            saved += 1
            total_saved += 1
        cap.release()
        print(f"{vp.name}: extracted {saved} frames")

    print(f"\nDONE! Saved {total_saved} starter frames to {OUT_DIR}")


if __name__ == "__main__":
    main()

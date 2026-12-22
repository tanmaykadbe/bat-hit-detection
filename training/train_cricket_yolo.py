"""Fine-tune a local YOLOv8 model for cricket (ball, bowler, batsman, umpire, stumps).

Once training completes, this script automatically copies `best.pt` to
`models/cricket_yolo.pt`. Cricket Studio's `backend/person_tracker.py` detects
and loads `models/cricket_yolo.pt` automatically on the next run!
"""

from __future__ import annotations

import shutil
from pathlib import Path

from ultralytics import YOLO

TRAINING_DIR = Path(__file__).resolve().parent
DATA_YAML = TRAINING_DIR / "data.yaml"
DEST_WEIGHTS = TRAINING_DIR.parent / "models" / "cricket_yolo.pt"


def main() -> None:
    if not (TRAINING_DIR / "dataset" / "images" / "train").exists():
        raise FileNotFoundError(
            "Dataset not found. Export your labeled images/labels in YOLOv8 format to:\n"
            f"  {TRAINING_DIR / 'dataset' / 'images' / 'train'}\n"
            f"  {TRAINING_DIR / 'dataset' / 'images' / 'val'}\n"
            f"  {TRAINING_DIR / 'dataset' / 'labels' / 'train'}\n"
            f"  {TRAINING_DIR / 'dataset' / 'labels' / 'val'}"
        )

    # Start from pretrained YOLOv8s (strong balance of speed & tiny-ball accuracy)
    model = YOLO("yolov8s.pt")
    results = model.train(
        data=str(DATA_YAML),
        epochs=80,
        imgsz=960,      # Higher res keeps tiny far-crease cricket balls crisp
        batch=8,
        patience=20,
        project=str(TRAINING_DIR / "runs"),
        name="cricket_yolo",
        exist_ok=True,
    )
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if best_pt.exists():
        DEST_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, DEST_WEIGHTS)
        print(f"\nSUCCESS! Installed custom cricket model to: {DEST_WEIGHTS}")
        print("Restart Cricket Studio — it will automatically use models/cricket_yolo.pt.")


if __name__ == "__main__":
    main()

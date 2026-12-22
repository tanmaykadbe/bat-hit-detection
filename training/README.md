# Training Your Own High-Accuracy Cricket Model (100% Free)

Cricket Studio already uses **YOLOv8 + ByteTrack + per-player cropped MediaPipe Pose** out of the box with `models/yolov8n.pt`.

For **maximum accuracy** on **tiny cricket balls, exact bowler vs. umpire vs. non-striker roles, and stump-out/bowled detection**, train a custom `models/cricket_yolo.pt` model on your behind-the-bowler videos:

## 1. Record Clean Data
Follow your **Behind-the-Bowler Camera Setup Guide**:
- 120–150+ deliveries across 6–10 nets/grounds
- 3.5–4.5 m behind bowler's stumps, 1.60–1.75 m high, 8°–12° tilt
- Both stump sets visible + 10–15% headroom above release
- 60 fps+ recommended, locked tripod & locked exposure

## 2. Extract Frames & Label (Free)
Use **CVAT** (open source) or **Roboflow** (free tier) to label ~1,500–3,000 frames with these 5 classes:
- `0`: `ball`
- `1`: `bowler`
- `2`: `batsman`
- `3`: `umpire`
- `4`: `stumps`

Export in **YOLOv8** format into:
```text
training/dataset/
├── images/train/
├── images/val/
├── labels/train/
└── labels/val/
```

## 3. Train (Free Colab GPU or Local GPU/CPU)
```powershell
cd cricket-ai-local
.\.venv\Scripts\python.exe training\train_cricket_yolo.py
```

When training finishes, `best.pt` is automatically copied to `models/cricket_yolo.pt`. Restart Cricket Studio and `backend/person_tracker.py` will automatically switch to your custom cricket model!

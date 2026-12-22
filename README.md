# Cricket Studio (Local Edition)

A **100% free, local** cricket video analysis web app built with **FastAPI**, **OpenCLIP**, **YOLOv8 + ByteTrack**, **OpenCV**, **MediaPipe PoseLandmarker**, and **FFmpeg** — zero Gemini API, zero cloud keys, and no paid services required.

## Features
- **Local Sports Gate (OpenCLIP `ViT-B-32`)**: Checks whether an uploaded video is cricket/sports-related before processing and rejects non-sports videos (`HTTP 400`).
- **Automatic Shot Segregation + Manual Re-Trim**: Detects scene cuts and bowler overhead release peaks to auto-trim individual deliveries, plus an **Adjust Trim Window (`Start / End` → `Apply Trim & Re-Track`)** bar in the UI.
- **Ball Tracking & Broadcast Annotations**: Detects **Release**, **Bounce**, **Impact**, estimated **Ball Speed (`km/h` & `mph`)**, and **Seam/Spin Deviation**, rendering trajectory trails, event callouts, HUD overlay, and mini pitch radar into browser-playable **H.264 MP4** videos.
- **YOLOv8 + ByteTrack Dual Pose Estimation**: Tracks every person on screen with persistent ByteTrack IDs and runs single-person MediaPipe Pose inside cropped bowler and batsman boxes so skeletons don't lock onto umpires or non-strikers.
- **Custom Cricket Model Ready (`models/cricket_yolo.pt`)**: Drop in a fine-tuned model trained on your behind-the-bowler data (`training/`) to upgrade ball and stump-hit detection automatically.
- **Pitch, Bowler & Batsman Analysis**: Interactive 2D Rectangular Pitch Map (`20.12m × 3.05m`) and role-based coaching insights.
- **Playback Speed & Frame Controls**: Speed presets/slider, frame stepping, and clickable **Release** / **Bounce** / **Impact** jump markers.

## Prerequisites
- **Python 3.10+** (tested on Python 3.14 on Windows)
- **Internet once (only for first-time package & OpenCLIP weight download)** — after that, the app runs completely offline with `HF_HUB_OFFLINE=1`.
- **FFmpeg** is bundled automatically via `imageio-ffmpeg` (no separate install required).

## Quick Start (First-Time Setup)

### Windows (PowerShell)
```powershell
cd cricket-ai-local

# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install open-source dependencies
pip install -r requirements.txt

# 3. Start the server (after OpenCLIP weights are cached, keep HF_HUB_OFFLINE=1)
$env:HF_HUB_OFFLINE="1"
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8010
```

> **First run only:** If OpenCLIP weights are not cached yet on your machine, omit `$env:HF_HUB_OFFLINE="1"` for the very first startup so `open-clip-torch` can download the free `ViT-B-32` weights once. On every run after that, set `$env:HF_HUB_OFFLINE="1"` to run 100% offline.

### macOS / Linux (bash/zsh)
```bash
cd cricket-ai-local

# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install open-source dependencies
pip install -r requirements.txt

# 3. Start the server (omit HF_HUB_OFFLINE=1 on very first run if weights aren't cached)
HF_HUB_OFFLINE=1 python -m uvicorn backend.main:app --host 127.0.0.1 --port 8010
```

Once started, open your browser to:
```
http://127.0.0.1:8010/
```

## Using the App
1. Select one of the built-in clips in `samples/` **or** upload your own `.mp4` cricket video.
2. Click **Detect Shots** — OpenCLIP verifies the video is cricket/sports and splits it into individual deliveries.
3. Click **Track** on a single delivery (or **Track All**) to run dual pose estimation, ball tracking, bounce detection, and H.264 rendering.
4. Use the player's **playback speed controls** and **Release / Bounce / Impact** jump buttons to inspect each frame, and check the **2D pitch map** and **biomechanics** panels below.
5. Click **Download** to save an annotated MP4 locally (all outputs are also saved in `data/outputs/`).

## Running Automated Tests
```powershell
# Windows (PowerShell)
.\.venv\Scripts\python.exe -m tests.test_local_engine
```
```bash
# macOS / Linux
python -m tests.test_local_engine
```

## API Endpoints
| Method | Route | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the Cricket Studio web UI (`frontend/index.html`) |
| `GET` | `/api/health` | Health check and pose model readiness |
| `GET` | `/api/samples` | Lists built-in sample clips in `samples/` |
| `POST` | `/api/shots/detect` | Runs sports gate, segregates deliveries, trims clips |
| `POST` | `/api/shots/track` | Runs pose + ball tracking + telemetry + H.264 render |
| `POST` | `/api/shots/retrim` | Manually re-trims a shot window and re-tracks it |
| `GET` | `/api/history` | Returns saved analysis history (`data/history.json`) |
| `DELETE` | `/api/history/{history_id}` | Deletes a single history entry |
| `POST` | `/api/history/clear` | Clears saved history |
| `GET` | `/api/video/{filename}` | Streams trimmed/annotated MP4 videos |
| `GET` | `/api/download/{filename}` | Downloads an annotated MP4 locally |

## Project Structure
```text
cricket-ai-local/
├── backend/
│   ├── main.py                # FastAPI server, API routes, history storage
│   ├── vision_classifier.py   # Local OpenCLIP sports gate & scene classifier
│   ├── person_tracker.py      # YOLOv8 + ByteTrack tracker + custom cricket_yolo loader
│   ├── pose_biomechanics.py   # Cropped & fallback MediaPipe pose + biomechanics
│   └── cricket_engine.py      # Shot segregation, ball tracking, bounce fit, rendering
├── training/
│   ├── data.yaml              # 5-class YOLO dataset config (ball, bowler, batsman, umpire, stumps)
│   ├── extract_frames.py      # Extract starter frames from sample/input clips
│   ├── train_cricket_yolo.py  # Fine-tune custom models/cricket_yolo.pt
│   └── README.md              # Step-by-step free labeling & training guide
├── frontend/
│   ├── index.html             # Minimal web UI layout (no external CDNs)
│   ├── styles.css             # Styling
│   └── app.js                 # API calls, player controls, 2D pitch map canvas
├── models/
│   └── pose_landmarker_full.task  # Bundled local MediaPipe Pose model
├── samples/                   # Built-in cricket sample videos
├── data/
│   ├── uploads/               # Uploaded videos (created at runtime)
│   ├── outputs/               # Trimmed clips, annotated MP4s, thumbnails
│   └── history.json           # Saved analysis history
├── tests/
│   └── test_local_engine.py   # End-to-end backend tests
└── requirements.txt           # Open-source Python dependencies
```

## Notes & Limitations
- **Monocular 2D video:** Because standard videos come from a single camera (not multi-camera Hawk-Eye rigs), ball speed and pitch coordinates are physics-based **estimates**.
- **`IMPACT` marker:** Currently placed at the end of the tracked trajectory (`end_idx`), so it does not distinguish between a bat hit and a beat/miss.
- **No paid APIs:** Everything runs locally on CPU with zero recurring cost, API keys, or external network requests once OpenCLIP weights are cached.

## Troubleshooting
- **PowerShell blocks `Activate.ps1`:** Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or call `.\.venv\Scripts\python.exe` directly without activating.
- **Port `8010` already in use:** Pass a different port, e.g. `--port 8020`, and open `http://127.0.0.1:8020/`.
- **Offline startup error on first run:** Remove `HF_HUB_OFFLINE=1` once so OpenCLIP can download and cache its free `ViT-B-32` weights locally.

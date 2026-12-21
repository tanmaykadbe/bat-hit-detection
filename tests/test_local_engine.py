"""End-to-end verification tests for the 100% free Local Cricket AI Engine."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.main import app


def _make_non_sport_video(path: Path) -> None:
    """Create a synthetic office/presentation-slide video (non-sports)."""
    w, h = 640, 360
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h))
    try:
        for i in range(18):
            img = np.full((h, w, 3), (245, 245, 248), dtype=np.uint8)
            cv2.rectangle(img, (40, 40), (600, 320), (220, 225, 235), 2)
            cv2.putText(img, "Quarterly Budget Report Slide", (75, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 60), 2)
            cv2.putText(img, f"Revenue Table Row {i + 1}: $120,000", (90, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (70, 70, 90), 2)
            cv2.rectangle(img, (90, 240), (350, 275), (80, 120, 190), -1)
            writer.write(img)
    finally:
        writer.release()


def run_tests() -> None:
    client = TestClient(app)

    # 1. Health & Samples
    health = client.get("/api/health").json()
    assert health["status"] == "healthy", health
    assert health["pose_model_ready"] is True, health

    samples = client.get("/api/samples").json()
    assert samples["count"] >= 2, samples
    sample_names = [s["name"] for s in samples["samples"]]
    print("Available samples:", sample_names, flush=True)

    # 2. Non-sports rejection test
    non_sport_path = Path(__file__).resolve().parent / "non_sport_slide.mp4"
    _make_non_sport_video(non_sport_path)
    try:
        with non_sport_path.open("rb") as f:
            r_bad = client.post(
                "/api/shots/detect",
                files={"file": ("non_sport_slide.mp4", f, "video/mp4")},
            )
        assert r_bad.status_code == 400, f"Expected 400 rejection, got {r_bad.status_code}: {r_bad.text}"
        bad_json = r_bad.json()
        assert bad_json["success"] is False
        assert "Only sports videos are allowed" in bad_json["error"]
        print("Non-sport video properly rejected:", bad_json["error"])
    finally:
        non_sport_path.unlink(missing_ok=True)

    # 3. Real Drive Cricket Sample Detection + Shot Segregation + Tracking + Pitch/Pose/MP4
    for sample_name in ("prev_net_delivery_1.mp4", "drive_cricket_clip_2.mp4"):
        if sample_name not in sample_names:
            continue
        r_det = client.post("/api/shots/detect", json={"sample_name": sample_name})
        assert r_det.status_code == 200, r_det.text
        det = r_det.json()
        assert det["is_sports_video"] is True
        assert det["is_cricket_video"] is True
        assert det["shots_count"] >= 1, det
        shot_ids = [s["shot_id"] for s in det["shots"][:2]]

        r_trk = client.post(
            "/api/shots/track",
            json={"shot_ids": shot_ids, "shots": det["shots"], "show_pose": True},
        )
        assert r_trk.status_code == 200, r_trk.text
        trk = r_trk.json()
        assert trk["tracked_count"] >= 1, trk

        t0 = trk["tracked_shots"][0]
        tel = t0["telemetry"]
        assert "pitch_map" in tel and "pitch_analysis" in tel
        assert "pose_summary" in tel and "shot_insights" in tel
        assert "speed_kmh" in tel and "release_frame" in tel and "end_frame" in tel

        vid_res = client.get(t0["video_url"])
        assert vid_res.status_code == 200
        assert len(vid_res.content) > 10000

        print(f"Verified {sample_name}:", {
            "segregated_shots": det["shots_count"],
            "tracked_shots": trk["tracked_count"],
            "speed_kmh": tel["speed_kmh"],
            "pitch_zone": tel["pitch_zone"],
            "line": tel["line"],
            "quality_status": tel["quality_status"],
            "bowler_pose_frames": tel["pose_summary"]["bowler"].get("detected_frames"),
            "batsman_pose_frames": tel["pose_summary"]["batsman"].get("detected_frames"),
            "mp4_bytes": len(vid_res.content),
        })

    # Clear test history so user starts clean
    client.post("/api/history/clear")
    print("ALL LOCAL ENGINE TESTS PASSED!")


if __name__ == "__main__":
    run_tests()

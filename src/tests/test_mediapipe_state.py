"""MediaPipe-only awake / drowsy state (used when no --weights is given)."""
import csv

from app import run
from calibration import Baseline
from config import load_config
from detect.mediapipe_state import MpThresholds, classify
from tests.helpers import FakeExtractor, make_face, write_clip

BASE = Baseline(ear_open=0.30, mar_closed=0.10, mouth_w=0.5, yaw=0.0, pitch=0.0, seconds=20, n_samples=100)
TH = MpThresholds(eye_closed_ratio=0.6, mouth_open_delta=0.25, head_down_deg=20.0)


def test_open_eyes_closed_mouth_straight_head_is_awake():
    s = classify(make_face(ear=0.30, mar=0.10, pitch=0.0), BASE, TH)
    assert (s.label, s.reason) == ("awake", "")


def test_closed_eyes_are_drowsy():
    s = classify(make_face(ear=0.15, mar=0.10, pitch=0.0), BASE, TH)
    assert s.label == "drowsy" and s.reason == "eyes closed"


def test_open_mouth_is_yawning():
    s = classify(make_face(ear=0.30, mar=0.50, pitch=0.0), BASE, TH)
    assert s.label == "drowsy" and s.reason == "yawning"


def test_head_down_uses_negative_pitch():
    assert classify(make_face(ear=0.30, mar=0.10, pitch=-25.0), BASE, TH).reason == "head down"
    assert classify(make_face(ear=0.30, mar=0.10, pitch=25.0), BASE, TH).label == "awake"  # head up


def test_reasons_are_combined():
    s = classify(make_face(ear=0.10, mar=0.60, pitch=-30.0), BASE, TH)
    assert s.reason == "eyes closed, yawning, head down"


def test_thresholds_are_relative_to_the_calibration():
    # the same EAR is awake for a person whose open eyes are small, and drowsy for a person with large open eyes
    small_eyes = Baseline(0.20, 0.10, 0.5, 0.0, 0.0, 20, 100)
    assert classify(make_face(ear=0.15), small_eyes, TH).label == "awake"   # 0.15 >= 0.6 x 0.20
    assert classify(make_face(ear=0.15), BASE, TH).label == "drowsy"        # 0.15 <  0.6 x 0.30


def test_no_face_and_no_calibration_states():
    assert classify(None, BASE, TH).label == "no face"
    assert classify(make_face(), None, TH).label == "calibrating"


def test_app_logs_mediapipe_state_only_without_yolo(tmp_path):
    clip = write_clip(tmp_path / "clip.mp4", n_frames=40, fps=10)
    cfg, args = load_config(["--video", str(clip), "--fast", "--headless", "--no-alarm", "--calib", "0.5"])
    cfg["logs"]["dir"] = str(tmp_path / "logs")
    cfg["calibration"]["min_face_samples"] = 5
    # open eyes during calibration (first 10 frames), closed eyes afterwards
    ext = FakeExtractor(lambda i: make_face(ear=0.30 if i < 10 else 0.12))
    run(cfg, args, extractor=ext, detector=None)
    rows = list(csv.DictReader(open(next((tmp_path / "logs").glob("frames_live_*.csv")), newline="", encoding="utf-8")))
    assert rows[0]["mp_state"] == "calibrating"           # before the baseline exists
    assert rows[8]["mp_state"] == "awake"                  # calibrated, open eyes
    assert rows[-1]["mp_state"] == "drowsy" and rows[-1]["mp_reason"] == "eyes closed"


def test_app_leaves_mediapipe_state_empty_when_yolo_is_used(tmp_path):
    from tests.helpers import FakeDetector
    clip = write_clip(tmp_path / "clip.mp4", n_frames=20, fps=10)
    cfg, args = load_config(["--video", str(clip), "--fast", "--headless", "--no-alarm", "--calib", "0.5"])
    cfg["logs"]["dir"] = str(tmp_path / "logs")
    cfg["calibration"]["min_face_samples"] = 5
    run(cfg, args, extractor=FakeExtractor(lambda i: make_face(ear=0.30)), detector=FakeDetector("awake", 0.9))
    rows = list(csv.DictReader(open(next((tmp_path / "logs").glob("frames_live_*.csv")), newline="", encoding="utf-8")))
    assert all(r["mp_state"] == "" and r["yolo_label"] == "awake" for r in rows)

"""End-to-end checks of app.run() with a synthetic clip and fake MediaPipe / YOLO stand-ins."""
import csv
import math

import numpy as np

import app
from config import load_config
from pipeline import Result
from rules.engine import RuleEngine, Sample
from tests.helpers import FakeDetector, FakeExtractor, make_face, write_clip


def _cfg(tmp_path, clip, **overrides):
    cfg, args = load_config(["--video", str(clip), "--fast", "--headless", "--no-alarm", "--calib", "0.5"])
    cfg["logs"]["dir"] = str(tmp_path / "logs")
    cfg["calibration"]["min_face_samples"] = 5
    cfg["detector"]["weights"] = None   # MediaPipe-only unless a test injects a detector
    for key, value in overrides.items():
        cfg[key] = value
    return cfg, args


def test_run_headless_on_a_clip_writes_all_logs(tmp_path):
    clip = write_clip(tmp_path / "clip.mp4", n_frames=40, fps=10)   # 4 s of video
    cfg, args = _cfg(tmp_path, clip)
    args.fusion = 1
    ext = FakeExtractor(lambda i: make_face(ear=0.30, mar=0.1, pitch=-1.0))
    det = FakeDetector("awake", 0.8)
    code = app.run(cfg, args, extractor=ext, detector=det)
    assert code == 0
    assert ext.closed

    logs = tmp_path / "logs"
    frame_files = list(logs.glob("frames_live_*.csv"))
    assert len(frame_files) == 1
    with open(frame_files[0], newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 40                                  # every frame of the clip was processed
    assert rows[0]["yolo_label"] == "awake"
    assert float(rows[-1]["t"]) > 3.0                       # video time reached the end

    baselines = list((logs / "baselines.csv").read_text(encoding="utf-8").splitlines())
    assert len(baselines) == 2                              # header + one calibration
    assert list(logs.glob("timing_live_*.csv"))


def test_calibration_baseline_is_used_for_ear_ratio_and_head_angle(tmp_path):
    clip = write_clip(tmp_path / "clip.mp4", n_frames=40, fps=10)
    cfg, args = _cfg(tmp_path, clip)
    # first 10 frames: calibration pose (pitch 0, EAR 0.30); then eyes half closed and head down 10 deg
    ext = FakeExtractor(lambda i: make_face(ear=0.30 if i < 10 else 0.15, pitch=0.0 if i < 10 else -10.0))
    app.run(cfg, args, extractor=ext, detector=None)
    rows = list(csv.DictReader(open(next((tmp_path / "logs").glob("frames_live_*.csv")), newline="", encoding="utf-8")))
    late = rows[-1]
    assert float(late["ear_ratio"]) == float(late["ear_ratio"])  # not NaN
    assert abs(float(late["ear_ratio"]) - 0.5) < 0.05
    assert abs(float(late["head_down_deg"]) - 10.0) < 0.5


def test_run_without_face_writes_empty_measurements(tmp_path):
    clip = write_clip(tmp_path / "clip.mp4", n_frames=10, fps=10)
    cfg, args = _cfg(tmp_path, clip)
    app.run(cfg, args, extractor=FakeExtractor(lambda i: None), detector=None)
    rows = list(csv.DictReader(open(next((tmp_path / "logs").glob("frames_live_*.csv")), newline="", encoding="utf-8")))
    assert all(r["face"] == "0" for r in rows)
    assert all(r["ear_ratio"] == "" for r in rows)


def test_overlay_draws_without_changing_the_frame_size():
    img = np.full((480, 640, 3), 128, np.uint8)
    det = FakeDetector("drowsy", 0.7)(img)
    res = Result(idx=0, t=0.0, image=img, face=make_face(ear=0.3, pitch=-12.0),
                 det=det, features_ms=5.0, yolo_ms=8.0)
    out = app.draw_overlay(res, "YOLO: DROWSY 0.70", app.COL_DROWSY, None, True, 12.0, 12.0)
    assert out.shape == img.shape
    assert not np.array_equal(out, img)


def test_rule_engine_placeholder_raises_no_alarm():
    engine = RuleEngine()
    s = Sample(t=1.0, face=True, ear_ratio=0.1, mar=0.9, head_down_deg=30.0, yolo_label="drowsy", yolo_conf=0.9)
    assert engine.update(s) == []
    assert math.isfinite(s.t)

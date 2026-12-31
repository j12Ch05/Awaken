"""Awaken! live app (Part D): camera or clip -> MediaPipe features (+ YOLO) -> calibration, overlay, CSV logs, beeps.

Start:      python app.py                       (camera 0, calibration 20 s, MediaPipe features only)
Options:    python app.py --help                (or run_app.bat --help)
Examples:   python app.py --calib 30 --person J
            python app.py --weights models/training_2/e4/best.pt --person P
            python app.py --video ..\\clips\\J_test.mp4 --fast --headless

Keys (window mode):  c = recalibrate     s = save a picture     1 / 2 = test beep level 1 / 2     q or Esc = quit

Outputs (in logs/):  baselines.csv (one row per calibration, appended across runs)
                     frames_<person>_<time>.csv (one row per processed frame)
                     timing_<person>_<time>.csv (per-stage timing and FPS of the run)
"""
from __future__ import annotations

import math
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from alarm.beeps import AlarmPlayer
from calibration import Baseline, Calibrator, head_down_deg
from detect.mediapipe_state import MpThresholds, classify as classify_mediapipe
from config import SRC_DIR, load_config, load_project_classes, resolve
from csv_logs import BASELINE_COLUMNS, FRAME_COLUMNS, TIMING_COLUMNS, CsvLog
from features.features import FeatureExtractor, FaceFeatures
from pipeline import EOS, CaptureThread, InferenceThread, Result, Slot
from modes import FUSION, MEDIAPIPE, YOLO, WeightsError, load_detector, select_mode
from rules.engine import EngineStatus, RuleEngine, Sample
from rules.event_log import EventLog

WINDOW = "Awaken! live (q quit, c calibrate, s snapshot, 1/2 test beep)"
COL_AWAKE = (80, 200, 80)
COL_DROWSY = (60, 60, 235)
COL_NEUTRAL = (110, 110, 110)
COL_CALIB = (120, 100, 40)
COL_NO_FACE = (90, 90, 90)
COL_HEAD = (0, 140, 255)


def mouth_width_ratio(face: FaceFeatures) -> float:
    """Mouth corner distance divided by inter-ocular distance (same as auto_events.py)."""
    p = face.landmarks_px
    iod = float(np.linalg.norm(p[33] - p[263]))
    return float(np.linalg.norm(p[61] - p[291])) / max(iod, 1e-6)


def calibration_sample(face: Optional[FaceFeatures]) -> dict:
    if face is None:
        return {"face": False, "ear": math.nan, "mar": math.nan, "mouth_w": math.nan,
                "yaw": math.nan, "pitch": math.nan}
    return {"face": True, "ear": face.ear, "mar": face.mar, "mouth_w": mouth_width_ratio(face),
            "yaw": face.yaw, "pitch": face.pitch}


def draw_overlay(res: Result, state_text: str, state_color: tuple, baseline: Optional[Baseline],
                 head_flag: bool, fps: float, head_deg: Optional[float]) -> np.ndarray:
    img = res.image.copy()
    face = res.face
    if face is not None:
        x1, y1, x2, y2 = (int(v) for v in face.face_box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 200, 0), 2)
        mx1, my1, mx2, my2 = (int(v) for v in face.mouth_box)
        cv2.rectangle(img, (mx1, my1), (mx2, my2), (0, 0, 255), 1)
    if res.det is not None:
        x1, y1, x2, y2 = (int(v) for v in res.det.box)
        color = COL_DROWSY if res.det.label == "drowsy" else COL_AWAKE
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        cv2.putText(img, f"{res.det.label} {res.det.conf:.2f}", (x1, max(y1 - 8, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

    cv2.rectangle(img, (0, 0), (img.shape[1], 40), state_color, -1)
    cv2.putText(img, state_text, (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    lines = [f"FPS {fps:4.1f}   features {res.features_ms:4.0f} ms" +
             (f"   yolo {res.yolo_ms:4.0f} ms" if res.yolo_ms is not None else "")]
    if face is not None:
        ratio = f"EAR {face.ear / baseline.ear_open:.2f} of open" if baseline else f"EAR {face.ear:.2f}"
        lines.append(f"{ratio}   MAR {face.mar:.2f}   pitch {face.pitch:+.0f} deg"
                     + (f"   head down {head_deg:+.0f} deg" if head_deg is not None else ""))
    for i, text in enumerate(lines):
        y = img.shape[0] - 12 - (len(lines) - 1 - i) * 24
        color = COL_HEAD if (i == len(lines) - 1 and head_flag) else (235, 235, 235)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (6, y - th - 4), (12 + tw, y + 6), (0, 0, 0), -1)
        cv2.putText(img, text, (9, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return img

def banner(status: EngineStatus, mode: str, seen: bool) -> tuple[str, tuple]:
    """Top bar from the rule engine. seen = face (or YOLO detection) in this frame."""
    name = {MEDIAPIPE: "MediaPipe", YOLO: "YOLO", FUSION: "Fusion"}[mode]
    missing = "nothing detected" if mode == YOLO else "no face"
    if status.face_missing:
        return f"{name}: FACE NOT FOUND", COL_NO_FACE
    if status.level:
        word = "ASLEEP" if status.level == 2 else "DROWSY"
        return f"{name}: {word} ({status.reason})", COL_DROWSY
    if not seen:
        return f"{name}: {missing}", COL_NO_FACE
    return f"{name}: AWAKE", COL_AWAKE

def _stage_row(name: str, values: list[float]) -> dict:
    if not values:
        return {"stage": name, "n": 0, "mean_ms": "", "p95_ms": "", "max_ms": ""}
    arr = np.array(values, dtype=float)
    return {"stage": name, "n": len(arr), "mean_ms": float(arr.mean()),
            "p95_ms": float(np.percentile(arr, 95)), "max_ms": float(arr.max())}


def run(cfg: dict, args, extractor=None, detector=None, alarm_play=None) -> int:
    """Run the app. extractor / detector / alarm_play can be injected (used by the tests)."""
    headless = bool(args.headless)
    person = str(cfg["person"])
    log_dir = resolve(cfg["logs"]["dir"])
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    project_classes = load_project_classes()
    weights = cfg["detector"]["weights"]
    try:
        mode = select_mode(detector is not None or weights is not None, args.fusion)
        if mode != MEDIAPIPE and detector is None:
            detector = load_detector(weights, project_classes, cfg["detector"]["imgsz"], cfg["detector"]["conf"])
    except (ValueError, WeightsError) as exc:
        print(f"[app] error: {exc}")
        return 2
    uses_mp = mode != YOLO
    if not uses_mp:
        extractor = None            # InferenceThread skips MediaPipe when this is None
    elif extractor is None:
        extractor = FeatureExtractor(resolve(cfg["features"]["model"]), cfg["features"]["box_margin"],
                                     cfg["features"]["mode"])
    print(f"[app] mode: {mode}" + (f"   weights: {weights}" if mode != MEDIAPIPE else ""))

    alarm_cfg = cfg["alarm"]
    alarm = AlarmPlayer({lvl: resolve(p) for lvl, p in alarm_cfg["sounds"].items()},
                        enabled=alarm_cfg["enabled"],
                        **({"play": alarm_play} if alarm_play else {}))

    event_log = EventLog(log_dir / f"events_{person}_{stamp}.csv")
    engine = RuleEngine(event_log=event_log, use_mediapipe=uses_mp)

    mp_th = MpThresholds(eye_closed_ratio=cfg["mediapipe_state"]["eye_closed_ratio"],
                         mouth_open_delta=cfg["mediapipe_state"]["mouth_open_delta"],
                         head_down_deg=cfg["head"]["down_deg"])

    baseline_log = CsvLog(log_dir / "baselines.csv", BASELINE_COLUMNS)
    frame_log = CsvLog(log_dir / f"frames_{person}_{stamp}.csv", FRAME_COLUMNS) if cfg["logs"]["frames"] else None

    is_file = bool(cfg.get("video"))
    video_path = None
    if is_file:
        video_path = Path(cfg["video"])
        if not video_path.is_absolute() and not video_path.exists():
            video_path = SRC_DIR / video_path
    source = str(video_path) if is_file else int(cfg["camera"])

    stop = threading.Event()
    frames_slot, results_slot = Slot(), Slot()
    capture = CaptureThread(source, frames_slot, stop, is_file=is_file,
                            pace=is_file and not args.fast, width=cfg["width"], height=cfg["height"])
    infer = InferenceThread(extractor, detector, frames_slot, results_slot, stop, wait=is_file)

    calibrator = Calibrator(cfg["calibration"]["seconds"], cfg["calibration"]["min_face_samples"])
    calib_source = "startup"
    baseline: Optional[Baseline] = None
    timings = {"features": [], "yolo": [], "overlay": []}
    if uses_mp:
        calibrator.start(0.0)
        print(f"[app] calibrating for {cfg['calibration']['seconds']:.0f} s: eyes open, mouth closed, look straight ahead")

    alarm.start()
    capture.start()
    infer.start()

    seen = 0
    n_results = 0
    wall0 = time.monotonic()
    last_t = 0.0
    snapshot_no = 0
    exit_code = 0
    try:
        while True:
            res, seen = results_slot.get_newer(seen, timeout=0.02)
            if res is None:
                if not infer.is_alive():
                    break
                if not headless:
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                continue
            if res is EOS:
                break

            n_results += 1
            last_t = res.t
            face = res.face
            fps = n_results / max(time.monotonic() - wall0, 1e-6)

            timings["features"].append(res.features_ms)
            if res.yolo_ms is not None:
                timings["yolo"].append(res.yolo_ms)

            if calibrator.active:
                done = calibrator.update(res.t, calibration_sample(face))
                if done is not None:
                    baseline = done
                    engine.reset()
                    baseline_log.write({"timestamp": datetime.now().isoformat(timespec="seconds"),
                                        "person": person, "source": calib_source, "seconds": done.seconds,
                                        "n_samples": done.n_samples, "ear_open": done.ear_open,
                                        "mar_closed": done.mar_closed, "mouth_w": done.mouth_w,
                                        "yaw": done.yaw, "pitch": done.pitch})
                    print(f"[app] calibrated ({done.n_samples} face frames): open-eye EAR {done.ear_open:.3f}, "
                          f"MAR {done.mar_closed:.3f}, pitch {done.pitch:+.1f}")
                elif calibrator.restarted:
                    print("[app] too few frames with a face during calibration: starting again")

            head_deg = head_down_deg(baseline, face.pitch) if (face is not None and baseline) else None
            ratio = face.ear / baseline.ear_open if (face is not None and baseline) else None
            det = res.det
            # MediaPipe-only state: used only when no YOLO model is loaded (YOLO path is unchanged)
            mp_state = None
            if mode == MEDIAPIPE:
                mp_state = classify_mediapipe(face, baseline, mp_th)
            seen_now = face is not None if uses_mp else det is not None
            sample = Sample(t=res.t, face=seen_now, ear_ratio=ratio,
                            mar_closed=baseline.mar_closed if baseline else None,
                            mar=face.mar if face is not None else None, head_down_deg=head_deg,
                            yolo_label=det.label if det else None, yolo_conf=det.conf if det else None)
            alerts = engine.update(sample)
            for level in alerts:
                alarm.trigger(level)

            if frame_log is not None:
                frame_log.write({
                    "t": res.t, "frame_idx": res.idx, "face": int(face is not None),
                    "ear": face.ear if face else "", "ear_ratio": ratio if ratio is not None else "",
                    "mar": face.mar if face else "", "yaw": face.yaw if face else "",
                    "pitch": face.pitch if face else "", "head_down_deg": head_deg if head_deg is not None else "",
                    "yolo_label": det.label if det else "", "yolo_conf": det.conf if det else "",
                    "features_ms": res.features_ms, "yolo_ms": res.yolo_ms if res.yolo_ms is not None else "",
                    "mp_state": mp_state.label if mp_state else "",
                    "mp_reason": mp_state.reason if mp_state else "",
                    "alarm": ";".join(alerts),
                    "mode": mode,
                    "level": engine.status.level,
                    "level_reason": engine.status.reason,
                })

            if calibrator.active:
                state_text, state_color = f"CALIBRATING {calibrator.remaining(res.t):.0f} s - eyes open, mouth closed", COL_CALIB
            else:
                state_text, state_color = banner(engine.status, mode, seen_now)
            head_flag = head_deg is not None and head_deg >= engine.th.head.down_deg

            if not headless:
                o0 = time.perf_counter()
                shown = draw_overlay(res, state_text, state_color, baseline, head_flag, fps, head_deg)
                cv2.imshow(WINDOW, shown)
                timings["overlay"].append((time.perf_counter() - o0) * 1000.0)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("c") and uses_mp:
                    calibrator.start(res.t)
                    baseline = None          # no alarms from the old baseline while recalibrating
                    engine.reset()
                    calib_source = "key_c"
                    print("[app] recalibrating: eyes open, mouth closed, look straight ahead")
                elif key == ord("s"):
                    snapshot_no += 1
                    path = log_dir / f"snapshot_{person}_{stamp}_{snapshot_no}.png"
                    cv2.imwrite(str(path), shown)
                    print(f"[app] saved {path}")
                elif key == ord("1"):
                    alarm.trigger("level1")
                elif key == ord("2"):
                    alarm.trigger("level2")

            if args.max_seconds and res.t >= args.max_seconds:
                break
    except KeyboardInterrupt:
        print("[app] stopped with Ctrl+C")
    finally:
        stop.set()
        capture.join(timeout=5)
        infer.join(timeout=5)
        alarm.close()
        if extractor is not None:
            extractor.close()
        event_log.close()
        baseline_log.close()
        if frame_log is not None:
            frame_log.close()
        if not headless:
            cv2.destroyAllWindows()
        if capture.error:
            print(f"[app] capture error: {capture.error}")
            exit_code = 1

        wall = time.monotonic() - wall0
        rows = [_stage_row("features", timings["features"]),
                _stage_row("yolo", timings["yolo"]),
                _stage_row("overlay", timings["overlay"])]
        rows.append({"stage": "end_to_end_fps", "n": n_results,
                     "mean_ms": round(n_results / wall, 2) if wall > 0 else "", "p95_ms": "", "max_ms": ""})
        timing_log = CsvLog(log_dir / f"timing_{person}_{stamp}.csv", TIMING_COLUMNS)
        for row in rows:
            timing_log.write(row)
        timing_log.close()
        print(f"[app] {n_results} frames in {wall:.1f} s, {n_results / max(wall, 1e-6):.1f} FPS; "
              f"video/camera time reached {last_t:.1f} s")
        for row in rows[:3]:
            if row["n"]:
                print(f"[app]   {row['stage']:8s} mean {row['mean_ms']:.1f} ms  p95 {row['p95_ms']:.1f} ms")
        print(f"[app] logs in {log_dir}")
    return exit_code


def main(argv: Optional[list[str]] = None) -> int:
    cfg, args = load_config(argv)
    return run(cfg, args)


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
03_label_own_clips.py - turn a clip from record_clips.py into YOLO training/test images (plan step 9c).

For every Nth frame of the video it:
  * looks up the class from the events CSV (awake / drowsy; "ignore" periods and the first/last
    --margin seconds of every event are dropped, because you need a moment to react),
  * finds the face box with P's features.py (MediaPipe),
  * saves  <out>/images/<split>/<name>.jpg  and  <out>/labels/<split>/<name>.txt   (YOLO format),
  * writes a report with the reason for every skipped frame, plus a few check pictures with the box drawn.

Usage:
    python 03_label_own_clips.py --video clips/P_A_xxx.mp4 --events clips/P_A_xxx_events.csv \
        --frames clips/P_A_xxx_frames.csv --model features/face_landmarker.task \
        --features-dir features --split train --out dataset_own --every 5

    --split train   for P's session A clips (training)
    --split test    for J's session B clips (independent test, never trained on)
    --stub          test mode without MediaPipe (fixed face box) - only to check the script itself

Class ids (same as configs/classes.yaml): awake = 0, drowsy = 1.
"""
import argparse
import csv
import os
import sys
from collections import Counter

import cv2

CLASS_ID = {"awake": 0, "drowsy": 1}  # same ids as configs/classes.yaml
FEATURES_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "features"))


def yolo_line(cid, box, w, h):
    x1, y1, x2, y2 = box
    return f"{cid} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


class StubExtractor:
    """Fixed centred box, only for testing the script without MediaPipe."""

    class _F:
        def __init__(self, box):
            self.face_box = box

    def __call__(self, img):
        h, w = img.shape[:2]
        return self._F((w * 0.33, h * 0.2, w * 0.67, h * 0.8))

    def close(self):
        pass


def parse_time(s):
    """'12.5' -> 12.5 ; '1:05' -> 65 ; '0:01:05.5' -> 65.5"""
    s = s.strip()
    if ":" in s:
        parts = [float(p) for p in s.split(":")]
        sec = 0.0
        for p in parts:
            sec = sec * 60 + p
        return sec
    return float(s)


def load_events(path):
    """Columns: class, t_start, t_end (required); event (optional). Lines starting with # are ignored.
    Works for the CSV written by record_clips.py AND for a hand-written one."""
    ev = []
    with open(path) as f:
        rows = csv.DictReader(line for line in f if line.strip() and not line.lstrip().startswith("#"))
        for r in rows:
            cls = r["class"].strip().lower()
            if cls not in CLASS_ID and cls != "ignore":
                sys.exit(f"Unknown class '{cls}' in {path} (use awake, drowsy or ignore)")
            a, b = parse_time(r["t_start"]), parse_time(r["t_end"])
            if b <= a:
                sys.exit(f"t_end must be after t_start in {path}: {r}")
            ev.append((cls, a, b, (r.get("event") or "manual").strip()))
    return ev


def class_at(t, events, margin):
    for cls, a, b, name in events:
        if a <= t < b:
            if cls not in CLASS_ID:
                return None, "ignore_period"
            if t < a + margin or t > b - margin:
                return None, "margin"
            return cls, name
    return None, "outside_events"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--frames", help="frames CSV from record_clips.py. Leave out for videos you filmed "
                                     "yourself: the time is then frame number / video fps")
    ap.add_argument("--model", help="path to face_landmarker.task (not needed with --stub)")
    ap.add_argument("--features-dir", default=FEATURES_DIR, help="folder that contains features.py")
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--out", default="dataset_own")
    ap.add_argument("--every", type=int, default=5, help="take every Nth frame")
    ap.add_argument("--margin", type=float, default=0.7, help="seconds dropped at both ends of every event")
    ap.add_argument("--stub", action="store_true")
    a = ap.parse_args()

    if a.stub:
        extractor = StubExtractor()
    else:
        if not a.model:
            sys.exit("--model is required (or use --stub for a script test)")
        sys.path.insert(0, a.features_dir)
        from features import FeatureExtractor  # P's module (needs mediapipe)
        extractor = FeatureExtractor(a.model)

    events = load_events(a.events)
    times = {}
    if a.frames:
        with open(a.frames) as f:
            for r in csv.DictReader(f):
                times[int(r["frame_idx"])] = float(r["t"])

    stem = os.path.splitext(os.path.basename(a.video))[0]
    img_dir = os.path.join(a.out, "images", a.split)
    lab_dir = os.path.join(a.out, "labels", a.split)
    chk_dir = os.path.join(a.out, "check", a.split)
    for d in (img_dir, lab_dir, chk_dir):
        os.makedirs(d, exist_ok=True)

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"Cannot open {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not a.frames:
        if not fps or fps < 1:
            sys.exit("Cannot read the video fps; pass --frames or re-encode the video with a fixed frame rate")
        print(f"No frames CSV: using time = frame number / {fps:.2f} fps "
              f"(check that the video has a constant frame rate; phone videos can vary slightly)")
    counts, skipped, report, chk = Counter(), Counter(), [], Counter()
    idx = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % a.every:
            continue
        t = times.get(idx) if a.frames else idx / fps
        if t is None:
            skipped["no_timestamp"] += 1
            continue
        cls, why = class_at(t, events, a.margin)
        if cls is None:
            skipped[why] += 1
            report.append((idx, round(t, 3), "skip", why))
            continue
        face = extractor(frame)
        if face is None:
            skipped["no_face"] += 1
            report.append((idx, round(t, 3), "skip", "no_face"))
            continue
        h, w = frame.shape[:2]
        name = f"{stem}_f{idx:05d}"
        cv2.imwrite(os.path.join(img_dir, name + ".jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        with open(os.path.join(lab_dir, name + ".txt"), "w") as fh:
            fh.write(yolo_line(CLASS_ID[cls], face.face_box, w, h) + "\n")
        counts[cls] += 1
        report.append((idx, round(t, 3), cls, why))
        if chk[cls] < 6:  # a few pictures to look at
            x1, y1, x2, y2 = (int(v) for v in face.face_box)
            vis = frame.copy()
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0) if cls == "awake" else (0, 0, 255), 2)
            cv2.putText(vis, f"{cls} ({why})", (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imwrite(os.path.join(chk_dir, name + ".jpg"), vis)
            chk[cls] += 1
    cap.release()
    extractor.close()

    rep = os.path.join(a.out, f"report_{stem}.csv")
    with open(rep, "w", newline="") as f:
        w_ = csv.writer(f)
        w_.writerow(["frame_idx", "t", "decision", "detail"])
        w_.writerows(report)
    print(f"Saved: awake={counts['awake']}  drowsy={counts['drowsy']}  -> {img_dir}")
    print("Skipped: " + (", ".join(f"{k}={v}" for k, v in skipped.items()) or "none"))
    print(f"Look at the pictures in {chk_dir} (box drawn, class written) before using the labels.")
    print(f"Report: {rep}")
    if counts["awake"] == 0 or counts["drowsy"] == 0:
        print("WARNING: one class has no frames - check the events CSV, --margin and --every.")


if __name__ == "__main__":
    main()

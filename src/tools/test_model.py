#!/usr/bin/env python3
"""
test_model.py - try the trained model (best.pt) with OpenCV, on a webcam or on a video, and score it.

1) LIVE webcam (laptop, opens a window, q = quit):
       python test_model.py --weights best.pt --source 0
2) A VIDEO (works in Colab too, no window; saves an annotated video + predictions CSV):
       python test_model.py --weights best.pt --source j_vid_day_light.mp4 --headless
3) A VIDEO + the events CSV from auto_events.py / live_events.py  -> numbers, not just a feeling:
       python test_model.py --weights best.pt --source j_vid_day_light.mp4 --events j_vid_day_light_auto_events.csv --headless
   Frames inside 'awake' events should be predicted awake, frames inside 'drowsy' events drowsy
   ('ignore' events and 0.7 s at the edges of each event are skipped).

Outputs (in --out-dir, default model_test/): <name>_annotated.mp4, <name>_predictions.csv, and with --events
<name>_score.txt. Never trained on? Use a video the model has NOT seen (J's clips), not the Roboflow images.
"""
import argparse
import csv
import os
import sys
import time
from collections import Counter

NAMES = {0: "awake", 1: "drowsy"}
COL = {"awake": (80, 200, 80), "drowsy": (60, 60, 235), "none": (140, 140, 140)}


def read_events(path):
    ev = []
    with open(path, newline="") as fh:
        rows = [r for r in csv.reader(l for l in fh if not l.lstrip().startswith("#"))]
    head = [h.strip() for h in rows[0]]
    for r in rows[1:]:
        d = dict(zip(head, r))
        ev.append((d["class"].strip(), float(d["t_start"]), float(d["t_end"]), d.get("event", "")))
    return ev


def truth_at(t, ev, margin):
    for cls, a, e, _ in ev:
        if cls in ("awake", "drowsy") and a + margin <= t <= e - margin:
            return cls
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", default="0", help="0 = webcam, or a video file")
    ap.add_argument("--events", help="events CSV (class,t_start,t_end,event) to score against")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--margin", type=float, default=0.7)
    ap.add_argument("--out-dir", default="model_test")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=0)
    P = ap.parse_args()

    import cv2
    from ultralytics import YOLO
    model = YOLO(P.weights)
    is_cam = P.source.isdigit()
    cap = cv2.VideoCapture(int(P.source) if is_cam else P.source)
    if not cap.isOpened():
        sys.exit("Cannot open the source (webcam: Colab has none, use a video file there)")
    if is_cam:
        fps = 10.0  # Lower this if still too fast, or raise it if too slow
    else:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if fps < 1 or fps > 120:
            fps = 30.0
    os.makedirs(P.out_dir, exist_ok=True)
    stem = "webcam" if is_cam else os.path.splitext(os.path.basename(P.source))[0]
    base = os.path.join(P.out_dir, stem)
    ev = read_events(P.events) if P.events else []
    writer, rows, idx, t0 = None, [], -1, time.monotonic()
    WIN = "Awaken model test (q = quit)"
    if not P.headless:  # resizable window: the picture scales when you drag or maximize it
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(WIN, 1024, 576)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            t = (time.monotonic() - t0) if is_cam else idx / fps
            res = model.predict(frame, imgsz=P.imgsz, conf=P.conf, verbose=False)[0]
            pred, conf = "none", 0.0
            if len(res.boxes):
                k = int(res.boxes.conf.argmax())
                pred, conf = NAMES[int(res.boxes.cls[k])], float(res.boxes.conf[k])
                x1, y1, x2, y2 = [int(v) for v in res.boxes.xyxy[k]]
                cv2.rectangle(frame, (x1, y1), (x2, y2), COL[pred], 3)
                cv2.putText(frame, f"{pred} {conf:.2f}", (x1, max(y1 - 8, 18)), 0, 0.8, COL[pred], 2, cv2.LINE_AA)
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), (0, 0, 0), -1)
            cv2.putText(frame, f"{pred.upper()}  {conf:.2f}   t={t:.1f}s", (8, 24), 0, 0.7, COL[pred], 2, cv2.LINE_AA)
            rows.append((idx, round(t, 3), pred, round(conf, 3)))
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(base + "_annotated.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(frame)
            if not P.headless:
                cv2.imshow(WIN, frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            if P.max_seconds and t >= P.max_seconds:
                break
    except KeyboardInterrupt:
        print("Stopped - saving ...")
    cap.release()
    if writer:
        writer.release()
    if not P.headless:
        cv2.destroyAllWindows()

    with open(base + "_predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame_idx", "t", "pred", "conf"])
        w.writerows(rows)
    tot = Counter(r[2] for r in rows)
    lines = [f"Frames: {len(rows)}   predicted awake {tot['awake']}, drowsy {tot['drowsy']}, no face/box {tot['none']}"]
    if ev:
        conf_m, missing = Counter(), Counter()
        for _, t, pred, _c in rows:
            tr = truth_at(t, ev, P.margin)
            if tr is None:
                continue
            if pred == "none":
                missing[tr] += 1
            else:
                conf_m[(tr, pred)] += 1
        lines.append("\nFrame-level score vs events CSV (rows = truth, columns = model):")
        lines.append(f"{'truth':8s} {'pred awake':>11s} {'pred drowsy':>12s} {'no box':>7s} {'correct %':>10s}")
        for tr in ("awake", "drowsy"):
            n = conf_m[(tr, "awake")] + conf_m[(tr, "drowsy")] + missing[tr]
            ok_ = conf_m[(tr, tr)]
            lines.append(f"{tr:8s} {conf_m[(tr, 'awake')]:11d} {conf_m[(tr, 'drowsy')]:12d} {missing[tr]:7d} "
                         f"{(100 * ok_ / n if n else float('nan')):10.1f}")
        lines.append("\nPer event (share of frames the model got right):")
        for cls, a, e, name in ev:
            if cls not in ("awake", "drowsy"):
                continue
            sel = [r[2] for r in rows if a + P.margin <= r[1] <= e - P.margin]
            if sel:
                lines.append(f"  {cls:7s} {name:22s} {a:7.1f}-{e:7.1f}s  {100 * sum(p == cls for p in sel) / len(sel):5.1f}% "
                             f"of {len(sel)} frames")
        lines.append("\nRead it as: drowsy-row 'correct %' = recall of drowsy (most important); "
                     "awake-row 'pred drowsy' = false alarms.")
    txt = "\n".join(lines)
    print("\n" + txt)
    if ev:
        with open(base + "_score.txt", "w", encoding="utf-8") as fh:
            fh.write(txt + "\n")
    print(f"\nSaved in {P.out_dir}/: {stem}_annotated.mp4, {stem}_predictions.csv" + (f", {stem}_score.txt" if ev else ""))


if __name__ == "__main__":
    main()

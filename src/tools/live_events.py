#!/usr/bin/env python3
"""
live_events.py - LIVE version of auto_events.py: film yourself with the webcam and watch the
events appear in real time on a scrolling "stock market" dashboard.

What you see (one window):
    left   camera picture with the face box, the CURRENT STATE banner, and an event ticker tape
    right  4 live charts: EAR (eyes), MAR (mouth), yaw (left/right), pitch (up/down)
           - last 30 s scroll to the left, the newest point is on the right edge
           - big number = current value, arrow + delta = change in the last second (green up / red down)
           - dashed red lines = thresholds; coloured bands = detected events
             (green = awake, red = drowsy, grey = ignore, dark green = normal)

It uses exactly the same detector as auto_events.py (it re-runs it every 0.5 s on the last 45 s), so
what you see live is what auto_events.py would write for the same recording.

Run it on your LAPTOP (it needs a window and a webcam; Colab cannot do this):
    pip install opencv-python mediapipe numpy matplotlib
    python live_events.py --model features/face_landmarker.task --features-dir features --person J
    python live_events.py --model features/face_landmarker.task --features-dir features --person J --sunglasses

Keys:   c = recalibrate (look at the camera, eyes open, mouth closed, ~8 s)     s = save a picture of the dashboard
        q or Esc = stop and save

First 8 seconds = CALIBRATION: look straight at the camera, eyes open, mouth closed. That gives your
personal "open eye" EAR, closed-mouth MAR and straight-head angles. Then the detector starts.

When you stop, it saves into --out-dir (default live_events/):
    <person>_<time>.mp4              the raw video (no overlay)          -> input for 03_label_own_clips.py
    <person>_<time>_frames.csv       exact time of every saved frame
    <person>_<time>_signals.csv      the measurements (re-run with auto_events.py --signals-csv ... if you like)
    <person>_<time>_auto_events.csv  the events CSV for step 11 / 03_label_own_clips.py
    <person>_<time>_timeline.png     the full-session chart
Then:
    python 03_label_own_clips.py --video live_events/J_xxx.mp4 --events live_events/J_xxx_auto_events.csv \\
           --frames live_events/J_xxx_frames.csv --model features/face_landmarker.task --features-dir features --split test --out data_own

Test without a camera:   --video some_clip.mp4      (plays the clip like a live feed)
                         --video some_clip.mp4 --headless   (no window, just saves the outputs)
Direction flags --right-is / --down-is work as in auto_events.py: if the live "head_turn_right" fires when you
turn LEFT, restart with --right-is negative (same for --down-is).
THIS IS A DRAFT LABELLER: thresholds are starting values; use the dashed lines to see why something did or did not fire.
"""
import argparse
import csv
import os
import sys
import time
from datetime import datetime

import numpy as np

import auto_events as ae

BG = (22, 18, 18)
PANEL = (36, 30, 30)
GRID = (62, 56, 56)
TXT = (225, 225, 225)
DIM = (150, 150, 150)
UP, DOWN = (110, 210, 90), (80, 80, 235)
COL = {"awake": (80, 200, 80), "drowsy": (60, 60, 235), "ignore": (160, 160, 160)}
NORMAL_COL = (45, 95, 45)
FONT = 0  # cv2.FONT_HERSHEY_SIMPLEX
W, H = 1280, 720
CAM_W, CAM_H = 640, 480


def lerp_y(v, lo, hi, y0, y1):
    return int(y1 - (v - lo) / max(hi - lo, 1e-9) * (y1 - y0))


def seg_color(cls, name):
    return NORMAL_COL if name == "normal" else COL[cls]


class Dash:
    """Draws the whole dashboard into one numpy canvas (cv2 only, fast)."""

    def __init__(self, P, cv2):
        self.P, self.cv2 = P, cv2
        self.panels = []
        top, ph, gap = 8, 172, 8
        for i, (key, title) in enumerate((("ear", "EAR  eyes"), ("mar", "MAR  mouth"),
                                          ("yaw", "YAW  left / right"), ("pitch", "PITCH  up / down"))):
            y0 = top + i * (ph + gap)
            self.panels.append((key, title, 656, y0, 1272, y0 + ph))

    def thresholds(self, key, base):
        P = self.P
        if base is None:
            return []
        if key == "ear":
            return [] if P.sunglasses else [P.eye_closed_frac * base["ear_open"]]
        if key == "mar":
            return [P.yawn_mar]
        if key == "yaw":
            return [base["yaw"] + P.turn_deg, base["yaw"] - P.turn_deg]
        return [base["pitch"] + P.pitch_deg, base["pitch"] - P.pitch_deg]

    def chart(self, cv, key, title, x0, y0, x1, y1, t_now, win, T, V, segs, base):
        cv2 = self.cv2
        cv2.rectangle(cv, (x0, y0), (x1, y1), PANEL, -1)
        pad_top, pad_bot = 34, 8
        py0, py1 = y0 + pad_top, y1 - pad_bot
        t_lo = t_now - win
        m = (T >= t_lo) & ~np.isnan(V)
        th = self.thresholds(key, base)
        vals = list(V[m]) + th
        if len(vals) >= 2:
            lo, hi = min(vals), max(vals)
        else:
            lo, hi = 0.0, 1.0
        minspan = {"ear": 0.15, "mar": 0.6, "yaw": 40.0, "pitch": 40.0}[key]
        if hi - lo < minspan:
            c = (hi + lo) / 2
            lo, hi = c - minspan / 2, c + minspan / 2
        mg = (hi - lo) * 0.08
        lo, hi = lo - mg, hi + mg
        # event bands
        ov = cv.copy()
        for cls, a, e, name in segs:
            if e < t_lo:
                continue
            xa = int(x0 + max(a - t_lo, 0) / win * (x1 - x0))
            xb = int(x0 + min(e - t_lo, win) / win * (x1 - x0))
            cv2.rectangle(ov, (xa, py0), (max(xb, xa + 1), py1), seg_color(cls, name), -1)
        cv[y0:y1, x0:x1] = cv2.addWeighted(ov[y0:y1, x0:x1], 0.35, cv[y0:y1, x0:x1], 0.65, 0)
        for f in (0.25, 0.5, 0.75):  # grid
            yy = int(py1 - f * (py1 - py0))
            cv2.line(cv, (x0, yy), (x1, yy), GRID, 1)
        for tv in th:  # dashed thresholds
            yy = lerp_y(tv, lo, hi, py0, py1)
            for xs in range(x0, x1, 12):
                cv2.line(cv, (xs, yy), (min(xs + 6, x1), yy), (70, 70, 230), 1)
        # the line
        pts, last = [], None
        for tt, vv in zip(T[T >= t_lo], V[T >= t_lo]):
            if np.isnan(vv):
                if len(pts) > 1:
                    cv2.polylines(cv, [np.array(pts, np.int32)], False, (255, 220, 120), 2, cv2.LINE_AA)
                pts = []
                continue
            x = int(x0 + (tt - t_lo) / win * (x1 - x0))
            pts.append((x, lerp_y(vv, lo, hi, py0, py1)))
            last = pts[-1]
        if len(pts) > 1:
            cv2.polylines(cv, [np.array(pts, np.int32)], False, (255, 220, 120), 2, cv2.LINE_AA)
        if last is not None:
            cv2.circle(cv, last, 4, (255, 255, 255), -1, cv2.LINE_AA)
        # ticker header: current value + 1 s change
        cv2.putText(cv, title, (x0 + 8, y0 + 22), FONT, 0.55, DIM, 1, cv2.LINE_AA)
        good = ~np.isnan(V) & (T <= t_now)
        if good.any():
            cur = V[good][-1]
            prev_mask = good & (T <= T[good][-1] - 1.0)
            delta = cur - V[prev_mask][-1] if prev_mask.any() else 0.0
            col = UP if delta >= 0 else DOWN
            arrow = "^" if delta >= 0 else "v"
            fmt = "{:.2f}" if key in ("ear", "mar") else "{:+.0f}"
            s = fmt.format(cur)
            cv2.putText(cv, s, (x1 - 230, y0 + 26), FONT, 0.85, TXT, 2, cv2.LINE_AA)
            cv2.putText(cv, f"{arrow} {delta:+.2f}" if key in ("ear", "mar") else f"{arrow} {delta:+.0f}",
                        (x1 - 110, y0 + 24), FONT, 0.55, col, 2, cv2.LINE_AA)
        cv2.rectangle(cv, (x0, y0), (x1, y1), GRID, 1)

    def draw(self, frame, lm, t_now, win, T, S, segs, base, state, tape, status, rec):
        cv2 = self.cv2
        cv = np.full((H, W, 3), BG, np.uint8)
        # camera
        cam = cv2.resize(frame, (CAM_W, CAM_H))
        if lm is not None:
            sx, sy = CAM_W / frame.shape[1], CAM_H / frame.shape[0]
            x0, y0 = lm.min(axis=0)
            x1, y1 = lm.max(axis=0)
            cv2.rectangle(cam, (int(x0 * sx), int(y0 * sy)), (int(x1 * sx), int(y1 * sy)), state[1], 2)
        cv[0:CAM_H, 0:CAM_W] = cam
        if rec:
            cv2.circle(cv, (24, 24), 8, (40, 40, 240), -1, cv2.LINE_AA)
            cv2.putText(cv, f"REC {t_now:5.1f}s", (40, 30), FONT, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        # state banner
        cv2.rectangle(cv, (0, CAM_H), (CAM_W, CAM_H + 56), state[1], -1)
        cv2.putText(cv, state[0], (14, CAM_H + 38), FONT, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(cv, status, (14, CAM_H + 72), FONT, 0.5, DIM, 1, cv2.LINE_AA)
        # ticker tape
        cv2.putText(cv, "EVENT TAPE (newest first)", (14, CAM_H + 96), FONT, 0.5, DIM, 1, cv2.LINE_AA)
        for i, (cls, a, e, name, live) in enumerate(tape[:6]):
            y = CAM_H + 120 + i * 20
            cv2.circle(cv, (20, y - 5), 5, COL[cls], -1, cv2.LINE_AA)
            mm, ss = divmod(int(a), 60)
            txt = f"{mm:02d}:{ss:02d}  {name:<22s} {cls:<7s} {e - a:4.1f}s" + ("  LIVE" if live else "")
            cv2.putText(cv, txt, (34, y), FONT, 0.5, TXT if live else DIM, 1, cv2.LINE_AA)
        # charts
        for key, title, x0, y0, x1, y1 in self.panels:
            self.chart(cv, key, title, x0, y0, x1, y1, t_now, win, S["t"], S[key], segs, base)
        cv2.putText(cv, f"last {win:.0f} s   (c = recalibrate, s = snapshot, q = stop)", (660, H - 6),
                    FONT, 0.45, DIM, 1, cv2.LINE_AA)
        return cv


def finished_tape(final, live_segs, t_now):
    rows = [(c, a, e, n, False) for c, a, e, n in final if n != "normal"]
    rows += [(c, a, e, n, True) for c, a, e, n in live_segs if n != "normal" and e >= t_now - 2.0]
    rows.sort(key=lambda r: r[1], reverse=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description="Live event detection with a scrolling dashboard")
    ap.add_argument("--model", default=os.path.join(ae.FEATURES_DIR, "face_landmarker.task"))
    ap.add_argument("--features-dir", default=ae.FEATURES_DIR, help="folder with features.py")
    ap.add_argument("--person", default="live")
    ap.add_argument("--out-dir", default="live_events")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--video", help="play a video file as if it were live (testing)")
    ap.add_argument("--headless", action="store_true", help="no window (testing / servers)")
    ap.add_argument("--no-save-video", action="store_true", help="do not write the raw video")
    ap.add_argument("--max-seconds", type=float, default=0, help="stop automatically after N seconds (0 = never)")
    ap.add_argument("--calib", type=float, default=8.0, help="seconds of calibration at the start")
    ap.add_argument("--hz", type=float, default=15.0, help="measurements per second (15 matches auto_events.py)")
    ap.add_argument("--window", type=float, default=45.0, help="seconds the detector looks back")
    ap.add_argument("--chart-seconds", type=float, default=30.0, help="seconds shown on the charts")
    ap.add_argument("--every", type=float, default=0.5, help="re-run the detector every N seconds")
    ae.add_threshold_args(ap)
    P = ap.parse_args()

    import cv2
    sys.path.insert(0, P.features_dir)
    from features import FeatureExtractor
    ext = FeatureExtractor(P.model)

    if P.video:
        cap = cv2.VideoCapture(P.video)
    else:
        cap = cv2.VideoCapture(P.cam)
    if not cap.isOpened():
        sys.exit("Cannot open the camera/video (try --cam 1, close other apps that use the camera)")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if src_fps < 1 or src_fps > 120:
        src_fps = 30.0

    os.makedirs(P.out_dir, exist_ok=True)
    stem = f"{P.person}_{datetime.now():%Y%m%d_%H%M%S}"
    base_path = os.path.join(P.out_dir, stem)
    writer, frames_log = None, []
    dash = Dash(P, cv2)

    S = {k: [] for k in ("t", "face", "ear", "mar", "yaw", "pitch", "mouth_w", "frame_idx")}
    base = None
    calib_start = 0.0
    calibrating = True
    final, segs_live = [], []
    last_det = -1e9
    last_sample = -1e9
    last_lm = None
    t0 = time.monotonic()
    idx = -1
    last_view = None
    print("Calibration: look straight at the camera, eyes open, mouth closed ...")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        t = (idx / src_fps) if P.video else (time.monotonic() - t0)
        if P.video and not P.headless:  # play at real speed
            lag = (t0 + t) - time.monotonic()
            if lag > 0:
                time.sleep(lag)
        if not P.no_save_video:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(base_path + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
            writer.write(frame)
            frames_log.append((idx, round(t, 4)))

        # --- measure (at --hz)
        if t - last_sample >= 1.0 / P.hz - 0.5 / src_fps:  # tolerance: frame times jitter
            last_sample = t
            f = ext(frame)
            if f is None:
                for k, v in (("face", 0), ("ear", np.nan), ("mar", np.nan), ("yaw", np.nan),
                             ("pitch", np.nan), ("mouth_w", np.nan)):
                    S[k].append(v)
                last_lm = None
            else:
                p = f.landmarks_px
                iod = float(np.linalg.norm(p[33] - p[263]))
                mw = float(np.linalg.norm(p[61] - p[291])) / max(iod, 1e-6)
                for k, v in (("face", 1), ("ear", f.ear), ("mar", f.mar), ("yaw", f.yaw),
                             ("pitch", f.pitch), ("mouth_w", mw)):
                    S[k].append(float(v))
                last_lm = p
            S["t"].append(t)
            S["frame_idx"].append(idx)

        # --- calibration
        if calibrating and t - calib_start >= P.calib:
            tt = np.array(S["t"])
            sel = tt >= calib_start
            arr = {k: np.array(S[k], float)[sel] for k in ("face", "ear", "mar", "yaw", "pitch", "mouth_w")}
            v = (arr["face"] == 1) & ~np.isnan(arr["ear"])
            if v.sum() >= 15:
                base = dict(ear_open=float(np.percentile(arr["ear"][v], 75)),
                            mar_closed=float(np.percentile(arr["mar"][v], 20)),
                            wr=float(np.median(arr["mouth_w"][v])),
                            yaw=float(np.median(arr["yaw"][v])),
                            pitch=float(np.median(arr["pitch"][v])))
                calibrating = False
                print(f"Calibrated: open-eye EAR {base['ear_open']:.3f} | MAR {base['mar_closed']:.3f} | "
                      f"yaw {base['yaw']:+.1f} | pitch {base['pitch']:+.1f}")
            else:  # face not seen: keep trying
                calib_start = t
                print("No face during calibration, trying again ...")

        # --- detect events on the last --window seconds
        if (not calibrating) and base is not None and t - last_det >= P.every and len(S["t"]) > 20:
            last_det = t
            tt = np.array(S["t"])
            sel = tt >= (t - P.window)
            sig = {k: np.array(S[k], float)[sel] for k in ("t", "face", "ear", "mar", "yaw", "pitch", "mouth_w")}
            if (sig["face"] == 1).sum() >= 10:
                segs_live, _ = ae.detect(sig, P, base_override=base)
                t_win0 = sig["t"][0]
                for c, a, e, n in segs_live:  # finished events go on the tape for good
                    if e <= t - 2.0 and (a >= t_win0 + 0.5 or t_win0 <= 0.5):
                        if not any(n == fn and a < fe and e > fa for fc, fa, fe, fn in final):
                            final.append((c, a, e, n))

        # --- dashboard
        if True:  # dashboard is built every frame (also headless: it feeds the saved picture)
            Tn = np.array(S["t"], float)
            Sn = {k: np.array(S[k], float) for k in ("t", "ear", "mar", "yaw", "pitch")}
            if calibrating:
                left = max(P.calib - (t - calib_start), 0)
                state = (f"CALIBRATING  {left:.0f}s", (120, 100, 40))
                status = "Look at the camera, eyes open, mouth closed"
            elif last_lm is None:
                state = ("NO FACE", (90, 90, 90))
                status = "Face not found"
            else:
                active = [s for s in segs_live if s[2] >= t - 0.75 and s[3] != "normal"]
                if active:
                    c, a, e, n = active[-1]
                    state = (f"{c.upper()}  -  {n}", COL[c] if c != "ignore" else (110, 110, 110))
                else:
                    state = ("AWAKE  (normal)", (60, 140, 60)) if any(
                        s[3] == "normal" and s[2] >= t - 0.75 for s in segs_live) else ("...", (80, 80, 80))
                status = (f"base EAR {base['ear_open']:.2f}  yaw {base['yaw']:+.0f}  pitch {base['pitch']:+.0f}"
                          f"{'   SUNGLASSES mode' if P.sunglasses else ''}")
            tape = finished_tape(final, segs_live, t)
            view = dash.draw(frame, last_lm, t, P.chart_seconds, Tn, Sn, segs_live, base, state, tape,
                             status, writer is not None)
            last_view = view
            if not P.headless:
                cv2.imshow("Awaken live events", view)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                if k == ord("c"):
                    calibrating, calib_start, base = True, t, None
                    segs_live = []
                    print("Recalibrating ...")
                if k == ord("s"):
                    cv2.imwrite(f"{base_path}_snapshot_{int(t)}s.png", view)
        if P.max_seconds and t >= P.max_seconds:
            break

    cap.release()
    if writer is not None:
        writer.release()
    ext.close()
    if not P.headless:
        cv2.destroyAllWindows()
    if last_view is not None:
        cv2.imwrite(base_path + "_last_view.png", last_view)

    # --- save everything
    if len(S["t"]) < 20 or base is None:
        sys.exit("Too little data (calibration never finished?). Nothing saved except the video.")
    with open(base_path + "_signals.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame_idx", "t", "face", "ear", "mar", "yaw", "pitch", "mouth_w"])
        for i in range(len(S["t"])):
            w.writerow([S["frame_idx"][i], round(S["t"][i], 4), int(S["face"][i])] +
                       ["" if np.isnan(S[k][i]) else S[k][i] for k in ("ear", "mar", "yaw", "pitch", "mouth_w")])
    with open(base_path + "_frames.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame_idx", "t"])
        w.writerows(frames_log)
    sig = {k: np.array(S[k], float) for k in ("t", "face", "ear", "mar", "yaw", "pitch", "mouth_w")}
    segs, curves = ae.detect(sig, P, base_override=base)
    ev = base_path + "_auto_events.csv"
    ae.write_events(ev, segs, [
        f"recorded LIVE by live_events.py, baselines from the first {P.calib:.0f} s - CHECK before using",
        f"sunglasses={P.sunglasses} yawn_mar={P.yawn_mar} eye_closed_frac={P.eye_closed_frac} "
        f"turn_deg={P.turn_deg} pitch_deg={P.pitch_deg} right_is={P.right_is} down_is={P.down_is}"])
    ae.plot_timeline(base_path + "_timeline.png", curves, segs, P)
    print(f"\nSaved in {P.out_dir}/ : {stem}.mp4, _frames.csv, _signals.csv, _auto_events.csv, _timeline.png")
    print(f"Events CSV: {ev}  ({len(segs)} events)")
    print("Next: python 03_label_own_clips.py --video", base_path + ".mp4", "--events", ev,
          "--frames", base_path + "_frames.csv", "--model", P.model, "--features-dir", P.features_dir,
          "--split test --out data_own")


if __name__ == "__main__":
    main()

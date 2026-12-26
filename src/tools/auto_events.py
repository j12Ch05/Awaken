#!/usr/bin/env python3
"""
auto_events.py - find the events in a video AUTOMATICALLY and write the events CSV for 03_label_own_clips.py.

No timestamps to write by hand. For every frame it measures (with P's features.py / MediaPipe):
EAR (eye openness), MAR (mouth opening), mouth width, head yaw (left/right) and head pitch (up/down),
then detects:

    sleeping / eyes_closed / slow_blinks   -> class drowsy   (not in --sunglasses mode: eyes are hidden)
    yawn                                   -> class drowsy
    laughing                               -> class awake    (mouth wide AND mouth corners pulled back)
    head_turn_left / head_turn_right / head_up   -> class ignore (distraction is out of scope)
    head_down                              -> ignore (drowsy with --sunglasses or --head-down-class drowsy)
    normal                                 -> class awake    (clearly calm stretches: eyes open, mouth closed, head straight)

Everything between these (ambiguous moments) is left out on purpose, and 03_label_own_clips.py
also drops 0.7 s at both ends of each event.

THIS IS A DRAFT LABELLER, NOT AN ORACLE. Thresholds are starting values (not tuned on real faces).
You check it in 2 minutes with the two pictures it makes:
    <stem>_timeline.png     curves of EAR / MAR / yaw / pitch with the detected events coloured
    <stem>_event_sheet.jpg  one snapshot per event with its name written on it
If an event is wrong, change one threshold and re-run in seconds with --signals-csv (no video pass).

Usage (Colab):
    python auto_events.py --video V.mp4 --model /content/face_landmarker.task --features-dir /content
    python auto_events.py --video V_sun.mp4 --model ... --features-dir ... --sunglasses
    python auto_events.py --video V.mp4 --signals-csv auto_events/V_signals.csv --yawn-mar 0.5   # re-run fast
Then:
    python 03_label_own_clips.py --video V.mp4 --events auto_events/V_auto_events.csv ...

Direction settings: whether a positive yaw means "right" and a positive pitch means "down" depends on the
3D model in features.py. Look at the first head_turn / head_down picture in the event sheet; if it is
the wrong way round, use --right-is negative and/or --down-is positive.
Pitch convention (confirmed by the nod test): NEGATIVE pitch = head down, so --down-is defaults to negative.
"""
import argparse
import csv
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)  # all-NaN windows where the face is lost

CLASSES = ("awake", "drowsy", "ignore")
FEATURES_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "features"))


# ----------------------------------------------------------------------------- signals
def extract_signals(video, model, features_dir, step, out_csv):
    import cv2
    sys.path.insert(0, features_dir)
    from features import FeatureExtractor  # P's module (needs mediapipe)
    ext = FeatureExtractor(model)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        sys.exit(f"Cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1:
        sys.exit("Cannot read the video fps")
    rows, idx = [], -1
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        idx += 1
        if idx % step:
            continue
        t = idx / fps
        f = ext(fr)
        if f is None:
            rows.append((idx, t, 0, "", "", "", "", ""))
        else:
            p = f.landmarks_px
            iod = float(np.linalg.norm(p[33] - p[263]))
            mw = float(np.linalg.norm(p[61] - p[291])) / max(iod, 1e-6)
            rows.append((idx, t, 1, f.ear, f.mar, f.yaw, f.pitch, mw))
        if len(rows) % 500 == 0:
            print(f"  {len(rows)} samples ({t:.0f} s)")
    cap.release()
    ext.close()
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame_idx", "t", "face", "ear", "mar", "yaw", "pitch", "mouth_w"])
        w.writerows(rows)
    return fps


def load_signals(path):
    cols = {k: [] for k in ("frame_idx", "t", "face", "ear", "mar", "yaw", "pitch", "mouth_w")}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            for k in cols:
                cols[k].append(float(r[k]) if r[k] != "" else np.nan)
    return {k: np.array(v, dtype=float) for k, v in cols.items()}


# ----------------------------------------------------------------------------- helpers
def fill_gaps(x, max_gap):
    x = x.copy()
    n = len(x)
    i = 0
    while i < n:
        if np.isnan(x[i]):
            j = i
            while j < n and np.isnan(x[j]):
                j += 1
            if i > 0 and j < n and (j - i) <= max_gap:
                x[i:j] = np.linspace(x[i - 1], x[j], j - i + 2)[1:-1]
            i = j
        else:
            i += 1
    return x


def rolling_median(x, w):
    if w <= 1:
        return x
    pad = w // 2
    xp = np.pad(x, pad, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(xp, w)
    with np.errstate(all="ignore"):
        return np.nanmedian(win, axis=1)[: len(x)]


def runs(mask, t, dt, min_dur, merge_gap):
    """Contiguous True stretches -> list of (first_index, last_index), merging gaps <= merge_gap seconds
    and dropping stretches shorter than min_dur seconds."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    out, s, p = [], idx[0], idx[0]
    for i in idx[1:]:
        if t[i] - t[p] > dt * 1.5 + merge_gap:
            out.append((s, p))
            s = i
        p = i
    out.append((s, p))
    return [(a, b) for a, b in out if (t[b] + dt - t[a]) >= min_dur]


# ----------------------------------------------------------------------------- detection
def detect(sig, P, base_override=None):
    t = sig["t"]
    n = len(t)
    dt = float(np.median(np.diff(t))) if n > 1 else 0.1
    gap = int(round(0.5 / dt))
    ear = rolling_median(fill_gaps(sig["ear"], gap), 3)
    mar = rolling_median(fill_gaps(sig["mar"], gap), 3)
    yaw = rolling_median(fill_gaps(sig["yaw"], gap), 5)
    pitch = rolling_median(fill_gaps(sig["pitch"], gap), 5)
    wr = rolling_median(fill_gaps(sig["mouth_w"], gap), 3)
    valid = ~np.isnan(ear) & ~np.isnan(mar) & ~np.isnan(yaw) & ~np.isnan(pitch)
    if valid.sum() < 10:
        sys.exit("Face found in fewer than 10 samples: nothing to detect (dark video? wrong model path?)")

    base = dict(
        ear_open=float(np.nanpercentile(ear[valid], 75)),
        mar_closed=float(np.nanpercentile(mar[valid], 20)),
        wr=float(np.nanmedian(wr[valid])),
        yaw=float(np.nanmedian(yaw[valid])),
        pitch=float(np.nanmedian(pitch[valid])),
    )
    if base_override:  # live mode: baselines come from the calibration seconds, not from the window
        base.update(base_override)
    dyaw, dpitch = yaw - base["yaw"], pitch - base["pitch"]
    sgn_r = 1.0 if P.right_is == "positive" else -1.0
    sgn_d = 1.0 if P.down_is == "positive" else -1.0
    down = dpitch * sgn_d  # positive = looking down
    right = dyaw * sgn_r   # positive = turned to the right
    hd_class = P.head_down_class
    if hd_class == "auto":
        hd_class = "drowsy" if P.sunglasses else "ignore"

    layers = []  # (priority, class, name, boolean mask)

    def add(prio, cls, name, a, b):
        m = np.zeros(n, bool)
        m[a:b + 1] = True
        layers.append((prio, cls, name, m & valid))

    PR = {"awake": 1, "drowsy": 2, "laugh": 3, "ignore": 4, "force_ignore": 5}

    # calm, clearly normal stretches
    calm = valid & (np.abs(dyaw) < 12) & (np.abs(dpitch) < 10) & (mar < P.awake_mar)
    if not P.sunglasses:
        calm &= ear >= 0.85 * base["ear_open"]
    if (not P.sunglasses) or P.awake_normal:
        for a, b in runs(calm, t, dt, 2.0, 0.5):
            add(PR["awake"], "awake", "normal", a, b)

    # eyes
    closed = np.zeros(n, bool)
    if not P.sunglasses:
        closed = valid & (ear < P.eye_closed_frac * base["ear_open"])
        for a, b in runs(closed, t, dt, P.eye_min, 0.3):
            dur = t[b] + dt - t[a]
            add(PR["drowsy"], "drowsy", "sleeping" if dur >= 3.0 else "eyes_closed", a, b)
        longs = [(a, b) for a, b in runs(closed, t, dt, 0.4, 0.0) if (t[b] + dt - t[a]) < 1.0]
        groups, cur = [], []
        for a, b in longs:
            if cur and t[a] - (t[cur[-1][1]] + dt) > 4.0:
                groups.append(cur)
                cur = []
            cur.append((a, b))
        if cur:
            groups.append(cur)
        for g in groups:
            if len(g) >= 3:
                add(PR["drowsy"], "drowsy", "slow_blinks", g[0][0], g[-1][1])

    # mouth: yawn vs laugh
    wide = valid & (mar > P.yawn_mar)
    laugh_mask = np.zeros(n, bool)
    for a, b in runs(wide, t, dt, 1.0, 0.4):
        dur = t[b] + dt - t[a]
        wr_ratio = float(np.nanmean(wr[a:b + 1])) / base["wr"]
        mstd = float(np.nanstd(mar[a:b + 1]))
        if wr_ratio >= P.laugh_wr or mstd >= P.laugh_std:
            add(PR["laugh"], "awake", "laughing", a, b)
            laugh_mask[a:b + 1] = True
        elif dur >= 1.5:
            add(PR["drowsy"], "drowsy", "yawn", a, b)
        else:
            add(PR["ignore"], "ignore", "mouth_open_short", a, b)
    ov = closed & laugh_mask
    if ov.any():
        layers.append((PR["force_ignore"], "ignore", "eyes_closed_in_laugh", ov & valid))

    # head
    for a, b in runs(valid & (np.abs(right) > P.turn_deg), t, dt, 0.5, 0.3):
        side = "right" if np.nanmean(right[a:b + 1]) > 0 else "left"
        c = P.turn_class
        add(PR["laugh"] if c == "awake" else PR["ignore"], c, f"head_turn_{side}", a, b)
    for a, b in runs(valid & (down < -P.pitch_deg), t, dt, 0.5, 0.3):
        add(PR["ignore"], "ignore", "head_up", a, b)
    for a, b in runs(valid & (down > P.pitch_deg), t, dt, 1.0, 0.3):
        add(PR["drowsy"] if hd_class == "drowsy" else PR["ignore"], hd_class, "head_down", a, b)

    # rasterise by priority (higher priority wins) and turn back into segments
    ids = {}
    lab = np.zeros(n, int)
    for prio, cls, name, mask in sorted(layers, key=lambda x: x[0]):
        key = (cls, name)
        ids.setdefault(key, len(ids) + 1)
        lab[mask] = ids[key]
    inv = {v: k for k, v in ids.items()}
    segs = []
    i = 0
    while i < n:
        if lab[i] == 0:
            i += 1
            continue
        j = i
        while j + 1 < n and lab[j + 1] == lab[i] and t[j + 1] - t[j] <= dt * 1.5:
            j += 1
        if t[j] + dt - t[i] >= 0.5:
            cls, name = inv[lab[i]]
            segs.append((cls, round(float(t[i]), 3), round(float(t[j] + dt), 3), name))
        i = j + 1
    segs.sort(key=lambda s: s[1])
    curves = dict(t=t, ear=ear, mar=mar, yaw=yaw, pitch=pitch, valid=valid, base=base,
                  dt=dt, down=down, right=right)
    return segs, curves


# ----------------------------------------------------------------------------- outputs
def write_events(path, segs, header):
    with open(path, "w", newline="") as fh:
        for line in header:
            fh.write("# " + line + "\n")
        w = csv.writer(fh)
        w.writerow(["class", "t_start", "t_end", "event"])
        w.writerows(segs)


def plot_timeline(path, curves, segs, P):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("matplotlib not installed: timeline picture skipped")
        return
    t, b = curves["t"], curves["base"]
    col = {"awake": "#7bc67b", "drowsy": "#e06666", "ignore": "#bbbbbb"}
    fig, ax = plt.subplots(4, 1, figsize=(14, 8), sharex=True)
    ax[0].plot(t, curves["ear"], lw=0.8)
    if not P.sunglasses:
        ax[0].axhline(P.eye_closed_frac * b["ear_open"], color="r", ls="--", lw=0.8)
    ax[0].set_ylabel("EAR")
    ax[1].plot(t, curves["mar"], lw=0.8)
    ax[1].axhline(P.yawn_mar, color="r", ls="--", lw=0.8)
    ax[1].set_ylabel("MAR")
    ax[2].plot(t, curves["yaw"], lw=0.8)
    ax[2].axhline(b["yaw"] + P.turn_deg, color="r", ls="--", lw=0.8)
    ax[2].axhline(b["yaw"] - P.turn_deg, color="r", ls="--", lw=0.8)
    ax[2].set_ylabel("yaw")
    ax[3].plot(t, curves["pitch"], lw=0.8)
    ax[3].axhline(b["pitch"] + P.pitch_deg, color="r", ls="--", lw=0.8)
    ax[3].axhline(b["pitch"] - P.pitch_deg, color="r", ls="--", lw=0.8)
    ax[3].set_ylabel("pitch")
    ax[3].set_xlabel("seconds")
    for cls, a, e, name in segs:
        for x in ax:
            x.axvspan(a, e, color=col[cls], alpha=0.25 if name != "normal" else 0.08)
        ax[0].text(a, ax[0].get_ylim()[1], name, rotation=90, va="top", fontsize=6)
    fig.suptitle("coloured = detected events (green awake, red drowsy, grey ignore); dashed = thresholds")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def event_sheet(path, video, segs, max_n=30):
    import cv2
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        return
    fps = cap.get(cv2.CAP_PROP_FPS)
    pick = [s for s in segs if s[3] != "normal"]
    seen, chosen = {}, []
    for s in pick:  # up to 4 pictures per event type
        seen[s[3]] = seen.get(s[3], 0) + 1
        if seen[s[3]] <= 4:
            chosen.append(s)
    chosen = chosen[:max_n]
    if not chosen:
        return
    cell, cols = 260, 5
    rows = (len(chosen) + cols - 1) // cols
    sheet = np.full((rows * cell, cols * cell, 3), 30, np.uint8)
    for k, (cls, a, e, name) in enumerate(chosen):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(((a + e) / 2) * fps))
        ok, fr = cap.read()
        if not ok:
            continue
        h, w = fr.shape[:2]
        sc = cell / max(h, w)
        fr = cv2.resize(fr, (int(w * sc), int(h * sc)))
        c = {"awake": (80, 200, 80), "drowsy": (60, 60, 230), "ignore": (170, 170, 170)}[cls]
        cv2.rectangle(fr, (0, 0), (fr.shape[1] - 1, 20), (0, 0, 0), -1)
        cv2.putText(fr, f"{name} [{cls}] {a:.1f}s", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1)
        r_, c_ = divmod(k, cols)
        sheet[r_ * cell:r_ * cell + fr.shape[0], c_ * cell:c_ * cell + fr.shape[1]] = fr
    cap.release()
    cv2.imwrite(path, sheet)


def add_threshold_args(ap):
    ap.add_argument("--sunglasses", action="store_true", help="eyes hidden: no eye events, no automatic 'normal'")
    ap.add_argument("--awake-normal", action="store_true", help="with --sunglasses: still emit 'normal' stretches")
    # thresholds (starting values, not tuned on real faces)
    ap.add_argument("--eye-closed-frac", type=float, default=0.6, help="eyes closed if EAR < frac x open EAR")
    ap.add_argument("--eye-min", type=float, default=1.0, help="min seconds of closure for eyes_closed")
    ap.add_argument("--yawn-mar", type=float, default=0.45, help="mouth 'wide open' above this MAR")
    ap.add_argument("--laugh-wr", type=float, default=1.10, help="mouth width ratio above which it is a laugh")
    ap.add_argument("--laugh-std", type=float, default=0.12, help="MAR std (oscillation) above which it is a laugh")
    ap.add_argument("--awake-mar", type=float, default=0.30)
    ap.add_argument("--turn-deg", type=float, default=25)
    ap.add_argument("--pitch-deg", type=float, default=20)
    ap.add_argument("--right-is", choices=["positive", "negative"], default="positive")
    ap.add_argument("--down-is", choices=["positive", "negative"], default="negative",
                    help="negative (default): negative pitch = head down")
    ap.add_argument("--turn-class", choices=["ignore", "awake"], default="ignore")
    ap.add_argument("--head-down-class", choices=["auto", "ignore", "drowsy"], default="auto")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video")
    ap.add_argument("--model", help="face_landmarker.task")
    ap.add_argument("--features-dir", default=FEATURES_DIR)
    ap.add_argument("--signals-csv", help="reuse signals from an earlier run (skips the slow video pass)")
    ap.add_argument("--out-dir", default="auto_events")
    ap.add_argument("--step", type=int, default=2, help="analyse every Nth frame (2 = 15 Hz for 30 fps video)")
    add_threshold_args(ap)
    P = ap.parse_args()

    if not P.video and not P.signals_csv:
        sys.exit("Give --video (and --model) or --signals-csv")
    stem = os.path.splitext(os.path.basename(P.video or P.signals_csv))[0].replace("_signals", "")
    os.makedirs(P.out_dir, exist_ok=True)
    sig_path = P.signals_csv or os.path.join(P.out_dir, f"{stem}_signals.csv")
    if not P.signals_csv:
        if not P.model:
            sys.exit("--model is required when reading a video")
        print("Reading the video (this is the slow part)...")
        extract_signals(P.video, P.model, P.features_dir, P.step, sig_path)
        print("Signals saved:", sig_path)
    sig = load_signals(sig_path)
    segs, curves = detect(sig, P)

    b = curves["base"]
    print(f"\nBaselines: open-eye EAR {b['ear_open']:.3f} | closed-mouth MAR {b['mar_closed']:.3f} | "
          f"yaw {b['yaw']:+.1f} | pitch {b['pitch']:+.1f}")
    print(f"Face found in {100 * np.mean(sig['face'] == 1):.0f}% of analysed frames")
    tot = {}
    for cls, a, e, name in segs:
        k = (cls, name)
        c, d = tot.get(k, (0, 0.0))
        tot[k] = (c + 1, d + e - a)
    print(f"\n{'class':8s} {'event':24s} {'count':>5s} {'seconds':>8s}")
    for (cls, name), (c, d) in sorted(tot.items()):
        print(f"{cls:8s} {name:24s} {c:5d} {d:8.1f}")
    if P.sunglasses:
        print("\nSunglasses mode: closed eyes cannot be seen, so sleeping/eyes_closed/slow_blinks were NOT detected.")

    ev_path = os.path.join(P.out_dir, f"{stem}_auto_events.csv")
    write_events(ev_path, segs, [
        f"auto-generated by auto_events.py from {os.path.basename(sig_path)} - CHECK before using",
        f"sunglasses={P.sunglasses} yawn_mar={P.yawn_mar} eye_closed_frac={P.eye_closed_frac} "
        f"turn_deg={P.turn_deg} pitch_deg={P.pitch_deg} right_is={P.right_is} down_is={P.down_is}"])
    plot_timeline(os.path.join(P.out_dir, f"{stem}_timeline.png"), curves, segs, P)
    if P.video and os.path.exists(P.video):
        event_sheet(os.path.join(P.out_dir, f"{stem}_event_sheet.jpg"), P.video, segs)
    print(f"\nEvents CSV : {ev_path}")
    print(f"Check      : {P.out_dir}/{stem}_timeline.png  and  {P.out_dir}/{stem}_event_sheet.jpg")
    print("Next       : python 03_label_own_clips.py --video <video> --events", ev_path, "...")


if __name__ == "__main__":
    main()

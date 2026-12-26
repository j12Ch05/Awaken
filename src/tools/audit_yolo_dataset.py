#!/usr/bin/env python3
"""
audit_yolo_dataset.py - audit a YOLO-format dataset (e.g. a Roboflow export) before using it.

Usage (Colab):
    python audit_yolo_dataset.py /content/rf_data --out audit_yolo_report.txt --sheet boxes_sheet.jpg

Expected layout (Roboflow "YOLO" export): data.yaml + train|valid|val|test / images + labels.
Reports: classes, images and boxes per split and class, box sizes, empty labels, image sizes and
colour/grayscale, Roboflow augmentation copies, LEAKAGE between splits (shared source images and
near-duplicate images), and saves a contact sheet with the boxes drawn.
Needs: pillow, numpy (pyyaml optional).  Never modifies the dataset.
"""
import argparse
import collections
import os
import random
import re
import sys

import numpy as np
from PIL import Image, ImageDraw

LINES = []
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_ALIASES = {"train": "train", "valid": "val", "val": "val", "validation": "val", "test": "test"}


def out(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def read_lines(path):
    with open(path) as fh:
        return fh.read().splitlines()


def hr(t):
    out("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


def read_yaml(path):
    try:
        import yaml
        with open(path) as f:
            return yaml.safe_load(f)
    except Exception:
        d = {}
        with open(path) as f:
            txt = f.read()
        m = re.search(r"names:\s*\[(.*?)\]", txt, re.S)
        if m:
            d["names"] = [x.strip().strip("'\"") for x in m.group(1).split(",") if x.strip()]
        else:
            m = re.search(r"names:\s*\n((?:\s+\d+:.*\n?)+)", txt)
            if m:
                d["names"] = {int(k): v.strip().strip("'\"") for k, v in re.findall(r"(\d+):\s*(.*)", m.group(1))}
        return d


def find_splits(root):
    res = {}
    for d in sorted(os.listdir(root)):
        key = SPLIT_ALIASES.get(d.lower())
        if key and os.path.isdir(os.path.join(root, d)):
            ip, lp = os.path.join(root, d, "images"), os.path.join(root, d, "labels")
            if os.path.isdir(ip):
                res[key] = (ip, lp)
    return res


def ahash(path):
    try:
        with Image.open(path) as im:
            a = np.asarray(im.convert("L").resize((8, 8), Image.BILINEAR), dtype=np.float32)
        bits = (a > a.mean()).flatten()
        return np.packbits(bits).view(np.uint64)[0]
    except Exception:
        return None


POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hamming_min(a_hashes, b_hashes, chunk=500):
    """for each hash in a: smallest Hamming distance to any hash in b."""
    b = np.array(b_hashes, dtype=np.uint64)
    res = []
    for i in range(0, len(a_hashes), chunk):
        a = np.array(a_hashes[i:i + chunk], dtype=np.uint64)
        x = (a[:, None] ^ b[None, :]).view(np.uint8).reshape(len(a), len(b), 8)
        res.append(POP[x].sum(axis=2).min(axis=1))
    return np.concatenate(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="audit_yolo_report.txt")
    ap.add_argument("--sheet", default="boxes_sheet.jpg")
    ap.add_argument("--max-hash", type=int, default=6000, help="max images per split for near-duplicate check")
    a = ap.parse_args()

    root = a.root
    if not os.path.isdir(root):
        sys.exit(f"Not a folder: {root}")
    ypath = next((os.path.join(root, f) for f in ("data.yaml", "dataset.yaml") if os.path.exists(os.path.join(root, f))), None)
    hr("1. DATA.YAML")
    names = {}
    if ypath:
        y = read_yaml(ypath)
        n = y.get("names", {})
        names = dict(enumerate(n)) if isinstance(n, list) else {int(k): v for k, v in n.items()}
        out(f"File: {ypath}")
        out(f"Classes ({len(names)}): {names}")
        for k in ("nc", "train", "val", "test", "roboflow"):
            if k in y:
                out(f"  {k}: {y[k]}")
    else:
        out("No data.yaml found (class names unknown; class ids will be shown).")

    splits = find_splits(root)
    hr("2. SPLITS")
    if not splits:
        out("No train/valid/test folders with an images/ subfolder found. Check the path.")
        return
    stats = {}
    for sp, (ip, lp) in splits.items():
        imgs = sorted(f for f in os.listdir(ip) if os.path.splitext(f)[1].lower() in IMG_EXT)
        cls_boxes = collections.Counter()
        cls_imgs = collections.Counter()
        empty = missing = 0
        wh = collections.defaultdict(list)
        for f in imgs:
            lf = os.path.join(lp, os.path.splitext(f)[0] + ".txt")
            if not os.path.exists(lf):
                missing += 1
                continue
            seen = set()
            n_lines = 0
            with open(lf) as fh:
                for line in fh:
                    p = line.split()
                    if len(p) >= 5:
                        c = int(float(p[0]))
                        cls_boxes[c] += 1
                        seen.add(c)
                        n_lines += 1
                        wh[c].append((float(p[3]), float(p[4])))
            if n_lines == 0:
                empty += 1
            for c in seen:
                cls_imgs[c] += 1
        stats[sp] = dict(imgs=imgs, ip=ip, boxes=cls_boxes, wh=wh)
        out(f"\n[{sp}] images: {len(imgs)} | label files missing: {missing} | empty labels (background): {empty}")
        out(f"   {'class':24s} {'boxes':>8s} {'images':>8s}  mean box w x h (normalised)")
        for c in sorted(set(cls_boxes) | set(names)):
            nm = names.get(c, f"id{c}")
            w = np.mean([x[0] for x in wh[c]]) if wh[c] else 0
            h = np.mean([x[1] for x in wh[c]]) if wh[c] else 0
            out(f"   {nm:24s} {cls_boxes[c]:8d} {cls_imgs[c]:8d}  {w:.2f} x {h:.2f}")
    tot = sum(len(s["imgs"]) for s in stats.values())
    out("\nShare of images: " + ", ".join(f"{k}={len(v['imgs'])} ({100*len(v['imgs'])/tot:.0f}%)" for k, v in stats.items()))

    hr("3. IMAGES")
    rnd = random.Random(0)
    allimgs = [(sp, os.path.join(s["ip"], f)) for sp, s in stats.items() for f in s["imgs"]]
    samp = rnd.sample(allimgs, min(300, len(allimgs)))
    sizes, modes, gray = collections.Counter(), collections.Counter(), 0
    for sp, p in samp:
        with Image.open(p) as im:
            sizes[im.size] += 1
            modes[im.mode] += 1
            arr = np.asarray(im.convert("RGB"))
            if (arr[..., 0] == arr[..., 1]).all() and (arr[..., 1] == arr[..., 2]).all():
                gray += 1
    out("Sizes (WxH): " + ", ".join(f"{s}={c}" for s, c in sizes.most_common(6)))
    out("Modes: " + ", ".join(f"{m}={c}" for m, c in modes.most_common()))
    out(f"Grayscale content in sample: {gray}/{len(samp)}  (0 = colour dataset -> do NOT convert webcam to gray)")
    if len(sizes) == 1:
        (w, h), = sizes
        out(f"All images are {w}x{h}. If this is square but your webcam is 4:3, Roboflow 'stretch' resize was applied: "
            f"use the same preprocessing in the app (see plan).")

    hr("4. ROBOFLOW NAMES AND AUGMENTATION COPIES")
    pat = re.compile(r"^(.*?)_(jpg|jpeg|png)\.rf\.([0-9a-f]+)$", re.I)
    bases = {}
    for sp, s in stats.items():
        b = collections.Counter()
        for f in s["imgs"]:
            m = pat.match(os.path.splitext(f)[0])
            b[m.group(1) if m else os.path.splitext(f)[0]] += 1
        bases[sp] = b
        copies = sum(1 for v in b.values() if v > 1)
        out(f"[{sp}] images {len(s['imgs'])} from {len(b)} distinct source names; sources with >1 copy (augmentation): {copies}")
    ex = [f for f in stats[next(iter(stats))]["imgs"][:8]]
    out("Example file names: " + "; ".join(ex[:5]))
    names_list = list(bases)
    out("\nSOURCE-NAME OVERLAP BETWEEN SPLITS (should be 0):")
    for i in range(len(names_list)):
        for j in range(i + 1, len(names_list)):
            ov = set(bases[names_list[i]]) & set(bases[names_list[j]])
            out(f"   {names_list[i]} vs {names_list[j]}: {len(ov)} shared source names")

    hr("5. NEAR-DUPLICATE LEAKAGE (perceptual hash, sampled)")
    hashes = {}
    for sp, s in stats.items():
        files = s["imgs"]
        if len(files) > a.max_hash:
            files = rnd.sample(files, a.max_hash)
        hs = [h for h in (ahash(os.path.join(s["ip"], f)) for f in files) if h is not None]
        hashes[sp] = hs
    for sp in ("val", "test"):
        if sp in hashes and "train" in hashes and hashes["train"] and hashes[sp]:
            d = hamming_min(hashes[sp], hashes["train"])
            out(f"[{sp}] images with a near-duplicate in train (Hamming <= 4 of 64): {100*np.mean(d <= 4):.0f}%   "
                f"(<= 8: {100*np.mean(d <= 8):.0f}%)")
    if "val" in hashes and "test" in hashes and hashes["val"] and hashes["test"]:
        d = hamming_min(hashes["test"], hashes["val"])
        out(f"[test] near-duplicate in val (<= 4): {100*np.mean(d <= 4):.0f}%")
    out("Reading guide: above ~30% means val/test numbers will look far better than real-world performance "
        "(same person / same video frames in several splits).")

    hr("6. CONTACT SHEET WITH BOXES")
    pick = rnd.sample(allimgs, min(24, len(allimgs)))
    cols, cell = 6, 200
    rows = (len(pick) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * cell), (30, 30, 30))
    palette = [(255, 80, 80), (80, 255, 80), (80, 160, 255), (255, 220, 60), (255, 120, 255), (60, 240, 240), (255, 160, 60)]
    for i, (sp, p) in enumerate(pick):
        with Image.open(p) as im:
            im = im.convert("RGB")
            W, H = im.size
            d = ImageDraw.Draw(im)
            lf = os.path.join(stats[sp]["ip"].replace("images", "labels"), os.path.splitext(os.path.basename(p))[0] + ".txt")
            if os.path.exists(lf):
                for line in read_lines(lf):
                    q = line.split()
                    if len(q) >= 5:
                        c = int(float(q[0]))
                        xc, yc, bw, bh = (float(v) for v in q[1:5])
                        box = [(xc - bw / 2) * W, (yc - bh / 2) * H, (xc + bw / 2) * W, (yc + bh / 2) * H]
                        d.rectangle(box, outline=palette[c % len(palette)], width=max(2, W // 160))
                        d.text((box[0] + 2, box[1] + 2), names.get(c, str(c)), fill=palette[c % len(palette)])
            im.thumbnail((cell, cell))
            sheet.paste(im, ((i % cols) * cell, (i // cols) * cell))
    sheet.save(a.sheet, quality=85)
    out(f"Saved {a.sheet}: 24 random images with their boxes and class names. Please look at it.")

    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(LINES))
    print(f"\nReport saved to {a.out}")


if __name__ == "__main__":
    main()

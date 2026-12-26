#!/usr/bin/env python3
"""
make_data_yaml.py - Step 12 helper: check configs/classes.yaml against the downloaded Roboflow dataset,
write a clean data.yaml (absolute path), count boxes per class and split, and test-load it with Ultralytics.

Never edits the raw dataset. Only writes the new data.yaml (default: <dataset>/data_v1.yaml).

Usage (Colab):
    !python make_data_yaml.py /content/Drowsiness-Detection-2 --classes /content/classes.yaml
"""
import argparse
import glob
import os
import sys
from collections import Counter

import yaml


SRC_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def load_yaml(path):
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def names_of(d):
    n = d["names"]
    return dict(enumerate(n)) if isinstance(n, list) else {int(k): v for k, v in n.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", help="folder with the raw Roboflow download (contains data.yaml, train/, valid/, test/)")
    ap.add_argument("--classes", default=os.path.join(SRC_DIR, "configs", "classes.yaml"))
    ap.add_argument("--out", help="output yaml (default: <dataset>/data_v1.yaml)")
    P = ap.parse_args()
    root = os.path.abspath(P.dataset)
    raw_path = os.path.join(root, "data.yaml")
    if not os.path.exists(raw_path):
        sys.exit(f"No data.yaml in {root}. Check the folder (ls it). Roboflow's file is named data.yaml.")
    raw = load_yaml(raw_path)
    cfg = load_yaml(P.classes)
    src, proj, mapping = names_of({"names": cfg["source_classes"]}), names_of({"names": cfg["project_classes"]}), cfg["mapping"]
    got = names_of(raw)

    print(f"Dataset data.yaml classes : {got}")
    print(f"classes.yaml source       : {src}")
    if got != src:
        sys.exit("MISMATCH: classes.yaml source_classes differ from the dataset's data.yaml. Fix classes.yaml.")
    identity = all(mapping.get(n) == n for n in src.values()) and src == proj
    if not identity:
        sys.exit("classes.yaml renames/merges/drops classes: write scripts/02_remap_classes.py first (not needed for awake/drowsy).")
    print("Mapping is identity -> no remap needed, no label file is changed.\n")

    splits = {}
    for name, folder in (("train", "train"), ("val", "valid"), ("test", "test")):
        if os.path.isdir(os.path.join(root, folder, "images")):
            splits[name] = folder
    out = P.out or os.path.join(root, "data_v1.yaml")
    data = {"path": root, **{k: f"{v}/images" for k, v in splits.items()},
            "nc": len(proj), "names": {k: v for k, v in proj.items()}}
    with open(out, "w") as fh:
        yaml.safe_dump(data, fh, sort_keys=False)
    print("Wrote", out)

    bad = 0
    print(f"\n{'split':6s} {'images':>7s} {'no label':>9s} " + " ".join(f"{v:>8s}" for v in proj.values()))
    for k, folder in splits.items():
        imgs = [p for e in ("jpg", "jpeg", "png") for p in glob.glob(os.path.join(root, folder, "images", f"*.{e}"))]
        cnt, missing = Counter(), 0
        for im in imgs:
            lab = os.path.join(root, folder, "labels", os.path.splitext(os.path.basename(im))[0] + ".txt")
            if not os.path.exists(lab):
                missing += 1
                continue
            for line in open(lab):
                parts = line.split()
                if not parts:
                    continue
                c = int(float(parts[0]))
                if c not in proj:
                    bad += 1
                cnt[c] += 1
        print(f"{k:6s} {len(imgs):7d} {missing:9d} " + " ".join(f"{cnt[i]:8d}" for i in proj))
    if bad:
        print(f"WARNING: {bad} boxes have a class id outside {list(proj)}")

    try:
        from ultralytics.data.utils import check_det_dataset
        d = check_det_dataset(out)
        print(f"\nUltralytics loaded {out}: nc={d['nc']} names={d['names']}  -> OK")
    except ImportError:
        print("\n(ultralytics not installed here: !pip install ultralytics, then re-run to test-load)")
    except Exception as ex:
        sys.exit(f"\nUltralytics could NOT load {out}: {ex}")


if __name__ == "__main__":
    main()

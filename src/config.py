"""Load configs/app.yaml and configs/classes.yaml and apply command-line overrides.

All relative paths in the config are relative to the src/ folder, so the app can be started
from any working directory (the .bat / .sh launchers change into src/ anyway).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import yaml

SRC_DIR = Path(__file__).resolve().parent
CONFIG_DIR = SRC_DIR / "configs"
DEFAULT_APP_CONFIG = CONFIG_DIR / "app.yaml"
CLASSES_PATH = CONFIG_DIR / "classes.yaml"


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def resolve(path_value: Optional[str]) -> Optional[Path]:
    """Turn a config path into an absolute path (relative paths are taken from src/)."""
    if not path_value:
        return None
    p = Path(path_value)
    return p if p.is_absolute() else (SRC_DIR / p)


def load_project_classes(path: Path = CLASSES_PATH) -> dict[int, str]:
    """Return {id: name} for the classes the project trains and detects (classes.yaml, section 2)."""
    names = load_yaml(path)["project_classes"]
    classes = {int(k): str(v) for k, v in names.items()}
    if sorted(classes) != list(range(len(classes))):
        raise ValueError(f"class ids in {path} must be 0..N-1 without gaps, got {sorted(classes)}")
    return classes


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Awaken! live drowsiness app")
    ap.add_argument("--config", default=str(DEFAULT_APP_CONFIG), help="app config YAML")
    ap.add_argument("--calib", type=float, help="calibration seconds at start (default from config, 20)")
    ap.add_argument("--person", help="name written into the logs, e.g. P or J")
    ap.add_argument("--cam", type=int, help="camera index")
    ap.add_argument("--video", help="play a video file instead of the camera (testing)")
    ap.add_argument("--weights", "--weight", dest="weights", help="YOLO model file (.onnx or .pt). Without it the app runs MediaPipe only")
    ap.add_argument("--fusion", type=int, choices=[0, 1], default=0, help="1 = combine MediaPipe and YOLO (needs --weights); default 0")
    ap.add_argument("--features-mode", choices=["image", "video"], help="MediaPipe running mode")
    ap.add_argument("--imgsz", type=int, help="YOLO input size (training size is 640)")
    ap.add_argument("--conf", type=float, help="YOLO confidence threshold")
    ap.add_argument("--no-alarm", action="store_true", help="do not play beeps")
    ap.add_argument("--no-frame-log", action="store_true", help="do not write the per-frame CSV")
    ap.add_argument("--headless", action="store_true", help="no window (tests, servers)")
    ap.add_argument("--fast", action="store_true", help="with --video: do not wait for real time")
    ap.add_argument("--max-seconds", type=float, help="stop after N seconds of video or camera time")
    return ap


def load_config(argv: Optional[list[str]] = None) -> tuple[dict, argparse.Namespace]:
    """Read the YAML config and merge the command-line options over it."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.fusion == 1 and args.weights is None:
        parser.error("--fusion 1 needs a model file: add --weights <file.pt|file.onnx>")
    cfg = load_yaml(Path(args.config))

    if args.calib is not None:
        cfg["calibration"]["seconds"] = args.calib
    if args.person is not None:
        cfg["person"] = args.person
    if args.cam is not None:
        cfg["camera"] = args.cam
    if args.video is not None:
        cfg["video"] = args.video
    # The YOLO model comes only from --weights <file>; there is no default model.
    cfg["detector"]["weights"] = args.weights
    if args.features_mode is not None:
        cfg["features"]["mode"] = args.features_mode
    if args.imgsz is not None:
        cfg["detector"]["imgsz"] = args.imgsz
    if args.conf is not None:
        cfg["detector"]["conf"] = args.conf
    if args.no_alarm:
        cfg["alarm"]["enabled"] = False
    if args.no_frame_log:
        cfg["logs"]["frames"] = False
    if cfg["calibration"]["seconds"] <= 0:
        raise SystemExit("calibration seconds must be greater than 0")
    if cfg["features"]["mode"] not in ("image", "video"):
        raise SystemExit("features.mode must be 'image' or 'video'")
    return cfg, args

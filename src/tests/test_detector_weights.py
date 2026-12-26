"""Checks against the real trained checkpoints (skipped automatically when the files are not present)."""
from pathlib import Path

import numpy as np
import pytest

from config import SRC_DIR, load_project_classes
from detect.yolo_detector import YoloDetector

BEST_PT = SRC_DIR / "models" / "training_2" / "e4" / "best.pt"
ultralytics = pytest.importorskip("ultralytics")


@pytest.mark.skipif(not BEST_PT.is_file(), reason="models/training_2/e4/best.pt not present")
def test_best_pt_loads_with_project_classes_and_runs_on_a_frame():
    det = YoloDetector(BEST_PT, load_project_classes(), imgsz=640, conf=0.25)
    assert det.names == {0: "awake", 1: "drowsy"}
    out = det(np.full((480, 640, 3), 90, np.uint8))   # blank frame: expect no detection
    assert out is None


@pytest.mark.skipif(not BEST_PT.is_file(), reason="models/training_2/e4/best.pt not present")
def test_onnx_export_of_the_same_model_loads_through_the_app_path(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")  # needed by the ONNX exporter
    from ultralytics import YOLO
    # Export from a copy: Ultralytics writes the .onnx next to the file it exports,
    # so exporting in place would overwrite the real models/.../best.onnx.
    copy_dir = tmp_path / "export"
    copy_dir.mkdir()
    copied_pt = copy_dir / "best.pt"
    copied_pt.write_bytes(BEST_PT.read_bytes())
    exported = Path(YOLO(str(copied_pt), task="detect").export(format="onnx", imgsz=640, dynamic=False,
                                                               simplify=False))
    target = tmp_path / "best.onnx"
    target.write_bytes(exported.read_bytes())
    det = YoloDetector(target, load_project_classes(), imgsz=640, conf=0.25)
    assert det.names == {0: "awake", 1: "drowsy"}
    assert det(np.full((480, 640, 3), 90, np.uint8)) is None


def test_missing_weights_give_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        YoloDetector(tmp_path / "nope.onnx", load_project_classes())

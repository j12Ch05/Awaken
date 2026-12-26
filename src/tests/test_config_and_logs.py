import csv

import pytest

from config import load_config, load_project_classes, resolve
from csv_logs import BASELINE_COLUMNS, CsvLog


def test_default_config_loads_with_defaults():
    cfg, args = load_config([])
    assert cfg["calibration"]["seconds"] == 20
    assert cfg["features"]["mode"] == "image"
    assert cfg["detector"]["weights"] is None   # no YOLO model unless --weights is given
    assert args.headless is False


def test_command_line_overrides_config():
    cfg, _ = load_config(["--calib", "30", "--person", "J", "--features-mode", "video", "--no-alarm",
                          "--no-frame-log", "--weights", "models/training_2/e4/best.pt", "--imgsz", "512"])
    assert cfg["calibration"]["seconds"] == 30
    assert cfg["person"] == "J"
    assert cfg["features"]["mode"] == "video"
    assert cfg["alarm"]["enabled"] is False
    assert cfg["logs"]["frames"] is False
    assert cfg["detector"]["weights"] == "models/training_2/e4/best.pt"
    assert cfg["detector"]["imgsz"] == 512


def test_bad_calibration_time_is_rejected():
    with pytest.raises(SystemExit):
        load_config(["--calib", "0"])


def test_classes_match_the_dataset_yaml():
    assert load_project_classes() == {0: "awake", 1: "drowsy"}


def test_relative_paths_resolve_from_src():
    assert resolve("features/face_landmarker.task").is_file()
    assert resolve(None) is None


def test_baseline_csv_writes_header_once_and_appends(tmp_path):
    path = tmp_path / "baselines.csv"
    row = {"timestamp": "t", "person": "P", "source": "startup", "seconds": 20, "n_samples": 300,
           "ear_open": 0.31, "mar_closed": 0.05, "mouth_w": 0.5, "yaw": 1.0, "pitch": -2.0}
    for _ in range(2):
        log = CsvLog(path, BASELINE_COLUMNS)
        log.write(row)
        log.close()
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == BASELINE_COLUMNS
    assert len(rows) == 3
    assert rows[1][BASELINE_COLUMNS.index("ear_open")] == "0.3100"

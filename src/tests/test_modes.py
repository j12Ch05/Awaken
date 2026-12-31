import pytest

from config import load_config
from modes import FUSION, MEDIAPIPE, YOLO, WeightsError, check_weights_path, select_mode
from rules.engine import RuleEngine, Sample


@pytest.mark.parametrize("has_weights, fusion, expected",
                         [(False, 0, MEDIAPIPE), (True, 0, YOLO), (True, 1, FUSION)])
def test_select_mode(has_weights, fusion, expected):
    assert select_mode(has_weights, fusion) == expected


def test_fusion_without_weights_is_rejected(capsys):
    with pytest.raises(SystemExit) as exc:
        load_config(["--fusion", "1"])
    assert exc.value.code == 2
    assert "--weights" in capsys.readouterr().err


def test_weight_alias_and_default_fusion():
    cfg, args = load_config(["--weight", "m.pt"])
    assert cfg["detector"]["weights"] == "m.pt" and args.fusion == 0


@pytest.mark.parametrize("name, content", [("no.pt", None), ("a.txt", b"x"), ("empty.pt", b"")])
def test_bad_weight_paths(tmp_path, name, content):
    path = tmp_path / name
    if content is not None:
        path.write_bytes(content)
    with pytest.raises(WeightsError):
        check_weights_path(str(path))


def test_yolo_only_stops_at_level1():
    engine = RuleEngine(use_mediapipe=False)
    for i in range(300):
        engine.update(Sample(t=i / 10, face=True, ear_ratio=None, mar=None, head_down_deg=None,
                             yolo_label="drowsy", yolo_conf=0.9))
    assert engine.status.level == 1 and engine.status.reason == "yolo"
"""Thresholds of the rule engine: typed defaults, loading from configs/thresholds.yaml, checks (plan step 28).

load_thresholds() merges, from lowest to highest priority:
  1. the defaults below (they are the Phase 5 starting values of the project plan),
  2. configs/classes.yaml -> rules (YOLO drowsy label and minimum confidence, so class names live in one place),
  3. configs/thresholds.yaml,
  4. an optional dict of overrides (used by tests and by RuleEngine(config=...)).
Unknown keys and impossible values raise ValueError with the name of the key, so a typo in the YAML
never silently falls back to a default.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Optional

from config import CLASSES_PATH, CONFIG_DIR, load_yaml

THRESHOLDS_PATH = CONFIG_DIR / "thresholds.yaml"


@dataclass(frozen=True)
class EyeTh:
    closed_ratio: float = 0.6
    level1_closure_s: float = 1.0
    level2_closure_s: float = 2.0


@dataclass(frozen=True)
class PerclosTh:
    window_s: float = 60.0
    closed_ratio: float = 0.6
    min_valid_s: float = 30.0
    level1: float = 0.20
    level2: float = 0.40


@dataclass(frozen=True)
class YawnTh:
    window_s: float = 300.0
    min_duration_s: float = 1.5
    level1_count: int = 3
    mar_open_delta: float = 0.25
    mar_open_abs: float = 0.45


@dataclass(frozen=True)
class HeadTh:
    down_deg: float = 20.0
    window_s: float = 60.0
    nod_min_s: float = 0.2
    level1_nods: int = 3
    hold_level1_s: float = 2.0
    hold_level2_s: float = 3.0


@dataclass(frozen=True)
class YoloTh:
    drowsy_label: str = "drowsy"
    min_conf: float = 0.5
    hold_s: float = 1.0


@dataclass(frozen=True)
class TimingTh:
    hysteresis_drop_s: float = 3.0
    level1_cooldown_s: float = 10.0
    level2_repeat_s: float = 4.0
    no_face_s: float = 5.0
    gap_reset_s: float = 1.0


@dataclass(frozen=True)
class Thresholds:
    eye: EyeTh = EyeTh()
    perclos: PerclosTh = PerclosTh()
    yawn: YawnTh = YawnTh()
    head: HeadTh = HeadTh()
    yolo: YoloTh = YoloTh()
    timing: TimingTh = TimingTh()


_SECTIONS = {f.name for f in fields(Thresholds)}


def _merge(th: Thresholds, data: dict, source: str) -> Thresholds:
    """Return th with the values of data (section -> key -> value) applied."""
    if not isinstance(data, dict):
        raise ValueError(f"{source}: expected a mapping of sections, got {type(data).__name__}")
    unknown = set(data) - _SECTIONS
    if unknown:
        raise ValueError(f"{source}: unknown section(s) {sorted(unknown)}; valid sections: {sorted(_SECTIONS)}")
    for name, values in data.items():
        if values is None:
            continue
        section = getattr(th, name)
        if not isinstance(values, dict):
            raise ValueError(f"{source}: section '{name}' must be a mapping of keys to values")
        known = {f.name: f for f in fields(section)}
        bad = set(values) - set(known)
        if bad:
            raise ValueError(f"{source}: unknown key(s) {sorted(bad)} in '{name}'; valid keys: {sorted(known)}")
        cast = {}
        for key, value in values.items():
            current = getattr(section, key)
            try:
                if isinstance(current, str):
                    cast[key] = str(value)
                elif isinstance(current, int) and not isinstance(current, bool):
                    if float(value) != int(float(value)):
                        raise ValueError("must be a whole number")
                    cast[key] = int(float(value))
                else:
                    cast[key] = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{source}: {name}.{key} = {value!r} is not valid ({exc})") from exc
        th = replace(th, **{name: replace(section, **cast)})
    return th


def validate(th: Thresholds) -> Thresholds:
    """Reject values that cannot work. Returns th so it can be chained."""
    problems = []

    def positive(path: str, value: float) -> None:
        if not value > 0:
            problems.append(f"{path} must be greater than 0 (got {value})")

    for section in ("eye", "perclos", "yawn", "head", "yolo", "timing"):
        for f in fields(getattr(th, section)):
            value = getattr(getattr(th, section), f.name)
            if isinstance(value, (int, float)):
                positive(f"{section}.{f.name}", value)
    if th.eye.level2_closure_s < th.eye.level1_closure_s:
        problems.append("eye.level2_closure_s must be >= eye.level1_closure_s")
    if th.perclos.level2 < th.perclos.level1:
        problems.append("perclos.level2 must be >= perclos.level1")
    if not (th.perclos.level1 <= 1 and th.perclos.level2 <= 1):
        problems.append("perclos levels are fractions between 0 and 1")
    if th.perclos.min_valid_s > th.perclos.window_s:
        problems.append("perclos.min_valid_s cannot be longer than perclos.window_s")
    if th.head.hold_level2_s < th.head.hold_level1_s:
        problems.append("head.hold_level2_s must be >= head.hold_level1_s")
    if th.head.nod_min_s >= th.head.hold_level1_s:
        problems.append("head.nod_min_s must be shorter than head.hold_level1_s")
    if th.eye.closed_ratio >= 1.5 or th.perclos.closed_ratio >= 1.5:
        problems.append("closed_ratio values are fractions of the open-eye EAR (about 0.2 to 0.9)")
    if not 0 < th.yolo.min_conf <= 1:
        problems.append("yolo.min_conf must be between 0 and 1")
    if problems:
        raise ValueError("invalid thresholds:\n  - " + "\n  - ".join(problems))
    return th


def load_thresholds(path: Optional[Path] = None, classes_path: Optional[Path] = None,
                    overrides: Optional[dict] = None) -> Thresholds:
    """Defaults, then classes.yaml rules, then thresholds.yaml, then overrides. See the module docstring."""
    th = Thresholds()

    classes_path = Path(classes_path) if classes_path else CLASSES_PATH
    if classes_path.is_file():
        rules = load_yaml(classes_path).get("rules") or {}
        yolo = {}
        if "state_class_drowsy" in rules:
            yolo["drowsy_label"] = rules["state_class_drowsy"]
        if "min_confidence" in rules:
            yolo["min_conf"] = rules["min_confidence"]
        if yolo:
            th = _merge(th, {"yolo": yolo}, str(classes_path))

    path = Path(path) if path else THRESHOLDS_PATH
    if path.is_file():
        th = _merge(th, load_yaml(path), str(path))
    elif path != THRESHOLDS_PATH:
        raise FileNotFoundError(f"thresholds file not found: {path}")

    if overrides:
        th = _merge(th, overrides, "overrides")
    return validate(th)

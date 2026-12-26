"""Personal baseline from a short calibration (eyes open, mouth closed, head straight).

The formulas are the ones used in live_events.py / auto_events.py so that the app and the
analysis tools agree:
  ear_open   = 75th percentile of EAR      (the eyes-open level for this person)
  mar_closed = 20th percentile of MAR      (the closed-mouth level)
  mouth_w    = median mouth width          (used later for laughing vs yawning)
  yaw, pitch = median head angles          (the 'straight ahead' reference)
Head-down amount = baseline pitch - current pitch, so a positive value means the head is down
(negative pitch = head down, from the nod test).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

KEYS = ("ear", "mar", "mouth_w", "yaw", "pitch")


@dataclass(frozen=True)
class Baseline:
    ear_open: float
    mar_closed: float
    mouth_w: float
    yaw: float
    pitch: float
    seconds: float
    n_samples: int


def compute_baseline(samples: list[dict], seconds: float, min_samples: int = 15) -> Optional[Baseline]:
    """samples: dicts with 'face' (bool) and the KEYS values. Only frames with a face are used.
    Returns None when there are too few usable frames."""
    rows = [s for s in samples if s.get("face") and all(np.isfinite(s[k]) for k in KEYS)]
    if len(rows) < min_samples:
        return None
    arr = {k: np.array([r[k] for r in rows], dtype=float) for k in KEYS}
    return Baseline(
        ear_open=float(np.percentile(arr["ear"], 75)),
        mar_closed=float(np.percentile(arr["mar"], 20)),
        mouth_w=float(np.median(arr["mouth_w"])),
        yaw=float(np.median(arr["yaw"])),
        pitch=float(np.median(arr["pitch"])),
        seconds=float(seconds),
        n_samples=len(rows),
    )


def head_down_deg(baseline: Baseline, pitch: float) -> float:
    """Positive = head down relative to the calibrated straight-ahead pose."""
    return baseline.pitch - pitch


class Calibrator:
    """Collects samples for `seconds` of time and returns a Baseline when done.

    If too few frames show a face, the calibration restarts from the current time
    (`restarted` becomes True for that one call so the UI can say so)."""

    def __init__(self, seconds: float, min_samples: int = 15):
        self.seconds = seconds
        self.min_samples = min_samples
        self.start_t: Optional[float] = None
        self.samples: list[dict] = []
        self.restarted = False

    @property
    def active(self) -> bool:
        return self.start_t is not None

    def start(self, t: float) -> None:
        self.start_t = t
        self.samples = []
        self.restarted = False

    def remaining(self, t: float) -> float:
        if not self.active:
            return 0.0
        return max(self.seconds - (t - self.start_t), 0.0)

    def update(self, t: float, sample: dict) -> Optional[Baseline]:
        """Feed one measurement. Returns the finished Baseline once, otherwise None."""
        if not self.active:
            return None
        self.samples.append(sample)
        self.restarted = False
        if t - self.start_t < self.seconds:
            return None
        baseline = compute_baseline(self.samples, self.seconds, self.min_samples)
        if baseline is None:
            self.start(t)
            self.restarted = True
            return None
        self.start_t = None
        self.samples = []
        return baseline

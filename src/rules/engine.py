"""Rule engine interface (Part E, steps 25-28). Part D only defines the contract.

The app builds one Sample per processed frame and calls RuleEngine.update(sample).
update() returns the alarm levels to play now (a list of 'level1' / 'level2' names, or []).
The placeholder below never raises an alarm, so Part D runs with no alert logic.

Part E will replace the body of update() with:
  * continuous eye-closure time, PERCLOS over 60 s, yawn count over 5 min, nod count (step 25)
  * fusion of the YOLO state with the MediaPipe cues (step 26)
  * hysteresis, beep cooldown and the no-face timeout (step 27)
  * thresholds read from configs/thresholds.yaml (step 28)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Sample:
    """Everything the rules may use for one frame. Values are None before calibration or without a face."""
    t: float                       # seconds since the run started
    face: bool
    ear_ratio: Optional[float]     # EAR / calibrated open-eye EAR (1.0 = eyes as open as calibration)
    mar: Optional[float]
    head_down_deg: Optional[float] # positive = head down relative to calibration
    yolo_label: Optional[str]      # 'awake' / 'drowsy' or None when YOLO is off or sees nothing
    yolo_conf: Optional[float]


class RuleEngine:
    """Placeholder: no alerts yet."""

    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}

    def update(self, sample: Sample) -> list[str]:
        return []

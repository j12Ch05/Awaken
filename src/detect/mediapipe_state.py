"""MediaPipe-only awake / drowsy decision. Used only when no YOLO model is given (no --weights).

All thresholds are relative to the personal calibration, so they adapt to each person and camera:
  drowsy if any of
    * eyes closed:  EAR < eye_closed_ratio x calibrated open-eye EAR          (configs/app.yaml: mediapipe_state)
    * yawning:      MAR > calibrated closed-mouth MAR + mouth_open_delta      (configs/app.yaml: mediapipe_state)
    * head down:    calibrated pitch - pitch >= head.down_deg                 (configs/app.yaml: head)
  otherwise awake.

This is a per-frame display state. Blinks and talking can cause brief flicker; duration and
smoothing rules belong to the rule engine (Part E).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from calibration import Baseline, head_down_deg


@dataclass(frozen=True)
class MpThresholds:
    eye_closed_ratio: float = 0.6
    mouth_open_delta: float = 0.25
    head_down_deg: float = 20.0


@dataclass(frozen=True)
class MpState:
    label: str     # 'awake' | 'drowsy' | 'no face' | 'calibrating'
    reason: str    # e.g. 'eyes closed, head down' (empty when awake)


def classify(face, baseline: Optional[Baseline], th: MpThresholds) -> MpState:
    """face: FaceFeatures or None. baseline: calibration result or None."""
    if face is None:
        return MpState("no face", "")
    if baseline is None:
        return MpState("calibrating", "")

    reasons = []
    if face.ear < th.eye_closed_ratio * baseline.ear_open:
        reasons.append("eyes closed")
    if face.mar > baseline.mar_closed + th.mouth_open_delta:
        reasons.append("yawning")
    if head_down_deg(baseline, face.pitch) >= th.head_down_deg:
        reasons.append("head down")
    if reasons:
        return MpState("drowsy", ", ".join(reasons))
    return MpState("awake", "")

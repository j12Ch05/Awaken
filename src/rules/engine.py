"""Rule engine (Part E, steps 25-28): turns per-frame measurements into alarm levels.

Contract with app.py (unchanged from Part D): the app builds one Sample per processed frame and calls
RuleEngine.update(sample), which returns the alarm names to play now: [] or ['level1'] or ['level2'].

What the engine does
  step 25  cues over sliding windows: continuous eye-closure time, PERCLOS (60 s), yawns (5 min), nods (60 s),
           head held down
  step 26  fusion: YOLO 'drowsy' OR any MediaPipe cue gives Level 1. Level 2 needs a duration cue
           (long closure, high PERCLOS, head held down with eyes closed); YOLO alone never gives Level 2
  step 27  hysteresis (a level rises at once, drops after timing.hysteresis_drop_s of lower readings),
           Level-1 beep cooldown, Level-2 beep repeat while the cue lasts, "Face not found" after no_face_s
  step 28  every number comes from configs/thresholds.yaml (rules/thresholds.py)

engine.status (EngineStatus) is for the overlay: level, reason, face_missing, calibrating, metrics.
An optional EventLog receives one row per level change.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Union

from rules.event_log import EventLog
from rules.thresholds import Thresholds, load_thresholds
from rules.windows import NodCounter, Perclos, RunTimer, YawnCounter

LEVEL_NAMES = {1: "level1", 2: "level2"}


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
    mar_closed: Optional[float] = None  # calibrated closed-mouth MAR (baseline.mar_closed); optional, added in Part E


@dataclass
class EngineStatus:
    """What the overlay can show. level is the held level (0, 1, 2); raw_level is this frame's reading."""
    level: int = 0
    raw_level: int = 0
    reason: str = ""               # cues behind the current level, e.g. 'eye_closure+yolo'
    face_missing: bool = False     # no face for no_face_s: show "Face not found"
    calibrating: bool = False      # face present but no calibrated ratio yet
    metrics: dict = field(default_factory=dict)


class RuleEngine:
    """config: None (thresholds.yaml + defaults), a Thresholds object, or a dict of overrides in the same
    shape as thresholds.yaml, e.g. {'eye': {'level1_closure_s': 0.8}}."""

    def __init__(self, config: Union[None, dict, Thresholds] = None, event_log: Optional[EventLog] = None, use_mediapipe: bool = True):
        if isinstance(config, Thresholds):
            self.th = config
        else:
            self.th = load_thresholds(overrides=config or None)
        self.use_mediapipe = use_mediapipe   # False = YOLO-only mode
        self.event_log = event_log
        self.status = EngineStatus()
        self._build()

    # ------------------------------------------------------------------ state
    def _build(self) -> None:
        th, gap = self.th, self.th.timing.gap_reset_s
        self._eye_run = RunTimer(gap)
        self._perclos = Perclos(th.perclos.window_s, gap)
        self._yawns = YawnCounter(th.yawn.window_s, th.yawn.min_duration_s, gap)
        self._nods = NodCounter(th.head.window_s, th.head.nod_min_s, th.head.hold_level1_s, gap)
        self._yolo_run = RunTimer(gap)
        self._level = 0
        self._lower_since: Optional[float] = None
        self._no_face_since: Optional[float] = None
        self._last_l1 = -math.inf
        self._last_l2 = -math.inf
        self._last_cues: tuple[str, dict, dict] = ("", {}, {})

    def reset(self) -> None:
        """Forget all windows and levels. Call it when the person recalibrates or a new session starts."""
        self._build()
        self.status = EngineStatus()

    # ------------------------------------------------------------------ main entry point
    def update(self, sample: Sample) -> list[str]:
        t = sample.t
        th = self.th

        if not sample.face:
            return self._no_face(sample)
        self._no_face_since = None
        
        if self.use_mediapipe and sample.ear_ratio is None:
            # face seen but not calibrated yet: nothing to measure against, no alarm
            self._break_runs()
            self.status = EngineStatus(calibrating=True)
            return []
        
        evaluate = self._evaluate if self.use_mediapipe else self._evaluate_yolo_only
        raw, cues, measured, limits = evaluate(sample)
        level = self._hysteresis(t, raw, cues, measured, limits)

        alerts: list[str] = []
        if raw >= 2:
            if t - self._last_l2 >= th.timing.level2_repeat_s:
                alerts.append(LEVEL_NAMES[2])
                self._last_l2 = t
        elif raw == 1:
            if t - self._last_l1 >= th.timing.level1_cooldown_s:
                alerts.append(LEVEL_NAMES[1])
                self._last_l1 = t

        reason = "+".join(cues.get(raw, [])) if raw else self.status.reason if level else ""
        self.status = EngineStatus(level=level, raw_level=raw, reason=reason, metrics=measured)
        return alerts

    # ------------------------------------------------------------------ cues (steps 25 and 26)
    def _evaluate(self, s: Sample):
        th, t = self.th, s.t
        eyes_closed = s.ear_ratio < th.eye.closed_ratio
        by_level: dict[int, list[str]] = {1: [], 2: []}
        limits: dict = {}

        # continuous eye closure
        closure = self._eye_run.update(t, eyes_closed)
        if closure >= th.eye.level2_closure_s:
            by_level[2].append("eye_closure")
            limits["level2_closure_s"] = th.eye.level2_closure_s
        elif closure >= th.eye.level1_closure_s:
            by_level[1].append("eye_closure")
            limits["level1_closure_s"] = th.eye.level1_closure_s

        # PERCLOS over the window (needs enough valid data)
        self._perclos.update(t, s.ear_ratio < th.perclos.closed_ratio)
        perclos = self._perclos.value
        if self._perclos.valid_s >= th.perclos.min_valid_s:
            if perclos >= th.perclos.level2:
                by_level[2].append("perclos")
                limits["perclos_level2"] = th.perclos.level2
            elif perclos >= th.perclos.level1:
                by_level[1].append("perclos")
                limits["perclos_level1"] = th.perclos.level1

        # yawns: mouth open longer than min_duration_s, counted over the window
        mouth_open = False
        if s.mar is not None:
            limit = (s.mar_closed + th.yawn.mar_open_delta) if s.mar_closed is not None else th.yawn.mar_open_abs
            mouth_open = s.mar > limit
        yawns = self._yawns.update(t, mouth_open)
        if yawns >= th.yawn.level1_count:
            by_level[1].append("yawns")
            limits["yawn_level1_count"] = th.yawn.level1_count

        # head: nods in the window, or held down
        head_down = s.head_down_deg is not None and s.head_down_deg >= th.head.down_deg
        nods, held = self._nods.update(t, head_down)
        if held >= th.head.hold_level2_s and eyes_closed:
            by_level[2].append("head_down_eyes_closed")
            limits["hold_level2_s"] = th.head.hold_level2_s
        elif held >= th.head.hold_level1_s:
            by_level[1].append("head_held")
            limits["hold_level1_s"] = th.head.hold_level1_s
        if nods >= th.head.level1_nods:
            by_level[1].append("nods")
            limits["level1_nods"] = th.head.level1_nods

        # YOLO second opinion: Level 1 only
        yolo_s = self._yolo_run.update(t, self._yolo_vote(s))
        if yolo_s >= th.yolo.hold_s:
            by_level[1].append("yolo")
            limits["yolo_min_conf"] = th.yolo.min_conf

        measured = {"ear_ratio": s.ear_ratio, "closure_s": closure, "perclos": perclos,
                    "yawns": yawns, "nods": nods, "head_down_s": held,
                    "head_down_deg": s.head_down_deg if s.head_down_deg is not None else float("nan"),
                    "yolo_s": yolo_s}
        raw = 2 if by_level[2] else 1 if by_level[1] else 0
        # when a level-2 cue is active, the level-1 cues are listed too, for the log
        cues = {2: by_level[2] + by_level[1], 1: by_level[1]}
        return raw, cues, measured, limits

    def _yolo_vote(self, s: Sample) -> bool:
        return (s.yolo_label == self.th.yolo.drowsy_label and s.yolo_conf is not None
                and s.yolo_conf >= self.th.yolo.min_conf)

    def _evaluate_yolo_only(self, s: Sample):
        """Same YOLO cue as in fusion (Level 1 only), without any MediaPipe cue."""
        yolo_s = self._yolo_run.update(s.t, self._yolo_vote(s))
        raw = 1 if yolo_s >= self.th.yolo.hold_s else 0
        measured = {"yolo_s": yolo_s, "yolo_conf": s.yolo_conf}
        limits = {"yolo_min_conf": self.th.yolo.min_conf, "yolo_hold_s": self.th.yolo.hold_s} if raw else {}
        return raw, {1: ["yolo"] if raw else [], 2: []}, measured, limits

    # ------------------------------------------------------------------ hysteresis and events (step 27)
    def _hysteresis(self, t: float, raw: int, cues: dict, measured: dict, limits: dict) -> int:
        before = self._level
        if raw >= self._level:
            self._level = raw
            self._lower_since = None
        else:
            if self._lower_since is None:
                self._lower_since = t
            if t - self._lower_since >= self.th.timing.hysteresis_drop_s:
                self._level = raw
                self._lower_since = None

        if self._level > before:
            cue = "+".join(cues[raw])
            self._last_cues = (cue, measured, limits)
            self._log(t, "raise", self._level, cue, measured, limits)
        elif self._level < before:
            cue, m, lim = self._last_cues
            self._log(t, "clear", self._level, cue, measured, lim)
        return self._level

    def _no_face(self, s: Sample) -> list[str]:
        if self._no_face_since is None:
            self._no_face_since = s.t
            self._break_runs()
        missing = s.t - self._no_face_since >= self.th.timing.no_face_s
        if missing:
            if self._level:
                self._log(s.t, "clear", 0, "face_not_found", {"no_face_s": s.t - self._no_face_since},
                          {"no_face_s": self.th.timing.no_face_s})
            self._level = 0
            self._lower_since = None
            self._yawns.reset()
            self._nods.reset()
        self.status = EngineStatus(level=self._level, face_missing=missing,
                                   reason="face_not_found" if missing else "")
        return []

    def _break_runs(self) -> None:
        """Face lost or not calibrated: running timers restart; windows keep their past counts."""
        self._eye_run.reset()
        self._yolo_run.reset()
        self._yawns.run.reset()
        self._nods.break_run()
        self._perclos.break_run()

    def _log(self, t: float, event: str, level: int, cue: str, measured: dict, limits: dict) -> None:
        if self.event_log is not None:
            self.event_log.write(t, event, level, cue, measured, limits)

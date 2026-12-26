# J → P handoff: Section E (steps 25–28, rule engine)

Status: **steps 25, 26, 27, 28 are implemented and unit-tested. Step 29 (wiring into `app.py`) is not applied**: `app.py` is your file and was left untouched. Exact wiring is in section 5.

## 1. What J completed

| Step | Done | Where |
|---|---|---|
| 25 Cues over sliding windows | continuous eye closure, PERCLOS (60 s), yawns (5 min), nods (60 s), head held down | `rules/windows.py`, `rules/engine.py` |
| 26 Fusion | YOLO `drowsy` OR any MediaPipe cue → Level 1; Level 2 needs a duration cue; YOLO alone never gives Level 2 | `rules/engine.py` |
| 27 Hysteresis, cooldown, no face | rise at once, drop after 3 s; L1 beep at most once per 10 s; L2 beep repeats while the cue lasts; no face 5 s → `face_missing`, level 0, no alarm; event log | `rules/engine.py`, `rules/event_log.py` |
| 28 Thresholds file | all numbers in `configs/thresholds.yaml`, loaded and validated | `rules/thresholds.py`, `configs/thresholds.yaml` |

The starting values are the Phase 5 table of the project plan. Values the plan does not give are marked `[ASSUMED]` in `thresholds.yaml` (see section 6).

## 2. Files

**New**
- `src/configs/thresholds.yaml`
- `src/rules/thresholds.py`
- `src/rules/windows.py`
- `src/rules/event_log.py`
- `src/tests/test_rules.py` (36 tests)
- `docs/J_TO_P_HANDOFF.md` (this file)

**Modified**
- `src/rules/engine.py`: placeholder body replaced. Kept: `Sample` and its seven fields, `RuleEngine(config=None)`, `update(sample) -> list[str]` returning `[]`, `['level1']` or `['level2']`. Added: optional `Sample.mar_closed` (default `None`, so existing callers still work), `RuleEngine(config, event_log=None)`, `engine.status`, `engine.reset()`.

**Not touched**: `app.py`, `config.py`, `csv_logs.py` (reused, not changed), `calibration.py`, `pipeline.py`, `detect/`, `features/`, `alarm/`, `configs/app.yaml`, `configs/classes.yaml`, `tests/test_app.py`, `src/README.md`. Nothing was deleted.

## 3. How it works

Per frame `update(sample)`:
1. No face: after `timing.no_face_s` (5 s) `status.face_missing = True` and the level is forced to 0. No alarm is ever returned without a face. The running timers restart when the face reappears.
2. Face but `ear_ratio is None` (calibrating): `status.calibrating = True`, no alarm.
3. Otherwise each cue gets a level:
   - eye closure (`ear_ratio < eye.closed_ratio`): ≥ 1.0 s L1, ≥ 2.0 s L2
   - PERCLOS: ≥ 0.20 L1, ≥ 0.40 L2 (only with ≥ 30 s of valid data in the window)
   - yawns: ≥ 3 episodes of ≥ 1.5 s in 5 min → L1
   - head: ≥ 3 nods in 60 s, or held ≥ 2 s → L1; held ≥ 3 s with eyes closed → L2
   - YOLO: `drowsy`, conf ≥ 0.5, lasting ≥ 1.0 s → L1
4. Raw level = highest cue. Held level rises immediately and drops only after 3 s of lower readings.
5. Beeps use the *raw* level: L2 beeps repeat every 4 s while the L2 cue is true (stops the moment the eyes open); L1 beeps at most once per 10 s.

Time always comes from `Sample.t`, never the wall clock. A gap of more than 1 s between samples restarts the running timers.

`engine.status` (an `EngineStatus`): `level`, `raw_level`, `reason` (e.g. `eye_closure+yolo`), `face_missing`, `calibrating`, `metrics` (`ear_ratio, closure_s, perclos, yawns, nods, head_down_s, head_down_deg, yolo_s`).

Event log (`rules/event_log.py`): one row each time the held level changes. Columns `timestamp, t, event (raise|clear), level, cue, measured, thresholds`. Numbers and text only; no frames.

Thresholds: `load_thresholds()` merges defaults, then `classes.yaml → rules` (YOLO label and min confidence), then `thresholds.yaml`. Unknown keys or impossible values raise `ValueError` naming the key.

## 4. Integration points
- `RuleEngine` is imported by `app.py` as before: `from rules.engine import RuleEngine, Sample`.
- `RuleEngine()` with no arguments already loads `configs/thresholds.yaml`. **So the engine becomes live in the app the moment this file set is merged**, even before the step 29 wiring, but without `mar_closed` (yawns use the absolute `mar_open_abs`), without the event log and without the overlay messages.
- `thresholds.py` imports `CONFIG_DIR`, `CLASSES_PATH`, `load_yaml` from `config.py`; `event_log.py` imports `CsvLog` from `csv_logs.py`.

## 5. What P should do next (step 29 wiring, all in `app.py`)

1. **Create the engine with an event log** (where `engine = RuleEngine()` is now):
   ```python
   from rules.event_log import EventLog
   event_log = EventLog(log_dir / f"events_{person}_{stamp}.csv")   # same folder and naming as frames_/timing_
   engine = RuleEngine(event_log=event_log)
   ...
   event_log.close()                                               # next to the other log.close() calls
   ```
2. **Pass the calibrated closed-mouth MAR** when building the `Sample`: add `mar_closed=baseline.mar_closed if baseline is not None else None` (use whatever name holds the `Baseline` in `run()`).
3. **Overlay**: read `engine.status`. Show "Face not found" when `status.face_missing`; show the level and `status.reason` when `status.level > 0`. The alarm calls (`alarm.trigger(level)` for each name in `alerts`) stay exactly as they are.
4. **Recalibration**: call `engine.reset()` when calibration restarts, so old windows do not carry over.
5. **Tests**: `tests/test_app.py::test_rule_engine_placeholder_raises_no_alarm` still passes (a single sample cannot trigger anything) but its name and the `RuleEngine` docstring text in `src/README.md` are now stale. Suggested rename: `test_rule_engine_single_frame_raises_no_alarm`. In `src/README.md` replace "Rule engine (`rules/engine.py`) is a placeholder that raises no alarm. Part E fills it in" with a short description of section 3 and add `rules/{thresholds,windows,event_log}.py` and `configs/thresholds.yaml` to the layout list. I did not edit `src/README.md` (it is not in my local mirror and is P's document).
6. Optional: add `events_*.csv` to the log description in the README.
7. Run `run_tests.sh` / `run_tests.bat` on your machine (with the model file in place).

## 6. Assumptions (please confirm or change in `thresholds.yaml`)
- `perclos.closed_ratio = 0.6` (same closed test as the eye cue) and `perclos.min_valid_s = 30`.
- `yawn.mar_open_delta = 0.25` (same as `app.yaml`), `mar_open_abs = 0.45` fallback (the `auto_events.py` default).
- `head.nod_min_s = 0.2`: shorter head-down moves are noise. A nod is a head-down episode that ends before `hold_level1_s`.
- `yolo.hold_s = 1.0`: a YOLO vote must last 1 s to count.
- `timing.level2_repeat_s = 4.0` (the plan says only "repeats until eyes open"; `level2.wav` is about 3 s).
- `timing.gap_reset_s = 1.0`.
- The plan's `posture_alert` row is not implemented (class set is only awake/drowsy).
- Yawns only raise Level 1, as in the plan.

## 7. Outstanding issues and honest limits
- **Thresholds are starting values**, not tuned. Step 32 (threshold sweep) must run on real clips.
- The tests use synthetic series only. No webcam run of the full app with the new engine has been done.
- My local mirror lacked `features/face_landmarker.task` (binary, not copied). In the mirror, 4 of P's tests fail only because of that: `test_relative_paths_resolve_from_src`, `test_model_file_is_present`, `test_blank_image_has_no_face_in_image_mode`, `test_video_mode_returns_none_on_blank_frames_and_needs_timestamps`. They failed identically before my changes. They should pass on your machine.
- `YawnCounter`: a yawn is counted when it reaches 1.5 s, so the third yawn raises Level 1 mid-yawn.
- Level 1 reason text after a drop shows the last reason until the next reading; cosmetic only.

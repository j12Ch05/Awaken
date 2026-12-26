"""Tests of the Part E rule engine on synthetic series (no camera, no models)."""
import csv

import pytest

from rules.engine import RuleEngine, Sample
from rules.event_log import EVENT_COLUMNS, EventLog
from rules.thresholds import Thresholds, load_thresholds
from rules.windows import NodCounter, Perclos, RunTimer, YawnCounter

FPS = 10.0


def sample(t, ear=1.0, face=True, mar=0.3, mar_closed=0.3, head=0.0, yolo=None, conf=None):
    return Sample(t=t, face=face, ear_ratio=ear, mar=mar, head_down_deg=head,
                  yolo_label=yolo, yolo_conf=conf, mar_closed=mar_closed)


def run(engine, seconds, start=0.0, **kw):
    """Feed constant samples for `seconds`; return (alerts as (t, name) list, end time)."""
    alerts, n = [], int(round(seconds * FPS))
    for i in range(n):
        t = start + i / FPS
        for a in engine.update(sample(t, **kw)):
            alerts.append((round(t, 2), a))
    return alerts, start + n / FPS


# ------------------------------------------------------------------ thresholds
def test_defaults_match_the_plan():
    th = load_thresholds()
    assert (th.eye.level1_closure_s, th.eye.level2_closure_s) == (1.0, 2.0)
    assert (th.perclos.window_s, th.perclos.level1, th.perclos.level2) == (60, 0.20, 0.40)
    assert (th.yawn.window_s, th.yawn.level1_count, th.yawn.min_duration_s) == (300, 3, 1.5)
    assert (th.head.level1_nods, th.head.hold_level1_s, th.head.hold_level2_s) == (3, 2.0, 3.0)
    assert (th.timing.hysteresis_drop_s, th.timing.level1_cooldown_s, th.timing.no_face_s) == (3.0, 10.0, 5.0)
    assert th.yolo.drowsy_label == "drowsy" and th.yolo.min_conf == 0.5   # from classes.yaml


def test_yaml_file_is_valid_and_overrides_work(tmp_path):
    f = tmp_path / "t.yaml"
    f.write_text("eye:\n  level1_closure_s: 0.8\n")
    assert load_thresholds(path=f).eye.level1_closure_s == 0.8


@pytest.mark.parametrize("text", ["eye:\n  level1_clousre_s: 1\n", "nope:\n  a: 1\n",
                                  "eye:\n  level1_closure_s: 3\n  level2_closure_s: 2\n",
                                  "eye:\n  level1_closure_s: abc\n", "perclos:\n  level1: 1.5\n"])
def test_bad_thresholds_are_rejected(tmp_path, text):
    f = tmp_path / "t.yaml"
    f.write_text(text)
    with pytest.raises(ValueError):
        load_thresholds(path=f)


def test_missing_explicit_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_thresholds(path=tmp_path / "missing.yaml")


# ------------------------------------------------------------------ windows
def test_run_timer_resets_on_gap():
    r = RunTimer(gap_s=1.0)
    assert r.update(0.0, True) == 0.0
    assert r.update(0.5, True) == 0.5
    assert r.update(3.0, True) == 0.0          # 2.5 s hole: unknown, restart
    assert r.update(3.4, True) == pytest.approx(0.4)


def test_perclos_fraction_and_valid_time():
    p = Perclos(window_s=60, gap_s=1.0)
    for i in range(101):                        # 10 s: first 3 s closed
        p.update(i / 10, closed=i / 10 < 3)
    assert p.valid_s == pytest.approx(10.0)
    assert 0.28 < p.value < 0.32


def test_yawn_counter_needs_min_duration():
    y = YawnCounter(window_s=300, min_s=1.5, gap_s=1.0)
    t = 0.0
    for dur in (1.0, 2.0, 1.8):                 # only the last two are yawns
        for i in range(int(dur * 10)):
            y.update(t, True); t += 0.1
        for i in range(10):
            y.update(t, False); t += 0.1
    assert y.update(t, False) == 2


def test_nod_counter_ignores_held_head():
    n = NodCounter(window_s=60, min_s=0.2, max_s=2.0, gap_s=1.0)
    t = 0.0
    for dur in (0.5, 3.0, 0.4):                 # nod, long hold (not a nod), nod
        for i in range(int(dur * 10)):
            n.update(t, True); t += 0.1
        for i in range(5):
            n.update(t, False); t += 0.1
    assert n.update(t, False)[0] == 2


# ------------------------------------------------------------------ engine: eye closure (step 25)
def test_normal_state_gives_no_alarm():
    alerts, _ = run(RuleEngine(), 70)
    assert alerts == []


def test_blink_does_not_alarm():
    e = RuleEngine()
    _, t = run(e, 5)
    alerts, t = run(e, 0.3, start=t, ear=0.2)
    more, _ = run(e, 5, start=t)
    assert alerts + more == []


def test_closure_of_1_2_s_gives_level1_only():
    e = RuleEngine()
    _, t = run(e, 2)
    alerts, t = run(e, 1.3, start=t, ear=0.2)
    assert [a for _, a in alerts] == ["level1"]
    assert e.status.level == 1 and "eye_closure" in e.status.reason


def test_closure_of_2_s_gives_level2_and_repeats_until_eyes_open():
    e = RuleEngine()
    _, t = run(e, 2)
    alerts, t = run(e, 9, start=t, ear=0.2)
    names = [a for _, a in alerts]
    assert names[0] == "level1" and names.count("level2") >= 2
    assert e.status.level == 2
    after, _ = run(e, 3, start=t)               # eyes open: level2 stops at once
    assert after == []


def test_level2_beep_interval():
    e = RuleEngine()
    alerts, _ = run(e, 12, ear=0.2)
    l2 = [t for t, a in alerts if a == "level2"]
    assert l2[0] == pytest.approx(2.0, abs=0.11)
    assert all(abs((b - a) - 4.0) < 0.15 for a, b in zip(l2, l2[1:]))


# ------------------------------------------------------------------ cooldown and hysteresis (step 27)
def test_level1_beep_cooldown_with_flicker():
    e = RuleEngine()
    alerts = []
    t = 0.0
    for _ in range(5):                          # five 1.2 s closures separated by 0.5 s of open eyes
        a, t = run(e, 1.2, start=t, ear=0.2); alerts += a
        a, t = run(e, 0.5, start=t); alerts += a
    l1 = [x for x, a in alerts if a == "level1"]
    assert len(l1) >= 1
    assert all(b - a >= 10 for a, b in zip(l1, l1[1:]))


def test_hysteresis_holds_level_for_drop_time():
    e = RuleEngine()
    _, t = run(e, 1)
    _, t = run(e, 2.2, start=t, ear=0.2)
    assert e.status.level == 2
    _, t = run(e, 1.0, start=t)
    assert e.status.level == 2 and e.status.raw_level == 0      # held
    _, t = run(e, 3.0, start=t)
    assert e.status.level == 0


# ------------------------------------------------------------------ PERCLOS
def test_perclos_level1_after_enough_data():
    e = RuleEngine()
    t = 0.0
    alerts = []
    for _ in range(4):                           # 10 s cycle: 3 s closed (30 %), blocks below 1 s closure never occur
        a, t = run(e, 0.7, start=t, ear=0.2); alerts += a
        a, t = run(e, 1.6, start=t); alerts += a
    # 4 s of data per 4 cycles is below min_valid_s: no perclos reason yet
    assert "perclos" not in e.status.reason
    for _ in range(12):
        a, t = run(e, 0.7, start=t, ear=0.2); alerts += a
        a, t = run(e, 1.6, start=t); alerts += a
    assert e.status.metrics["perclos"] > 0.2
    assert e.status.level >= 1 and "perclos" in e.status.reason


def test_perclos_not_used_before_min_valid_time():
    e = RuleEngine()
    _, t = run(e, 0.6, ear=0.2)                  # 100 % closed but only 0.6 s of data
    assert e.status.metrics["perclos"] == 1.0
    assert "perclos" not in e.status.reason and e.status.level == 0


# ------------------------------------------------------------------ yawns and head
def test_three_yawns_give_level1_and_two_do_not():
    e = RuleEngine()
    t, names = 0.0, []
    for k in range(3):
        a, t = run(e, 2.0, start=t, mar=0.8); names += [x for _, x in a]
        if k == 1:
            assert names == []
        a, t = run(e, 3.0, start=t); names += [x for _, x in a]
    assert names == ["level1"] and "yawns" in e.status.reason


def test_short_mouth_openings_are_not_yawns():
    e = RuleEngine()
    t, names = 0.0, []
    for _ in range(6):
        a, t = run(e, 1.0, start=t, mar=0.8); names += a
        a, t = run(e, 2.0, start=t); names += a
    assert names == []


def test_yawn_uses_absolute_mar_without_calibration():
    e = RuleEngine()
    t = 0.0
    for _ in range(3):
        for i in range(20):
            e.update(Sample(t, True, 1.0, 0.6, 0.0, None, None)); t += 0.1
        for i in range(30):
            e.update(Sample(t, True, 1.0, 0.2, 0.0, None, None)); t += 0.1
    assert "yawns" in e.status.reason


def test_head_held_2_s_gives_level1_and_3_s_with_closed_eyes_gives_level2():
    e = RuleEngine()
    a, t = run(e, 2.3, head=30.0)
    assert [x for _, x in a] == ["level1"]
    e2 = RuleEngine()
    a, t = run(e2, 3.3, head=30.0, ear=0.2)
    assert "level2" in [x for _, x in a]
    e3 = RuleEngine()
    a, t = run(e3, 4.0, head=30.0)               # eyes open: stays level 1
    assert "level2" not in [x for _, x in a]


def test_three_nods_give_level1():
    e = RuleEngine()
    t, names = 0.0, []
    for _ in range(3):
        a, t = run(e, 0.6, start=t, head=30.0); names += [x for _, x in a]
        a, t = run(e, 1.0, start=t); names += [x for _, x in a]
    assert names == ["level1"] and "nods" in e.status.reason


# ------------------------------------------------------------------ YOLO fusion (step 26)
def test_yolo_drowsy_gives_level1_after_hold_but_never_level2():
    e = RuleEngine()
    a, t = run(e, 0.5, yolo="drowsy", conf=0.9)
    assert a == []                               # shorter than yolo.hold_s
    a, t = run(e, 20, start=t, yolo="drowsy", conf=0.9)
    names = [x for _, x in a]
    assert "level1" in names and "level2" not in names


def test_low_confidence_or_awake_yolo_is_ignored():
    e = RuleEngine()
    a1, t = run(e, 5, yolo="drowsy", conf=0.3)
    a2, _ = run(e, 5, start=t, yolo="awake", conf=0.99)
    assert a1 + a2 == []


def test_yolo_plus_mediapipe_cue_reports_both():
    e = RuleEngine()
    run(e, 1.5, ear=0.2, yolo="drowsy", conf=0.9)
    assert "eye_closure" in e.status.reason and "yolo" in e.status.reason


# ------------------------------------------------------------------ no face / calibration (step 27)
def test_no_face_for_5_s_sets_flag_and_no_alarm():
    e = RuleEngine()
    _, t = run(e, 3, ear=0.2)                    # already at level 2 / 1
    alerts = []
    for i in range(80):
        alerts += e.update(Sample(t + i / FPS, False, None, None, None, None, None))
        if i / FPS < 4.9:
            assert not e.status.face_missing
    assert alerts == []
    assert e.status.face_missing and e.status.level == 0


def test_closure_timer_does_not_survive_a_face_loss():
    e = RuleEngine()
    _, t = run(e, 0.8, ear=0.2)
    for i in range(3):
        e.update(Sample(t + i / FPS, False, None, None, None, None, None))
    t += 0.3
    a, _ = run(e, 0.5, start=t, ear=0.2)         # 0.8 + 0.5 would pass 1 s if the timer survived
    assert a == []


def test_no_alarm_while_calibrating():
    e = RuleEngine()
    for i in range(100):
        assert e.update(Sample(i / FPS, True, None, None, None, "drowsy", 0.99)) == []
    assert e.status.calibrating


def test_gap_in_samples_restarts_timers():
    e = RuleEngine()
    e.update(sample(0.0, ear=0.2))
    e.update(sample(0.1, ear=0.2))
    assert e.update(sample(5.0, ear=0.2)) == []  # 5 s hole is not a 5 s closure


def test_reset_clears_state():
    e = RuleEngine()
    run(e, 3, ear=0.2)
    e.reset()
    assert e.status.level == 0 and e.update(sample(0.0, ear=0.2)) == []


# ------------------------------------------------------------------ event log
def test_event_log_rows_have_no_image_data(tmp_path):
    from datetime import datetime
    log = EventLog(tmp_path / "events.csv", clock=lambda: datetime(2027, 1, 1, 12, 0, 0))
    e = RuleEngine(event_log=log)
    _, t = run(e, 1)
    _, t = run(e, 2.5, start=t, ear=0.2)
    _, t = run(e, 5, start=t)
    log.close()
    rows = list(csv.DictReader(open(tmp_path / "events.csv", encoding="utf-8")))
    assert list(rows[0].keys()) == EVENT_COLUMNS
    events = [(r["event"], r["level"]) for r in rows]
    assert ("raise", "1") in events and ("raise", "2") in events and ("clear", "0") in events
    raise2 = [r for r in rows if r["event"] == "raise" and r["level"] == "2"][0]
    assert raise2["cue"].startswith("eye_closure") and "closure_s=" in raise2["measured"]
    assert "level2_closure_s=2.0" in raise2["thresholds"] and raise2["timestamp"] == "2027-01-01T12:00:00"
    assert all(len(r["measured"]) < 300 for r in rows)


def test_config_dict_overrides_and_thresholds_object():
    e = RuleEngine({"eye": {"level1_closure_s": 0.5, "level2_closure_s": 1.0}})
    a, _ = run(e, 0.7, ear=0.2)
    assert [x for _, x in a] == ["level1"]
    assert RuleEngine(Thresholds()).th == Thresholds()

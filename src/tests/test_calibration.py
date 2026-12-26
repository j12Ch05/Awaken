import math

import numpy as np
import pytest

from calibration import Calibrator, compute_baseline, head_down_deg
from tests.helpers import make_face


def sample(ear, mar=0.1, mouth_w=0.5, yaw=0.0, pitch=0.0, face=True):
    if not face:
        return {"face": False, "ear": math.nan, "mar": math.nan, "mouth_w": math.nan, "yaw": math.nan, "pitch": math.nan}
    return {"face": True, "ear": ear, "mar": mar, "mouth_w": mouth_w, "yaw": yaw, "pitch": pitch}


def test_baseline_uses_percentiles_and_medians():
    ears = np.linspace(0.20, 0.40, 101)
    samples = [sample(e, mar=0.05 + 0.001 * i, pitch=-3.0) for i, e in enumerate(ears)]
    b = compute_baseline(samples, seconds=20)
    assert b.ear_open == pytest.approx(np.percentile(ears, 75))
    assert b.mar_closed == pytest.approx(np.percentile([0.05 + 0.001 * i for i in range(101)], 20))
    assert b.pitch == pytest.approx(-3.0)
    assert b.n_samples == 101


def test_frames_without_face_are_ignored():
    samples = [sample(0.3) for _ in range(20)] + [sample(0, face=False) for _ in range(500)]
    b = compute_baseline(samples, seconds=20)
    assert b.n_samples == 20
    assert b.ear_open == pytest.approx(0.3)


def test_too_few_face_frames_gives_none():
    assert compute_baseline([sample(0.3) for _ in range(14)], seconds=20, min_samples=15) is None


def test_head_down_is_positive_when_pitch_is_negative():
    b = compute_baseline([sample(0.3, pitch=2.0) for _ in range(20)], seconds=20)
    assert head_down_deg(b, pitch=-15.0) == pytest.approx(17.0)   # negative pitch = head down
    assert head_down_deg(b, pitch=10.0) == pytest.approx(-8.0)    # head up gives a negative value


def test_calibrator_finishes_after_time_and_returns_baseline_once():
    cal = Calibrator(seconds=2.0, min_samples=3)
    cal.start(0.0)
    results = [cal.update(t / 10, sample(0.3)) for t in range(0, 21)]
    finished = [r for r in results if r is not None]
    assert len(finished) == 1
    assert not cal.active
    assert finished[0].seconds == 2.0


def test_calibrator_restarts_when_no_face():
    cal = Calibrator(seconds=1.0, min_samples=5)
    cal.start(0.0)
    for t in np.arange(0.0, 1.05, 0.1):
        out = cal.update(float(t), sample(0, face=False))
    assert out is None
    assert cal.restarted is True
    assert cal.active
    assert cal.remaining(1.0) == pytest.approx(1.0)


def test_remaining_counts_down():
    cal = Calibrator(seconds=20)
    cal.start(5.0)
    assert cal.remaining(8.0) == pytest.approx(17.0)
    assert cal.remaining(100.0) == 0.0


def test_make_face_helper_is_usable():
    assert make_face(ear=0.25).ear == 0.25

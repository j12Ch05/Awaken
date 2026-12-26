"""Sliding-window helpers of the rule engine (plan step 25). Plain Python, no OpenCV or MediaPipe.

All times are the `t` seconds of the Sample (not the wall clock), so the same code works live and in tests.
"""
from __future__ import annotations

from collections import deque
from typing import Optional


class RunTimer:
    """How long a condition has been true without interruption.

    update(t, cond) returns the current run length in seconds (0.0 while cond is False).
    A hole of more than gap_s between two updates (dropped frames, a pause) restarts the run, because
    nothing is known about what happened in the hole.
    """

    def __init__(self, gap_s: float):
        self.gap_s = gap_s
        self.start: Optional[float] = None
        self._last: Optional[float] = None

    def update(self, t: float, cond: bool) -> float:
        if self._last is not None and (t - self._last > self.gap_s or t < self._last):
            self.start = None
        self._last = t
        if not cond:
            self.start = None
            return 0.0
        if self.start is None:
            self.start = t
        return t - self.start

    def reset(self) -> None:
        self.start = None
        self._last = None


class Perclos:
    """Fraction of time the eyes were closed in the last window_s seconds of valid (face + calibrated) data."""

    def __init__(self, window_s: float, gap_s: float):
        self.window_s = window_s
        self.gap_s = gap_s
        self._items: deque = deque()   # (t, dt, closed)
        self._last: Optional[float] = None

    def update(self, t: float, closed: bool) -> None:
        dt = 0.0
        if self._last is not None and 0 < t - self._last <= self.gap_s:
            dt = t - self._last          # the time since the previous sample is credited to the current state
        self._last = t
        self._items.append((t, dt, closed))
        while self._items and self._items[0][0] < t - self.window_s:
            self._items.popleft()

    def break_run(self) -> None:
        """Face lost or recalibrating: the next sample does not credit the time in between."""
        self._last = None

    @property
    def valid_s(self) -> float:
        return sum(dt for _, dt, _ in self._items)

    @property
    def value(self) -> float:
        valid = self.valid_s
        if valid <= 0:
            return 0.0
        return sum(dt for _, dt, closed in self._items if closed) / valid

    def reset(self) -> None:
        self._items.clear()
        self._last = None


class EventCounter:
    """Counts events inside a sliding window. add(t) records one event; count(t) returns how many are recent."""

    def __init__(self, window_s: float):
        self.window_s = window_s
        self._times: deque = deque()

    def add(self, t: float) -> None:
        self._times.append(t)

    def count(self, t: float) -> int:
        while self._times and self._times[0] < t - self.window_s:
            self._times.popleft()
        return len(self._times)

    def reset(self) -> None:
        self._times.clear()


class YawnCounter:
    """Counts mouth-open episodes of at least min_s. An episode is counted once, when it reaches min_s."""

    def __init__(self, window_s: float, min_s: float, gap_s: float):
        self.run = RunTimer(gap_s)
        self.min_s = min_s
        self.events = EventCounter(window_s)
        self._counted = False

    def update(self, t: float, open_mouth: bool) -> int:
        length = self.run.update(t, open_mouth)
        if length == 0.0:
            self._counted = False
        elif length >= self.min_s and not self._counted:
            self.events.add(t)
            self._counted = True
        return self.events.count(t)

    def reset(self) -> None:
        self.run.reset()
        self.events.reset()
        self._counted = False


class NodCounter:
    """Counts short head-down episodes (a nod = head goes down and comes back up).

    An episode counts as a nod when it ends after at least min_s and before max_s. An episode that lasts
    max_s or longer is a held head-down, which the engine handles separately, so it is not counted as a nod.
    """

    def __init__(self, window_s: float, min_s: float, max_s: float, gap_s: float):
        self.run = RunTimer(gap_s)
        self.min_s = min_s
        self.max_s = max_s
        self.events = EventCounter(window_s)
        self._prev = 0.0

    def update(self, t: float, down: bool) -> tuple[int, float]:
        """Returns (nods in window, current head-down run in seconds)."""
        length = self.run.update(t, down)
        if not down and self._prev > 0.0:
            if self.min_s <= self._prev < self.max_s:
                self.events.add(t)
        self._prev = length
        return self.events.count(t), length

    def break_run(self) -> None:
        """Face lost: drop the running episode without counting it."""
        self.run.reset()
        self._prev = 0.0

    def reset(self) -> None:
        self.break_run()
        self.events.reset()

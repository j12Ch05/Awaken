"""Alert event log (plan step 27 / Phase 5): one CSV row each time the alert level changes.

Columns: timestamp, level, triggering cue, measured values, thresholds. Numbers and text only,
no frames or images are ever written here.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from csv_logs import CsvLog

EVENT_COLUMNS = ["timestamp", "t", "event", "level", "cue", "measured", "thresholds"]


class EventLog:
    """Wraps CsvLog with the event columns. clock is injectable so tests do not depend on the wall time."""

    def __init__(self, path: Path, clock: Optional[Callable[[], datetime]] = None):
        self._csv = CsvLog(path, EVENT_COLUMNS, flush_every=1)   # events are rare: flush each one
        self._clock = clock or datetime.now
        self.path = Path(path)

    def write(self, t: float, event: str, level: int, cue: str, measured: dict, thresholds: dict) -> None:
        self._csv.write({
            "timestamp": self._clock().isoformat(timespec="seconds"),
            "t": round(t, 2),
            "event": event,                 # 'raise' (level went up) or 'clear' (level went down)
            "level": level,
            "cue": cue,
            "measured": _pairs(measured),
            "thresholds": _pairs(thresholds),
        })

    def close(self) -> None:
        self._csv.close()


def _pairs(values: dict) -> str:
    out = []
    for key, value in values.items():
        out.append(f"{key}={value:.3f}" if isinstance(value, float) else f"{key}={value}")
    return ";".join(out)

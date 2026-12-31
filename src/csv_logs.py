"""CSV logging. Column names match the analysis tools in tools/ (same style as featuresLive.py)."""
from __future__ import annotations

import csv
from pathlib import Path

BASELINE_COLUMNS = ["timestamp", "person", "source", "seconds", "n_samples",
                    "ear_open", "mar_closed", "mouth_w", "yaw", "pitch"]
FRAME_COLUMNS = ["t", "frame_idx", "face", "ear", "ear_ratio", "mar", "yaw", "pitch",
                 "head_down_deg", "yolo_label", "yolo_conf", "mp_state", "mp_reason",
                 "features_ms", "yolo_ms", "alarm",
                 "mode", "level", "level_reason"]
TIMING_COLUMNS = ["stage", "n", "mean_ms", "p95_ms", "max_ms"]


class CsvLog:
    """Appends rows to a CSV file. Writes the header only when the file is new."""

    def __init__(self, path: Path, columns: list[str], flush_every: int = 30):
        self.path = Path(path)
        self.columns = columns
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not self.path.exists() or self.path.stat().st_size == 0
        self._fh = open(self.path, "a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=columns, extrasaction="ignore")
        if new_file:
            self._writer.writeheader()
        self._rows = 0
        self._flush_every = flush_every

    def write(self, row: dict) -> None:
        self._writer.writerow({k: _fmt(row.get(k, "")) for k in self.columns})
        self._rows += 1
        if self._rows % self._flush_every == 0:
            self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def _fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)

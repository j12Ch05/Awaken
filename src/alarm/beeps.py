"""Beep playback on its own thread. Level 1 = first warning, level 2 = second level (asleep).

The main loop only calls trigger(); it never waits for the sound to finish.
On Windows the wav is played with the built-in winsound module (no extra package).
On macOS afplay is used, on Linux aplay (from alsa-utils).
"""
from __future__ import annotations

import queue
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable, Optional

LEVELS = ("level1", "level2")


def play_wav(path: Path) -> None:
    """Play one wav file and return when it has finished."""
    if sys.platform.startswith("win"):
        import winsound
        winsound.PlaySound(str(path), winsound.SND_FILENAME)
    elif sys.platform == "darwin":
        subprocess.run(["afplay", str(path)], check=False)
    else:
        player = shutil.which("aplay")
        if player is None:
            raise RuntimeError("no audio player found (install alsa-utils for aplay)")
        subprocess.run([player, "-q", str(path)], check=False)


class AlarmPlayer:
    def __init__(self, sounds: dict[str, Optional[Path]], enabled: bool = True,
                 play: Callable[[Path], None] = play_wav, log: Callable[[str], None] = print):
        unknown = set(sounds) - set(LEVELS)
        if unknown:
            raise ValueError(f"unknown alarm levels in config: {sorted(unknown)}")
        self.sounds = sounds
        self.enabled = enabled
        self._play = play
        self._log = log
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._warned: set[str] = set()
        self.played: list[str] = []  # levels that were actually played (used by tests)
        self._thread = threading.Thread(target=self._run, name="alarm", daemon=True)
        for level in LEVELS:
            path = sounds.get(level)
            if enabled and (path is None or not Path(path).is_file()):
                log(f"[alarm] {level}: sound file missing ({path}); this level will be silent")

    def start(self) -> None:
        if self.enabled:
            self._thread.start()

    def trigger(self, level: str) -> None:
        if level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}, not {level!r}")
        if self.enabled:
            self._queue.put(level)

    def close(self) -> None:
        if self._thread.is_alive():
            self._queue.put(None)
            self._thread.join(timeout=5)

    def _run(self) -> None:
        while True:
            level = self._queue.get()
            if level is None:
                break
            path = self.sounds.get(level)
            if path is None or not Path(path).is_file():
                if level not in self._warned:
                    self._warned.add(level)
                    self._log(f"[alarm] no sound file for {level}; skipped")
                continue
            try:
                self._play(Path(path))
                self.played.append(level)
            except Exception as exc:  # audio problems must never stop the app
                self._log(f"[alarm] could not play {level}: {exc}")

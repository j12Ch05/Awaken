"""Capture and inference threads for the live app.

  CaptureThread  reads frames (camera or video file) into a Slot.
  InferenceThread takes the newest frame, runs MediaPipe features and (optionally) YOLO,
                 and puts one Result into a second Slot.
  The main thread (app.py) draws, calibrates, logs and triggers alarms.

Live camera: a Slot holds only the newest item (older frames are dropped), so the camera
never waits for inference and the displayed picture is always current.
Video file (testing): every frame is handed over in order (wait=True), so no frame is skipped
and the CSV covers the whole clip.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

import cv2
import numpy as np

EOS = object()  # end-of-stream marker, passed through both slots


class Slot:
    """One-item mailbox.

    put(item)            overwrites any unread item (live mode).
    put(item, wait=True) waits until the reader has taken the previous item (file mode).
    get_newer(seen)      returns (item, seq) for an item that is newer than `seen`, or (None, seen)
                         after `timeout` seconds.
    """

    def __init__(self):
        self._cond = threading.Condition()
        self._item: Any = None
        self._seq = 0
        self._unread = False

    def put(self, item: Any, wait: bool = False, stop: Optional[threading.Event] = None) -> None:
        with self._cond:
            while wait and self._unread and not (stop and stop.is_set()):
                self._cond.wait(0.1)
            self._item = item
            self._seq += 1
            self._unread = True
            self._cond.notify_all()

    def get_newer(self, seen: int, timeout: float = 0.1) -> tuple[Any, int]:
        with self._cond:
            if self._seq == seen:
                self._cond.wait(timeout)
            if self._seq == seen:
                return None, seen
            self._unread = False
            self._cond.notify_all()
            return self._item, self._seq


@dataclass
class Frame:
    idx: int
    t: float          # seconds since the start (video time for files, wall time for cameras)
    image: np.ndarray


@dataclass
class Result:
    idx: int
    t: float
    image: np.ndarray
    face: Any                     # FaceFeatures or None
    det: Any                      # Detection or None
    features_ms: float
    yolo_ms: Optional[float]      # None when YOLO is not used


class CaptureThread(threading.Thread):
    def __init__(self, source, out: Slot, stop: threading.Event, is_file: bool = False,
                 pace: bool = False, width: Optional[int] = None, height: Optional[int] = None):
        super().__init__(name="capture", daemon=True)
        self.source = source
        self.out = out
        self.stop_event = stop
        self.is_file = is_file
        self.pace = pace
        self.width, self.height = width, height
        self.error: Optional[str] = None
        self.frames_read = 0

    def run(self) -> None:
        cap = cv2.VideoCapture(self.source)
        try:
            if not cap.isOpened():
                self.error = f"cannot open {self.source!r} (try --cam 1, or close other apps that use the camera)"
                return
            if not self.is_file:
                if self.width:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                if self.height:
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            fps = cap.get(cv2.CAP_PROP_FPS) if self.is_file else 0.0
            if not fps or fps < 1 or fps > 240:
                fps = 30.0
            t0 = time.monotonic()
            idx = 0
            while not self.stop_event.is_set():
                ok, image = cap.read()
                if not ok:
                    break
                if self.is_file:
                    t = idx / fps
                    if self.pace:
                        delay = t0 + t - time.monotonic()
                        if delay > 0:
                            time.sleep(delay)
                else:
                    t = time.monotonic() - t0
                self.out.put(Frame(idx, t, image), wait=self.is_file, stop=self.stop_event)
                idx += 1
                self.frames_read = idx
        finally:
            cap.release()
            self.out.put(EOS, wait=self.is_file, stop=self.stop_event)


class InferenceThread(threading.Thread):
    def __init__(self, extractor, detector, frames_in: Slot, results_out: Slot,
                 stop: threading.Event, wait: bool = False):
        super().__init__(name="inference", daemon=True)
        self.extractor = extractor
        self.detector = detector
        self.frames_in = frames_in
        self.results_out = results_out
        self.stop_event = stop
        self.wait = wait

    def run(self) -> None:
        seen = 0
        while True:
            frame, seen = self.frames_in.get_newer(seen, timeout=0.1)
            if frame is None:
                if self.stop_event.is_set():
                    break
                continue
            if frame is EOS:
                self.results_out.put(EOS, wait=self.wait, stop=self.stop_event)
                break
            t0 = time.perf_counter()
            face = self.extractor(frame.image, timestamp_ms=frame.t * 1000.0) if self.extractor else None
            t1 = time.perf_counter()
            det = self.detector(frame.image) if self.detector else None
            t2 = time.perf_counter()
            result = Result(
                idx=frame.idx, t=frame.t, image=frame.image, face=face, det=det,
                features_ms=(t1 - t0) * 1000.0,
                yolo_ms=(t2 - t1) * 1000.0 if self.detector else None,
            )
            self.results_out.put(result, wait=self.wait, stop=self.stop_event)

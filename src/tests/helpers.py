"""Shared test helpers: synthetic faces and a synthetic video clip (no camera, no real face needed)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from features.features import FaceFeatures


def make_face(ear: float = 0.3, mar: float = 0.1, pitch: float = 0.0, yaw: float = 0.0,
              w: int = 640, h: int = 480) -> FaceFeatures:
    """A FaceFeatures with plausible landmark positions for the indices the app reads (33, 263, 61, 291)."""
    pts = np.tile(np.array([[w / 2, h / 2]], dtype=np.float64), (468, 1))
    pts[33] = (250, 220)
    pts[263] = (390, 220)   # inter-ocular distance 140 px
    pts[61] = (280, 320)
    pts[291] = (360, 320)   # mouth width 80 px -> ratio 0.571
    box = (200.0, 150.0, 440.0, 380.0)
    return FaceFeatures(ear_left=ear, ear_right=ear, ear=ear, mar=mar, pitch=pitch, yaw=yaw, roll=0.0,
                        face_box=box, left_eye_box=box, right_eye_box=box, mouth_box=box,
                        landmarks_px=pts)


class FakeExtractor:
    """Stands in for FeatureExtractor. Returns the face given by `script(i)` for frame i (None = no face)."""

    def __init__(self, script=None):
        self.script = script or (lambda i: make_face())
        self.calls = 0
        self.timestamps: list = []
        self.closed = False

    def __call__(self, image, timestamp_ms=None):
        self.timestamps.append(timestamp_ms)
        face = self.script(self.calls)
        self.calls += 1
        return face

    def close(self):
        self.closed = True


class FakeDetector:
    """Stands in for YoloDetector: always returns the same label."""

    def __init__(self, label="drowsy", conf=0.9):
        self.label, self.conf = label, conf
        self.calls = 0

    def __call__(self, image):
        from detect.yolo_detector import Detection
        self.calls += 1
        return Detection(label=self.label, conf=self.conf, box=(100.0, 100.0, 300.0, 300.0))


def write_clip(path: Path, n_frames: int = 30, fps: float = 30.0, size=(640, 480)) -> Path:
    """Write a short mp4 with a grey gradient (no face in it)."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(n_frames):
        frame = np.full((size[1], size[0], 3), (i * 4) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path

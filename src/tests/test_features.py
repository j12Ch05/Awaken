import numpy as np
import pytest

from features.features import FeatureExtractor, eye_aspect_ratio, mouth_aspect_ratio, DEFAULT_MODEL, LEFT_EYE_EAR, MOUTH_CORNERS


def test_model_file_is_present():
    assert DEFAULT_MODEL.is_file()


def test_eye_aspect_ratio_of_an_open_and_a_closed_eye():
    pts = np.zeros((468, 2))
    # p1 outer, p4 inner corner 10 px apart; upper/lower lids 4 px apart -> EAR 0.4
    pts[LEFT_EYE_EAR[0]] = (0, 0)
    pts[LEFT_EYE_EAR[3]] = (10, 0)
    pts[LEFT_EYE_EAR[1]] = (3, -2)
    pts[LEFT_EYE_EAR[5]] = (3, 2)
    pts[LEFT_EYE_EAR[2]] = (7, -2)
    pts[LEFT_EYE_EAR[4]] = (7, 2)
    assert eye_aspect_ratio(pts, LEFT_EYE_EAR) == pytest.approx(0.4)
    pts[LEFT_EYE_EAR[1]] = pts[LEFT_EYE_EAR[5]] = (3, 0)
    pts[LEFT_EYE_EAR[2]] = pts[LEFT_EYE_EAR[4]] = (7, 0)
    assert eye_aspect_ratio(pts, LEFT_EYE_EAR) == pytest.approx(0.0)


def test_mouth_aspect_ratio_is_vertical_over_width():
    pts = np.zeros((468, 2))
    pts[MOUTH_CORNERS[0]] = (0, 0)
    pts[MOUTH_CORNERS[1]] = (20, 0)
    for a, b in [(13, 14), (82, 87), (312, 317)]:
        pts[a] = (10, 0)
        pts[b] = (10, 10)
    assert mouth_aspect_ratio(pts) == pytest.approx(0.5)


def test_blank_image_has_no_face_in_image_mode():
    ext = FeatureExtractor(DEFAULT_MODEL, mode="image")
    try:
        assert ext(np.zeros((480, 640, 3), np.uint8)) is None
    finally:
        ext.close()


def test_video_mode_returns_none_on_blank_frames_and_needs_timestamps():
    ext = FeatureExtractor(DEFAULT_MODEL, mode="video")
    try:
        assert ext(np.zeros((480, 640, 3), np.uint8), timestamp_ms=0) is None
        assert ext(np.zeros((480, 640, 3), np.uint8), timestamp_ms=0) is None  # forced to increase, no error
        with pytest.raises(ValueError):
            ext(np.zeros((480, 640, 3), np.uint8))
    finally:
        ext.close()


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        FeatureExtractor(DEFAULT_MODEL, mode="stream")

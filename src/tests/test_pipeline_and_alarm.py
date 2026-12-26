import threading
import time
from pathlib import Path

import pytest

from alarm.beeps import AlarmPlayer
from pipeline import EOS, CaptureThread, InferenceThread, Slot
from tests.helpers import FakeDetector, FakeExtractor, write_clip


def test_live_slot_keeps_only_the_newest_item():
    slot = Slot()
    slot.put("a")
    slot.put("b")
    slot.put("c")
    item, seq = slot.get_newer(0, timeout=0.01)
    assert item == "c"
    item, seq2 = slot.get_newer(seq, timeout=0.01)
    assert item is None and seq2 == seq


def test_waiting_slot_blocks_producer_until_item_is_taken():
    slot = Slot()
    slot.put("first")
    done = threading.Event()

    def producer():
        slot.put("second", wait=True)
        done.set()

    th = threading.Thread(target=producer)
    th.start()
    time.sleep(0.2)
    assert not done.is_set()          # still waiting: "first" not taken yet
    item, _ = slot.get_newer(0, timeout=0.5)
    assert item == "first"
    th.join(timeout=2)
    assert done.is_set()


def test_capture_and_inference_process_every_frame_of_a_clip(tmp_path):
    clip = write_clip(tmp_path / "clip.mp4", n_frames=12, fps=30)
    stop = threading.Event()
    frames, results = Slot(), Slot()
    extractor, detector = FakeExtractor(), FakeDetector()
    cap = CaptureThread(str(clip), frames, stop, is_file=True, pace=False)
    inf = InferenceThread(extractor, detector, frames, results, stop, wait=True)
    cap.start()
    inf.start()
    seen, got = 0, []
    while True:
        item, seen = results.get_newer(seen, timeout=2.0)
        if item is None:
            break
        if item is EOS:
            break
        got.append(item)
    cap.join(timeout=5)
    inf.join(timeout=5)
    assert [r.idx for r in got] == list(range(12))
    assert all(r.det.label == "drowsy" for r in got)
    assert len(extractor.timestamps) == 12
    assert extractor.timestamps == sorted(extractor.timestamps)   # frame times only go forward
    assert all(r.yolo_ms is not None for r in got)


def test_capture_reports_a_clip_it_cannot_open(tmp_path):
    stop = threading.Event()
    frames = Slot()
    cap = CaptureThread(str(tmp_path / "missing.mp4"), frames, stop, is_file=True)
    cap.start()
    cap.join(timeout=5)
    assert cap.error and "cannot open" in cap.error


def test_alarm_plays_on_its_own_thread_and_skips_missing_files(tmp_path):
    wav = tmp_path / "level1.wav"
    wav.write_bytes(b"RIFF")
    played = []
    main_thread = threading.get_ident()
    seen_threads = []

    def fake_play(path: Path):
        seen_threads.append(threading.get_ident())
        played.append(path.name)

    messages = []
    alarm = AlarmPlayer({"level1": wav, "level2": tmp_path / "nope.wav"}, enabled=True,
                        play=fake_play, log=messages.append)
    alarm.start()
    alarm.trigger("level1")
    alarm.trigger("level2")          # file missing: skipped, warned once
    alarm.trigger("level2")
    alarm.close()
    assert played == ["level1.wav"]
    assert seen_threads and seen_threads[0] != main_thread
    assert sum("level2" in m for m in messages) == 2  # one message at start-up, one for the skip
    assert alarm.played == ["level1"]


def test_disabled_alarm_never_plays(tmp_path):
    wav = tmp_path / "level1.wav"
    wav.write_bytes(b"RIFF")
    played = []
    alarm = AlarmPlayer({"level1": wav}, enabled=False, play=played.append, log=lambda m: None)
    alarm.start()
    alarm.trigger("level1")
    alarm.close()
    assert played == []


def test_unknown_alarm_level_is_an_error(tmp_path):
    alarm = AlarmPlayer({}, enabled=False, log=lambda m: None)
    with pytest.raises(ValueError):
        alarm.trigger("level9")

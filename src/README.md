# Awaken! - live drowsiness app (src/)

Everything the app needs lives in this folder. Run commands from `src/` (the launchers do this for you).

## Quick start

1. Install: `pip install -r requirements.txt`
2. Put the alarm sounds in `sounds/` (`level1.wav`, `level2.wav`, see `sounds/README.md`).
3. Models live in `models/training_<generation>/<run>/`, for example `models/training_2/e4/best.onnx`. The YOLO model is used only when you pass `--weights <file>`.
4. Start (add `--weights <file>` to use YOLO):
   - Windows: `run_app.bat`
   - macOS / Linux: `./run_app.sh`

Without `--weights` the app runs MediaPipe features only (EAR, MAR, head pitch) and says so.

## Options (any launcher)

| Option | Meaning |
|---|---|
| `--calib 30` | calibration seconds at start (default 20) |
| `--person J` | name written into the logs |
| `--weights <file>` | YOLO model to use (.onnx or .pt). set --fusion 0 to use without Mediapipe |
| `--fusion`         | if we use  fusion of yolo and Mediapipe, default= 0, valid values 0, 1          |
| `--features-mode video` | MediaPipe tracking mode (default `image`) |
| `--cam 1` | another camera |
| `--video clip.mp4 --fast --headless` | run on a recorded clip (testing) |
| `--no-alarm`, `--no-frame-log`, `--headless` | switches |
| `--help` | full list |


Examples: `run_app.bat --calib 30 --person J` (features only), `./run_app.sh --weights models/training_2/e4/best.onnx --person P` (with YOLO).`./run_app.sh --weights models/training_2/e4/best.onnx --fusion 1 --person P` (for YOLO+ features).

## Keys (window)

`c` recalibrate - `s` save a picture - `1` / `2` test beep level 1 / 2 - `q` or Esc quit.

## What the app does

- **Capture thread** reads the camera and keeps only the newest frame.
- **Inference thread** runs MediaPipe (`features/features.py`) and, when `--weights` is given, YOLO (`detect/yolo_detector.py`).
- **Main thread** shows the overlay, runs calibration (`calibration.py`), writes the logs (`csv_logs.py`) and sends alarm requests.
- **Alarm thread** (`alarm/beeps.py`) plays the wav files without blocking the picture.
- **Rule engine** (`rules/engine.py`) holds the functions that determine what alarm to raise.

Preprocessing matches training: colour BGR frames, YOLO letterbox at 640 (the Ultralytics default). No grayscale.

MediaPipe-only mode (no `--weights`): the overlay shows AWAKE or DROWSY from the calibration. DROWSY if the eyes are closed (EAR below `eye_closed_ratio` x the open-eye EAR), the mouth is open (MAR above the closed-mouth MAR + `mouth_open_delta`), or the head is down (`head.down_deg`). Thresholds are in `configs/app.yaml`. With `--weights` the overlay shows the YOLO label as before.

Head pitch: negative = head down. The overlay shows "head down +N deg" relative to the calibrated pose.

## Logs (`logs/`, not committed)

- `baselines.csv`: one row per calibration, appended across runs.
- `frames_<person>_<time>.csv`: one row per processed frame.
- `timing_<person>_<time>.csv`: per-stage mean / p95 / max ms and end-to-end FPS.
- `snapshot_*.png`: pictures saved with `s`.

## Tests

`run_tests.bat` or `./run_tests.sh` (or `python -m pytest -q`). They need no camera and no YOLO weights.

## Layout

```
app.py              entry point (threads, calibration, overlay, logs, keys)
config.py           loads configs/app.yaml and configs/classes.yaml, applies command-line options
calibration.py      baseline and head-down calculation
csv_logs.py         CSV writer for baselines, frames and timing
pipeline.py         capture / inference threads and the frame hand-over
modes.py            mode selection and model checks
features/           MediaPipe feature extractor + face_landmarker.task
detect/             YOLO detector wrapper (.pt / .onnx)
alarm/              beep player thread
rules/              rule engine interface (Part E)
configs/            app.yaml (settings), classes.yaml (class names, shared with the training tools)
tools/              analysis and dataset scripts (see tools/README.md)
tests/              unit and end-to-end tests
sounds/ models/      your wav files and model weights (not in git)
```

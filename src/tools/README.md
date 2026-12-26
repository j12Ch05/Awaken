# Analysis and dataset tools

These scripts are not part of the live app. They are kept for the dataset audits, the own-clip
labelling and the model checks. Run them from `src/` (or from anywhere, the paths are built from
the script location). `python tools/<name>.py --help` lists the options.

| Script | Plan step | Purpose |
|---|---|---|
| `audit_yolo_dataset.py` | 7 | audit a Roboflow YOLO export: classes, boxes, sizes, copies, split leakage, contact sheet |
| `make_data_yaml.py` | 12 | check `configs/classes.yaml` against the download and write a clean `data_v1.yaml` |
| `compare_csv.py` | general | compare two CSV files (exact or with a tolerance), e.g. `best.pt` vs `best.onnx` predictions |
| `auto_events.py` | 11 | find events (eyes closed, yawns, head turns, laughing) in a clip and write the events CSV |
| `live_events.py` | 11 | the live version of `auto_events.py` with a dashboard, records a clip and its events |
| `label_own_clips.py` | 9c | turn a clip and its events CSV into YOLO images and labels |
| `test_model.py` | 20, 30 | run `best.pt` on a webcam or clip and score it against an events CSV |
| `audit_nthu_dataset.py` | Plan B | audit the NTHU Hugging Face (parquet) dataset |
| `build_nthu_split.py` | Plan B | leakage-safe train/val/test split of the NTHU frames |

## Conventions

- Head pitch: negative = head down. `auto_events.py` and `live_events.py` therefore default to
  `--down-is negative` (confirmed by the nod test). Use `--down-is positive` only if a recording
  shows the opposite.
- Event classes are `awake`, `drowsy` and `ignore`. Class ids match `configs/classes.yaml` (awake = 0, drowsy = 1).
- Features come from `../features/features.py`; the default model is `../features/face_landmarker.task`.
- These tools never modify their input files.

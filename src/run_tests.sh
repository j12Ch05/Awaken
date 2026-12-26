#!/usr/bin/env bash
# Run the unit tests (no webcam or YOLO weights needed).
cd "$(dirname "$0")" && exec python3 -m pytest -q "$@"

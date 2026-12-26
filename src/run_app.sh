#!/usr/bin/env bash
# Awaken! live app (macOS / Linux). Extra options go to app.py, for example:
#   ./run_app.sh --calib 30 --person J
#   ./run_app.sh --weights models/training_2/e4/best.pt --person P
#   ./run_app.sh --help
cd "$(dirname "$0")" && exec python3 app.py "$@"

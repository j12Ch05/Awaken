@echo off
REM Run the unit tests (no webcam or YOLO weights needed).
cd /d "%~dp0"
python -m pytest -q
if errorlevel 1 pause

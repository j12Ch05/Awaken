@echo off
REM Awaken! live app (Windows). Any extra options are passed on to app.py, for example:
REM   run_app.bat --calib 30 --person J
REM   run_app.bat --weights models\training_2\e4\best.pt --person P
REM   run_app.bat --help
cd /d "%~dp0"
python app.py %*
if errorlevel 1 pause

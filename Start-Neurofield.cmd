@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Install the Python environment using the commands in README.md first.
  pause
  exit /b 1
)
start "Neurofield worker" ".venv\Scripts\python.exe" -m apps.worker.main
start "Neurofield API" ".venv\Scripts\python.exe" -m uvicorn apps.api.main:app --host 127.0.0.1 --port 8000
echo Open http://127.0.0.1:8000 and select Real inference.
echo Close the worker and API windows to stop the application.
pause

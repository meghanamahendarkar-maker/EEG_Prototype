@echo off
setlocal
cd /d "%~dp0"
py -3.12 -V || goto :missing
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv || goto :failed
)
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto :failed
".venv\Scripts\python.exe" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 || goto :failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :failed
echo Setup complete. Double-click Start-Neurofield.cmd.
pause
exit /b 0
:missing
echo Install 64-bit Python 3.12 with the Python launcher and run this file again.
pause
exit /b 1
:failed
echo Setup stopped. Review the error above before starting Neurofield.
pause
exit /b 1

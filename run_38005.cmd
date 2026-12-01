@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  set "RUNNER_PYTHON=.venv\Scripts\python.exe"
) else (
  set "RUNNER_PYTHON=python"
)
if "%~1"=="" (
  "%RUNNER_PYTHON%" main.py --input input --output output
) else (
  "%RUNNER_PYTHON%" main.py --input "%~1" --output output
)
pause

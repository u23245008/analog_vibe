@echo off
setlocal
cd /d "%~dp0"
set "TASK_PYTHON=python"
if exist ".venv\Scripts\python.exe" set "TASK_PYTHON=.venv\Scripts\python.exe"
if "%~1"=="" (
  "%TASK_PYTHON%" challenge2\denoise_369.py --input input --output output
) else (
  "%TASK_PYTHON%" challenge2\denoise_369.py --input "%~1" --output output
)
if errorlevel 1 (
  echo Processing failed. See the error above and the installation steps in README.md.
)
pause

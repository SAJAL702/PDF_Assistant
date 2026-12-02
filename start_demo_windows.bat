@echo off
setlocal
cd /d "%~dp0"
title Contract RAG Assistant - Demo

echo Contract RAG Assistant - Demo mode
echo This mode uses keyword search and excerpts. No LLM runs.
echo.

if exist ".venv\Scripts\python.exe" goto check_environment

py -3.12 -c "import sys; sys.exit(0 if (3,11) <= sys.version_info[:2] < (3,14) else 1)" >nul 2>&1
if not errorlevel 1 goto use_py312
py -3 -c "import sys; sys.exit(0 if (3,11) <= sys.version_info[:2] < (3,14) else 1)" >nul 2>&1
if not errorlevel 1 goto use_py3
python -c "import sys; sys.exit(0 if (3,11) <= sys.version_info[:2] < (3,14) else 1)" >nul 2>&1
if not errorlevel 1 goto use_python

echo No supported Python installation was found.
echo Install Python 3.12, then run this file again.
goto failed

:use_py312
set "RAG_PY_CMD=py -3.12"
goto create_environment

:use_py3
set "RAG_PY_CMD=py -3"
goto create_environment

:use_python
set "RAG_PY_CMD=python"
goto create_environment

:create_environment
echo Creating this project's Python environment...
%RAG_PY_CMD% -m venv ".venv"
if errorlevel 1 goto failed

:check_environment
".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if (3,11) <= sys.version_info[:2] < (3,14) else 1)"
if errorlevel 1 goto unsupported_environment

echo Checking demo packages...
".venv\Scripts\python.exe" -m pip install -r requirements-demo.txt
if errorlevel 1 goto failed

echo.
echo Starting demo at http://127.0.0.1:8000
echo Keep this window open. Press Ctrl+C to stop.
".venv\Scripts\python.exe" run.py --demo
if errorlevel 1 goto failed
exit /b 0

:unsupported_environment
echo The existing .venv needs Python 3.11 through 3.13.
echo Use Python 3.12 to recreate only this project's .venv, then retry.
goto failed

:failed
echo.
echo The demo could not finish starting, or it stopped with an error.
echo Keep the message above for troubleshooting.
pause
exit /b 1

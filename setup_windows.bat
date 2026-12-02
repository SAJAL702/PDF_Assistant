@echo off
setlocal
cd /d "%~dp0"
title Contract RAG Assistant - Setup

echo Contract RAG Assistant - Python setup
echo This installs the local app packages. Model downloads are separate.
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
echo Supported versions: Python 3.11 through 3.13.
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

echo Installing packages. The first installation may take several minutes...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed

echo.
echo Setup completed.
echo Open Ollama and check: ollama list
echo If needed, download the model: ollama pull llama3.2:3b
echo Then double-click start_windows.bat.
echo The embedding model downloads on its first use in the app.
pause
exit /b 0

:unsupported_environment
echo.
echo This project's existing .venv uses an unsupported Python version.
echo Use Python 3.12 to recreate only this project's .venv, then retry.
echo Your documents and other projects do not need to be removed.
goto failed

:failed
echo.
echo Setup did not finish. Keep the error message above for troubleshooting.
pause
exit /b 1

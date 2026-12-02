@echo off
setlocal
cd /d "%~dp0"
title Contract RAG Assistant

if not exist ".venv\Scripts\python.exe" goto missing_setup

echo Starting Contract RAG Assistant...
echo Keep this window open while you use the app.
echo Browser address: http://127.0.0.1:8000
echo Press Ctrl+C in this window to stop.
echo.

".venv\Scripts\python.exe" run.py
if errorlevel 1 goto failed
exit /b 0

:missing_setup
echo Run setup_windows.bat first, then start this file again.
pause
exit /b 1

:failed
echo.
echo The app stopped with an error. Keep the message above for troubleshooting.
echo If only demo packages are installed, run setup_windows.bat first.
pause
exit /b 1

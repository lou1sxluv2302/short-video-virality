@echo off
rem Start the annotation server (Tailscale only). Keep this window open while annotating.
cd /d "%~dp0\..\.."
set PYTHONUTF8=1
.venv\Scripts\python.exe -m app.annotate.server
pause

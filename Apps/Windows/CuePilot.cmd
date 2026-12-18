@echo off
rem Pick the game window: hover it when asked. Ctrl+Alt+H shows/hides lines, Ctrl+Alt+Q quits.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run setup.ps1 first.
  exit /b 1
)
.venv\Scripts\python -m cuepilot live --pick %*

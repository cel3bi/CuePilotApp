@echo off
rem Opens the CuePilot panel, which finds the game by itself.
rem With arguments it runs in this window instead, e.g.  CuePilot.cmd live --window "8 Ball"
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run setup.ps1 first.
  pause
  exit /b 1
)
if "%~1"=="" (
  start "" .venv\Scripts\pythonw.exe -m cuepilot
) else (
  .venv\Scripts\python.exe -m cuepilot %*
)

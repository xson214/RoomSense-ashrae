@echo off
setlocal
cd /d "%~dp0" || goto :fail
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "APP_PY=.venv\Scripts\python.exe"
if exist "%APP_PY%" goto :dependencies
py -3.12 -V >nul 2>&1
if errorlevel 1 goto :usepython
py -3.12 -m venv .venv || goto :fail
goto :install

:usepython
python -c "import sys; sys.exit(sys.version_info[:2] != (3,12))" >nul 2>&1
if errorlevel 1 (
  echo Install Python 3.12 for Windows with Tcl/Tk, then run RoomSense.bat again.
  goto :fail
)
python -m venv .venv || goto :fail
goto :install

:dependencies
"%APP_PY%" -s -c "import av, cv2, torch, torchvision, transformers, jsonschema, lap, PIL.ImageTk, tkinter; from roomsense.config import load_config; from importlib.metadata import version; version('ultralytics')" >nul 2>&1
if not errorlevel 1 goto :models

:install
echo Installing RoomSense dependencies...
"%APP_PY%" -s -m pip install -r requirements.txt || goto :fail

:models
"%APP_PY%" -s -m tools.fetch_models || goto :fail
if /i "%~1"=="--check" exit /b 0
"%APP_PY%" -s -m roomsense.gui || goto :fail
exit /b 0

:fail
echo RoomSense could not start. See the error above.
if /i not "%~1"=="--check" pause
exit /b 1

@echo off
setlocal
cd /d "%~dp0" || goto :fail
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "APP_PY=.venv\Scripts\python.exe"

if not exist "%APP_PY%" (
  echo Creating the RoomSense Python environment...
  py -3.12 -m venv .venv || goto :python
)
goto :dependencies

:python
python -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))" || goto :missing_python
python -m venv .venv || goto :fail

:dependencies
"%APP_PY%" -s -c "import av, cv2, joblib, lap, pandas, streamlit, torch, torchvision, transformers; from importlib.metadata import version; from roomsense.config import load_config; from roomsense.thermal import estimate_people; version('ultralytics'); assert version('scikit-learn') == '1.7.2' and version('streamlit') == '1.57.0'" >nul 2>&1
if errorlevel 1 (
  echo Installing RoomSense and Streamlit dependencies...
  "%APP_PY%" -s -m pip install -r requirements.txt -r requirements-streamlit.txt || goto :fail
)

for %%F in (metadata.json pmv_model.pt preprocessor.joblib) do (
  if not exist "artifacts_pmv\pmv\%%F" (
    echo Missing artifacts_pmv\pmv\%%F.
    goto :fail
  )
)

"%APP_PY%" -s -c "from pathlib import Path; from tools.fetch_models import FILES; raise SystemExit(any(not (Path('models') / name).is_file() for name, _, _ in FILES))"
if errorlevel 1 (
  echo Downloading RoomSense model files...
  "%APP_PY%" -s -m tools.fetch_models || goto :fail
)

if /i "%~1"=="--check" (
  echo RoomSense PMV is ready.
  exit /b 0
)

set "HEADLESS=false"
if /i "%~1"=="--headless" set "HEADLESS=true"
echo Starting RoomSense PMV. Press Ctrl+C in this window to stop.
"%APP_PY%" -s -m streamlit run streamlit_app.py --server.headless %HEADLESS% --server.showEmailPrompt false || goto :fail
exit /b 0

:missing_python
echo Install Python 3.12 for Windows, then run this file again.

:fail
echo RoomSense PMV could not start. See the error above.
if /i not "%~1"=="--check" if /i not "%~1"=="--headless" pause
exit /b 1

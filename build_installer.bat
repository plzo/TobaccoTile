@echo off
setlocal
cd /d "%~dp0"
if defined PYTHON_EXE (
  "%PYTHON_EXE%" scripts\build_release.py installer
) else if exist "local-only\venv\Scripts\python.exe" (
  "local-only\venv\Scripts\python.exe" scripts\build_release.py installer
) else (
  python scripts\build_release.py installer
)
if errorlevel 1 (
  echo Build failed. See the error above. Install requirements-build.txt and NSIS 3.
  pause
  exit /b 1
)
echo Windows installer ready in local-only\releases.
pause

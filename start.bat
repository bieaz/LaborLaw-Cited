@echo off
rem LaborLaw-Cited launcher (Windows cmd / double-click).
rem This is only a convenience wrapper around the manual command documented
rem in README; it never creates the venv or installs packages.
rem Usage:
rem   start.bat
rem   start.bat --server.port 8502
setlocal
cd /d "%~dp0"

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
if exist "%VENV_PY%" (
  set "PY=%VENV_PY%"
) else (
  set "PY=python"
)

if not exist "%~dp0.env" (
  echo [hint] .env not found. Copy .env.example to .env and set DASHSCOPE_API_KEY.
)

"%PY%" -c "import streamlit" >nul 2>nul
if errorlevel 1 (
  echo [error] streamlit is not available for "%PY%".
  echo         Create the venv and install dependencies first ^(see README^):
  echo           python -m venv .venv
  echo           .venv\Scripts\python.exe -m pip install -r requirements.txt
  exit /b 1
)

echo Starting LaborLaw-Cited at http://localhost:8501 ...
echo Press Ctrl+C to stop.
"%PY%" -m streamlit run "%~dp0app.py" %*
exit /b %ERRORLEVEL%

@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo Divine Truth Archive Assistant - launcher
echo.

where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python was not found on PATH.
  echo Install Python 3.11+ from https://www.python.org/downloads/ and reopen this window.
  echo Make sure "Add python.exe to PATH" is enabled during install.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo [setup] Creating virtual environment in .venv ...
  python -m venv .venv
  if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment.
    pause
    exit /b 1
  )
)

call ".venv\Scripts\activate.bat"
if errorlevel 1 (
  echo [ERROR] Failed to activate virtual environment.
  pause
  exit /b 1
)

if not exist ".venv\.deps_installed" (
  echo [setup] Installing Python dependencies ^(first run, may take a few minutes^)...
  python -m pip install --upgrade pip
  if errorlevel 1 goto :deps_error
  python -m pip install -r requirements.txt
  if errorlevel 1 goto :deps_error
  echo installed> ".venv\.deps_installed"
)

if not exist ".env" (
  if exist ".env.example" (
    copy /Y ".env.example" ".env" >nul
    echo [setup] Created .env from .env.example.
    echo [IMPORTANT] Edit .env and add at least one API key before asking questions.
    echo.
  ) else (
    echo [WARN] .env.example not found; create .env manually.
  )
)

if not exist "chroma_db\" (
  echo [WARN] chroma_db\ was not found.
  echo The app needs the vector index to answer questions.
  echo Options:
  echo   1^) Download the prebuilt chroma-db artifact from GitHub Actions and extract it here.
  echo   2^) Build it locally: python build_index.py
  echo.
)

echo [run] Starting Streamlit app...
python -m streamlit run app.py
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
  echo.
  echo [ERROR] Streamlit exited with code %EXIT_CODE%.
  pause
)
exit /b %EXIT_CODE%

:deps_error
echo [ERROR] Dependency installation failed.
echo Check your internet connection and try running this file again.
pause
exit /b 1

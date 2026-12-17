#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "Divine Truth Archive Assistant - launcher"
echo

if ! command -v python3 >/dev/null 2>&1; then
  echo "[ERROR] python3 not found. Install Python 3.11+ and retry." >&2
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "[setup] Creating virtual environment in .venv ..."
  python3 -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

if [ ! -f ".venv/.deps_installed" ]; then
  echo "[setup] Installing Python dependencies (first run, may take a few minutes)..."
  python -m pip install --upgrade pip
  python -m pip install -r requirements.txt
  echo installed > .venv/.deps_installed
fi

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  cp .env.example .env
  echo "[setup] Created .env from .env.example."
  echo "[IMPORTANT] Edit .env and add at least one API key before asking questions."
  echo
fi

if [ ! -d "chroma_db" ]; then
  echo "[WARN] chroma_db/ was not found."
  echo "The app needs the vector index to answer questions."
  echo "Options:"
  echo "  1) Download the prebuilt chroma-db artifact from GitHub Actions and extract it here."
  echo "  2) Build it locally: python build_index.py"
  echo
fi

echo "[run] Starting Streamlit app..."
exec python -m streamlit run app.py

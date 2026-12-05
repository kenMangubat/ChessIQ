#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

FORCE_UPDATE=0
IS_SELFCHECK=0
for arg in "$@"; do
    case "$arg" in
        --update) FORCE_UPDATE=1 ;;
        --selfcheck) IS_SELFCHECK=1 ;;
    esac
done

PY_CMD=""
for cand in python3 python; do
    if command -v "$cand" >/dev/null 2>&1; then
        if "$cand" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >/dev/null 2>&1; then
            PY_CMD="$cand"
            break
        fi
    fi
done

if [ -z "$PY_CMD" ]; then
    echo "[ERROR] Python 3.10 or newer was not found."
    echo "Install Python 3.10+ via your package manager or https://www.python.org/downloads/"
    exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
    echo "Creating virtual environment in .venv ..."
    "$PY_CMD" -m venv .venv
fi

NEED_INSTALL=0
if [ "$FORCE_UPDATE" -eq 1 ]; then
    NEED_INSTALL=1
elif ! ".venv/bin/python" -c "import pygame, chess, numpy; raise SystemExit(0 if getattr(pygame, 'IS_CE', False) else 1)" >/dev/null 2>&1; then
    NEED_INSTALL=1
fi

if [ "$NEED_INSTALL" -eq 1 ]; then
    echo "Installing required packages from others/requirements.txt ..."
    ".venv/bin/python" -m pip install --disable-pip-version-check -r others/requirements.txt
fi

if [ "$IS_SELFCHECK" -eq 1 ]; then
    exec ".venv/bin/python" main.py --selfcheck
fi

if [ ! -x "engine/stockfish" ]; then
    echo "Stockfish engine not found. Running automatic Stockfish setup ..."
    if ! ".venv/bin/python" -m others.setup_stockfish; then
        echo "[WARNING] Stockfish could not be installed automatically."
        echo "Follow the manual instructions above, or press Enter to launch anyway."
        read -r _ || true
    fi
fi

echo "Launching Chess Ken ..."
exec ".venv/bin/python" main.py

@echo off
setlocal EnableExtensions

cd /d "%~dp0.."

set "FORCE_UPDATE=0"
set "IS_SELFCHECK=0"
for %%A in (%*) do (
    if /I "%%~A"=="--update" set "FORCE_UPDATE=1"
    if /I "%%~A"=="--selfcheck" set "IS_SELFCHECK=1"
)

set "PY_CMD="
where py >nul 2>&1
if %errorlevel%==0 (
    py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
    if %errorlevel%==0 set "PY_CMD=py -3"
)

if not defined PY_CMD (
    where python >nul 2>&1
    if %errorlevel%==0 (
        python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
        if %errorlevel%==0 set "PY_CMD=python"
    )
)

if not defined PY_CMD (
    echo [ERROR] Python 3.10 or newer was not found on this computer.
    echo Please install Python 3.10+ from https://www.python.org/downloads/
    echo Make sure "Add Python to PATH" is checked during installation.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment in .venv ...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv.
        pause
        exit /b 1
    )
)

set "NEED_INSTALL=0"
if "%FORCE_UPDATE%"=="1" (
    set "NEED_INSTALL=1"
) else (
    ".venv\Scripts\python.exe" -c "import pygame, chess, numpy, sys; raise SystemExit(0 if getattr(pygame, 'IS_CE', False) else 1)" >nul 2>&1
    if errorlevel 1 set "NEED_INSTALL=1"
)

if "%NEED_INSTALL%"=="1" (
    echo Installing required packages from others\requirements.txt ...
    ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r others\requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies from others\requirements.txt.
        echo Check your internet connection and try running others\run_game.bat again.
        pause
        exit /b 1
    )
)

if "%IS_SELFCHECK%"=="1" (
    ".venv\Scripts\python.exe" main.py --selfcheck
    exit /b %errorlevel%
)

if not exist "engine\stockfish.exe" (
    echo Stockfish engine not found. Running automatic Stockfish setup ...
    ".venv\Scripts\python.exe" -m others.setup_stockfish
    if errorlevel 1 (
        echo [WARNING] Stockfish could not be installed automatically.
        echo Follow the manual / USB instructions above, or press any key to launch anyway.
        pause
    )
)

echo Launching Chess Ken ...
".venv\Scripts\python.exe" main.py
if errorlevel 1 (
    echo [ERROR] The game exited with an error.
    pause
    exit /b 1
)

endlocal

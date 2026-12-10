@echo off
setlocal EnableExtensions

rem Build and package the Chess Ken Windows ONEDIR portable build (single ChessKen.exe).
rem Usage:
rem   others\build_exe.bat                                         -> delivers to <repo>\dist
rem   others\build_exe.bat "C:\Path\To\Folder"                     -> delivers folder + ChessKen-<ver>-win64.zip
rem   others\build_exe.bat "C:\Path\To\Folder" "CustomZipName"     -> delivers folder + CustomZipName.zip
rem   set CHESSKEN_DELIVER_DIR=... & set CHESSKEN_ZIP_NAME=... & others\build_exe.bat

cd /d "%~dp0.."
set "REPO_ROOT=%CD%"

set "DELIVER_DIR=%~1"
if not defined DELIVER_DIR set "DELIVER_DIR=%CHESSKEN_DELIVER_DIR%"
if not defined DELIVER_DIR set "DELIVER_DIR=%REPO_ROOT%\dist"

set "ZIP_NAME=%~2"
if not defined ZIP_NAME set "ZIP_NAME=%CHESSKEN_ZIP_NAME%"

set "PY_EXE=%REPO_ROOT%\.venv\Scripts\python.exe"
if not exist "%PY_EXE%" (
    echo [ERROR] Virtual environment not found at "%PY_EXE%".
    echo Run others\run_game.bat first to set up .venv.
    exit /b 1
)

if not exist "%REPO_ROOT%\engine\stockfish.exe" (
    echo [ERROR] engine\stockfish.exe not found.
    echo Run "%PY_EXE%" -m others.setup_stockfish first.
    exit /b 1
)

rem Check PyInstaller is installed (build-time only; see others\requirements-build.txt)
"%PY_EXE%" -c "import PyInstaller" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] PyInstaller is not installed in .venv.
    echo Install build-time dependencies with:
    echo   "%PY_EXE%" -m pip install -r others\requirements-build.txt
    exit /b 1
)

rem Read single source-of-truth APP_VERSION from others/config.py
for /f "usebackq delims=" %%V in (`.venv\Scripts\python.exe -c "from others.config import APP_VERSION; print(APP_VERSION)"`) do set "APP_VERSION=%%V"
if not defined APP_VERSION (
    echo [ERROR] Could not read APP_VERSION from others\config.py.
    exit /b 1
)

if not defined ZIP_NAME set "ZIP_NAME=ChessKen-%APP_VERSION%-win64"

echo ============================================================
echo  Building Chess Ken %APP_VERSION% (ONEDIR, single .exe, UPX OFF)
echo  Delivery target: "%DELIVER_DIR%"
echo  ZIP filename:    "%ZIP_NAME%.zip"
echo ============================================================

"%PY_EXE%" -m PyInstaller --noconfirm --clean --distpath "%REPO_ROOT%\dist" --workpath "%REPO_ROOT%\build" "%REPO_ROOT%\others\chessken.spec"
if errorlevel 1 (
    echo [ERROR] PyInstaller build failed.
    exit /b 1
)

set "BUILT_DIR=%REPO_ROOT%\dist\ChessKen"
if not exist "%BUILT_DIR%\ChessKen.exe" (
    echo [ERROR] Expected output "%BUILT_DIR%\ChessKen.exe" was not created.
    exit /b 1
)

rem Pass paths via env vars so spaces and trailing slashes are always safe
set "CK_REPO_ROOT=%REPO_ROOT%"
set "CK_BUILT_DIR=%BUILT_DIR%"
set "CK_DELIVER_DIR=%DELIVER_DIR%"
set "CK_APP_VERSION=%APP_VERSION%"
set "CK_ZIP_NAME=%ZIP_NAME%"

"%PY_EXE%" -c "import datetime, os, shutil, zipfile; from pathlib import Path; repo = Path(os.environ['CK_REPO_ROOT']).resolve(); built = Path(os.environ['CK_BUILT_DIR']).resolve(); deliver = Path(os.environ['CK_DELIVER_DIR']).resolve(); zip_stem = os.environ['CK_ZIP_NAME']; zip_stem = zip_stem[:-4] if zip_stem.lower().endswith('.zip') else zip_stem; top_exes = sorted(p.name for p in built.iterdir() if p.is_file() and p.suffix.lower() == '.exe'); assert top_exes == ['ChessKen.exe'], f'Expected exactly one top-level exe [ChessKen.exe], got {top_exes}'; shutil.copy2(repo / 'others' / 'README_RELEASE.txt', built / 'HOW_TO_PLAY.txt'); lic_base = (repo / 'others' / 'THIRD-PARTY-LICENSES.txt').read_text(encoding='utf-8').rstrip(); voice_prov = (repo / 'assets' / 'sounds' / 'voice' / 'README.md').read_text(encoding='utf-8').strip(); (built / 'THIRD-PARTY-LICENSES.txt').write_text(lic_base + '\n\n' + voice_prov + '\n', encoding='utf-8'); deliver.mkdir(parents=True, exist_ok=True); target_folder = deliver / 'ChessKen'; target_zip = deliver / f'{zip_stem}.zip'; same_as_dist = (target_folder == built); stamp = datetime.datetime.now().strftime('%%Y%%m%%d_%%H%%M%%S'); prev_root = deliver / '_previous' / stamp; to_archive = []; (not same_as_dist and target_folder.exists()) and to_archive.append(target_folder); seen = set(); [((seen.add(p) or to_archive.append(p)) if p not in seen and p.exists() else None) for p in [target_zip, *sorted(deliver.glob('ChessKen*.zip'))]]; to_archive and prev_root.mkdir(parents=True, exist_ok=True); [shutil.move(str(p), str(prev_root / p.name)) for p in to_archive]; (print('Archived prior deliverables to:', prev_root, [p.name for p in to_archive]) if to_archive else None); (shutil.copytree(built, target_folder) if not same_as_dist else None); print('Creating zip from delivered folder:', target_zip); zf = zipfile.ZipFile(target_zip, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6); [zf.write(p, arcname=(Path('ChessKen') / p.relative_to(target_folder)).as_posix()) for p in sorted(target_folder.rglob('*')) if p.is_file()]; zf.close(); print('Top-level executables:', top_exes); print('Delivered folder:', target_folder); print('Delivered zip:   ', target_zip)"
if errorlevel 1 (
    echo [ERROR] Packaging / delivery step failed.
    exit /b 1
)

echo.
echo [OK] Chess Ken %APP_VERSION% built and delivered successfully!
echo      Folder: "%DELIVER_DIR%\ChessKen"
echo      Zip:    "%DELIVER_DIR%\%ZIP_NAME%.zip"
endlocal
exit /b 0

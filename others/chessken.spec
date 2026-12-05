# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller ONEDIR specification for ChessIQ ("Chess Ken").

Builds:
  - ChessKen.exe      : Windowed (no console) main application
  - ChessKen-diag.exe : Console-enabled diagnostic launcher sharing _internal/

Strict rules enforced here:
  - UPX compression OFF for all binaries/EXE/COLLECT (never recompress stockfish.exe)
  - Runtime-only asset & data allowlist (no raw PGNs, backups, move_logs, tests,
    scratch files, raw source media, or build-time packages)
  - No hardcoded machine-specific delivery paths (handled by others/build_exe.bat)
"""

from __future__ import annotations

from pathlib import Path
import re
import sys

from PyInstaller.utils.hooks import copy_metadata
from PyInstaller.utils.win32.versioninfo import (
    FixedFileInfo,
    StringFileInfo,
    StringStruct,
    StringTable,
    VarFileInfo,
    VarStruct,
    VSVersionInfo,
)

REPO_ROOT = Path(SPECPATH).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from others.config import APP_VERSION  # noqa: E402


def _parse_version_tuple(ver_str: str) -> tuple[int, int, int, int]:
    nums = [int(x) for x in re.findall(r"\d+", ver_str)[:4]]
    while len(nums) < 4:
        nums.append(0)
    return (nums[0], nums[1], nums[2], nums[3])


def _make_version_info(exe_name: str, description: str) -> VSVersionInfo:
    vtuple = _parse_version_tuple(APP_VERSION)
    return VSVersionInfo(
        ffi=FixedFileInfo(
            filevers=vtuple,
            prodvers=vtuple,
            mask=0x3F,
            flags=0x0,
            OS=0x40004,
            fileType=0x1,
            subtype=0x0,
            date=(0, 0),
        ),
        kids=[
            StringFileInfo(
                [
                    StringTable(
                        "040904B0",
                        [
                            StringStruct("CompanyName", "ChessIQ"),
                            StringStruct("FileDescription", description),
                            StringStruct("FileVersion", APP_VERSION),
                            StringStruct("InternalName", Path(exe_name).stem),
                            StringStruct("OriginalFilename", exe_name),
                            StringStruct("ProductName", "Chess Ken"),
                            StringStruct("ProductVersion", APP_VERSION),
                        ],
                    )
                ]
            ),
            VarFileInfo([VarStruct("Translation", [1033, 1200])]),
        ],
    )


# ── Explicit runtime-only asset & data allowlist ──────────────────────
PIECE_SVGS = (
    "wK.svg", "wQ.svg", "wR.svg", "wB.svg", "wN.svg", "wP.svg",
    "bK.svg", "bQ.svg", "bR.svg", "bB.svg", "bN.svg", "bP.svg",
)

UI_ASSETS = (
    "gamelogo.png",
    "sickken.png",
    "focusken.png",
    "conditionken.jpg",
    "new_bot.jpg",
    "timecontrol.png",
    "philippine.png",
    "bullet.jpg",
    "blitz.webp",
    "rapid.png",
    "resign.png",
    "restart.jpg",
    "newgame",
)

ICON_ASSETS = (
    "icons/chessken.ico",
    "icons/chessken_master.png",
)

SFX_ASSETS = (
    "sounds/bg_music.ogg",
    "sounds/capture.wav",
    "sounds/castle.wav",
    "sounds/check.wav",
    "sounds/checkmate.wav",
    "sounds/game_end.wav",
    "sounds/game_start.wav",
    "sounds/move_opponent.wav",
    "sounds/move_self.wav",
    "sounds/promote.wav",
    "sounds/stalemate.wav",
)

RUNTIME_DATA_FILES = (
    "ken_book.db",
    "ken_style_profile.json",
    "chess_openings.tsv",
    "speech_lines.json",
)

datas: list[tuple[str, str]] = []

# 1. Piece SVGs & UI images
for name in PIECE_SVGS + UI_ASSETS:
    src = REPO_ROOT / "assets" / name
    if not src.is_file():
        raise FileNotFoundError(f"Required runtime asset missing: {src}")
    datas.append((str(src), "assets"))

# 2. Icons (excluding preview_sizes.png)
for rel in ICON_ASSETS:
    src = REPO_ROOT / "assets" / rel
    if not src.is_file():
        raise FileNotFoundError(f"Required icon asset missing: {src}")
    datas.append((str(src), "assets/icons"))

# 3. Music & SFX
for rel in SFX_ASSETS:
    src = REPO_ROOT / "assets" / rel
    if not src.is_file():
        raise FileNotFoundError(f"Required sound asset missing: {src}")
    datas.append((str(src), "assets/sounds"))

# 4. All voice WAV clips (preserving subfolders; excluding README.md which goes into THIRD-PARTY-LICENSES.txt)
voice_root = REPO_ROOT / "assets" / "sounds" / "voice"
voice_wavs = sorted(voice_root.rglob("*.wav"))
if not voice_wavs:
    raise FileNotFoundError(f"No voice WAV files found under {voice_root}")
for wav in voice_wavs:
    rel_parent = wav.relative_to(REPO_ROOT).parent.as_posix()
    datas.append((str(wav), rel_parent))

# 5. Runtime data files ONLY (explicitly excludes *.pgn, *.bak_*, calibration_results.*, move_logs/)
for name in RUNTIME_DATA_FILES:
    src = REPO_ROOT / "data" / name
    if not src.is_file():
        raise FileNotFoundError(f"Required runtime data file missing: {src}")
    datas.append((str(src), "data"))

# 6. Stockfish binary copied verbatim as data (NEVER UPX-compressed or stripped)
stockfish_src = REPO_ROOT / "engine" / "stockfish.exe"
if not stockfish_src.is_file():
    raise FileNotFoundError(
        f"Required engine binary missing: {stockfish_src}. Run others/setup_stockfish.py first."
    )
datas.append((str(stockfish_src), "engine"))

# 7. Package metadata so --selfcheck reports exact library versions in frozen mode
for dist_name in ("chess", "numpy", "pygame-ce"):
    try:
        datas += copy_metadata(dist_name)
    except Exception:
        pass

icon_ico = str(REPO_ROOT / "assets" / "icons" / "chessken.ico")

EXCLUDES = [
    # Build, test, and offline voice-generation tools
    "PyInstaller",
    "pytest",
    "_pytest",
    "pluggy",
    "iniconfig",
    "pygments",
    "colorama",
    "edge_tts",
    "gtts",
    "omnivoice",
    "torch",
    "torchaudio",
    "torchvision",
    "soundfile",
    "scipy",
    "PIL",
    "Pillow",
    "tkinter",
    "_tkinter",
    "unittest",
    "pydoc",
    "doctest",
    # Non-runtime project scripts/modules
    "tests",
    "others.generate_voice_clips",
    "others.clip_audio",
    "others.extract_sounds",
    "others.generate_music",
    "others.make_icon",
    "others.play_clip",
    "others.setup_stockfish",
    "calibration.calibrate_bots",
    "calibration.explain_move",
]

HIDDEN_IMPORTS = [
    "chess.engine",
    "chess.pgn",
    "calibration.build_book",
    "calibration.style_analyzer",
    "ui.sound_manager",
    "ui.speech_bubble",
]

a = Analysis(
    [str(REPO_ROOT / "main.py")],
    pathex=[str(REPO_ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=HIDDEN_IMPORTS,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=EXCLUDES,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe_windowed = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ChessKen",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=icon_ico,
    version=_make_version_info("ChessKen.exe", "Chess Ken — Personalized Chess Bot Game"),
)

exe_diag = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ChessKen-diag",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=icon_ico,
    version=_make_version_info("ChessKen-diag.exe", "Chess Ken — Console Diagnostic Launcher"),
)

coll = COLLECT(
    exe_windowed,
    exe_diag,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=["*"],
    name="ChessKen",
)

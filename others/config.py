"""Shared project paths."""

import os
from pathlib import Path
import shutil
import sys


def resolve_base_dir() -> Path:
    """Resolve the read-only resource root (supports source runs and PyInstaller)."""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_user_data_dir(app_name: str = "ChessKen") -> Path:
    """Return the platform-appropriate per-user writable data directory."""
    if sys.platform == "win32":
        root = os.environ.get("APPDATA") or os.environ.get("LOCALAPPDATA")
        if root:
            return Path(root) / app_name
        return Path.home() / "AppData" / "Roaming" / app_name
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / app_name
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg) / app_name
    return Path.home() / ".local" / "share" / app_name


def get_writable_data_dir(source_data_dir: Path | None = None) -> Path:
    """Return a writable data directory: repo data/ from source when writable, else per-user dir."""
    if getattr(sys, "frozen", False):
        return get_user_data_dir()
    target = source_data_dir if source_data_dir is not None else DATA_DIR
    probe = target if target.exists() else target.parent
    if probe.exists() and os.access(probe, os.W_OK):
        return target
    return get_user_data_dir()


IS_FROZEN: bool = bool(getattr(sys, "frozen", False))
# Single source of truth for application version (used by --selfcheck, build script, and exe metadata)
APP_VERSION: str = "0.1.0-test"
BASE_DIR = resolve_base_dir()
APP_DIR = Path(sys.executable).resolve().parent if IS_FROZEN else BASE_DIR
ASSETS_DIR = BASE_DIR / "assets"
ICONS_DIR = ASSETS_DIR / "icons"
SOUNDS_DIR = ASSETS_DIR / "sounds"
VOICE_DIR = SOUNDS_DIR / "voice"
BG_MUSIC_PATH = SOUNDS_DIR / "bg_music.ogg"
BLUNDER_SOURCE_AUDIO_PATH = ASSETS_DIR / "walang kanen buseng.mp3"
BLUNDER_CLIP_PATH = VOICE_DIR / "walang_kanin_buseng.wav"
DATA_DIR = BASE_DIR / "data"
ENGINE_DIR = BASE_DIR / "engine"

# Logo & application icon paths
# Checks assets/chesslogo.png first, falling back to assets/gamelogo.png.
LOGO_SOURCE_PATH = (
    ASSETS_DIR / "chesslogo.png"
    if (ASSETS_DIR / "chesslogo.png").is_file()
    else ASSETS_DIR / "gamelogo.png"
)
ICON_MASTER_PATH = ICONS_DIR / "chessken_master.png"
# Future PyInstaller build: pass --icon=assets/icons/chessken.ico (ICON_ICO_PATH)
ICON_ICO_PATH = ICONS_DIR / "chessken.ico"
ICON_PREVIEW_PATH = ICONS_DIR / "preview_sizes.png"


def _is_executable_binary(path: Path) -> bool:
    """Return True if *path* is a file and executable on the current platform."""
    if not path.is_file():
        return False
    if sys.platform != "win32":
        return os.access(path, os.X_OK)
    return True


def get_stockfish_path() -> Path | None:
    """Find the Stockfish executable path in ENGINE_DIR (or bundle dir) or system PATH.

    Checks bundled/local engine directories first (using platform-ordered binary names),
    then globs for stockfish binaries, and finally falls back to system PATH.
    Returns None if no executable binary is found.
    """
    search_dirs: list[Path] = [ENGINE_DIR]
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        for extra in (exe_dir / "engine", exe_dir):
            if extra not in search_dirs:
                search_dirs.append(extra)

    names = ("stockfish.exe", "stockfish") if sys.platform == "win32" else ("stockfish", "stockfish.exe")
    for directory in search_dirs:
        for candidate in names:
            local_path = directory / candidate
            if _is_executable_binary(local_path):
                return local_path

    for directory in search_dirs:
        if directory.exists():
            for candidate_path in sorted(directory.glob("stockfish*")):
                if _is_executable_binary(candidate_path) and (
                    candidate_path.suffix.lower() in (".exe", "") or not candidate_path.suffix
                ):
                    return candidate_path

    which_path = shutil.which("stockfish")
    if which_path:
        return Path(which_path)

    return None


# Opening book and style database
BOOK_DB_PATH = DATA_DIR / "ken_book.db"
STYLE_PROFILE_PATH = DATA_DIR / "ken_style_profile.json"
OPENINGS_TSV_PATH = DATA_DIR / "chess_openings.tsv"
SPEECH_LINES_PATH = DATA_DIR / "speech_lines.json"

# Offline bot calibration output files
CALIBRATION_JSON_PATH = DATA_DIR / "calibration_results.json"
CALIBRATION_CSV_PATH = DATA_DIR / "calibration_results.csv"

# Per-game bot move provenance logs (repo data/move_logs from writable source, per-user dir when frozen/RO)
PROVENANCE_LOG_DIR = get_writable_data_dir(DATA_DIR) / "move_logs"

# PGN game archives located directly inside data/
PGN_FILES: list[Path] = sorted(DATA_DIR.glob("*.pgn"))

# Explicit PGN path constants
EMKEN_GAMES_PGN = DATA_DIR / "emkengames.pgn"
KEN_IS_NOT_HERE_PGN = DATA_DIR / "ken_is_not_here.pgn"
LICHESS_KEN_UCLM1_BLACK_PGN = DATA_DIR / "lichess_KEN_UCLM1_blackk.pgn"
LICHESS_KEN_UCLM1_WHITE_PGN = DATA_DIR / "lichess_KEN_UCLM1_white.pgn"
LICHESS_THISSS_KENN_PGN = DATA_DIR / "lichess_thisssKenn.pgn"
LICHESS_UCLM_KEN2_PGN = DATA_DIR / "lichess_UCLM_Ken2.pgn"

# Mapping by stem name for convenient lookup
PGN_MAP: dict[str, Path] = {path.stem: path for path in PGN_FILES}

# Cross-platform system font families (exact Segoe UI / Consolas on Windows)
UI_FONT_FAMILY: str = (
    "Segoe UI"
    if sys.platform == "win32"
    else "Segoe UI,Helvetica Neue,DejaVu Sans,Ubuntu,Liberation Sans,Arial"
)
SYMBOL_FONT_FAMILY: str = (
    "Segoe UI Symbol"
    if sys.platform == "win32"
    else "Segoe UI Symbol,Apple Symbols,DejaVu Sans,Noto Sans Symbols,Arial"
)
MONO_FONT_FAMILY: str = (
    "Consolas"
    if sys.platform == "win32"
    else "Consolas,Menlo,DejaVu Sans Mono,Liberation Mono,monospace"
)


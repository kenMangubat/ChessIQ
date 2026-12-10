"""ChessIQ — main entry point.

Initialises Pygame, opens a full-screen window, and runs the screen-manager
loop.  All UI / drawing logic lives in the individual screen classes.
"""

from collections import deque
import ctypes
import datetime
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import pygame

from others.config import (
    APP_VERSION,
    ASSETS_DIR,
    BASE_DIR,
    BG_MUSIC_PATH,
    BOOK_DB_PATH,
    DEFAULT_USER_SETTINGS,
    ENGINE_DIR,
    ICON_ICO_PATH,
    ICON_MASTER_PATH,
    IS_FROZEN,
    LOGO_SOURCE_PATH,
    MONO_FONT_FAMILY,
    OPENINGS_TSV_PATH,
    PROVENANCE_LOG_DIR,
    SOUNDS_DIR,
    SPEECH_LINES_PATH,
    STYLE_PROFILE_PATH,
    UI_FONT_FAMILY,
    VOICE_DIR,
    get_stockfish_path,
    get_user_data_dir,
    load_user_settings,
    normalize_user_settings,
    save_user_settings,
)
from screens.dashboard import DashboardScreen
from screens.game import GameScreen
from screens.opponent_select import OpponentSelectScreen
from screens.settings import SettingsScreen
from ui.sound_manager import SoundManager

# ── constants ────────────────────────────────────────────────────────
FPS = 60
WINDOW_TITLE = "Chess Ken"
SCREEN_TRANSITION_DURATION: float = 0.20  # smooth 200ms cross-fade between screens
_REQUIRED_PIECE_SVGS = (
    "wK.svg", "wQ.svg", "wR.svg", "wB.svg", "wN.svg", "wP.svg",
    "bK.svg", "bQ.svg", "bR.svg", "bB.svg", "bN.svg", "bP.svg",
)
_REQUIRED_UI_ASSETS = (
    "gamelogo.png",
    "icons/chessken_master.png",
    "icons/chessken.ico",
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

logger = logging.getLogger("chessiq.startup")


def _enable_windows_dpi_awareness() -> None:
    """Enable per-monitor DPI awareness on Windows before creating the display."""
    if sys.platform != "win32":
        return
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 (-4)
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return
    except Exception:
        pass
    try:
        # PROCESS_PER_MONITOR_DPI_AWARE (2)
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def _set_windows_app_user_model_id() -> None:
    """Set a custom Windows AppUserModelID so the taskbar shows our icon."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ChessIQ.ChessKen")
    except Exception:
        pass


def _set_window_icon() -> None:
    """Set the Pygame window/taskbar icon from the processed master before set_mode."""
    icon_path = ICON_MASTER_PATH if ICON_MASTER_PATH.is_file() else LOGO_SOURCE_PATH
    if not icon_path.is_file():
        return
    try:
        raw = pygame.image.load(str(icon_path))
        icon_surf = pygame.transform.smoothscale(raw, (64, 64))
        pygame.display.set_icon(icon_surf)
    except Exception as exc:
        logger.warning("Could not set window icon from %s: %s", icon_path, exc)


def _run_startup_self_check() -> list[str]:
    """Log runtime versions and verify required assets, data, and Stockfish.

    Returns a list of user-facing warning messages for missing critical files.
    """
    if not logging.getLogger().handlers:
        if IS_FROZEN:
            handlers: list[logging.Handler] = []
            try:
                log_dir = get_user_data_dir()
                log_dir.mkdir(parents=True, exist_ok=True)
                handlers.append(
                    logging.FileHandler(
                        log_dir / "chessken.log", mode="a", encoding="utf-8"
                    )
                )
            except OSError:
                handlers.append(logging.NullHandler())
            logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                handlers=handlers,
            )
        else:
            logging.basicConfig(
                level=logging.INFO,
                format="[%(levelname)s] %(name)s: %(message)s",
            )

    is_ce = bool(getattr(pygame, "IS_CE", False))
    pkg_label = "pygame-ce" if is_ce else "pygame"
    logger.info(
        "Runtime: Chess Ken %s | Python %s | %s %s (SDL %s)",
        APP_VERSION,
        platform.python_version(),
        pkg_label,
        pygame.version.ver,
        ".".join(str(x) for x in pygame.version.SDL),
    )

    warnings: list[str] = []

    try:
        importlib.metadata.distribution("pygame")
        logger.warning(
            "Plain 'pygame' package detected alongside/instead of 'pygame-ce'. "
            "SVG board pieces require 'pygame-ce'. Run: pip uninstall pygame && pip install pygame-ce==2.5.8"
        )
        if not is_ce:
            warnings.append("Plain 'pygame' detected instead of 'pygame-ce'. Pieces may not render.")
    except importlib.metadata.PackageNotFoundError:
        pass

    missing_svgs = [
        name for name in _REQUIRED_PIECE_SVGS if not (ASSETS_DIR / name).is_file()
    ]
    if missing_svgs:
        logger.warning("Missing piece SVG assets in %s: %s", ASSETS_DIR, ", ".join(missing_svgs))
        warnings.append(f"Missing {len(missing_svgs)} piece SVG(s) in assets/.")
    else:
        logger.info("Assets check OK (%s)", ASSETS_DIR)

    if not BOOK_DB_PATH.is_file():
        logger.warning("Opening book DB not found: %s", BOOK_DB_PATH)
        warnings.append(f"Missing book DB: {BOOK_DB_PATH.name}")
    else:
        logger.info("Book DB OK (%s)", BOOK_DB_PATH.name)

    if not STYLE_PROFILE_PATH.is_file():
        logger.warning("Style profile not found: %s", STYLE_PROFILE_PATH)
        warnings.append(f"Missing style profile: {STYLE_PROFILE_PATH.name}")
    else:
        logger.info("Style profile OK (%s)", STYLE_PROFILE_PATH.name)

    stockfish_path = get_stockfish_path()
    if stockfish_path is None:
        logger.error(
            "Stockfish binary not found. Place 'stockfish.exe' in '%s' or add it to PATH.",
            ENGINE_DIR,
        )
        warnings.append(
            f"Stockfish engine missing! Run others\\run_game.bat or copy 'stockfish.exe' into '{ENGINE_DIR.name}/' by USB (fallback bot active without it)."
        )
    else:
        logger.info("Stockfish OK (%s)", stockfish_path)

    return warnings


def _probe_stockfish_binary() -> tuple[str, str]:
    """Probe Stockfish availability and executability without altering game state.

    Returns ``(status, detail)`` where status is one of:
    ``"ok"``, ``"missing"``, ``"not_executable"``, ``"wrong_arch"``, or ``"error"``.
    """
    sf_path = get_stockfish_path()
    if sf_path is None:
        if ENGINE_DIR.is_dir():
            for cand in sorted(ENGINE_DIR.glob("stockfish*")):
                if cand.is_file() and cand.suffix.lower() in (".exe", ""):
                    if sys.platform != "win32" and not os.access(cand, os.X_OK):
                        return (
                            "not_executable",
                            f"{cand} exists but is missing execute permission (run: chmod +x '{cand}')",
                        )
        return (
            "missing",
            f"No Stockfish binary found in {ENGINE_DIR} or PATH",
        )

    if sys.platform != "win32" and not os.access(sf_path, os.X_OK):
        return (
            "not_executable",
            f"{sf_path} is not executable (run: chmod +x '{sf_path}')",
        )

    popen_kwargs: dict[str, object] = {
        "input": "uci\ncompiler\nquit\n",
        "capture_output": True,
        "text": True,
        "timeout": 5.0,
    }
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        proc = subprocess.run([str(sf_path)], **popen_kwargs)  # type: ignore[arg-type]
    except PermissionError as exc:
        return ("error", f"{sf_path} permission/AV blocked: {exc}")
    except OSError as exc:
        winerr = getattr(exc, "winerror", None)
        if winerr in (193, 216) or getattr(exc, "errno", None) == 8:
            return ("wrong_arch", f"{sf_path} incompatible CPU/OS executable ({exc})")
        return ("error", f"{sf_path} failed to launch: {exc}")
    except subprocess.TimeoutExpired:
        return ("error", f"{sf_path} timed out during UCI handshake")

    # Windows STATUS_ILLEGAL_INSTRUCTION (0xC000001D / -1073741795) or POSIX SIGILL (-4 / 132)
    if proc.returncode in (-1073741795, 3221225501, -4, 132):
        return (
            "wrong_arch",
            f"{sf_path} exited with illegal instruction (code {proc.returncode}); CPU may lack SSE4.1/POPCNT",
        )

    out_lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    has_uciok = any(line == "uciok" for line in out_lines)
    if proc.returncode != 0 or not has_uciok:
        return (
            "error",
            f"{sf_path} failed UCI probe (exit={proc.returncode}, uciok={has_uciok})",
        )

    id_name = next((line[8:] for line in out_lines if line.startswith("id name ")), "Stockfish")
    comp_arch = next(
        (line.split(":", 1)[1].strip() for line in out_lines if "Compilation architecture" in line),
        "unknown",
    )
    return ("ok", f"{sf_path} | {id_name} ({comp_arch})")


def run_selfcheck(*, write_log: bool = True, log_dir: Path | None = None) -> int:
    """Run non-interactive environment diagnostics, write selfcheck.log, and return exit code."""
    from calibration.build_book import query_book_moves
    from ui.sound_manager import SOUND_NAMES, resolve_voice_clip_path
    from ui.speech_bubble import normalize_bot_id

    lines: list[str] = []
    critical_failures: list[str] = []

    def emit(line: str) -> None:
        lines.append(line)
        if sys.stdout is not None:
            print(line)

    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    emit("=== ChessIQ Self-Check ===")
    emit(f"Version:      {APP_VERSION}")
    emit(f"Timestamp:    {stamp}")
    emit(f"OS / Arch:    {platform.platform()} | {sys.platform} | {platform.machine()}")
    emit(f"Mode:         {'frozen' if IS_FROZEN else 'source'}")
    if IS_FROZEN:
        emit(f"Executable:   {sys.executable}")
    emit(f"BASE_DIR:     {BASE_DIR}")
    emit(f"ENGINE_DIR:   {ENGINE_DIR}")
    emit(f"Logs Dir:     {PROVENANCE_LOG_DIR}")

    is_ce = bool(getattr(pygame, "IS_CE", False))
    pkg_label = "pygame-ce" if is_ce else "pygame (PLAIN - SVG pieces require pygame-ce)"
    sdl_ver = ".".join(str(x) for x in pygame.version.SDL)
    try:
        chess_ver = importlib.metadata.version("chess")
    except importlib.metadata.PackageNotFoundError:
        chess_ver = "unknown"
    try:
        numpy_ver = importlib.metadata.version("numpy")
    except importlib.metadata.PackageNotFoundError:
        numpy_ver = "unknown"
    emit(f"Python:       {platform.python_version()}")
    emit(f"Pygame:       {pkg_label} {pygame.version.ver} (SDL {sdl_ver})")
    emit(f"Libraries:    python-chess/chess {chess_ver} | numpy {numpy_ver}")
    if not is_ce:
        critical_failures.append("Plain 'pygame' active instead of 'pygame-ce'")

    # Stockfish probe
    sf_status, sf_detail = _probe_stockfish_binary()
    emit(f"Stockfish:    [{sf_status.upper()}] {sf_detail}")
    if sf_status != "ok":
        critical_failures.append(f"Stockfish {sf_status}: {sf_detail}")

    # Audio status (safe headless check)
    audio_status = "unavailable (silent fallback)"
    mixer_inited_here = False
    try:
        if pygame.mixer.get_init() is None:
            pygame.mixer.init()
            mixer_inited_here = pygame.mixer.get_init() is not None
        init_info = pygame.mixer.get_init()
        if init_info is not None:
            freq, fmt, chans = init_info
            audio_status = f"OK ({freq} Hz, format={fmt}, channels={chans})"
    except pygame.error as exc:
        audio_status = f"unavailable ({exc}; game runs silently)"
    finally:
        if mixer_inited_here:
            try:
                pygame.mixer.quit()
            except Exception:
                pass
    emit(f"Audio:        {audio_status}")

    # Display info (without leaving a game window open)
    disp_inited_here = False
    try:
        if not pygame.display.get_init():
            pygame.display.init()
            disp_inited_here = True
        driver = pygame.display.get_driver()
        desktop_sizes = (
            pygame.display.get_desktop_sizes()
            if hasattr(pygame.display, "get_desktop_sizes")
            else []
        )
        emit(f"Display:      driver={driver} | desktops={desktop_sizes}")
    except pygame.error as exc:
        emit(f"Display:      unavailable ({exc})")
    finally:
        if disp_inited_here:
            try:
                pygame.display.quit()
            except Exception:
                pass

    # Runtime file checks
    missing_files: list[str] = []
    for svg_name in _REQUIRED_PIECE_SVGS:
        if not (ASSETS_DIR / svg_name).is_file():
            missing_files.append(f"assets/{svg_name}")
    for rel_asset in _REQUIRED_UI_ASSETS:
        if not (ASSETS_DIR / rel_asset).is_file():
            missing_files.append(f"assets/{rel_asset}")
    if not BG_MUSIC_PATH.is_file():
        missing_files.append("assets/sounds/bg_music.ogg")
    for cue in SOUND_NAMES:
        if not (SOUNDS_DIR / f"{cue}.wav").is_file():
            missing_files.append(f"assets/sounds/{cue}.wav")
    for req_data in (BOOK_DB_PATH, STYLE_PROFILE_PATH, OPENINGS_TSV_PATH, SPEECH_LINES_PATH):
        if not req_data.is_file():
            missing_files.append(f"data/{req_data.name}")

    # Check all voice-enabled clips resolved from speech_lines.json (explicit & per-bot)
    missing_voices: list[str] = []
    checked_voice_mappings = 0
    if SPEECH_LINES_PATH.is_file():
        try:
            sl_raw = json.loads(SPEECH_LINES_PATH.read_text(encoding="utf-8"))
            for item in sl_raw.get("lines", []):
                if not bool(item.get("voice_enabled", True)):
                    continue
                line_id = str(item.get("id", "")).strip()
                explicit_aud = str(item["audio"]) if item.get("audio") else None
                bots_raw = item.get("bots") or item.get("bot") or ()
                if isinstance(bots_raw, str):
                    bots = (normalize_bot_id(bots_raw),)
                else:
                    bots = tuple(normalize_bot_id(str(b)) for b in bots_raw)
                if not bots:
                    bots = ("focus_ken",)
                for bot_id in bots:
                    checked_voice_mappings += 1
                    resolved = resolve_voice_clip_path(
                        VOICE_DIR, bot_id, line_id, explicit_audio=explicit_aud
                    )
                    if resolved is None:
                        expected = (
                            f"assets/sounds/voice/{explicit_aud}"
                            if explicit_aud
                            else f"assets/sounds/voice/{bot_id}/{line_id}.wav"
                        )
                        if expected not in missing_voices:
                            missing_voices.append(expected)
        except Exception as exc:
            critical_failures.append(f"Invalid speech_lines.json: {exc}")

    # Read-only SQLite opening book probe
    book_status = "missing"
    if BOOK_DB_PATH.is_file():
        try:
            book_moves = query_book_moves(
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -",
                side="white",
                tier="focus",
                db_path=BOOK_DB_PATH,
            )
            book_status = f"OK (read-only query returned {len(book_moves)} opening move(s))"
        except Exception as exc:
            book_status = f"ERROR ({exc})"
            critical_failures.append(f"Book DB query failed: {exc}")
    emit(f"Book DB:      {book_status}")

    if missing_files:
        emit(f"Missing files ({len(missing_files)}): {', '.join(missing_files[:12])}")
        critical_failures.append(f"{len(missing_files)} required runtime file(s) missing")
    else:
        emit("Runtime files: OK (all required SVGs, UI assets, SFX, and data files present)")

    if missing_voices:
        sample = ", ".join(missing_voices[:6])
        emit(
            f"Voice clips:  WARNING ({len(missing_voices)}/{checked_voice_mappings} missing; "
            f"bubbles will show silently: {sample})"
        )
    else:
        emit(f"Voice clips:  OK ({checked_voice_mappings}/{checked_voice_mappings} resolved)")

    overall = "PASS" if not critical_failures else f"FAIL ({len(critical_failures)} issue(s))"
    emit(f"Overall:      {overall}")

    if write_log:
        target_dir = log_dir if log_dir is not None else get_user_data_dir()
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            log_path = target_dir / "selfcheck.log"
            log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            if sys.stdout is not None:
                print(f"Log written:  {log_path}")
        except OSError as exc:
            if sys.stdout is not None:
                print(f"Log warning:  could not write selfcheck.log to {target_dir}: {exc}")

    return 0 if not critical_failures else 1


class _PerfOverlay:
    """Lightweight F3-toggleable frame-time overlay (disabled by default)."""

    _WINDOW_SAMPLES = 240
    _REFRESH_INTERVAL = 0.15

    def __init__(self) -> None:
        self.visible: bool = False
        self._samples_ms: deque[float] = deque(maxlen=self._WINDOW_SAMPLES)
        self._cpu_samples_ms: deque[float] = deque(maxlen=self._WINDOW_SAMPLES)
        self._font: pygame.font.Font | None = None
        self._bg: pygame.Surface | None = None
        self._lines: list[pygame.Surface] = []
        self._last_refresh: float = 0.0

    def toggle(self) -> None:
        self.visible = not self.visible
        if self.visible:
            self._last_refresh = 0.0

    def record(self, frame_ms: float, cpu_ms: float | None = None) -> None:
        self._samples_ms.append(frame_ms)
        if cpu_ms is not None:
            self._cpu_samples_ms.append(cpu_ms)

    def stats(self) -> dict[str, float]:
        if not self._samples_ms:
            return {
                "fps": 0.0,
                "last": 0.0,
                "avg": 0.0,
                "p95": 0.0,
                "p99": 0.0,
                "worst": 0.0,
                "cpu_avg": 0.0,
                "cpu_p95": 0.0,
            }
        ordered = sorted(self._samples_ms)
        n = len(ordered)
        avg = sum(ordered) / n
        last = self._samples_ms[-1]
        p95 = ordered[min(n - 1, int(n * 0.95))]
        p99 = ordered[min(n - 1, int(n * 0.99))]
        worst = ordered[-1]
        fps = 1000.0 / avg if avg > 0.0 else 0.0
        if self._cpu_samples_ms:
            c_ord = sorted(self._cpu_samples_ms)
            cpu_avg = sum(c_ord) / len(c_ord)
            cpu_p95 = c_ord[min(len(c_ord) - 1, int(len(c_ord) * 0.95))]
        else:
            cpu_avg, cpu_p95 = avg, p95
        return {
            "fps": fps,
            "last": last,
            "avg": avg,
            "p95": p95,
            "p99": p99,
            "worst": worst,
            "cpu_avg": cpu_avg,
            "cpu_p95": cpu_p95,
        }

    def draw(self, surface: pygame.Surface) -> None:
        if not self.visible:
            return
        if self._font is None:
            self._font = pygame.font.SysFont(MONO_FONT_FAMILY, 14, bold=True)
        now = time.perf_counter()
        if not self._lines or (now - self._last_refresh) >= self._REFRESH_INTERVAL:
            self._last_refresh = now
            s = self.stats()
            texts = (
                f"FPS:   {s['fps']:5.1f}",
                f"CPU:   {s['cpu_avg']:5.2f} ms (P95 {s['cpu_p95']:4.2f})",
                f"Last:  {s['last']:5.2f} ms",
                f"Avg:   {s['avg']:5.2f} ms",
                f"P95:   {s['p95']:5.2f} ms",
                f"P99:   {s['p99']:5.2f} ms",
                f"Worst: {s['worst']:5.2f} ms",
            )
            self._lines = [
                self._font.render(t, True, (220, 255, 220)) for t in texts
            ]
            w = max(line.get_width() for line in self._lines) + 16
            h = sum(line.get_height() for line in self._lines) + 12
            if self._bg is None or self._bg.get_size() != (w, h):
                self._bg = pygame.Surface((w, h), pygame.SRCALPHA)
                self._bg.fill((12, 16, 22, 200))
                pygame.draw.rect(self._bg, (52, 211, 153, 180), self._bg.get_rect(), width=1, border_radius=6)

        assert self._bg is not None
        x, y = 12, 12
        surface.blit(self._bg, (x, y))
        cy = y + 6
        for line in self._lines:
            surface.blit(line, (x + 8, cy))
            cy += line.get_height()


class _StartupWarningBanner:
    """Top-center dismissible banner for missing runtime dependencies (e.g. Stockfish)."""

    def __init__(self, warnings: list[str]) -> None:
        self.warnings = warnings
        self.dismissed: bool = not warnings
        self._rect: pygame.Rect | None = None
        self._font: pygame.font.Font | None = None
        self._hint_font: pygame.font.Font | None = None
        self._cached_size: tuple[int, int] = (0, 0)
        self._bg: pygame.Surface | None = None
        self._lines: list[pygame.Surface] = []
        self._hint_surf: pygame.Surface | None = None

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Dismiss the banner on click; return True if the click was consumed."""
        if self.dismissed or self._rect is None:
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self._rect.collidepoint(event.pos):
                self.dismissed = True
                return True
        return False

    def draw(self, surface: pygame.Surface) -> None:
        if self.dismissed or not self.warnings:
            return
        sw, sh = surface.get_size()
        if self._font is None or self._cached_size != (sw, sh):
            self._cached_size = (sw, sh)
            scale = min(sw / 1280, sh / 720)
            self._font = pygame.font.SysFont(UI_FONT_FAMILY, max(14, int(16 * scale)), bold=True)
            self._hint_font = pygame.font.SysFont(UI_FONT_FAMILY, max(11, int(12 * scale)))
            self._lines = [
                self._font.render(msg, True, (254, 243, 199)) for msg in self.warnings
            ]
            self._hint_surf = self._hint_font.render(
                "Click this banner to dismiss", True, (253, 224, 71)
            )
            pad_x = max(16, int(20 * scale))
            pad_y = max(10, int(12 * scale))
            w = max(
                max(line.get_width() for line in self._lines),
                self._hint_surf.get_width(),
            ) + pad_x * 2
            w = min(w, sw - 24)
            h = sum(line.get_height() for line in self._lines) + self._hint_surf.get_height() + pad_y * 2 + 6
            self._rect = pygame.Rect((sw - w) // 2, 12, w, h)
            self._bg = pygame.Surface((w, h), pygame.SRCALPHA)
            self._bg.fill((120, 32, 24, 230))
            pygame.draw.rect(
                self._bg, (248, 113, 113, 230), self._bg.get_rect(), width=2, border_radius=8
            )

        assert self._bg is not None and self._rect is not None and self._hint_surf is not None
        surface.blit(self._bg, self._rect.topleft)
        cy = self._rect.top + 10
        for line in self._lines:
            lx = self._rect.centerx - line.get_width() // 2
            surface.blit(line, (lx, cy))
            cy += line.get_height()
        hx = self._rect.centerx - self._hint_surf.get_width() // 2
        surface.blit(self._hint_surf, (hx, cy + 4))


# =====================================================================
# App
# =====================================================================

class App:
    """Top-level application: owns the display and screen manager."""

    def __init__(self) -> None:
        _enable_windows_dpi_awareness()
        _set_windows_app_user_model_id()
        pygame.init()
        _set_window_icon()

        self._settings: dict[str, object] = load_user_settings()
        self.screen = self._create_display_surface(bool(self._settings["fullscreen"]))
        pygame.display.set_caption(WINDOW_TITLE)
        pygame.mouse.set_visible(True)

        startup_warnings = _run_startup_self_check()
        logger.info("Display surface: %dx%d", self.screen.get_width(), self.screen.get_height())

        self.clock = pygame.time.Clock()
        self._perf_overlay = _PerfOverlay()
        self._warning_banner = _StartupWarningBanner(startup_warnings)
        self.running: bool = True
        self._volume_percent = int(self._settings["sfx_volume"])
        self._sound_manager = SoundManager(
            volume=self._volume_percent / 100.0,
            sfx_volume=int(self._settings["sfx_volume"]) / 100.0,
            music_volume=int(self._settings["music_volume"]) / 100.0,
            voice_volume=int(self._settings["voice_volume"]) / 100.0,
        )
        self._premove_enabled: bool = bool(self._settings["premove_enabled"])
        self._selected_opponent: dict[str, object] | None = None
        self._settings_return_screen = "dashboard"
        self._paused_game_screen: GameScreen | None = None
        self._sync_menu_music("dashboard")

        # screen registry — maps names to factory callables
        self._screen_factories: dict[str, callable] = {
            "dashboard": lambda: DashboardScreen(self.screen),
            "opponent_select": lambda: OpponentSelectScreen(self.screen),
            "game": lambda: self._build_game_screen(defer_greeting=True),
            "settings": lambda: SettingsScreen(
                self.screen,
                self._volume_percent,
                self._set_volume,
                self._settings_return_screen,
                premove_enabled=self._premove_enabled,
                on_premove_changed=self._set_premove_enabled,
                settings=self._settings,
                on_settings_changed=self._apply_user_settings,
                on_reset_defaults=self._reset_user_settings,
            ),
        }

        self._transition_surf: pygame.Surface | None = None
        self._transition_elapsed: float = 0.0
        self._transition_active: bool = False
        self._has_drawn_frame: bool = False

        self._current_screen = self._screen_factories["dashboard"]()
        # Pre-decode opponent & match-setup assets off the main thread while on the Dashboard
        OpponentSelectScreen.preload_assets()
        GameScreen.preload_assets()

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Run the fixed-FPS application loop until exit."""
        while self.running:
            frame_start = time.perf_counter()
            raw_dt = self.clock.tick(FPS) / 1000.0
            dt = min(raw_dt, 0.1)
            work_start = time.perf_counter()

            # collect events once per frame
            events = pygame.event.get()
            filtered_events: list[pygame.event.Event] = []
            for event in events:
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_F3:
                    self._perf_overlay.toggle()
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_F11:
                    self._toggle_fullscreen()
                    continue
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    if not self._current_screen.captures_escape():
                        self._navigate("dashboard")
                elif self._warning_banner.handle_event(event):
                    continue
                filtered_events.append(event)

            # delegate to current screen (hold clicks briefly during screen cross-fade,
            # while still forwarding window resize events so layout never goes stale)
            if self._transition_active:
                resize_events = [e for e in filtered_events if e.type == pygame.VIDEORESIZE]
                if resize_events:
                    self._current_screen.handle_events(resize_events)
                    self._transition_surf = None
            else:
                self._current_screen.handle_events(filtered_events)
            self._current_screen.update(dt)
            self._current_screen.draw()
            self._has_drawn_frame = True

            if self._transition_active:
                self._transition_elapsed += min(dt, 0.05)
                t = min(1.0, self._transition_elapsed / max(SCREEN_TRANSITION_DURATION, 1e-6))
                eased = 1.0 - (1.0 - t) ** 3
                if self._transition_surf is not None and eased < 0.999:
                    alpha = max(0, min(255, round(255 * (1.0 - eased))))
                    if alpha > 0:
                        self._transition_surf.set_alpha(alpha)
                        self.screen.blit(self._transition_surf, (0, 0))
                if t >= 1.0:
                    self._transition_active = False
                    self._current_screen.on_transition_complete()

            self._warning_banner.draw(self.screen)
            self._perf_overlay.draw(self.screen)

            # check for navigation request
            if not self._transition_active and self._current_screen.next_screen is not None:
                self._navigate(self._current_screen.next_screen)

            pygame.display.flip()
            now = time.perf_counter()
            self._perf_overlay.record(
                (now - frame_start) * 1000.0,
                cpu_ms=(now - work_start) * 1000.0,
            )
  
        self._shutdown()

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------

    def _navigate(self, target: str) -> None:
        """Switch to a different screen by name, or exit."""
        if target == "exit":
            self.running = False
            return

        if target == "game" and isinstance(
            self._current_screen, OpponentSelectScreen
        ):
            self._selected_opponent = self._current_screen.selected_opponent
        if target == "game" and self._selected_opponent is None:
            raise RuntimeError("Cannot open the game before selecting an opponent.")
        if target == "settings":
            self._settings_return_screen = (
                "game" if isinstance(self._current_screen, GameScreen) else "dashboard"
            )

        preserving_game = target == "settings" and isinstance(self._current_screen, GameScreen)
        restoring_game = (
            target == "game"
            and getattr(self, "_paused_game_screen", None) is not None
            and not isinstance(self._current_screen, OpponentSelectScreen)
        )

        # Snapshot outgoing screen for a smooth cross-fade into the incoming screen
        if self._has_drawn_frame:
            size = self.screen.get_size()
            if self._transition_surf is None or self._transition_surf.get_size() != size:
                try:
                    self._transition_surf = pygame.Surface(size).convert()
                except pygame.error:
                    self._transition_surf = pygame.Surface(size)
            self._transition_surf.set_alpha(255)
            self._transition_surf.blit(self.screen, (0, 0))
            self._transition_elapsed = 0.0
            self._transition_active = True
        else:
            self._transition_active = False

        if preserving_game:
            self._current_screen.next_screen = None
            self._paused_game_screen = self._current_screen
            self._sound_manager.stop_voice()
            resolved_target = "settings"
            self._current_screen = self._screen_factories["settings"]()
        elif restoring_game:
            paused = self._paused_game_screen
            self._paused_game_screen = None
            assert paused is not None
            self._current_screen.close()
            resolved_target = "game"
            if paused.screen.get_size() != self.screen.get_size() or paused.screen is not self.screen:
                snapshot = paused.detach_live_state()
                paused.close()
                rebuilt = self._build_game_screen(defer_greeting=True)
                rebuilt.restore_live_state(snapshot)
                rebuilt.apply_settings(self._settings)
                self._current_screen = rebuilt
            else:
                paused.apply_settings(self._settings)
                paused.next_screen = None
                self._current_screen = paused
        else:
            paused = getattr(self, "_paused_game_screen", None)
            if paused is not None:
                self._paused_game_screen = None
                paused.close()
            factory = self._screen_factories.get(target)
            self._current_screen.close()
            if factory is not None:
                resolved_target = target
                self._current_screen = factory()
            else:
                # unknown screen — fall back to dashboard
                resolved_target = "dashboard"
                self._current_screen = self._screen_factories["dashboard"]()

        if not self._transition_active and not restoring_game:
            self._current_screen.on_transition_complete()

        self._sync_menu_music(resolved_target)
        # Absorb screen construction time so the first cross-fade frame starts smoothly
        self.clock.tick()

    def _should_play_menu_music(self, screen_name: str) -> bool:
        """Menu music plays on main menu screens and stops for time-control/match."""
        if screen_name in ("dashboard", "opponent_select"):
            return True
        if screen_name == "settings":
            return self._settings_return_screen != "game"
        return False

    def _sync_menu_music(self, screen_name: str) -> None:
        """Start or fade out background menu music based on the active screen."""
        if self._should_play_menu_music(screen_name):
            self._sound_manager.start_music(fade_ms=600)
        else:
            self._sound_manager.stop_music(fade_ms=400)

    def _get_selected_opponent(self) -> dict[str, object]:
        if self._selected_opponent is None:
            raise RuntimeError("No opponent has been selected.")
        return self._selected_opponent

    def _create_display_surface(self, fullscreen: bool) -> pygame.Surface:
        """Create a fullscreen or windowed (1280x720) Pygame surface with safe fallbacks."""
        if fullscreen:
            try:
                return pygame.display.set_mode((0, 0), pygame.FULLSCREEN, vsync=1)
            except pygame.error:
                try:
                    return pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
                except pygame.error as exc:
                    logger.warning(
                        "Fullscreen mode unavailable (%s); falling back to 1280x720 window.",
                        exc,
                    )
        try:
            return pygame.display.set_mode((1280, 720), vsync=1)
        except pygame.error:
            return pygame.display.set_mode((1280, 720))

    def _build_game_screen(self, *, defer_greeting: bool = True) -> GameScreen:
        return GameScreen(
            self.screen,
            self._get_selected_opponent(),
            premove_enabled=self._premove_enabled,
            sound_manager=self._sound_manager,
            defer_greeting=defer_greeting,
            settings=self._settings,
            on_time_control_changed=self._on_time_control_changed,
        )

    def _rebuild_current_screen_for_display(self) -> None:
        """Recreate the active screen after a fullscreen/windowed resolution switch."""
        self._transition_active = False
        self._transition_surf = None
        cur = self._current_screen
        if isinstance(cur, GameScreen):
            snapshot = cur.detach_live_state()
            cur.close()
            rebuilt = self._build_game_screen(defer_greeting=True)
            rebuilt.restore_live_state(snapshot)
            rebuilt.apply_settings(self._settings)
            self._current_screen = rebuilt
        elif isinstance(cur, SettingsScreen):
            cur.close()
            self._current_screen = self._screen_factories["settings"]()
        elif isinstance(cur, OpponentSelectScreen):
            cur.close()
            self._current_screen = self._screen_factories["opponent_select"]()
        else:
            cur.close()
            self._current_screen = self._screen_factories["dashboard"]()

    def _toggle_fullscreen(self) -> None:
        updated = dict(self._settings)
        updated["fullscreen"] = not bool(self._settings["fullscreen"])
        self._apply_user_settings(updated)

    def _apply_user_settings(self, new_settings: dict[str, object]) -> None:
        """Apply updated user settings to audio, display mode, active match, and disk."""
        prev_fullscreen = bool(self._settings.get("fullscreen", True))
        normalized = normalize_user_settings(new_settings)
        self._settings = normalized
        self._volume_percent = int(normalized["sfx_volume"])
        self._premove_enabled = bool(normalized["premove_enabled"])
        self._sound_manager.set_sfx_volume(int(normalized["sfx_volume"]) / 100.0)
        self._sound_manager.set_music_volume(int(normalized["music_volume"]) / 100.0)
        self._sound_manager.set_voice_volume(int(normalized["voice_volume"]) / 100.0)
        save_user_settings(self._settings)

        want_fullscreen = bool(normalized["fullscreen"])
        if want_fullscreen != prev_fullscreen:
            prev_size = self.screen.get_size()
            self.screen = self._create_display_surface(want_fullscreen)
            pygame.display.set_caption(WINDOW_TITLE)
            _set_window_icon()
            if self.screen.get_size() != prev_size or self._current_screen.screen is not self.screen:
                self._rebuild_current_screen_for_display()
            return

        if isinstance(self._current_screen, GameScreen):
            self._current_screen.apply_settings(self._settings)

    def _reset_user_settings(self) -> dict[str, object]:
        """Restore default user preferences, apply immediately, and persist."""
        defaults = dict(DEFAULT_USER_SETTINGS)
        self._apply_user_settings(defaults)
        return dict(self._settings)

    def _on_time_control_changed(self, label: str) -> None:
        if self._settings.get("last_time_control") == label:
            return
        self._settings["last_time_control"] = label
        save_user_settings(self._settings)

    def _set_volume(self, volume: int) -> None:
        """Keep the settings value when the settings screen is reopened."""
        self._volume_percent = max(0, min(100, int(volume)))
        self._settings["sfx_volume"] = self._volume_percent
        self._sound_manager.set_sfx_volume(self._volume_percent / 100.0)

    def _set_premove_enabled(self, enabled: bool) -> None:
        """Keep the premove setting across screens and clear queued premoves if disabled."""
        self._premove_enabled = bool(enabled)
        self._settings["premove_enabled"] = self._premove_enabled
        if isinstance(self._current_screen, GameScreen):
            self._current_screen.set_premove_enabled(self._premove_enabled)

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def _shutdown(self) -> None:
        """Close the active (and any paused) screen, save settings, then quit."""
        paused = getattr(self, "_paused_game_screen", None)
        if paused is not None:
            self._paused_game_screen = None
            paused.close()
        self._current_screen.close()
        if hasattr(self, "_settings"):
            save_user_settings(self._settings)
        self._sound_manager.stop_music()
        pygame.quit()
        sys.exit()


# ── run ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if "--selfcheck" in sys.argv[1:]:
        raise SystemExit(run_selfcheck())
    if IS_FROZEN:
        try:
            App().run()
        except SystemExit:
            raise
        except Exception:
            logger.exception("Unhandled fatal error in Chess Ken %s", APP_VERSION)
            raise SystemExit(1)
    else:
        App().run()
  
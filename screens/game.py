"""Bot match setup and interactive game screen for Chess Ken."""

from collections import deque
from collections.abc import Callable
import ctypes
import datetime
import logging
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import threading

import chess
import chess.pgn
import numpy as np
import pygame

from bots.ken_bot import (
    BEST_MOVE_TOLERANCE_CP,
    BotWorker,
    KenBot,
    PlayerMoveEvaluation,
    fallback_heuristic_move,
    get_profile,
)
from chess_logic.chess_game import (
    ChessGame,
    GameOutcome,
    MatchClock,
    MoveInfo,
    TimeControlPreset,
    format_clock_seconds,
)
from others.config import (
    ASSETS_DIR,
    DEFAULT_USER_SETTINGS,
    MONO_FONT_FAMILY,
    OPENINGS_TSV_PATH,
    SYMBOL_FONT_FAMILY,
    UI_FONT_FAMILY,
    get_saved_games_dir,
    normalize_user_settings,
    sanitize_player_name,
)
from screens.base_screen import BaseScreen
from ui.animated_board import (
    AnimatedBoard,
    MAX_ANIMATION_DT,
    PREMOVE_ANIMATION_DURATION,
    _load_svg_at_size,
    ease_progress,
    get_bot_think_range,
)
from ui.button import Button
from ui.hamburger_menu import (
    ENDED_MATCH_ACTIONS,
    HamburgerMenu,
    MATCH_ACTIONS,
    SETUP_ACTIONS,
)
from ui.sound_manager import SoundManager
from ui.speech_bubble import (
    BUBBLE_APPEAR_DURATION,
    BUBBLE_AUDIO_TAIL_DELAY,
    BUBBLE_DISMISS_DURATION,
    BUBBLE_TEXT_CHANGE_DURATION,
    BUBBLE_TEXT_DELAY,
    BUBBLE_TEXT_DURATION,
    BUBBLE_VISIBLE_DURATION,
    BubblePhase,
    SETUP_BUBBLE_AUTO_DISMISS,
    SpeechBubbleController,
    SpeechLine,
    get_greeting_text,
    normalize_bot_id,
)


logger = logging.getLogger(__name__)

_NOTICE_DURATION = 2.5  # seconds a short sidebar notice stays visible
_LOW_TIME_WARN_THRESHOLD = 15.0  # play a soft tick each whole second at/below 15s
_ANALYSIS_EXPAND_DURATION = 0.34  # drawer glide open / close duration
_ANALYSIS_SCAN_DURATION = 0.52    # animated post-game scan sweep before reveal
_ANALYSIS_REVEAL_DURATION = 0.62  # staggered badge pop + rolling count cascade
PLAYER_USERNAME = "Player"
PLAYER_AVATAR_IMAGE = "focusken.png"

_STARTING_PIECE_COUNTS: tuple[tuple[chess.PieceType, str, int], ...] = (
    (chess.QUEEN, "Q", 1),
    (chess.ROOK, "R", 2),
    (chess.BISHOP, "B", 2),
    (chess.KNIGHT, "N", 2),
    (chess.PAWN, "P", 8),
)

_MOVE_QUALITY_META: tuple[tuple[str, str, tuple[int, int, int]], ...] = (
    ("PLAYER_BRILLIANT", "Brilliant", (36, 188, 158)),
    ("PLAYER_GREAT", "Great", (84, 152, 214)),
    ("PLAYER_BEST", "Best", (129, 182, 76)),
    ("PLAYER_GOOD", "Good", (136, 168, 118)),
    ("PLAYER_DUBIOUS", "Inaccuracy", (218, 162, 38)),
    ("PLAYER_MISTAKE", "Mistake", (224, 130, 46)),
    ("PLAYER_BLUNDER", "Blunder", (206, 64, 58)),
)
_MOVE_QUALITY_RIMS: dict[str, tuple[int, int, int]] = {
    "PLAYER_BRILLIANT": (90, 224, 198),
    "PLAYER_GREAT": (136, 190, 238),
    "PLAYER_BEST": (168, 214, 120),
    "PLAYER_GOOD": (172, 200, 156),
    "PLAYER_DUBIOUS": (242, 198, 96),
    "PLAYER_MISTAKE": (244, 168, 96),
    "PLAYER_BLUNDER": (234, 116, 110),
}
_MOVE_QUALITY_COLORS: dict[str, tuple[int, int, int]] = {
    key: color for key, _, color in _MOVE_QUALITY_META
}
_MOVE_QUALITY_EXPLICIT_EVENTS: frozenset[str] = frozenset(
    {
        "PLAYER_BRILLIANT",
        "PLAYER_GREAT",
        "PLAYER_DUBIOUS",
        "PLAYER_MISTAKE",
        "PLAYER_BLUNDER",
    }
)


def classify_summary_move(event: str | None, cp_loss: int) -> str:
    """Map a ``PlayerMoveEvaluation`` into a post-game move-review category.

    Preserves explicit judge accolades and errors verbatim (respecting the
    engine's win-probability gating) and splits remaining sound moves into
    ``PLAYER_BEST`` (within ``BEST_MOVE_TOLERANCE_CP``) or ``PLAYER_GOOD``.
    """
    if event in _MOVE_QUALITY_EXPLICIT_EVENTS:
        return str(event)
    if max(0, int(cp_loss)) <= BEST_MOVE_TOLERANCE_CP:
        return "PLAYER_BEST"
    return "PLAYER_GOOD"

_SHORTCUT_ITEMS: tuple[tuple[str, str], ...] = (
    ("Move piece", "Click / Drag"),
    ("Queue premove", "Move on bot turn"),
    ("Pick promotion (auto-queen on)", "Hold Alt"),
    ("Arrows & square highlights", "Right-drag"),
    ("Review previous / next move", "Left / Right"),
    ("Jump to start / live board", "Home / End"),
    ("Copy displayed FEN", "Ctrl + C"),
    ("Mute / unmute all audio", "M"),
    ("Toggle fullscreen", "F11"),
    ("Toggle performance HUD", "F3"),
    ("Cancel / close dialog", "Esc"),
    ("Show or hide this guide", "F1"),
)


def compute_captured_pieces(
    board: chess.Board,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(captured_by_white, captured_by_black)`` ordered Q, R, B, N, P.

    Counts compare the board against standard starting material and clamp each
    piece type at zero so promotions never yield negative capture counts.
    """
    by_white: list[str] = []
    by_black: list[str] = []
    for piece_type, letter, start_count in _STARTING_PIECE_COUNTS:
        missing_black = max(0, start_count - len(board.pieces(piece_type, chess.BLACK)))
        missing_white = max(0, start_count - len(board.pieces(piece_type, chess.WHITE)))
        if missing_black:
            by_white.extend([letter] * missing_black)
        if missing_white:
            by_black.extend([letter] * missing_white)
    return tuple(by_white), tuple(by_black)


def copy_text_to_clipboard(text: str) -> bool:
    """Copy UTF-8 text to the OS clipboard cleanly without flashing a console."""
    try:
        if hasattr(pygame, "scrap") and hasattr(pygame.scrap, "put_text"):
            pygame.scrap.put_text(text)
            return True
    except (pygame.error, RuntimeError):
        pass
    if sys.platform == "win32" and os.environ.get("SDL_VIDEODRIVER") != "dummy":
        try:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            subprocess.run(
                ["clip"],
                input=text.encode("utf-16-le"),
                check=True,
                timeout=2.0,
                creationflags=creationflags,
            )
            return True
        except (OSError, subprocess.SubprocessError):
            pass
    return False

# ── Chess.com-inspired warm charcoal & green palette ─────────────────
THEME_BG = (38, 36, 33)                 # #262421 main window canvas
THEME_SIDEBAR = (48, 46, 43)            # #302E2B warm dark charcoal sidebar
THEME_PANEL = (58, 56, 53)              # #3A3835 card / control surface
THEME_PANEL_ALT = (43, 41, 38)          # #2B2926 recessed / alternating row
THEME_SURFACE = (58, 56, 53)            # #3A3835 button base surface
THEME_SURFACE_HOVER = (69, 66, 64)      # #454240 button hover surface
THEME_POPOVER_BG = (42, 40, 37)         # #2A2825 expanded preset container
THEME_BORDER = (74, 71, 68)             # #4A4744 thin subtle border
THEME_POPOVER_BORDER = (84, 80, 76)     # #54504C popover outline
THEME_SHADOW = (20, 19, 17)             # subtle elevation shadow
THEME_TEXT = (242, 240, 236)            # #F2F0EC near-white primary text
THEME_MUTED = (168, 164, 158)           # #A8A49E secondary / section label text
THEME_BUBBLE = (255, 255, 255)          # #FFFFFF speech bubble
THEME_BUBBLE_BORDER = THEME_BUBBLE
THEME_BUBBLE_TEXT = (38, 36, 33)        # #262421 speech bubble text
THEME_GREEN = (129, 182, 76)            # #81B64C primary action / selected outline green
THEME_GREEN_DARK = (94, 143, 54)        # #5E8F36 gradient bottom / darker green edge
THEME_GREEN_HOVER_TOP = (145, 198, 88)  # #91C658 hover gradient top
THEME_GREEN_HOVER_BOT = (108, 160, 62)  # #6CA03E hover gradient bottom
THEME_SELECTED_FILL = (64, 62, 59)      # #403E3B selected preset fill
THEME_SELECTED_OUTLINE = THEME_GREEN    # #81B64C selected preset green outline
THEME_CLOCK_ACTIVE_BG = (238, 236, 232)
THEME_CLOCK_ACTIVE_TEXT = (38, 36, 33)
THEME_CLOCK_INACTIVE_BG = (43, 41, 38)
THEME_CLOCK_INACTIVE_TEXT = (168, 164, 158)
THEME_CLOCK_LOW_BG = (178, 58, 48)
THEME_CLOCK_LOW_TEXT = (255, 248, 246)

# Consistent 8 / 12 / 16 / 24 px spacing & corner radius scale
SPACE_XS = 8
SPACE_SM = 12
SPACE_MD = 16
SPACE_LG = 24
SPACE_XL = 32
RADIUS_SM = 8
RADIUS_MD = 10
RADIUS_BUBBLE = 12

SETUP_HEADER_FONT_SIZE = 26
SETUP_NAME_FONT_SIZE = 30
SETUP_ELO_FONT_SIZE = 16
SETUP_SECTION_FONT_SIZE = 16
SETUP_BUBBLE_FONT_SIZE = 18
SETUP_CHOICE_FONT_SIZE = 18
SETUP_PLAY_FONT_SIZE = 30
SETUP_MIN_HEADER_FONT_SIZE = 18
SETUP_MIN_NAME_FONT_SIZE = 20
SETUP_MIN_ELO_FONT_SIZE = 14
SETUP_MIN_SECTION_FONT_SIZE = 14
SETUP_MIN_BUBBLE_FONT_SIZE = 16
SETUP_MIN_CHOICE_FONT_SIZE = 16
SETUP_MIN_PLAY_FONT_SIZE = 22
SETUP_AVATAR_SIZE = 64
SETUP_BUTTON_HEIGHT = 52
SETUP_PLAY_BUTTON_HEIGHT = 58
SETUP_MIN_BUTTON_HEIGHT = 44
SETUP_MIN_PLAY_BUTTON_HEIGHT = 48
SETUP_BUBBLE_PADDING_X = SPACE_MD
SETUP_BUBBLE_PADDING_Y = SPACE_SM
SETUP_BUBBLE_TAIL_HALF_HEIGHT = SPACE_XS
SETUP_BUBBLE_TAIL_INSET = SPACE_XS // 4
SETUP_CHEVRON_RADIUS = 6
SETUP_MIN_CHEVRON_RADIUS = 5
SETUP_PROFILE_GAP = SPACE_MD
SETUP_MENU_BUBBLE_GAP = SPACE_XS
SETUP_SECTION_GAP = SPACE_LG
SETUP_LABEL_BUTTON_GAP = SPACE_XS
SETUP_PLAY_GAP = SPACE_XL
SETUP_BUTTON_GAP = SPACE_XS
SETUP_NAME_ELO_GAP = SPACE_XS

_BG = THEME_BG
_SIDEBAR = THEME_SIDEBAR
_PANEL = THEME_PANEL
_PANEL_ALT = THEME_PANEL_ALT
_BORDER = THEME_BORDER
_TEXT = THEME_TEXT
_BUBBLE_TEXT = THEME_BUBBLE_TEXT
_BUBBLE = THEME_BUBBLE
_MUTED = THEME_MUTED
_ACCENT = THEME_GREEN
_ACTIVE_PILL = (74, 104, 48)
_PILL_TEXT = (248, 250, 245)

# ── Warm Charcoal & Emerald Time Control design constants ────────────
# Derived directly from THEME_SIDEBAR (#302E2B) — zero blue-gray cast.
TC_BG_DEEP = THEME_SIDEBAR              # #302E2B existing sidebar warm charcoal
TC_TRIGGER_BG = (56, 54, 51)            # #383633 elevated warm charcoal control
TC_TRIGGER_HOVER = (65, 62, 58)         # #413E3A warm hover state
TC_TRIGGER_OPEN = (52, 50, 47)          # #34322F settled warm open state
TC_PANEL_BG = (41, 39, 37)              # #292725 unified expanded warm charcoal
TC_PANEL_TOP = (46, 44, 41)             # #2E2C29 subtle warm top sheen
TC_BTN_BG = (54, 52, 49)                # #363431 secondary warm charcoal button
TC_BTN_HOVER = (66, 63, 59)             # #423F3B refined warm hover surface
TC_ACCENT = (16, 185, 129)              # #10B981 primary emerald accent
TC_ACCENT_BRIGHT = (52, 211, 153)       # #34D399 crisp emerald highlight text
TC_SELECTED_ACCENT = (132, 204, 22)     # #84CC16 subtle lime-emerald harmony
TC_SELECTED_BG = (33, 59, 49)           # subtle emerald-tinted warm charcoal
TC_SELECTED_HOVER = (39, 71, 58)        # active hover warm emerald tint
TC_TEXT_PRIMARY = (245, 245, 244)       # #F5F5F4 warm crisp primary text
TC_TEXT_SECONDARY = (168, 162, 158)     # #A8A29E warm stone secondary text
TC_TEXT_SELECTED = (236, 253, 245)      # high-contrast mint-white active text
TC_BORDER_SUBTLE = (70, 67, 63)         # ~rgba(255, 255, 255, 0.10) on warm charcoal
TC_BTN_BORDER = (76, 73, 69)            # refined warm resting button border
TC_BTN_BORDER_HOVER = (102, 98, 93)     # refined warm hover button border
TC_TRIGGER_BORDER_IDLE = (78, 75, 71)   # warm neutral subtle trigger outline
TC_TRIGGER_SPECULAR = (74, 71, 67)      # warm top highlight (no cool tint)
TC_PANEL_SPECULAR = (68, 65, 61, 115)   # subtle warm panel top edge sheen
TC_DIVIDER_COLOR = (60, 58, 54)         # delicate warm section hairline
TC_CHIP_BG = (42, 40, 38)               # #2A2826 warm recessed icon chip
TC_CHIP_BORDER = (68, 65, 61)           # warm chip border
TC_PILL_BG = (32, 58, 48)               # emerald-tinted category pill fill
TC_PILL_BORDER = (44, 128, 96)          # emerald-tinted category pill border
TC_SHADOW_RGB = (16, 15, 13)            # warm charcoal shadow (never blue-black)
TC_STOPWATCH_ICON_FILE = "timecontrol.png"

# Consistent Time Control spacing & animation system
TC_SECTION_GAP = 26                     # profile -> TIME CONTROL heading (24-28px)
TC_HEADING_DROPDOWN_GAP = 10            # heading -> selected dropdown (10-12px)
TC_DROPDOWN_PANEL_GAP = 9               # dropdown -> options panel (8-10px)
TC_PANEL_PAD = 14                       # panel internal padding (12-14px)
TC_CATEGORY_GAP = 12                    # category separation (10-12px)
TC_CAT_LABEL_GAP = 6                    # category label -> button row
TC_BUTTON_GAP = 9                       # horizontal/vertical button gap (8-10px)
TC_BUTTON_HEIGHT = 38                   # equal height for No Timer & all presets
TC_PANEL_RADIUS = 12
TC_BTN_RADIUS = 9
TC_DROPDOWN_ANIM_DURATION = 0.24        # smooth 240ms expand/collapse
TC_SELECT_ANIM_SPEED = 10.0             # smooth ~220ms selection transition

# ── Chess.com-style Speech Bubble animation constants ────────────────
BUBBLE_ANIM_DURATION = BUBBLE_APPEAR_DURATION
BUBBLE_TEXT_SLIDE_PX = 7                # gentle upward text glide
BUBBLE_SCALE_START = 0.38               # emerges naturally from avatar tail tip


def _prefers_reduced_motion() -> bool:
    """Return True when OS or environment prefers reduced UI motion."""
    env_val = os.environ.get("CHESSIQ_REDUCED_MOTION", "").strip().lower()
    if env_val in ("1", "true", "yes", "on"):
        return True
    if env_val in ("0", "false", "no", "off"):
        return False
    if sys.platform == "win32":
        try:
            enabled = ctypes.c_int(1)
            # SPI_GETCLIENTAREAANIMATION = 0x1042
            ok = ctypes.windll.user32.SystemParametersInfoW(
                0x1042, 0, ctypes.byref(enabled), 0
            )
            if ok and enabled.value == 0:
                return True
        except Exception:
            pass
    return False


def _ease_out_back_soft(t: float) -> float:
    """Subtle spring-like ease-out curve (~3.5% settle, no cartoon bounce)."""
    x = max(0.0, min(1.0, t))
    c1 = 1.35
    c3 = c1 + 1.0
    xm = x - 1.0
    return 1.0 + c3 * xm * xm * xm + c1 * xm * xm


def _lerp_tc_rgb(
    a: tuple[int, int, int], b: tuple[int, int, int], t: float
) -> tuple[int, int, int]:
    t_c = max(0.0, min(1.0, t))
    return (
        int(a[0] + (b[0] - a[0]) * t_c),
        int(a[1] + (b[1] - a[1]) * t_c),
        int(a[2] + (b[2] - a[2]) * t_c),
    )


# ── Quiet walnut & soft sage Move Review palette (low-glare matte) ────
REV_OPENING_BG = (42, 40, 37)           # #2A2825 opening strip surface
REV_OPENING_BORDER = (56, 53, 49)       # #383531 soft whisper border
REV_ECO_TEXT = (148, 172, 126)          # #94AC7E soft sage ECO code
REV_OPENING_TEXT = (212, 207, 198)      # #D4CFC6 glare-free parchment title
REV_PANEL_BG = (39, 37, 34)             # #272522 move panel base
REV_ROW_ALT = (44, 42, 39)              # #2C2A27 gentle +5 zebra step
REV_ROW_HOVER = (55, 52, 48)            # #373430 borderless move hover pill
REV_SEL_BG = (62, 74, 54)               # #3E4A36 calm muted olive-sage active move
REV_SEL_BORDER = (106, 128, 88)         # #6A8058 soft sage hairline
REV_SEL_TEXT = (234, 236, 228)          # #EAECE4 calm active move text
REV_REVIEW_BG = (74, 66, 52)            # #4A4234 warm muted ochre-sand history review
REV_REVIEW_BORDER = (126, 112, 86)      # #7E7056 warm sand hairline
REV_REVIEW_TEXT = (236, 231, 220)       # #ECE7DC warm cream active review text
REV_DOCK_BG = (39, 37, 34)              # #272522 unified recessed nav dock
REV_BTN_BG = (49, 47, 43)               # #312F2B flush inner segment when enabled
REV_BTN_HOVER = (61, 58, 53)            # #3D3A35 soft hover lift
REV_BTN_PRESSED = (44, 42, 38)          # #2C2A26 calm pressed state
REV_BTN_DISABLED = (39, 37, 34)         # #272522 blends quietly into dock
REV_BTN_BORDER = (56, 53, 49)           # #383531 whisper dock border
REV_BTN_SPECULAR = (64, 61, 56)         # retained compatibility token
REV_PANEL_BORDER = (56, 53, 49)         # #383531 whisper panel outline
REV_TEXT_PRIMARY = (214, 209, 201)      # #D6D1C9 glare-free parchment notation
REV_TEXT_MUTED = (146, 141, 133)        # #928D85 warm stone move numbers
REV_ICON_ENABLED = (206, 201, 193)      # #CEC9C1 calm nav icon
REV_ICON_HOVER = (232, 228, 220)        # #E8E4DC lifted nav icon on hover
REV_ICON_DISABLED = (106, 101, 94)      # #6A655E quiet readable disabled icon
REV_SCROLL_THUMB = (78, 74, 68)         # subtle warm scrollbar thumb
REV_SCROLL_THUMB_HOVER = (106, 101, 93) # gentle scrollbar hover highlight
REV_STATUS_TEXT = (158, 153, 145)       # #9E9991 calm turn status footer
REV_STATUS_CHECK = (212, 140, 122)      # #D48C7A muted terracotta check status
REV_STATUS_ACCENT = (150, 178, 124)     # #96B27C muted sage notice/result status


_TC_FONT_PATH_CACHE: dict[str, str | None] = {}


def _load_tc_font(size: int, weight: str = "regular") -> pygame.font.Font:
    """Load Inter / Manrope / Noto Sans / Plus Jakarta Sans (with real-weight Segoe UI fallback)."""
    size = max(10, size)
    if weight not in _TC_FONT_PATH_CACHE:
        resolved: str | None = None
        if weight == "bold":
            for family in ("Inter", "Manrope", "Noto Sans", "Plus Jakarta Sans", "Segoe UI"):
                path = pygame.font.match_font(family, bold=True)
                if path:
                    resolved = path
                    break
        elif weight == "semibold":
            for family in (
                "Inter SemiBold",
                "Manrope SemiBold",
                "Noto Sans SemiBold",
                "Plus Jakarta Sans SemiBold",
                "Segoe UI Semibold",
                "Inter",
                "Manrope",
                "Noto Sans",
                "Plus Jakarta Sans",
                "Segoe UI",
            ):
                path = pygame.font.match_font(family)
                if path:
                    resolved = path
                    break
        else:
            for family in ("Inter", "Manrope", "Noto Sans", "Plus Jakarta Sans", "Segoe UI"):
                path = pygame.font.match_font(family)
                if path:
                    if path.lower().endswith("segoeuil.ttf"):
                        alt = Path(path).with_name("segoeui.ttf")
                        if alt.is_file():
                            path = str(alt)
                    resolved = path
                    break
        _TC_FONT_PATH_CACHE[weight] = resolved

    font_path = _TC_FONT_PATH_CACHE[weight]
    if font_path:
        return pygame.font.Font(font_path, size)
    return pygame.font.SysFont(UI_FONT_FAMILY, size, bold=(weight != "regular"))


# ── Modern Game Over Dialog design constants ─────────────────────────
DIALOG_MAX_WIDTH = 440
DIALOG_MIN_WIDTH = 270
DIALOG_CORNER_RADIUS = 16
DIALOG_PAD_X = 24
DIALOG_PAD_Y = 22
DIALOG_SECTION_GAP = 16
DIALOG_AVATAR_BASE = 80
DIALOG_AVATAR_MIN = 48
DIALOG_RESULT_ICON_BASE = 54
DIALOG_RESULT_ICON_MIN = 34
DIALOG_BUTTON_HEIGHT_BASE = 54
DIALOG_BUTTON_HEIGHT_MIN = 40
DIALOG_BUTTON_ICON_BASE = 22
DIALOG_BUTTON_GAP = 12
DIALOG_CLOSE_SIZE = 40
DIALOG_CLOSE_ICON_SIZE = 20
DIALOG_ENTRANCE_DURATION = 0.22
DIALOG_ENTRANCE_SLIDE_PX = 16
DIALOG_ENTRANCE_SCALE_START = 0.96
DIALOG_OVERLAY_ALPHA = 170  # ~67% dim for clear figure-ground separation

DIALOG_CARD_BG = (44, 42, 39)            # #2C2A27 elevated warm charcoal
DIALOG_CARD_BORDER = (80, 76, 71)        # #504C47 subtle card outline
DIALOG_SUBTITLE_COLOR = (218, 214, 208)  # high-contrast readable subtitle
DIALOG_META_COLOR = (158, 154, 148)      # subtle secondary stats
DIALOG_WIN_COLOR = THEME_GREEN           # #81B64C ChessIQ green
DIALOG_LOSS_COLOR = (232, 96, 92)        # soft red
DIALOG_DRAW_COLOR = (134, 166, 204)      # neutral blue-gray
DIALOG_CROWN_GOLD = (245, 198, 72)       # winner crown accent
DIALOG_LOSER_RING = (92, 88, 84)         # muted neutral ring
DIALOG_CLOSE_BG = (58, 55, 52)
DIALOG_CLOSE_HOVER = (78, 74, 70)
DIALOG_SECONDARY_BG = (60, 57, 54)
DIALOG_SECONDARY_HOVER = (78, 74, 70)
DIALOG_ROBOT_ACCENT = (52, 211, 153)     # emerald accent matching new_bot portrait
DIALOG_ROBOT_ICON_FILE = "new_bot.jpg"

# ── Chess.com-inspired Resign Confirmation Popover constants ─────────
RESIGN_CONFIRM_ANIM_DURATION = 0.16     # snappy 160ms fade + subtle float-up
RESIGN_CONFIRM_SLIDE_PX = 8
RESIGN_CONFIRM_SCALE_START = 0.96
RESIGN_CONFIRM_BG_TOP = (50, 48, 45)        # #32302D warm elevated charcoal
RESIGN_CONFIRM_BG_BOT = (40, 38, 36)        # #282624 warm deep charcoal
RESIGN_CONFIRM_BORDER = (80, 76, 72)        # #504C48 refined warm outline
RESIGN_CONFIRM_SPECULAR = (96, 91, 86, 130) # subtle top specular edge
RESIGN_CONFIRM_TEXT = (245, 245, 244)       # #F5F5F4 crisp title text
RESIGN_CANCEL_TOP = (72, 69, 65)            # #484541 neutral dark button
RESIGN_CANCEL_BOT = (58, 55, 52)            # #3A3734 subtle gradient bottom
RESIGN_CANCEL_HOVER_TOP = (86, 82, 78)
RESIGN_CANCEL_HOVER_BOT = (72, 69, 65)
RESIGN_CANCEL_BORDER = (94, 90, 85)
RESIGN_CANCEL_SHADOW = (26, 24, 23)
RESIGN_CANCEL_TEXT = (232, 229, 224)
RESIGN_DANGER_TOP = (236, 62, 52)           # #EC3E34 modern Chess.com crimson
RESIGN_DANGER_BOT = (206, 36, 28)           # #CE241C rich crimson bottom
RESIGN_DANGER_HOVER_TOP = (248, 76, 66)
RESIGN_DANGER_HOVER_BOT = (220, 44, 36)
RESIGN_DANGER_BORDER = (248, 108, 98)
RESIGN_DANGER_SHADOW = (128, 20, 16)
RESIGN_DANGER_TEXT = (255, 255, 255)


def format_endgame_dialog_text(
    outcome: GameOutcome,
    player_color: chess.Color,
    opponent_name: str,
) -> tuple[str, str, str]:
    """Return `(category, headline, subtitle)` from the human player's perspective.

    `category` is `'win'`, `'loss'`, or `'draw'`. Supports every termination
    produced by `ChessGame` and falls back gracefully on unknown reasons.
    """
    status = (outcome.status or "").strip().lower()
    if outcome.winner is None:
        category = "draw"
        headline = "Draw"
        draw_subtitles = {
            "stalemate": "Draw by stalemate",
            "draw_agreed": "Draw by agreement",
            "insufficient_material": "Draw by insufficient material",
            "threefold_repetition": "Draw by repetition",
            "fivefold_repetition": "Draw by repetition",
            "fifty_moves": "Draw by the 50-move rule",
            "seventyfive_moves": "Draw by the 75-move rule",
        }
        if status in draw_subtitles:
            subtitle = draw_subtitles[status]
        elif outcome.termination:
            subtitle = f"Draw by {outcome.termination.lower()}"
        else:
            subtitle = "Game ended in a draw"
        return category, headline, subtitle

    player_won = (outcome.winner == "white") == (player_color == chess.WHITE)
    category = "win" if player_won else "loss"
    headline = "You Won" if player_won else "You Lost"

    if status == "checkmate":
        subtitle = (
            "You won by checkmate" if player_won else f"{opponent_name} won by checkmate"
        )
    elif status == "resignation":
        subtitle = f"{opponent_name} resigned" if player_won else "You resigned"
    elif status == "timeout":
        subtitle = (
            f"{opponent_name} ran out of time" if player_won else "You ran out of time"
        )
    elif outcome.termination:
        winner_label = "You" if player_won else opponent_name
        subtitle = f"{winner_label} won by {outcome.termination.lower()}"
    else:
        subtitle = "You won the game" if player_won else f"{opponent_name} won the game"

    return category, headline, subtitle

# ── Structured time-control presets (No Timer + 9 timed presets) ─────
NO_TIMER_PRESET: TimeControlPreset | None = None

TIME_CONTROL_PRESETS: tuple[TimeControlPreset, ...] = (
    # Bullet
    TimeControlPreset("Bullet", 60, 0, "1 min"),
    TimeControlPreset("Bullet", 60, 1, "1 + 1"),
    TimeControlPreset("Bullet", 120, 1, "2 + 1"),
    # Blitz
    TimeControlPreset("Blitz", 180, 0, "3 min"),
    TimeControlPreset("Blitz", 180, 2, "3 + 2"),
    TimeControlPreset("Blitz", 300, 0, "5 min"),
    # Rapid
    TimeControlPreset("Rapid", 600, 0, "10 min"),
    TimeControlPreset("Rapid", 600, 5, "10 + 5"),
    TimeControlPreset("Rapid", 900, 10, "15 + 10"),
)

PRESET_BY_LABEL: dict[str, TimeControlPreset | None] = {
    "No Timer": None,
    **{preset.label: preset for preset in TIME_CONTROL_PRESETS},
}
DEFAULT_TIME_CONTROL_LABEL = "5 min"

TIME_CONTROL_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("BULLET", tuple(p.label for p in TIME_CONTROL_PRESETS if p.category == "Bullet")),
    ("BLITZ", tuple(p.label for p in TIME_CONTROL_PRESETS if p.category == "Blitz")),
    ("RAPID", tuple(p.label for p in TIME_CONTROL_PRESETS if p.category == "Rapid")),
)

TIME_CONTROL_PRESET_GROUPS: tuple[tuple[str, tuple[TimeControlPreset, ...]], ...] = (
    ("Bullet", tuple(p for p in TIME_CONTROL_PRESETS if p.category == "Bullet")),
    ("Blitz", tuple(p for p in TIME_CONTROL_PRESETS if p.category == "Blitz")),
    ("Rapid", tuple(p for p in TIME_CONTROL_PRESETS if p.category == "Rapid")),
)

_TIME_CONTROL_TO_GROUP: dict[str, str] = {
    preset.label: preset.category.upper() for preset in TIME_CONTROL_PRESETS
}


def resolve_time_control_preset(
    value: str | TimeControlPreset | None,
) -> TimeControlPreset | None:
    """Resolve a preset label or TimeControlPreset into a structured preset (None for No Timer)."""
    if value is None:
        return None
    if isinstance(value, TimeControlPreset):
        return None if value.base_seconds <= 0 else value
    return PRESET_BY_LABEL.get(value)


def get_time_control_category(value: str | TimeControlPreset | None) -> str:
    """Return the category key ('NO TIMER', 'BULLET', 'BLITZ', or 'RAPID') for a time control."""
    preset = resolve_time_control_preset(value)
    if preset is None:
        return "NO TIMER"
    return preset.category.upper()


def format_time_control_label(value: str | TimeControlPreset | None) -> str:
    """Format a selected time control for display in the selector bar."""
    preset = resolve_time_control_preset(value)
    if preset is None:
        return "No Timer"
    return preset.display_label


_PIECE_FIGURINES: dict[str, str] = {
    "K": "♔",
    "Q": "♕",
    "R": "♖",
    "B": "♗",
    "N": "♘",
}

_MAX_OPENING_SCAN_PLIES = 60

_FALLBACK_OPENING_LINES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("B00", "King's Pawn Game", ("e4",)),
    ("A40", "Queen's Pawn Game", ("d4",)),
    ("A10", "English Opening", ("c4",)),
    ("A04", "Zukertort Opening", ("Nf3",)),
    ("B20", "Sicilian Defense", ("e4", "c5")),
    ("B10", "Caro-Kann Defense", ("e4", "c6")),
    ("C00", "French Defense", ("e4", "e6")),
    ("C20", "King's Pawn Game", ("e4", "e5")),
    ("D06", "Queen's Gambit", ("d4", "d5", "c4")),
    ("E60", "King's Indian Defense", ("d4", "Nf6", "c4", "g6")),
)

_OPENING_EXACT_EPD_MAP: dict[str, tuple[str, str]] | None = None
_OPENING_NO_EP_EPD_MAP: dict[str, tuple[str, str]] | None = None


def _strip_ep_from_epd(epd: str) -> str:
    """Return the first 3 EPD fields (`board turn castling`) for ep-agnostic transpositions."""
    parts = epd.split(" ")
    return " ".join(parts[:3]) if len(parts) >= 3 else epd


def _get_opening_tables() -> tuple[dict[str, tuple[str, str]], dict[str, tuple[str, str]]]:
    """Lazily load the 3,880+ position ECO opening repertoire table (`epd -> (eco, name)`)."""
    global _OPENING_EXACT_EPD_MAP, _OPENING_NO_EP_EPD_MAP
    if _OPENING_EXACT_EPD_MAP is not None and _OPENING_NO_EP_EPD_MAP is not None:
        return _OPENING_EXACT_EPD_MAP, _OPENING_NO_EP_EPD_MAP

    exact_map: dict[str, tuple[str, str]] = {}
    no_ep_map: dict[str, tuple[str, str]] = {}

    if OPENINGS_TSV_PATH.is_file():
        with OPENINGS_TSV_PATH.open("r", encoding="utf-8") as fh:
            header_skipped = False
            for raw in fh:
                line = raw.rstrip("\r\n")
                if not line:
                    continue
                if not header_skipped:
                    header_skipped = True
                    if line.startswith("epd\t"):
                        continue
                cols = line.split("\t")
                if len(cols) < 3:
                    continue
                epd, eco, name = cols[0], cols[1], cols[2]
                entry = (eco, name)
                exact_map[epd] = entry
                no_ep_key = _strip_ep_from_epd(epd)
                if no_ep_key not in no_ep_map or epd.endswith(" -"):
                    no_ep_map[no_ep_key] = entry

    if not exact_map:
        for eco, name, moves in _FALLBACK_OPENING_LINES:
            board = chess.Board()
            for san in moves:
                board.push_san(san)
            epd = board.epd()
            exact_map[epd] = (eco, name)
            no_ep_map[_strip_ep_from_epd(epd)] = (eco, name)

    _OPENING_EXACT_EPD_MAP = exact_map
    _OPENING_NO_EP_EPD_MAP = no_ep_map
    return exact_map, no_ep_map


def identify_opening_with_eco(
    san_moves: list[str],
    initial_fen: str | None = None,
) -> tuple[str, str]:
    """Return `(eco_code, full_opening_name)` with full transposition awareness."""
    exact_map, no_ep_map = _get_opening_tables()
    is_standard_start = initial_fen is None or initial_fen == chess.STARTING_FEN

    try:
        board = chess.Board() if is_standard_start else chess.Board(initial_fen)
    except ValueError:
        return ("", "Custom Position")

    if not san_moves:
        if is_standard_start:
            return ("", "Starting Position")
        epd = board.epd()
        hit = exact_map.get(epd) or no_ep_map.get(_strip_ep_from_epd(epd))
        return hit if hit is not None else ("", "Custom Position")

    best_eco = ""
    best_name = "Custom Position"
    if not is_standard_start:
        start_epd = board.epd()
        start_hit = exact_map.get(start_epd) or no_ep_map.get(_strip_ep_from_epd(start_epd))
        if start_hit is not None:
            best_eco, best_name = start_hit

    for san in san_moves[:_MAX_OPENING_SCAN_PLIES]:
        try:
            board.push_san(san)
        except ValueError:
            cleaned = san.rstrip("+#!? ")
            try:
                board.push_san(cleaned)
            except ValueError:
                break
        epd = board.epd()
        hit = exact_map.get(epd)
        if hit is None:
            hit = no_ep_map.get(_strip_ep_from_epd(epd))
        if hit is not None:
            best_eco, best_name = hit

    return best_eco, best_name


def identify_opening(
    san_moves: list[str],
    initial_fen: str | None = None,
) -> str:
    """Identify the complete ECO repertoire opening name across any move order / transposition."""
    return identify_opening_with_eco(san_moves, initial_fen=initial_fen)[1]


def format_san_figurine(san: str) -> str:
    """Convert leading/promotion piece letters in SAN into chess figurine symbols."""
    if not san:
        return san
    if san[0] in _PIECE_FIGURINES:
        san = _PIECE_FIGURINES[san[0]] + san[1:]
    if "=" in san:
        head, tail = san.split("=", 1)
        if tail and tail[0] in _PIECE_FIGURINES:
            san = f"{head}={_PIECE_FIGURINES[tail[0]]}{tail[1:]}"
    return san


class GameScreen(BaseScreen):
    """Configure a bot match, then play it on an interactive board."""

    _asset_cache: dict[tuple[str, tuple[int, int]], pygame.Surface] = {}
    _raw_image_cache: dict[str, pygame.Surface] = {}
    _preprocessed_cache: dict[str, pygame.Surface] = {}
    _dialog_font_path_cache: dict[str, str | None] = {}
    _preload_started: bool = False
    _preload_lock = threading.Lock()

    @classmethod
    def _get_raw_image(cls, filename: str) -> pygame.Surface:
        """Return a decoded software Surface for *filename*, sharing OpponentSelect cache."""
        cached = cls._raw_image_cache.get(filename)
        if cached is not None:
            return cached
        try:
            from screens.opponent_select import OpponentSelectScreen

            opp_raw = OpponentSelectScreen._raw_avatar_cache.get(filename)
            if opp_raw is not None:
                cls._raw_image_cache[filename] = opp_raw
                return opp_raw
        except Exception:
            pass
        loaded = pygame.image.load(str(ASSETS_DIR / filename))
        cls._raw_image_cache[filename] = loaded
        return loaded

    @classmethod
    def _prepare_rapid_source(cls) -> pygame.Surface:
        """Crop and strip white background from rapid.png once (thread-safe software surface)."""
        key = "rapid_stripped"
        cached = cls._preprocessed_cache.get(key)
        if cached is not None:
            return cached
        loaded = cls._get_raw_image("rapid.png")
        w, h = loaded.get_size()
        side = min(w, h)
        crop = pygame.Rect((w - side) // 2, (h - side) // 2, side, side)
        surf = pygame.Surface((side, side), pygame.SRCALPHA)
        surf.blit(loaded, (0, 0), area=crop)
        cls._remove_edge_white_background(surf)
        cls._preprocessed_cache[key] = surf
        return surf

    @classmethod
    def _prepare_flag_source(cls) -> pygame.Surface:
        """Crop and strip white background from philippine.png once (thread-safe software surface)."""
        key = "philippine_stripped"
        cached = cls._preprocessed_cache.get(key)
        if cached is not None:
            return cached
        loaded = cls._get_raw_image("philippine.png")
        w, h = loaded.get_size()
        crop = pygame.Rect(0, round(h * 0.15), w, round(h * 0.70))
        surf = pygame.Surface(crop.size, pygame.SRCALPHA)
        surf.blit(loaded, (0, 0), area=crop)
        cls._remove_edge_white_background(surf)
        cls._preprocessed_cache[key] = surf
        return surf

    @classmethod
    def _prepare_stopwatch_source(cls) -> pygame.Surface | None:
        """Decode and strip white background from timecontrol.png once (thread-safe)."""
        key = "stopwatch_stripped"
        cached = cls._preprocessed_cache.get(key)
        if cached is not None:
            return cached
        icon_path = ASSETS_DIR / TC_STOPWATCH_ICON_FILE
        if not icon_path.is_file():
            return None
        loaded = cls._get_raw_image(TC_STOPWATCH_ICON_FILE)
        raw = pygame.Surface(loaded.get_size(), pygame.SRCALPHA)
        raw.blit(loaded, (0, 0))
        cls._strip_white_stopwatch_background(raw)
        bbox = raw.get_bounding_rect(min_alpha=12)
        if bbox.width > 0 and bbox.height > 0:
            raw = raw.subsurface(bbox).copy()
        cls._preprocessed_cache[key] = raw
        return raw

    @classmethod
    def preload_assets(cls) -> None:
        """Decode & preprocess heavy GameScreen assets off the main thread at startup."""
        with cls._preload_lock:
            if cls._preload_started:
                return
            cls._preload_started = True

        def _worker() -> None:
            asset_files = (
                "bullet.jpg",
                "blitz.webp",
                "rapid.png",
                "philippine.png",
                TC_STOPWATCH_ICON_FILE,
                "resign.png",
                "restart.jpg",
                "newgame",
                DIALOG_ROBOT_ICON_FILE,
                "sickken.png",
                "focusken.png",
                "conditionken.jpg",
            )
            for fname in asset_files:
                if fname in cls._raw_image_cache:
                    continue
                path = ASSETS_DIR / fname
                if path.is_file():
                    try:
                        cls._get_raw_image(fname)
                    except Exception:
                        pass
            for prep in (
                cls._prepare_rapid_source,
                cls._prepare_flag_source,
                cls._prepare_stopwatch_source,
            ):
                try:
                    prep()
                except Exception:
                    pass
            # Also warm SVG XML strings so board creation never touches disk
            try:
                from ui.animated_board import _PIECE_SVG_MAP, _SVG_XML_CACHE

                for svg_name in _PIECE_SVG_MAP.values():
                    svg_path = ASSETS_DIR / svg_name
                    key = str(svg_path)
                    if key not in _SVG_XML_CACHE and svg_path.is_file():
                        _SVG_XML_CACHE[key] = svg_path.read_text(encoding="utf-8")
            except Exception:
                pass

        threading.Thread(
            target=_worker, name="game-asset-preload", daemon=True
        ).start()

    def __init__(
        self,
        screen: pygame.Surface,
        opponent: dict[str, object],
        premove_enabled: bool = True,
        sound_manager: SoundManager | None = None,
        defer_greeting: bool = False,
        *,
        settings: dict[str, object] | None = None,
        on_time_control_changed: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(screen)
        self._scale = min(self.width / 1280, self.height / 720)
        self._layout_scale = max(self._scale, min(self.height / 720, 1.2))
        resolved_settings = normalize_user_settings(
            settings if settings is not None else DEFAULT_USER_SETTINGS
        )
        if settings is None:
            resolved_settings["premove_enabled"] = bool(premove_enabled)
        self._premove_enabled = bool(resolved_settings["premove_enabled"])
        self._player_name: str = sanitize_player_name(resolved_settings["player_name"])
        self._board_theme: str = str(resolved_settings["board_theme"])
        self._show_legal_moves: bool = bool(resolved_settings["show_legal_moves"])
        self._show_coordinates: bool = bool(resolved_settings["show_coordinates"])
        self._auto_queen: bool = bool(resolved_settings["auto_queen"])
        self._confirm_actions: bool = bool(resolved_settings["confirm_actions"])
        self._voice_mode: str = str(resolved_settings["voice_mode"])
        self._low_time_warning: bool = bool(resolved_settings["low_time_warning"])
        self._on_time_control_changed = on_time_control_changed
        self._sound_manager: SoundManager = (
            sound_manager if sound_manager is not None else SoundManager()
        )
        self._opponent_name = str(opponent["name"])
        self._bot_id = normalize_bot_id(self._opponent_name)
        self._opponent_elo = int(opponent["elo"])
        self._opponent_tagline = str(
            opponent.get("tagline") or get_greeting_text(self._bot_id)
        )
        self._selected_preset: TimeControlPreset | None = PRESET_BY_LABEL[
            DEFAULT_TIME_CONTROL_LABEL
        ]
        self._selected_time_control = DEFAULT_TIME_CONTROL_LABEL
        if settings is not None:
            saved_tc = str(resolved_settings.get("last_time_control", "")).strip()
            if saved_tc.lower() in ("no timer", "untimed", "none"):
                self._selected_preset = None
                self._selected_time_control = "No Timer"
            else:
                saved_preset = resolve_time_control_preset(saved_tc)
                if saved_preset is not None:
                    self._selected_preset = saved_preset
                    self._selected_time_control = saved_preset.label
        self._selected_side = "Random"
        self._game_started = False

        # ── match state (always backed by ChessGame, never demo replay) ─
        self._game: ChessGame = ChessGame()
        self._clock: MatchClock = MatchClock(self._selected_preset)
        self._resolved_side = "White"
        self._player_color: chess.Color = chess.WHITE
        self._bot: KenBot | None = None
        self._bot_worker: BotWorker | None = None
        # Incremented on restart / resign / draw so in-flight bot results are discarded.
        self._match_generation = 0
        # Generation of each outstanding bot request, in submission (FIFO) order.
        self._pending_requests: deque[int] = deque()
        self._bot_think_elapsed: float = 0.0
        self._bot_wait_remaining: float = 0.0
        self._ready_bot_move: tuple[chess.Move | None, bool] | None = None
        self._result_text: str | None = None
        self._notice_text: str | None = None
        self._notice_timer = 0.0
        self._fallback_notified: bool = False
        self._chat_text = self._opponent_tagline
        self._reduced_motion = _prefers_reduced_motion()
        self._last_bubble_msg = self._opponent_tagline
        self._bubble_text_anim_elapsed: float = BUBBLE_TEXT_CHANGE_DURATION
        self._speech = SpeechBubbleController(
            self._bot_id,
            reduced_motion=self._reduced_motion,
            is_audio_playing=self._sound_manager.is_voice_playing,
            play_audio=lambda line, bid: (
                self._sound_manager.play_voice(bid, line.id, explicit_audio=line.audio)
                if self._voice_mode == "voice_and_text"
                else False
            ),
            stop_audio=self._sound_manager.stop_voice,
        )
        # Defer greeting voice/bubble until after layout init (and screen transition when defer_greeting=True)
        self._defer_greeting: bool = bool(defer_greeting)
        self._setup_greeting_pending: bool = bool(defer_greeting)
        self._bubble_render_cache: dict[
            tuple[str, int, float],
            tuple[pygame.Surface, pygame.Surface, pygame.Rect, int, int, int],
        ] = {}
        self._bubble_work_canvas: pygame.Surface | None = None
        self._bubble_text_canvas: pygame.Surface | None = None
        self._tc_dropdown_canvas: pygame.Surface | None = None
        self._resign_btn_grad_cache: dict[
            tuple[int, int, tuple[int, int, int], tuple[int, int, int], int],
            pygame.Surface,
        ] = {}
        self._player_move_count: int = 0
        self._pending_player_eval_ctx: dict[str, object] | None = None
        self._pending_player_eval_result: PlayerMoveEvaluation | None = None
        self._pending_bot_move_speech: tuple[int, MoveInfo, int] | None = None
        self._pending_endgame_speech_event: str | None = None
        self._endgame_speech_fired: bool = False
        self._evaluated_plies: set[int] = set()
        self._ply_quality: dict[int, str] = {}
        self._move_quality_counts: dict[str, int] = {k: 0 for k, _, _ in _MOVE_QUALITY_META}
        self._last_low_time_sec: int | None = None
        self._captured_cache: tuple[str, tuple[str, ...], tuple[str, ...]] = ("", (), ())
        self._sidebar_show_summary: bool = False
        self._sidebar_show_pgn: bool = False
        self._can_show_analysis: bool = False
        self._analysis_state: str = "idle"  # "idle" | "analyzing" | "revealed"
        self._analysis_expand_t: float = 0.0
        self._analysis_scan_t: float = 0.0
        self._analysis_reveal_t: float = 0.0
        self._target_summary_h: int = 0
        self._summary_rect: pygame.Rect = pygame.Rect(0, 0, 0, 0)
        self._summary_hide_rect: pygame.Rect = pygame.Rect(0, 0, 0, 0)
        self._analyze_bar_rect: pygame.Rect = pygame.Rect(0, 0, 0, 0)
        self._pgn_bar_rect: pygame.Rect = pygame.Rect(0, 0, 0, 0)
        self._moves_list_h: int = 80
        self._sidebar_copy_timer: float = 0.0
        self._sidebar_save_timer: float = 0.0
        self._dialog_card_bg_cache: dict[tuple[int, int, int, str], pygame.Surface] = {}
        self._avatar_ring_cache: dict[tuple[int, tuple[int, int, int], int, bool], pygame.Surface] = {}
        self._quality_badge_cache: dict[tuple[str, int], pygame.Surface] = {}
        self._show_shortcuts_modal: bool = False
        self._shortcuts_card_rect: pygame.Rect = pygame.Rect(0, 0, 0, 0)
        self._shortcuts_close_rect: pygame.Rect = pygame.Rect(0, 0, 0, 0)
        self._current_eco = ""
        self._current_opening = "Starting Position"
        self._cached_material_diff: int = 0
        self._move_scroll_y = 0
        self._review_ply: int | None = None
        self._hovered_move_ply: int | None = None
        self._show_endgame_popup = False
        self._pending_endgame_popup = False
        self._popup_anim_elapsed: float = 0.0
        self._popup_card_surface: pygame.Surface | None = None
        self._popup_shadow_surface: pygame.Surface | None = None
        self._show_resign_confirm = False
        self._resign_confirm_anim: float = 0.0
        self._show_restart_confirm = False
        self._restart_confirm_anim: float = 0.0
        self._opponent_image: str = str(opponent["image"])
        self._san_surface_cache: dict[tuple[str, bool, str], pygame.Surface] = {}
        self._review_icon_cache: dict[tuple[str, int, tuple[int, int, int]], pygame.Surface] = {}
        self._ui_shape_cache: dict[
            tuple[
                int,
                int,
                int,
                tuple[int, int, int, int] | None,
                tuple[int, int, int, int] | None,
                int,
            ],
            pygame.Surface,
        ] = {}
        self._moves_layer: pygame.Surface | None = None
        self._scroll_fade_cache: dict[tuple[int, int, bool], pygame.Surface] = {}
        self._text_surface_cache: dict[
            tuple[int, str, tuple[int, int, int]], pygame.Surface
        ] = {}
        self._wrapped_lines_cache: dict[
            tuple[int, str, int, tuple[int, int, int]], list[pygame.Surface]
        ] = {}

        sidebar_width = min(
            max(1, int(430 * self._scale)),
            max(1, int(self.width * 0.45)),
        )
        self._sidebar_rect = pygame.Rect(
            self.width - sidebar_width, 0, sidebar_width, self.height
        )
        self._board_area = pygame.Rect(0, 0, self._sidebar_rect.left, self.height)
        self._board_surface = self.screen.subsurface(self._board_area)
        self._board = AnimatedBoard(
            self._board_area.width,
            self._board_area.height,
            self._scale,
            theme=self._board_theme,
            square_scale=0.102,
            show_legal_moves=self._show_legal_moves,
            show_coordinates=self._show_coordinates,
            auto_queen=self._auto_queen,
        )
        self._board.attach_game(self._game, flipped=False)
        # ── fonts ─────────────────────────────────────────────────────
        self._font_header = pygame.font.SysFont(
            UI_FONT_FAMILY, max(16, int(19 * self._scale)), bold=True
        )
        self._font_name = pygame.font.SysFont(
            UI_FONT_FAMILY, max(15, int(20 * self._scale)), bold=True
        )
        self._font_bar = pygame.font.SysFont(
            UI_FONT_FAMILY, max(14, int(16 * self._scale)), bold=True
        )
        self._font_elo = pygame.font.SysFont(
            UI_FONT_FAMILY, max(12, int(14 * self._scale)), bold=True
        )
        self._font_label = pygame.font.SysFont(
            UI_FONT_FAMILY, max(12, int(13 * self._scale)), bold=True
        )
        self._font_body = pygame.font.SysFont(
            UI_FONT_FAMILY, max(12, int(14 * self._scale))
        )
        self._font_small = pygame.font.SysFont(
            UI_FONT_FAMILY, max(11, int(12 * self._scale)), bold=True
        )
        self._font_opening = _load_tc_font(max(11, round(12.5 * self._scale)), "semibold")
        self._font_opening_compact = _load_tc_font(max(10, round(11 * self._scale)), "semibold")
        move_font_px = (
            11 if (self._sidebar_rect.width - max(SPACE_SM, int(18 * self._scale)) * 2) < 200
            else max(13, round(15 * self._scale))
        )
        move_num_px = 10 if move_font_px <= 11 else max(11, round(13 * self._scale))
        self._font_moves = _load_tc_font(move_font_px, "semibold")
        self._font_move_num = _load_tc_font(move_num_px, "regular")
        self._font_symbol = pygame.font.SysFont(
            SYMBOL_FONT_FAMILY, max(13, int(15 * self._scale))
        )
        self._font_choice = pygame.font.SysFont(
            UI_FONT_FAMILY, max(12, int(14 * self._scale)), bold=True
        )
        self._font_clock = pygame.font.SysFont(
            MONO_FONT_FAMILY, max(14, int(18 * self._scale)), bold=True
        )
        self._font_play = pygame.font.SysFont(
            UI_FONT_FAMILY, max(18, int(22 * self._scale)), bold=True
        )
        self._font_setup_header = pygame.font.SysFont(
            UI_FONT_FAMILY,
            max(SETUP_MIN_HEADER_FONT_SIZE, round(SETUP_HEADER_FONT_SIZE * self._scale)),
            bold=True,
        )
        self._font_setup_name = pygame.font.SysFont(
            UI_FONT_FAMILY,
            max(SETUP_MIN_NAME_FONT_SIZE, round(SETUP_NAME_FONT_SIZE * self._scale)),
            bold=True,
        )
        self._font_setup_elo = pygame.font.SysFont(
            UI_FONT_FAMILY,
            max(SETUP_MIN_ELO_FONT_SIZE, round(SETUP_ELO_FONT_SIZE * self._scale)),
            bold=True,
        )
        self._font_setup_label = pygame.font.SysFont(
            UI_FONT_FAMILY,
            max(
                SETUP_MIN_SECTION_FONT_SIZE,
                round(SETUP_SECTION_FONT_SIZE * self._scale),
            ),
            bold=True,
        )
        self._font_setup_bubble = _load_tc_font(
            max(
                SETUP_MIN_BUBBLE_FONT_SIZE,
                round(SETUP_BUBBLE_FONT_SIZE * self._scale),
            ),
            "regular",
        )
        self._font_setup_choice = pygame.font.SysFont(
            UI_FONT_FAMILY,
            max(
                SETUP_MIN_CHOICE_FONT_SIZE,
                round(SETUP_CHOICE_FONT_SIZE * self._scale),
            ),
            bold=True,
        )
        self._font_setup_play = pygame.font.SysFont(
            UI_FONT_FAMILY,
            max(SETUP_MIN_PLAY_FONT_SIZE, round(SETUP_PLAY_FONT_SIZE * self._scale)),
            bold=True,
        )

        # ── sidebar top box & avatars ─────────────────────────────────
        padding = max(SPACE_SM, int(18 * self._scale))
        content_left = self._sidebar_rect.left + padding
        content_width = self._sidebar_rect.width - padding * 2
        self._header_pos = (
            content_left,
            max(SPACE_SM, round(SPACE_MD * self._scale)),
        )
        self._header_setup_lines = self._get_wrapped_lines(
            "BOT MATCH SETUP",
            self._font_setup_header,
            THEME_TEXT,
            content_width,
        )
        self._header_play_surf = self._font_header.render(
            "Play Bots", True, THEME_TEXT
        )
        self._name_surface = self._font_setup_name.render(
            self._opponent_name, True, THEME_TEXT
        )
        self._elo_surface = self._font_setup_elo.render(
            f"ELO  {self._opponent_elo}", True, THEME_GREEN
        )
        self._avatar_size = max(40, round(SETUP_AVATAR_SIZE * self._scale))
        self._avatar = self._load_avatar(
            str(opponent["image"]), self._avatar_size
        )
        self._bar_avatar_size = max(28, int(38 * self._scale))
        self._bar_bot_avatar = self._load_avatar(
            str(opponent["image"]), self._bar_avatar_size
        )
        self._bar_player_avatar = self._load_avatar(
            PLAYER_AVATAR_IMAGE, self._bar_avatar_size
        )

        self._group_icon_size = max(14, int(18 * self._scale))
        self._group_icons = {
            "BULLET": self._load_group_icon("bullet.jpg", self._group_icon_size),
            "BLITZ": self._load_group_icon("blitz.webp", self._group_icon_size),
            "RAPID": self._load_group_icon("rapid.png", self._group_icon_size),
        }
        self._trigger_icon_size = max(18, round(23 * self._scale))
        self._trigger_icons = {
            "BULLET": self._load_group_icon("bullet.jpg", self._trigger_icon_size),
            "BLITZ": self._load_group_icon("blitz.webp", self._trigger_icon_size),
            "RAPID": self._load_group_icon("rapid.png", self._trigger_icon_size),
        }
        profile_top = (
            self._header_pos[1]
            + len(self._header_setup_lines) * self._font_setup_header.get_linesize()
            + max(SPACE_SM, round(SETUP_PROFILE_GAP * self._scale))
        )
        menu_bubble_gap = max(
            SPACE_XS, round(SETUP_MENU_BUBBLE_GAP * self._scale)
        )
        self._menu = HamburgerMenu(
            self.width,
            self.height,
            self._scale,
            actions=SETUP_ACTIONS,
            toggle_bottom_limit=profile_top - menu_bubble_gap,
        )
        avatar_top = max(
            profile_top,
            self._menu.toggle_rect.bottom + menu_bubble_gap,
        )
        self._avatar_rect = pygame.Rect(
            content_left,
            avatar_top,
            self._avatar_size,
            self._avatar_size,
        )
        bubble_gap = max(SPACE_XS, round(SPACE_SM * self._scale))
        bubble_width = max(
            1, content_width - self._avatar_size - bubble_gap
        )
        self._bubble_padding_x = max(
            SPACE_XS, round(SETUP_BUBBLE_PADDING_X * self._scale)
        )
        self._bubble_padding_y = max(
            SPACE_XS, round(SETUP_BUBBLE_PADDING_Y * self._scale)
        )
        self._tagline_rect = pygame.Rect(
            self._avatar_rect.right + bubble_gap,
            self._avatar_rect.top,
            bubble_width,
            1,
        )
        tagline_lines = self._get_wrapped_lines(
            self._opponent_tagline,
            self._font_setup_bubble,
            THEME_BUBBLE_TEXT,
            max(1, bubble_width - self._bubble_padding_x * 2),
        )
        self._tagline_rect.height = (
            max(1, len(tagline_lines)) * self._font_setup_bubble.get_linesize()
            + self._bubble_padding_y * 2
        )

        profile_bottom = max(self._avatar_rect.bottom, self._tagline_rect.bottom)
        name_gap = max(SPACE_XS, round(SETUP_PROFILE_GAP * self._scale))
        self._name_pos = (content_left, profile_bottom + name_gap)
        flag_width = max(16, round(26 * self._scale))
        flag_height = max(10, round(17 * self._scale))
        name_elo_gap = max(SPACE_XS, round(SETUP_NAME_ELO_GAP * self._scale))
        name_elo_width = (
            self._name_surface.get_width()
            + name_elo_gap
            + self._elo_surface.get_width()
            + name_elo_gap
            + flag_width
        )
        elo_y = self._name_pos[1]
        if name_elo_width > content_width:
            elo_y += self._font_setup_name.get_linesize() + name_elo_gap
            elo_x = content_left
        else:
            elo_x = content_left + self._name_surface.get_width() + name_elo_gap
        self._elo_pos = (elo_x, elo_y)
        self._flag_rect = pygame.Rect(0, 0, flag_width, flag_height)
        self._flag_rect.midleft = (
            self._elo_pos[0] + self._elo_surface.get_width() + name_elo_gap,
            self._elo_pos[1] + self._font_setup_elo.get_linesize() // 2,
        )
        self._profile_bottom = max(
            self._name_pos[1] + self._font_setup_name.get_linesize(),
            self._elo_pos[1] + self._font_setup_elo.get_linesize(),
            self._flag_rect.bottom,
        )
        self._flag_image = self._load_philippine_flag(
            (flag_width, flag_height)
        )
        bar_flag_w = max(18, int(24 * self._scale))
        bar_flag_h = max(12, int(16 * self._scale))
        self._bar_flag_image = self._load_philippine_flag((bar_flag_w, bar_flag_h))
        action_icon_size = max(16, int(19 * self._scale))
        self._action_icons: dict[str, pygame.Surface] = {
            "resign": self._load_action_icon("resign.png", action_icon_size, _TEXT),
            "newgame": self._load_action_icon("newgame", action_icon_size, _TEXT),
            "restart": self._load_action_icon("restart.jpg", action_icon_size, (255, 255, 255)),
        }
        self._bar_opp_label = self._font_bar.render(
            f"{self._opponent_name} ({self._opponent_elo})", True, THEME_TEXT
        )
        self._bar_player_label = self._font_bar.render(
            self._player_name, True, THEME_TEXT
        )

        # ── setup controls (Modern Dark-Emerald Time Control selector) ─
        self._time_dropdown_open = False
        self._time_dropdown_anim: float = 0.0
        tc_section_gap = max(18, round(TC_SECTION_GAP * self._scale))
        tc_heading_gap = max(8, round(TC_HEADING_DROPDOWN_GAP * self._scale))
        tc_panel_gap = max(6, round(TC_DROPDOWN_PANEL_GAP * self._scale))

        # Typography dedicated to Time Control (Manrope / Plus Jakarta Sans -> Segoe UI)
        self._font_tc_heading = _load_tc_font(
            max(11, round(13 * self._scale)), "bold"
        )
        trigger_font_px = (
            max(12, round(14 * self._scale))
            if content_width < 200
            else max(15, round(18 * self._scale))
        )
        self._font_tc_trigger = _load_tc_font(trigger_font_px, "bold")
        self._font_tc_trigger_cat = _load_tc_font(
            max(10, round(12 * self._scale)), "semibold"
        )
        self._font_tc_category = _load_tc_font(
            max(11, round(13 * self._scale)), "semibold"
        )

        self._no_timer_label_y = self._profile_bottom + tc_section_gap
        self._tc_heading_surf = self._build_tc_heading_surface()
        dropdown_h = max(
            SETUP_MIN_BUTTON_HEIGHT,
            round(SETUP_BUTTON_HEIGHT * self._scale),
        )
        dropdown_top = (
            self._no_timer_label_y
            + self._tc_heading_surf.get_height()
            + tc_heading_gap
        )
        self._time_dropdown_rect = pygame.Rect(
            content_left,
            dropdown_top,
            content_width,
            dropdown_h,
        )
        self._tc_panel_radius = max(8, round(TC_PANEL_RADIUS * self._scale))
        self._tc_btn_radius = max(7, round(TC_BTN_RADIUS * self._scale))
        self._btn_time_dropdown = Button(
            self._time_dropdown_rect,
            "",
            self._font_tc_trigger,
            color=TC_TRIGGER_BG,
            hover_color=TC_TRIGGER_HOVER,
            text_color=TC_TEXT_PRIMARY,
            border_radius=self._tc_panel_radius,
            border_color=TC_TRIGGER_BORDER_IDLE,
            border_width=1,
            accent_color=TC_ACCENT,
            press_feedback=True,
        )

        # Layout of grouped presets inside the expanded Time Control panel
        panel_top = self._time_dropdown_rect.bottom + tc_panel_gap
        bottom_margin = max(8, round(12 * self._scale))
        avail_panel_h = max(160, self.height - panel_top - bottom_margin)

        inner_pad = max(8, round(TC_PANEL_PAD * self._scale))
        button_gap = max(6, round(TC_BUTTON_GAP * self._scale))
        button_height = max(28, round(TC_BUTTON_HEIGHT * self._scale))
        cat_label_gap = max(4, round(TC_CAT_LABEL_GAP * self._scale))
        header_h = max(
            self._group_icon_size, self._font_tc_category.get_linesize()
        ) + cat_label_gap
        section_gap = max(7, round(TC_CATEGORY_GAP * self._scale))
        divider_space = max(10, round(14 * self._scale))
        inner_width = max(1, content_width - inner_pad * 2)

        # Choose crisp responsive option font so 3 columns fit whenever space permits
        choice_px = max(13, round(15 * self._scale))
        if inner_width < 230:
            choice_px = max(12, min(choice_px, 13))
        if inner_width < 160:
            choice_px = 11
        self._font_tc_choice = _load_tc_font(choice_px, "bold")
        max_preset_txt_w = max(
            self._font_tc_choice.size(preset.label)[0]
            for preset in TIME_CONTROL_PRESETS
        )
        min_choice_w = max_preset_txt_w + max(12, round(18 * self._scale))
        if min_choice_w * 3 + button_gap * 2 <= inner_width:
            time_column_count = 3
        elif min_choice_w * 2 + button_gap <= inner_width:
            time_column_count = 2
        else:
            time_column_count = 1

        # Compact vertical spacing proportionally only when viewport height is tight
        num_groups = len(TIME_CONTROL_PRESET_GROUPS)
        total_preset_rows = sum(
            (len(presets) + time_column_count - 1) // time_column_count
            for _, presets in TIME_CONTROL_PRESET_GROUPS
        )
        natural_h = (
            inner_pad * 2
            + button_height
            + divider_space
            + num_groups * header_h
            + total_preset_rows * button_height
            + (total_preset_rows - num_groups) * button_gap
            + (num_groups - 1) * section_gap
        )
        if natural_h > avail_panel_h:
            fit_ratio = avail_panel_h / max(1, natural_h)
            inner_pad = max(6, int(inner_pad * fit_ratio))
            button_gap = max(4, int(button_gap * fit_ratio))
            button_height = max(24, int(button_height * fit_ratio))
            cat_label_gap = max(3, int(cat_label_gap * fit_ratio))
            header_h = max(16, int(header_h * fit_ratio))
            section_gap = max(5, int(section_gap * fit_ratio))
            divider_space = max(6, int(divider_space * fit_ratio))

        inner_left = content_left + inner_pad
        inner_width = max(1, content_width - inner_pad * 2)
        choice_width = (
            inner_width - button_gap * (time_column_count - 1)
        ) // time_column_count
        # Center any rounding remainder (1-2px) evenly inside the panel
        grid_total_w = choice_width * time_column_count + button_gap * (time_column_count - 1)
        grid_left = inner_left + (inner_width - grid_total_w) // 2

        self._time_buttons: dict[str, Button] = {}
        self._time_btn_select_t: dict[str, float] = {}
        self._side_buttons: dict[str, Button] = {}

        cursor_y = panel_top + inner_pad
        no_timer_rect = pygame.Rect(
            grid_left,
            cursor_y,
            grid_total_w,
            button_height,
        )
        self._time_buttons["No Timer"] = self._make_choice_button(
            "No Timer", no_timer_rect
        )
        self._time_btn_select_t["No Timer"] = (
            1.0 if self._selected_time_control == "No Timer" else 0.0
        )
        self._tc_divider_y = no_timer_rect.bottom + divider_space // 2
        cursor_y = no_timer_rect.bottom + divider_space

        row_step = button_height + button_gap
        self._tc_header_row_h = header_h - cat_label_gap
        self._group_label_positions: dict[str, int] = {}
        for group_title, presets in TIME_CONTROL_PRESET_GROUPS:
            group_key = group_title.upper()
            self._group_label_positions[group_key] = cursor_y
            cursor_y += header_h
            num_rows = (len(presets) + time_column_count - 1) // time_column_count
            for index, preset in enumerate(presets):
                row = index // time_column_count
                column = index % time_column_count
                rect = pygame.Rect(
                    grid_left + column * (choice_width + button_gap),
                    cursor_y + row * row_step,
                    choice_width,
                    button_height,
                )
                self._time_buttons[preset.label] = self._make_choice_button(
                    preset.label, rect
                )
                self._time_btn_select_t[preset.label] = (
                    1.0 if self._selected_time_control == preset.label else 0.0
                )
            cursor_y += num_rows * row_step - button_gap + section_gap

        panel_height = (cursor_y - section_gap + inner_pad) - panel_top
        self._time_dropdown_panel_rect = pygame.Rect(
            content_left,
            panel_top,
            content_width,
            panel_height,
        )
        self._dropdown_inner_left = grid_left
        self._tc_grid_width = grid_total_w
        self._tc_panel_shadow, self._tc_panel_card = self._build_tc_panel_surfaces(
            self._time_dropdown_panel_rect.size, self._tc_panel_radius
        )
        self._tc_trigger_shadow, _ = self._build_tc_panel_surfaces(
            self._time_dropdown_rect.size, self._tc_panel_radius, shadow_pad=10
        )
        self._tc_check_icon = self._build_tc_check_icon(max(10, round(12 * self._scale)))
        self._tc_no_timer_icon_idle = self._build_tc_no_timer_icon(
            self._group_icon_size, TC_TEXT_SECONDARY
        )
        self._tc_no_timer_icon_active = self._build_tc_no_timer_icon(
            self._group_icon_size, TC_ACCENT
        )
        self._tc_trigger_no_timer_icon = self._build_tc_no_timer_icon(
            self._trigger_icon_size, TC_ACCENT_BRIGHT
        )

        # Side selection ("PLAY AS") and green PLAY button (no Standard/Rated/Daily)
        setup_content_gap = tc_section_gap
        side_btn_h = max(
            SETUP_MIN_BUTTON_HEIGHT,
            round(SETUP_BUTTON_HEIGHT * self._scale),
        )
        self._side_label_y = (
            self._time_dropdown_rect.bottom + setup_content_gap
        )
        side_y = (
            self._side_label_y
            + self._font_setup_label.get_linesize()
            + max(SPACE_XS, round(SETUP_LABEL_BUTTON_GAP * self._scale))
        )
        side_button_gap = max(
            SPACE_XS, round(SETUP_BUTTON_GAP * self._scale)
        )
        side_button_min_width = max(
            64, self._font_setup_choice.size("Random")[0] + SPACE_MD
        )
        side_is_stacked = content_width < (
            side_button_min_width * 3 + side_button_gap * 2
        )
        side_choice_w = (
            content_width
            if side_is_stacked
            else (content_width - side_button_gap * 2) // 3
        )
        for index, side in enumerate(("White", "Random", "Black")):
            row = index if side_is_stacked else 0
            column = 0 if side_is_stacked else index
            rect = pygame.Rect(
                content_left + column * (side_choice_w + side_button_gap),
                side_y + row * (side_btn_h + side_button_gap),
                side_choice_w,
                side_btn_h,
            )
            self._side_buttons[side] = self._make_choice_button(side, rect)

        side_bottom = max(
            button.base_rect.bottom for button in self._side_buttons.values()
        )
        play_h = max(
            SETUP_MIN_PLAY_BUTTON_HEIGHT,
            round(SETUP_PLAY_BUTTON_HEIGHT * self._scale),
        )
        play_y = side_bottom + max(
            SPACE_XL, round(SETUP_PLAY_GAP * self._scale)
        )
        play_rect = pygame.Rect(
            content_left,
            play_y,
            content_width,
            play_h,
        )
        self._btn_play = Button(
            play_rect,
            "PLAY",
            self._font_setup_play,
            color=THEME_GREEN,
            hover_color=THEME_GREEN_HOVER_TOP,
            text_color=(255, 255, 255),
            border_radius=max(8, int(RADIUS_MD * self._scale)),
            accent=True,
            gradient_colors=(THEME_GREEN, THEME_GREEN_DARK),
            hover_gradient_colors=(THEME_GREEN_HOVER_TOP, THEME_GREEN_HOVER_BOT),
            shadow_color=THEME_SHADOW,
            border_color=THEME_GREEN_DARK,
            border_width=1,
            accent_color=THEME_GREEN,
            press_feedback=True,
        )
        self._refresh_choice_styles()

        # ── gameplay sidebar layout ───────────────────────────────────
        thinking_pad_y = max(3, int(4 * self._scale))
        thinking_text_h = self._font_small.size("thinking...")[1]
        thinking_pill_h = thinking_text_h + thinking_pad_y * 2
        thinking_pill_gap = max(6, int(7 * self._scale))
        self._sidebar_thinking_top = self._avatar_rect.bottom + thinking_pill_gap
        self._sidebar_thinking_bottom = self._sidebar_thinking_top + thinking_pill_h

        opening_gap = max(8, int(10 * self._scale))
        profile_zone_bottom = max(
            self._sidebar_thinking_bottom,
            self._tagline_rect.bottom,
        )
        opening_top = max(
            int(150 * self._layout_scale),
            profile_zone_bottom + opening_gap,
        )
        opening_h = max(38, round(44 * self._scale))
        self._opening_rect = pygame.Rect(
            content_left, opening_top, content_width, opening_h
        )

        bottom_pad = max(12, int(SPACE_MD * self._scale))
        ctrl_h = max(38, int(46 * self._scale))
        ctrl_top = self.height - bottom_pad - ctrl_h
        footer_h = max(20, round(24 * self._scale))
        footer_top = ctrl_top - max(6, round(8 * self._scale)) - footer_h
        self._footer_rect = pygame.Rect(
            content_left, footer_top, content_width, footer_h
        )

        self._sb_content_left = content_left
        self._sb_content_width = content_width
        self._sb_footer_top = footer_top
        self._moves_pad_y = max(6, round(8 * self._scale))
        self._move_row_h = max(26, round(32 * self._scale))
        self._font_summary_hdr = _load_tc_font(max(11, round(12.5 * self._scale)), "semibold")
        self._font_summary_lbl = _load_tc_font(max(10, round(12 * self._scale)), "regular")
        self._font_summary_num = _load_tc_font(max(10, round(12 * self._scale)), "bold")
        self._font_pgn_btn = _load_tc_font(max(11, round(12.5 * self._scale)), "semibold")
        self._review_buttons: dict[str, Button] = {}
        self._btn_analyze = self._make_control_button(
            pygame.Rect(content_left, footer_top, max(40, content_width), 36),
            color=(122, 160, 90),
        )
        self._btn_sidebar_copy_pgn = self._make_control_button(
            pygame.Rect(content_left, footer_top, max(40, content_width // 2), 32),
            color=REV_BTN_BG,
        )
        self._btn_sidebar_save_pgn = self._make_control_button(
            pygame.Rect(content_left, footer_top, max(40, content_width // 2), 32),
            color=REV_BTN_BG,
        )
        self._sync_started_panel_layout(auto_scroll=False)

        # Lower control button (Resign / New Game when match ends)
        self._btn_resign = self._make_control_button(
            pygame.Rect(content_left, ctrl_top, content_width, ctrl_h)
        )

        # ── endgame popup modal (responsive layout) ───────────────────
        self._build_endgame_dialog_layout()
        self._build_resign_confirm_layout()
        self._build_restart_confirm_layout()

        # Trigger greeting only AFTER the entire screen & assets are ready
        # (when defer_greeting=True, App calls on_transition_complete() once fade-in finishes).
        if not self._defer_greeting and self._voice_mode != "off":
            self._speech.show_setup_greeting(fallback_text=self._opponent_tagline)

    def on_transition_complete(self) -> None:
        """Start setup greeting bubble & voice once the screen has smoothly faded into view."""
        if self._setup_greeting_pending and not self._game_started:
            self._setup_greeting_pending = False
            if self._voice_mode != "off":
                self._speech.show_setup_greeting(fallback_text=self._opponent_tagline)

    def apply_settings(self, settings: dict[str, object]) -> None:
        """Apply updated user settings immediately to this live or setup GameScreen."""
        normalized = normalize_user_settings(settings)
        new_name = sanitize_player_name(normalized["player_name"])
        if new_name != self._player_name:
            self._player_name = new_name
            self._bar_player_label = self._font_bar.render(
                self._player_name, True, THEME_TEXT
            )
        self._board_theme = str(normalized["board_theme"])
        self._board.set_theme(self._board_theme)
        self._show_legal_moves = bool(normalized["show_legal_moves"])
        self._board.set_show_legal_moves(self._show_legal_moves)
        self._show_coordinates = bool(normalized["show_coordinates"])
        self._board.set_show_coordinates(self._show_coordinates)
        self._auto_queen = bool(normalized["auto_queen"])
        self._board.set_auto_queen(self._auto_queen)
        self._confirm_actions = bool(normalized["confirm_actions"])
        if not self._confirm_actions:
            self._close_resign_confirm(immediate=True)
            self._close_restart_confirm(immediate=True)
        self._low_time_warning = bool(normalized["low_time_warning"])
        self.set_premove_enabled(bool(normalized["premove_enabled"]))

        new_voice_mode = str(normalized["voice_mode"])
        if new_voice_mode != self._voice_mode:
            self._voice_mode = new_voice_mode
            if new_voice_mode == "off":
                self._speech.dismiss_immediately()
                self._sound_manager.stop_voice()
                self._chat_text = ""
                self._last_bubble_msg = ""
            elif new_voice_mode == "text_only":
                self._sound_manager.stop_voice()

    def detach_live_state(self) -> dict[str, object]:
        """Extract match, clock, history, and running bot worker for a display resize."""
        state: dict[str, object] = {
            "game": self._game,
            "clock": self._clock,
            "game_started": self._game_started,
            "selected_side": self._selected_side,
            "resolved_side": self._resolved_side,
            "player_color": self._player_color,
            "selected_time_control": self._selected_time_control,
            "selected_preset": self._selected_preset,
            "bot": self._bot,
            "bot_worker": self._bot_worker,
            "match_generation": self._match_generation,
            "pending_requests": deque(self._pending_requests),
            "result_text": self._result_text,
            "show_endgame_popup": self._show_endgame_popup,
            "pending_endgame_popup": self._pending_endgame_popup,
            "endgame_speech_fired": self._endgame_speech_fired,
            "player_move_count": self._player_move_count,
            "evaluated_plies": set(self._evaluated_plies),
            "ply_quality": dict(self._ply_quality),
            "move_quality_counts": dict(self._move_quality_counts),
            "analysis_state": self._analysis_state,
            "analysis_expand_t": self._analysis_expand_t,
            "analysis_scan_t": self._analysis_scan_t,
            "analysis_reveal_t": self._analysis_reveal_t,
            "review_ply": self._review_ply,
            "last_low_time_sec": self._last_low_time_sec,
            "premove_queue": list(self._board._premove_queue),
            "flipped": self._board._flipped,
        }
        # Hand off ownership of the worker so close() on the old instance keeps it alive
        self._bot = None
        self._bot_worker = None
        self._pending_requests.clear()
        return state

    def restore_live_state(self, state: dict[str, object]) -> None:
        """Restore detached match state onto a freshly scaled GameScreen instance."""
        self._setup_greeting_pending = False
        self._game = state["game"]  # type: ignore[assignment]
        self._clock = state["clock"]  # type: ignore[assignment]
        self._game_started = bool(state["game_started"])
        self._selected_side = str(state["selected_side"])
        self._resolved_side = str(state["resolved_side"])
        self._player_color = state["player_color"]  # type: ignore[assignment]
        self._selected_time_control = str(state["selected_time_control"])
        self._selected_preset = state["selected_preset"]  # type: ignore[assignment]
        self._bot = state["bot"]  # type: ignore[assignment]
        self._bot_worker = state["bot_worker"]  # type: ignore[assignment]
        self._match_generation = int(state["match_generation"])
        self._pending_requests = deque(state["pending_requests"])  # type: ignore[arg-type]
        self._result_text = state["result_text"]  # type: ignore[assignment]
        self._show_endgame_popup = bool(state["show_endgame_popup"])
        self._pending_endgame_popup = bool(state["pending_endgame_popup"])
        self._endgame_speech_fired = bool(state["endgame_speech_fired"])
        self._player_move_count = int(state["player_move_count"])
        self._evaluated_plies = set(state["evaluated_plies"])  # type: ignore[arg-type]
        self._ply_quality = dict(state.get("ply_quality", {}))  # type: ignore[arg-type]
        self._move_quality_counts = dict(state["move_quality_counts"])  # type: ignore[arg-type]
        self._analysis_state = str(state.get("analysis_state", "idle"))
        self._analysis_expand_t = float(state.get("analysis_expand_t", 0.0))
        self._analysis_scan_t = float(state.get("analysis_scan_t", 0.0))
        self._analysis_reveal_t = float(state.get("analysis_reveal_t", 0.0))
        self._last_low_time_sec = state["last_low_time_sec"]  # type: ignore[assignment]
        self._board.attach_game(self._game, flipped=bool(state["flipped"]))
        self._board._premove_queue = list(state["premove_queue"])  # type: ignore[arg-type]
        if self._game_started:
            self._menu.set_actions(
                ENDED_MATCH_ACTIONS if self._game.is_game_over else MATCH_ACTIONS
            )
        else:
            self._menu.set_actions(SETUP_ACTIONS)
        self._refresh_choice_styles()
        self._sync_started_panel_layout(auto_scroll=True)
        self._sync_move_state(auto_scroll=True)
        saved_review = state["review_ply"]
        if saved_review is not None:
            self.set_review_ply(int(saved_review), play_sound=False)
        if self._show_endgame_popup:
            self._build_endgame_dialog_layout()
            self._popup_anim_elapsed = DIALOG_ENTRANCE_DURATION

    @classmethod
    def _load_avatar(cls, filename: str, size: int) -> pygame.Surface:
        cache_key = (f"avatar:{filename}", (size, size))
        if cache_key in cls._asset_cache:
            return cls._asset_cache[cache_key]

        raw = cls._get_raw_image(filename)
        image = raw.convert_alpha() if pygame.display.get_surface() is not None else raw.copy()
        width, height = image.get_size()
        scale = max(size / width, size / height)
        image = pygame.transform.smoothscale(
            image, (round(width * scale), round(height * scale))
        )
        crop = pygame.Rect(0, 0, size, size)
        crop.center = image.get_rect().center
        avatar = image.subsurface(crop).copy()
        mask = pygame.Surface((size, size), pygame.SRCALPHA)
        pygame.draw.circle(mask, (255, 255, 255, 255), (size // 2, size // 2), size // 2)
        avatar.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        if pygame.display.get_surface() is not None:
            try:
                avatar = avatar.convert_alpha()
            except pygame.error:
                pass
        cls._asset_cache[cache_key] = avatar
        return avatar

    @classmethod
    def _load_group_icon(cls, filename: str, size: int) -> pygame.Surface:
        cache_key = (filename, (size, size))
        if cache_key in cls._asset_cache:
            return cls._asset_cache[cache_key]

        if filename == "rapid.png":
            pre = cls._prepare_rapid_source()
            image = pre.convert_alpha() if pygame.display.get_surface() is not None else pre.copy()
        else:
            raw = cls._get_raw_image(filename)
            image = raw.convert_alpha() if pygame.display.get_surface() is not None else raw.copy()
            width, height = image.get_size()
            if filename == "bullet.jpg":
                work_side = max(128, size * 6)
                if width > work_side or height > work_side:
                    scale = work_side / max(width, height)
                    image = pygame.transform.smoothscale(
                        image,
                        (max(1, round(width * scale)), max(1, round(height * scale))),
                    )
                corner_r, corner_g, corner_b, _ = image.get_at((0, 0))
                if min(corner_r, corner_g, corner_b) > 120:
                    cls._remove_checkerboard_background(image)
                else:
                    cls._remove_dark_background(image)

        bounds = image.get_bounding_rect(min_alpha=24)
        if bounds.width > 0 and bounds.height > 0:
            image = image.subsurface(bounds).copy()

        bw, bh = image.get_size()
        fit_scale = min(size / max(1, bw), size / max(1, bh))
        scaled_w = max(1, min(size, round(bw * fit_scale)))
        scaled_h = max(1, min(size, round(bh * fit_scale)))
        scaled_img = pygame.transform.smoothscale(image, (scaled_w, scaled_h))

        icon = pygame.Surface((size, size), pygame.SRCALPHA)
        icon.blit(scaled_img, scaled_img.get_rect(center=(size // 2, size // 2)))
        if pygame.display.get_surface() is not None:
            try:
                icon = icon.convert_alpha()
            except pygame.error:
                pass
        cls._asset_cache[cache_key] = icon
        return icon

    @classmethod
    def _load_action_icon(
        cls,
        filename: str,
        size: int,
        tint_color: tuple[int, int, int] = _TEXT,
    ) -> pygame.Surface:
        """Load a dark-on-white action icon asset, strip white background, tint, and cache."""
        cache_key = (f"{filename}:{tint_color}", (size, size))
        if cache_key in cls._asset_cache:
            return cls._asset_cache[cache_key]

        raw = cls._get_raw_image(filename)
        image = raw.convert_alpha() if pygame.display.get_surface() is not None else raw.copy()
        rgb = pygame.surfarray.array3d(image).astype(np.float32)
        src_alpha = pygame.surfarray.array_alpha(image).astype(np.float32)

        lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        glyph_alpha = np.clip((245.0 - lum) * (255.0 / 210.0), 0.0, 255.0)
        glyph_alpha = np.where(lum >= 242.0, 0.0, glyph_alpha)
        final_alpha = np.clip(glyph_alpha * (src_alpha / 255.0), 0.0, 255.0).astype(
            np.uint8
        )

        tinted = pygame.Surface(image.get_size(), pygame.SRCALPHA)
        t_rgb = pygame.surfarray.pixels3d(tinted)
        t_rgb[:, :, 0] = tint_color[0]
        t_rgb[:, :, 1] = tint_color[1]
        t_rgb[:, :, 2] = tint_color[2]
        del t_rgb
        t_alpha = pygame.surfarray.pixels_alpha(tinted)
        t_alpha[:, :] = final_alpha
        del t_alpha

        bounds = tinted.get_bounding_rect(min_alpha=20)
        if bounds.width > 0 and bounds.height > 0:
            tinted = tinted.subsurface(bounds).copy()

        bw, bh = tinted.get_size()
        fit_scale = min(size / max(1, bw), size / max(1, bh))
        scaled_w = max(1, min(size, round(bw * fit_scale)))
        scaled_h = max(1, min(size, round(bh * fit_scale)))
        scaled_img = pygame.transform.smoothscale(tinted, (scaled_w, scaled_h))

        icon = pygame.Surface((size, size), pygame.SRCALPHA)
        icon.blit(scaled_img, scaled_img.get_rect(center=(size // 2, size // 2)))
        if pygame.display.get_surface() is not None:
            try:
                icon = icon.convert_alpha()
            except pygame.error:
                pass
        cls._asset_cache[cache_key] = icon
        return icon

    @classmethod
    def _load_philippine_flag(
        cls, size: tuple[int, int]
    ) -> pygame.Surface:
        cache_key = ("philippine.png", size)
        if cache_key in cls._asset_cache:
            return cls._asset_cache[cache_key]

        pre = cls._prepare_flag_source()
        image = pre.convert_alpha() if pygame.display.get_surface() is not None else pre
        flag = pygame.transform.smoothscale(image, size)
        if pygame.display.get_surface() is not None:
            try:
                flag = flag.convert_alpha()
            except pygame.error:
                pass
        cls._asset_cache[cache_key] = flag
        return flag

    @staticmethod
    def _remove_dark_background(image: pygame.Surface) -> None:
        rgb = pygame.surfarray.array3d(image)
        alpha = pygame.surfarray.pixels_alpha(image)
        dark_mask = np.max(rgb, axis=2) < 32
        alpha[dark_mask] = 0
        del alpha

    @staticmethod
    def _remove_checkerboard_background(image: pygame.Surface) -> None:
        """Extract the warm gold bullet glyph while removing the checkerboard and dark border."""
        rgb = pygame.surfarray.array3d(image).astype(np.int16)
        warmth = rgb[:, :, 0] - rgb[:, :, 2]
        alpha_vals = np.clip(((warmth - 35) * 2.2).astype(np.int16), 0, 255)
        alpha_vals = np.where((warmth <= 35) | (rgb[:, :, 0] < 100), 0, alpha_vals)
        alpha = pygame.surfarray.pixels_alpha(image)
        alpha[:, :] = alpha_vals.astype(np.uint8)
        del alpha

    @staticmethod
    def _remove_edge_white_background(image: pygame.Surface) -> None:
        rgb = pygame.surfarray.array3d(image)
        white = np.min(rgb, axis=2) >= 250  # shape (w, h)
        if not np.any(white):
            return
        w, h = white.shape
        w_bytes = white.tobytes()  # C-order: idx = x * h + y
        visited = bytearray(w * h)
        pending: deque[int] = deque()

        for x in range(w):
            for y in (0, h - 1):
                idx = x * h + y
                if w_bytes[idx] and not visited[idx]:
                    visited[idx] = 1
                    pending.append(idx)
        for y in range(1, h - 1):
            for x in (0, w - 1):
                idx = x * h + y
                if w_bytes[idx] and not visited[idx]:
                    visited[idx] = 1
                    pending.append(idx)

        while pending:
            idx = pending.popleft()
            x, y = divmod(idx, h)
            if x > 0:
                n = idx - h
                if w_bytes[n] and not visited[n]:
                    visited[n] = 1
                    pending.append(n)
            if x + 1 < w:
                n = idx + h
                if w_bytes[n] and not visited[n]:
                    visited[n] = 1
                    pending.append(n)
            if y > 0:
                n = idx - 1
                if w_bytes[n] and not visited[n]:
                    visited[n] = 1
                    pending.append(n)
            if y + 1 < h:
                n = idx + 1
                if w_bytes[n] and not visited[n]:
                    visited[n] = 1
                    pending.append(n)

        mask = np.frombuffer(visited, dtype=np.uint8).reshape((w, h)).astype(bool)
        alpha = pygame.surfarray.pixels_alpha(image)
        alpha[mask] = 0
        del alpha

    @property
    def selected_time_control(self) -> TimeControlPreset | None:
        """Return the selected structured TimeControlPreset, or None for No Timer."""
        return self._selected_preset

    @property
    def match_clock(self) -> MatchClock:
        """Return the active MatchClock instance for the match."""
        return self._clock

    def select_time_control(self, value: str | TimeControlPreset | None) -> None:
        """Set the active time control from a preset object, label string, or None."""
        preset = resolve_time_control_preset(value)
        self._selected_preset = preset
        self._selected_time_control = "No Timer" if preset is None else preset.label
        self._refresh_choice_styles()
        if self._on_time_control_changed is not None:
            self._on_time_control_changed(self._selected_time_control)

    def _get_cached_text(
        self,
        font: pygame.font.Font,
        text: str,
        color: tuple[int, int, int],
    ) -> pygame.Surface:
        """Return a cached rendered text surface for (font, text, color)."""
        key = (id(font), text, color)
        surf = self._text_surface_cache.get(key)
        if surf is None:
            surf = font.render(text, True, color)
            self._text_surface_cache[key] = surf
        return surf

    def _make_choice_button(self, label: str, rect: pygame.Rect) -> Button:
        return Button(
            rect,
            label,
            self._font_setup_choice,
            color=THEME_SURFACE,
            hover_color=THEME_SURFACE_HOVER,
            text_color=THEME_TEXT,
            border_radius=max(6, int(RADIUS_SM * self._scale)),
            border_color=THEME_BORDER,
            border_width=1,
            accent_color=THEME_GREEN,
            press_feedback=True,
        )

    def _make_control_button(
        self, rect: pygame.Rect, color: tuple[int, int, int] = THEME_SURFACE
    ) -> Button:
        return Button(
            rect,
            "",
            self._font_choice,
            color=color,
            hover_color=THEME_SURFACE_HOVER,
            text_color=THEME_TEXT,
            border_radius=max(6, int(RADIUS_SM * self._scale)),
            border_color=THEME_BORDER,
            border_width=1,
            accent_color=THEME_GREEN,
            press_feedback=True,
        )

    def _refresh_choice_styles(self) -> None:
        for value, button in self._time_buttons.items():
            selected = value == self._selected_time_control
            button.color = TC_SELECTED_BG if selected else TC_BTN_BG
            button.hover_color = TC_SELECTED_HOVER if selected else TC_BTN_HOVER
            button.text_color = TC_TEXT_SELECTED if selected else TC_TEXT_PRIMARY
            button.border_color = TC_ACCENT if selected else TC_BTN_BORDER
            button.border_width = max(2, round(2 * self._scale)) if selected else 1
            button.accent = selected
            button._accent_color = TC_ACCENT
        for value, button in self._side_buttons.items():
            selected = value == self._selected_side
            button.color = THEME_SELECTED_FILL if selected else THEME_SURFACE
            button.hover_color = THEME_SURFACE_HOVER
            button.text_color = THEME_TEXT if selected else THEME_MUTED
            button.border_color = (
                THEME_SELECTED_OUTLINE if selected else THEME_BORDER
            )
            button.border_width = max(2, int(2 * self._scale)) if selected else 1
            button.accent = selected

    def handle_events(self, events: list[pygame.event.Event]) -> None:
        for event in events:
            if event.type == pygame.KEYDOWN and event.key == pygame.K_F1:
                self._show_shortcuts_modal = not self._show_shortcuts_modal
                if self._show_shortcuts_modal:
                    self._menu.is_open = False
                    self._menu._open_anim = 0.0
                    self._board.cancel_drag()
                    self._board.cancel_annotation_drag()
                continue

            if self._show_shortcuts_modal:
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    self._show_shortcuts_modal = False
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 3):
                    if (
                        self._shortcuts_close_rect.collidepoint(event.pos)
                        or not self._shortcuts_card_rect.collidepoint(event.pos)
                    ):
                        self._show_shortcuts_modal = False
                continue

            if (
                event.type == pygame.KEYDOWN
                and event.key == pygame.K_c
                and bool(event.mod & pygame.KMOD_CTRL)
            ):
                fen = self.current_viewed_fen()
                copied = copy_text_to_clipboard(fen)
                self._show_notice("FEN copied" if copied else "Clipboard unavailable")
                continue

            if event.type == pygame.KEYDOWN and event.key == pygame.K_m:
                muted = self._sound_manager.toggle_mute()
                self._show_notice("Sound muted" if muted else "Sound unmuted")
                continue

            # When the Game Over modal is open (and menu closed), route clicks inside
            # the modal directly to the dialog so narrow-window close buttons stay usable.
            if (
                self._game_started
                and self._show_endgame_popup
                and not self._menu.is_open
                and not self._show_restart_confirm
            ):
                if event.type == pygame.KEYDOWN or (
                    hasattr(event, "pos")
                    and (
                        self._popup_rect.collidepoint(event.pos)
                        or self._popup_overlay_rect.collidepoint(event.pos)
                    )
                ):
                    self._handle_match_event(event)
                    continue

            menu_was_open = self._menu.is_open
            action = self._menu.handle_event(event)
            if action is not None:
                self._handle_menu_action(action)
                continue
            if self._menu.is_open:
                if self._show_resign_confirm:
                    self._close_resign_confirm()
                if self._show_restart_confirm:
                    self._close_restart_confirm()
            if menu_was_open or self._menu.is_open:
                self._board.cancel_annotation_drag()
                continue

            if self._show_restart_confirm:
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self._close_restart_confirm()
                    continue
                if self._btn_restart_cancel.handle_event(event):
                    self._close_restart_confirm()
                    continue
                if self._btn_restart_confirm.handle_event(event):
                    self._confirm_restart()
                    continue
                if event.type == pygame.MOUSEMOTION:
                    continue
                if event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 3):
                    if not self._restart_confirm_rect.collidepoint(event.pos):
                        self._close_restart_confirm()
                    continue
                if event.type == pygame.MOUSEBUTTONUP:
                    continue

            if self._game_started:
                self._handle_match_event(event)
                continue

            if (
                event.type == pygame.KEYDOWN
                and event.key == pygame.K_ESCAPE
                and self._time_dropdown_open
            ):
                self._time_dropdown_open = False
                continue

            if self._btn_time_dropdown.handle_event(event):
                self._time_dropdown_open = not self._time_dropdown_open
                continue

            if self._time_dropdown_open:
                selected_any = False
                for value, button in self._time_buttons.items():
                    if button.handle_event(event):
                        self.select_time_control(value)
                        self._time_dropdown_open = False
                        selected_any = True
                        break
                if selected_any:
                    continue
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if not self._time_dropdown_panel_rect.collidepoint(event.pos):
                        self._time_dropdown_open = False
                    continue
                if (
                    event.type == pygame.MOUSEMOTION
                    and self._time_dropdown_panel_rect.collidepoint(event.pos)
                ):
                    continue

            for value, button in self._side_buttons.items():
                if button.handle_event(event):
                    self._selected_side = value
                    self._refresh_choice_styles()
                    if value in ("White", "Black"):
                        self._board.set_flipped(value == "Black")
                    break

            if self._btn_play.handle_event(event):
                self._start_match()

    def update(self, dt: float) -> None:
        self._menu.update(dt)
        if self._notice_timer > 0:
            self._notice_timer = max(0.0, self._notice_timer - dt)
        if self._sidebar_copy_timer > 0.0:
            self._sidebar_copy_timer = max(0.0, self._sidebar_copy_timer - dt)
        if self._sidebar_save_timer > 0.0:
            self._sidebar_save_timer = max(0.0, self._sidebar_save_timer - dt)

        # Speech bubble state machine (appear -> 5s hold / audio finish -> roll left -> hidden)
        clamped_dt = min(max(0.0, dt), MAX_ANIMATION_DT)
        if self._game_started and self._chat_text and self._chat_text != self._last_bubble_msg:
            # Support dynamic direct _chat_text updates cleanly through the speech controller API
            self._last_bubble_msg = self._chat_text
            self._speech.show_custom_text(
                self._chat_text,
                auto_dismiss=True,
                visible_duration=BUBBLE_VISIBLE_DURATION,
            )
            self._bubble_text_anim_elapsed = (
                BUBBLE_TEXT_CHANGE_DURATION if self._reduced_motion else 0.0
            )
        self._speech.update(clamped_dt)
        if self._speech.is_visible:
            self._chat_text = self._speech.text
            self._last_bubble_msg = self._speech.text
        else:
            self._chat_text = ""
            self._last_bubble_msg = ""

        if self._reduced_motion:
            self._bubble_text_anim_elapsed = BUBBLE_TEXT_CHANGE_DURATION
        elif self._bubble_text_anim_elapsed < BUBBLE_TEXT_CHANGE_DURATION:
            self._bubble_text_anim_elapsed = min(
                BUBBLE_TEXT_CHANGE_DURATION,
                self._bubble_text_anim_elapsed + clamped_dt,
            )

        for button in (
            self._btn_restart_cancel,
            self._btn_restart_confirm,
        ):
            button.update(dt)
        if self._show_restart_confirm:
            if self._reduced_motion:
                self._restart_confirm_anim = 1.0
            elif self._restart_confirm_anim < 1.0:
                step = clamped_dt / max(0.01, RESIGN_CONFIRM_ANIM_DURATION)
                self._restart_confirm_anim = min(1.0, self._restart_confirm_anim + step)
        elif self._restart_confirm_anim > 0.0:
            if self._reduced_motion:
                self._restart_confirm_anim = 0.0
            else:
                step = clamped_dt / max(0.01, RESIGN_CONFIRM_ANIM_DURATION)
                self._restart_confirm_anim = max(0.0, self._restart_confirm_anim - step)

        if self._game_started:
            for button in (
                self._btn_resign,
                self._btn_resign_cancel,
                self._btn_resign_confirm,
                self._btn_popup_rematch,
                self._btn_popup_bots,
                self._btn_popup_close,
                self._btn_analyze,
                self._btn_sidebar_copy_pgn,
                self._btn_sidebar_save_pgn,
                *self._review_buttons.values(),
            ):
                button.update(dt)
            if self._show_resign_confirm:
                if self._reduced_motion:
                    self._resign_confirm_anim = 1.0
                elif self._resign_confirm_anim < 1.0:
                    step = clamped_dt / max(0.01, RESIGN_CONFIRM_ANIM_DURATION)
                    self._resign_confirm_anim = min(1.0, self._resign_confirm_anim + step)
            elif self._resign_confirm_anim > 0.0:
                if self._reduced_motion:
                    self._resign_confirm_anim = 0.0
                else:
                    step = clamped_dt / max(0.01, RESIGN_CONFIRM_ANIM_DURATION)
                    self._resign_confirm_anim = max(0.0, self._resign_confirm_anim - step)
            self._board.update(dt)
            self._flush_pending_bot_move_speech()
            self._try_execute_premove()
            if self._pending_endgame_popup and not self._board.is_animating:
                self._pending_endgame_popup = False
                self._open_endgame_popup()
            if self._game is not None and self._game.is_game_over:
                self._poll_player_eval_results()
                self._update_analysis_animation(clamped_dt)
            if self._show_endgame_popup and self._popup_anim_elapsed < DIALOG_ENTRANCE_DURATION:
                clamped_dt = min(max(0.0, dt), MAX_ANIMATION_DT)
                self._popup_anim_elapsed = min(
                    DIALOG_ENTRANCE_DURATION, self._popup_anim_elapsed + clamped_dt
                )
            self._update_clock(dt)
            self._update_bot(dt)
        else:
            clamped_dt = min(max(0.0, dt), MAX_ANIMATION_DT)
            dd_step = clamped_dt / max(0.01, TC_DROPDOWN_ANIM_DURATION)
            if self._time_dropdown_open:
                self._time_dropdown_anim = min(1.0, self._time_dropdown_anim + dd_step)
            else:
                self._time_dropdown_anim = max(0.0, self._time_dropdown_anim - dd_step)
            sel_step = 1.0 - math.exp(-TC_SELECT_ANIM_SPEED * clamped_dt)
            for value in self._time_buttons:
                target = 1.0 if value == self._selected_time_control else 0.0
                cur = self._time_btn_select_t.get(value, target)
                nxt = cur + (target - cur) * sel_step
                self._time_btn_select_t[value] = target if abs(target - nxt) < 1e-4 else nxt
            self._btn_time_dropdown.update(dt)
            self._btn_play.update(dt)
            for button in (*self._time_buttons.values(), *self._side_buttons.values()):
                button.update(dt)

    def _update_clock(self, dt: float) -> None:
        """Advance the active side's clock and trigger timeout if a flag falls."""
        if self._game is None:
            return
        if self._game.is_game_over:
            self._clock.pause()
            return
        if not self._clock.is_timed:
            return
        flagged = self._clock.tick(dt, self._game.turn_color)
        if flagged is not None:
            self._game.timeout(flagged)
            self._sound_manager.play("game_end")
            self._invalidate_pending_search()
            self._refresh_result()
            return
        if self._low_time_warning and self._game.turn_color == self._player_color:
            rem = self._clock.remaining(self._player_color)
            if 0.0 < rem <= _LOW_TIME_WARN_THRESHOLD:
                whole = math.ceil(rem)
                if self._last_low_time_sec is not None and whole < self._last_low_time_sec:
                    self._sound_manager.play_low_time_tick()
                self._last_low_time_sec = whole
            elif rem > _LOW_TIME_WARN_THRESHOLD:
                self._last_low_time_sec = int(_LOW_TIME_WARN_THRESHOLD) + 1

    def captures_escape(self) -> bool:
        """Esc cancels open dropdowns, premoves, promotion selector, annotations, or modals."""
        if self._show_shortcuts_modal:
            return True
        if not self._game_started:
            return self._time_dropdown_open or self._show_restart_confirm
        return (
            self._board.promotion_pending
            or self._show_resign_confirm
            or self._show_restart_confirm
            or self._show_endgame_popup
            or self.is_reviewing
            or self._board.has_premoves
            or self._board.premove_selected is not None
            or self._board.is_annotating
            or self._board.has_annotations
        )

    def close(self) -> None:
        """Stop voice audio, dismiss bubble, clear premoves/annotations, and stop bot worker."""
        self._setup_greeting_pending = False
        self._board.clear_premove()
        self._board.clear_annotations()
        self._speech.dismiss_immediately()
        self._sound_manager.stop_voice()
        if self._bot_worker is not None:
            try:
                self._bot_worker.stop(wait=False)
            except TypeError:
                self._bot_worker.stop()
        self._bot_worker = None
        self._bot = None
        self._pending_requests.clear()
        self._pending_player_eval_ctx = None
        self._pending_player_eval_result = None
        self._pending_bot_move_speech = None
        self._pending_endgame_speech_event = None
        self._endgame_speech_fired = False

    # ------------------------------------------------------------------
    # Match lifecycle
    # ------------------------------------------------------------------

    def _start_match(self) -> None:
        """Resolve the side, create the game and bot worker, and begin play."""
        self._time_dropdown_open = False
        self._time_dropdown_anim = 0.0
        self._game_started = True
        side = self._selected_side
        if side == "Random":
            side = random.choice(("White", "Black"))
        self._resolved_side = side
        self._player_color = chess.WHITE if side == "White" else chess.BLACK
        self._game = ChessGame()
        self._ensure_bot_worker()
        self._begin_new_game()

    def _ensure_bot_worker(self) -> None:
        if self._bot_worker is None:
            self._bot = KenBot(self._opponent_name)
            self._bot_worker = BotWorker(self._bot)

    def _begin_new_game(self) -> None:
        """Reset to the starting position with the current match settings."""
        assert self._game is not None
        self._invalidate_pending_search()
        self._game.reset()
        self._selected_preset = resolve_time_control_preset(
            self._selected_time_control
        )
        self._clock = MatchClock(self._selected_preset)
        self._board.attach_game(self._game, flipped=self._player_color == chess.BLACK)
        self._result_text = None
        self._show_endgame_popup = False
        self._pending_endgame_popup = False
        self._popup_anim_elapsed = 0.0
        self._show_resign_confirm = False
        self._resign_confirm_anim = 0.0
        self._show_restart_confirm = False
        self._restart_confirm_anim = 0.0
        self._notice_text = None
        self._notice_timer = 0.0
        self._fallback_notified = False
        self._setup_greeting_pending = False
        self._speech.reset_for_match()
        self._chat_text = ""
        self._last_bubble_msg = ""
        self._player_move_count = 0
        self._pending_player_eval_ctx = None
        self._pending_player_eval_result = None
        self._pending_bot_move_speech = None
        self._pending_endgame_speech_event = None
        self._endgame_speech_fired = False
        self._evaluated_plies.clear()
        self._ply_quality.clear()
        self._move_quality_counts = {k: 0 for k, _, _ in _MOVE_QUALITY_META}
        self._analysis_state = "idle"
        self._analysis_expand_t = 0.0
        self._analysis_scan_t = 0.0
        self._analysis_reveal_t = 0.0
        self._sidebar_copy_timer = 0.0
        self._sidebar_save_timer = 0.0
        self._captured_cache = ("", (), ())
        self._last_low_time_sec = (
            math.ceil(self._selected_preset.base_seconds)
            if self._selected_preset is not None and self._selected_preset.base_seconds > 0
            else None
        )
        self._review_ply = None
        self._hovered_move_ply = None
        self._menu.set_actions(MATCH_ACTIONS)
        self._sync_started_panel_layout(auto_scroll=True)
        self._sync_move_state(auto_scroll=True)
        self._sound_manager.play("game_start")
        if self._player_color == chess.WHITE:
            self._request_idle_player_pre_eval()

    def _invalidate_pending_search(self) -> None:
        """Mark any in-flight bot search as stale; its result will be discarded."""
        self._match_generation += 1
        self._bot_think_elapsed = 0.0
        self._bot_wait_remaining = 0.0
        self._ready_bot_move = None

    @property
    def _is_game_active(self) -> bool:
        return self._game_started and self._game is not None and not self._game.is_game_over

    @property
    def _bot_thinking(self) -> bool:
        return self._is_game_active and (
            self._match_generation in self._pending_requests
            or self._ready_bot_move is not None
        )

    def _show_notice(self, text: str) -> None:
        self._notice_text = text
        self._notice_timer = _NOTICE_DURATION

    def _sync_move_state(self, auto_scroll: bool = False) -> None:
        """Refresh opening banner, cached material diff, and move-list scroll bounds.

        Called after every played move, so right-click board annotations are
        cleared here (Chess.com behaviour: arrows vanish once a move is made).
        """
        self._board.clear_annotations()
        if self._game is None:
            self._current_eco = ""
            self._current_opening = "Starting Position"
            self._cached_material_diff = 0
            self._move_scroll_y = 0
            return
        self._current_eco, self._current_opening = identify_opening_with_eco(
            self._game.san_moves, self._game.initial_fen
        )
        self._cached_material_diff = self._game.material_diff()
        max_scroll = self._max_move_scroll()
        if auto_scroll:
            self._move_scroll_y = max_scroll
        else:
            self._move_scroll_y = max(0, min(self._move_scroll_y, max_scroll))

    @property
    def analysis_state(self) -> str:
        """Current post-game move review state: 'idle', 'analyzing', or 'revealed'."""
        return self._analysis_state

    def start_analysis(self) -> None:
        """Open the post-game Move review panel with slide, scan, and stagger animations."""
        if not (self._game_started and self._game is not None and self._game.is_game_over):
            return
        if not self._can_show_analysis:
            return
        self._show_endgame_popup = False
        if self._reduced_motion:
            self._analysis_state = "revealed"
            self._analysis_expand_t = 1.0
            self._analysis_scan_t = 1.0
            self._analysis_reveal_t = 1.0
        else:
            self._analysis_state = "analyzing"
            self._analysis_scan_t = 0.0
            self._analysis_reveal_t = 0.0
        self._sync_started_panel_layout(
            auto_scroll=(self._move_scroll_y >= max(0, self._max_move_scroll() - 4))
        )

    def hide_analysis(self) -> None:
        """Collapse the post-game Move review panel smoothly back to the Analyze trigger."""
        self._analysis_state = "idle"
        self._analysis_scan_t = 0.0
        self._analysis_reveal_t = 0.0
        if self._reduced_motion:
            self._analysis_expand_t = 0.0
            self._sync_started_panel_layout(auto_scroll=False)

    def _update_analysis_animation(self, dt: float) -> None:
        """Advance smooth drawer glide, scanning progress sweep, and staggered row cascade."""
        if dt <= 0.0:
            return
        prev_expand = self._analysis_expand_t
        was_at_bottom = self._move_scroll_y >= max(0, self._max_move_scroll() - 4)
        if self._analysis_state == "idle":
            if self._analysis_expand_t > 0.0:
                self._analysis_expand_t = max(
                    0.0,
                    self._analysis_expand_t - dt / max(0.05, _ANALYSIS_EXPAND_DURATION * 0.8),
                )
        elif self._analysis_state == "analyzing":
            self._analysis_expand_t = min(
                1.0, self._analysis_expand_t + dt / max(0.05, _ANALYSIS_EXPAND_DURATION)
            )
            self._analysis_scan_t = min(
                1.0, self._analysis_scan_t + dt / max(0.05, _ANALYSIS_SCAN_DURATION)
            )
            if self._analysis_expand_t >= 1.0 and self._analysis_scan_t >= 1.0:
                self._analysis_state = "revealed"
                self._analysis_reveal_t = 0.0
        elif self._analysis_state == "revealed":
            if self._analysis_expand_t < 1.0:
                self._analysis_expand_t = min(
                    1.0, self._analysis_expand_t + dt / max(0.05, _ANALYSIS_EXPAND_DURATION)
                )
            if self._analysis_reveal_t < 1.0:
                self._analysis_reveal_t = min(
                    1.0, self._analysis_reveal_t + dt / max(0.05, _ANALYSIS_REVEAL_DURATION)
                )
        if self._analysis_expand_t != prev_expand:
            self._sync_started_panel_layout(auto_scroll=was_at_bottom)

    def _sync_started_panel_layout(self, *, auto_scroll: bool = False) -> None:
        """Compute notation board, animated post-game Move review, Analyze bar, nav, and PGN dock."""
        content_left = self._sb_content_left
        content_width = self._sb_content_width
        footer_top = self._sb_footer_top
        s = self._scale
        dock_pad = max(3, round(4 * s))
        nav_gap = max(3, round(4 * s))
        review_h = max(36, round(40 * s))
        review_gap = max(8, round(10 * s))
        bar_gap = max(6, round(8 * s))
        is_over = bool(
            self._game_started and self._game is not None and self._game.is_game_over
        )
        self._sidebar_show_pgn = is_over and self._sidebar_rect.height >= 420
        cursor_bottom = footer_top - max(7, round(9 * s))

        if self._sidebar_show_pgn:
            pgn_h = max(34, round(37 * s))
            pgn_top = cursor_bottom - pgn_h
            self._pgn_bar_rect = pygame.Rect(content_left, pgn_top, content_width, pgn_h)
            inner_pw = max(40, content_width - dock_pad * 2)
            inner_ph = max(22, pgn_h - dock_pad * 2)
            half_w = (inner_pw - nav_gap) // 2
            self._btn_sidebar_copy_pgn.base_rect = pygame.Rect(
                content_left + dock_pad, pgn_top + dock_pad, half_w, inner_ph
            )
            self._btn_sidebar_save_pgn.base_rect = pygame.Rect(
                content_left + dock_pad + half_w + nav_gap,
                pgn_top + dock_pad,
                inner_pw - half_w - nav_gap,
                inner_ph,
            )
            cursor_bottom = pgn_top - bar_gap
        else:
            self._pgn_bar_rect = pygame.Rect(0, 0, 0, 0)

        moves_top = self._opening_rect.bottom + max(8, round(10 * s))
        full_box_h = max(80, (cursor_bottom - review_h - review_gap) - moves_top)
        has_brilliant = self._move_quality_counts.get("PLAYER_BRILLIANT", 0) > 0
        summary_rows = 4 if has_brilliant else 3
        row_h = max(23, round(26 * s))
        hdr_h = self._font_summary_hdr.get_linesize()
        pad_top = max(9, round(11 * s))
        pad_bot = max(9, round(11 * s))
        hdr_gap = max(6, round(8 * s))
        target_summary_h = pad_top + hdr_h + hdr_gap + summary_rows * row_h + pad_bot
        compact_w = content_width < 200
        min_list_h = max(78, self._move_row_h * 3)
        self._can_show_analysis = bool(
            is_over and not compact_w and (full_box_h - target_summary_h) >= min_list_h
        )
        self._target_summary_h = target_summary_h if self._can_show_analysis else 0
        self._summary_row_h = row_h
        self._summary_pad_top = pad_top
        self._summary_hdr_gap = hdr_gap

        expand_eased = (
            ease_progress(self._analysis_expand_t, "ease_out_cubic")
            if self._can_show_analysis
            else 0.0
        )
        full_analyze_h = max(35, round(38 * s))
        cur_analyze_h = (
            round(full_analyze_h * (1.0 - expand_eased)) if self._can_show_analysis else 0
        )
        cur_analyze_gap = round(bar_gap * (1.0 - expand_eased)) if cur_analyze_h > 0 else 0
        if cur_analyze_h > 0:
            analyze_top = cursor_bottom - cur_analyze_h
            self._analyze_bar_rect = pygame.Rect(
                content_left, analyze_top, content_width, cur_analyze_h
            )
            self._btn_analyze.base_rect = self._analyze_bar_rect.copy()
            cursor_bottom = analyze_top - cur_analyze_gap
        else:
            self._analyze_bar_rect = pygame.Rect(0, 0, 0, 0)
            self._btn_analyze.base_rect = pygame.Rect(0, 0, 0, 0)

        review_top = cursor_bottom - review_h
        self._review_bar_rect = pygame.Rect(content_left, review_top, content_width, review_h)
        nav_keys = ("first", "prev", "next", "last")
        inner_w = max(40, content_width - dock_pad * 2)
        inner_h = max(24, review_h - dock_pad * 2)
        nav_w = max(20, (inner_w - nav_gap * (len(nav_keys) - 1)) // len(nav_keys))
        nav_total_w = nav_w * len(nav_keys) + nav_gap * (len(nav_keys) - 1)
        nav_left = content_left + (content_width - nav_total_w) // 2
        nav_top = review_top + dock_pad
        for idx, key in enumerate(nav_keys):
            rect = pygame.Rect(
                nav_left + idx * (nav_w + nav_gap),
                nav_top,
                nav_w,
                inner_h,
            )
            if key in self._review_buttons:
                self._review_buttons[key].base_rect = rect
            else:
                self._review_buttons[key] = self._make_control_button(rect, color=REV_BTN_BG)

        moves_bottom = review_top - review_gap
        total_box_h = max(80, moves_bottom - moves_top)
        self._moves_rect = pygame.Rect(content_left, moves_top, content_width, total_box_h)

        cur_summary_h = round(target_summary_h * expand_eased) if self._can_show_analysis else 0
        if cur_summary_h > 2:
            self._sidebar_show_summary = True
            self._moves_list_h = max(40, total_box_h - cur_summary_h)
            self._summary_rect = pygame.Rect(
                self._moves_rect.left,
                self._moves_rect.top + self._moves_list_h,
                self._moves_rect.width,
                total_box_h - self._moves_list_h,
            )
            pad_x = max(11, round(14 * s))
            hide_w, hide_h = self._font_summary_lbl.size("Hide")
            self._summary_hide_rect = pygame.Rect(
                self._summary_rect.right - pad_x - hide_w - 6,
                self._summary_rect.top + pad_top - 4,
                hide_w + 12,
                max(hdr_h, hide_h) + 8,
            )
        else:
            self._sidebar_show_summary = False
            self._moves_list_h = total_box_h
            self._summary_rect = pygame.Rect(0, 0, 0, 0)
            self._summary_hide_rect = pygame.Rect(0, 0, 0, 0)

        max_scroll = self._max_move_scroll()
        if auto_scroll:
            self._move_scroll_y = max_scroll
        else:
            self._move_scroll_y = max(0, min(self._move_scroll_y, max_scroll))

    def _max_move_scroll(self) -> int:
        if self._game is None:
            return 0
        num_rows = (len(self._game.san_moves) + 1) // 2
        total_height = num_rows * self._move_row_h + self._moves_pad_y * 2
        return max(0, total_height - self._moves_list_h)

    def _open_endgame_popup(self) -> None:
        """Open the Game Over dialog, start its entrance animation, and fire endgame speech."""
        self._board.cancel_annotation_drag()
        self._build_endgame_dialog_layout()
        self._show_endgame_popup = True
        self._popup_anim_elapsed = 0.0
        event = self._pending_endgame_speech_event
        self._pending_endgame_speech_event = None
        if event is not None and not self._endgame_speech_fired:
            self._endgame_speech_fired = True
            if self._voice_mode != "off":
                fired = self._speech.trigger_event(
                    event,
                    auto_dismiss=False,
                    bypass_cooldown=True,
                    visible_duration=BUBBLE_VISIBLE_DURATION,
                )
                if fired is not None:
                    self._chat_text = fired.text
                    self._last_bubble_msg = fired.text

    @property
    def popup_entrance_progress(self) -> float:
        """Normalized [0.0, 1.0] progress of the Game Over dialog entrance animation."""
        if not self._show_endgame_popup or DIALOG_ENTRANCE_DURATION <= 0.0:
            return 0.0
        return min(1.0, max(0.0, self._popup_anim_elapsed / DIALOG_ENTRANCE_DURATION))

    def _endgame_speech_event(self, outcome: GameOutcome) -> str | None:
        """Return the bot speech event ('WIN', 'LOSS', 'DRAW') for *outcome*, or None if silent."""
        if not outcome.is_over or outcome.status == "resignation":
            return None
        if outcome.winner is None:
            return "DRAW"
        player_won = (outcome.winner == "white") == (self._player_color == chess.WHITE)
        return "LOSS" if player_won else "WIN"

    def _refresh_result(self) -> None:
        """Lock the board, pause clocks, stop stale voice/bubble, and reveal result UI."""
        if self._game is not None and self._game.is_game_over:
            self._close_resign_confirm(immediate=True)
            self._close_restart_confirm(immediate=True)
            self._speech.dismiss_immediately()
            self._chat_text = ""
            self._last_bubble_msg = ""
            self._pending_bot_move_speech = None
            self._pending_player_eval_ctx = None
            self._pending_player_eval_result = None
            self._clock.pause()
            outcome = self._game.outcome
            self._result_text = self._describe_outcome(outcome)
            if not self._endgame_speech_fired:
                self._pending_endgame_speech_event = self._endgame_speech_event(outcome)
            if self._board.is_animating:
                self._pending_endgame_popup = True
            else:
                self._pending_endgame_popup = False
                self._open_endgame_popup()
            self._board.clear_selection()
            self._board.clear_premove()
            self._menu.set_actions(ENDED_MATCH_ACTIONS)
            self._sync_started_panel_layout(auto_scroll=True)

    def _describe_outcome(self, outcome: GameOutcome) -> str:
        if outcome.winner is None:
            return f"Draw — {outcome.termination}"
        player_won = (outcome.winner == "white") == (self._player_color == chess.WHITE)
        verdict = "You win!" if player_won else f"{self._opponent_name} wins."
        return f"{outcome.termination} — {verdict}"

    def _endgame_chat_line(self, outcome: GameOutcome) -> str:
        if outcome.winner is None:
            return "Good game! Solid draw."
        player_won = (outcome.winner == "white") == (self._player_color == chess.WHITE)
        if player_won:
            return "Nice game! You got me that time."
        return "GG! Want a rematch?"

    def _flush_pending_bot_move_speech(self) -> None:
        """Fire queued bot board-event speech only after the bot's piece slide lands."""
        pending = self._pending_bot_move_speech
        if pending is None or self._board.is_animating:
            return
        self._pending_bot_move_speech = None
        gen, info, move_ply = pending
        if (
            not self._is_game_active
            or self._game is None
            or gen != self._match_generation
            or move_ply != len(self._game.move_history)
        ):
            return
        self._update_chat_for_move(info, move_ply=move_ply)

    def _update_chat_for_move(
        self, info: MoveInfo, *, move_ply: int | None = None
    ) -> None:
        """Trigger board-event speech ONLY for the bot's own non-ending moves."""
        if self._voice_mode == "off" or info.is_checkmate or self._game is None or self._game.is_game_over:
            return
        bot_color_name = "black" if self._player_color == chess.WHITE else "white"
        if info.color != bot_color_name:
            return
        ply = move_ply if move_ply is not None else len(self._game.move_history)
        event: str | None = None
        if info.is_check:
            event = "CHECK"
        elif info.is_promotion and (
            info.move.promotion == chess.QUEEN or info.promotion_piece == "Q"
        ):
            event = "PROMOTION"
        elif info.is_capture and info.captured_piece in ("Q", "R"):
            event = "HEAVY_CAPTURE"
        elif info.is_castling:
            event = "CASTLE"
        if event is not None:
            fired = self._speech.trigger_event(
                event,
                move_ply=ply,
                auto_dismiss=True,
                visible_duration=BUBBLE_VISIBLE_DURATION,
            )
            if fired is not None:
                self._chat_text = fired.text
                self._last_bubble_msg = fired.text

    # ------------------------------------------------------------------
    # Input & Sidebar Actions
    # ------------------------------------------------------------------

    def _handle_menu_action(self, action: str) -> None:
        if action == "settings":
            self.next_screen = "settings"
        elif action == "restart":
            if self._confirm_actions:
                self._open_restart_confirm()
            else:
                self._confirm_restart()
        elif action == "opponent_select":
            self.next_screen = "opponent_select"
        elif action == "dashboard":
            self.next_screen = "dashboard"
        elif action == "resign":
            if self._confirm_actions:
                self._open_resign_confirm()
            else:
                self._resign()
        elif action == "offer_draw":
            self._offer_draw()

    @property
    def is_resign_confirm_open(self) -> bool:
        """True while the Chess.com-style resign confirmation popover is open."""
        return self._show_resign_confirm

    @property
    def is_restart_confirm_open(self) -> bool:
        """True while the restart confirmation popover is open."""
        return self._show_restart_confirm

    def _open_restart_confirm(self) -> None:
        """Open the 'Are you sure you want to restart?' confirmation popover."""
        self._close_resign_confirm(immediate=True)
        self._time_dropdown_open = False
        self._board.cancel_drag()
        self._board.cancel_annotation_drag()
        self._show_restart_confirm = True
        self._restart_confirm_anim = 1.0 if self._reduced_motion else 0.0

    def _close_restart_confirm(self, *, immediate: bool = False) -> None:
        """Dismiss the restart confirmation popover (smoothly unless immediate=True)."""
        self._show_restart_confirm = False
        if immediate or self._reduced_motion:
            self._restart_confirm_anim = 0.0

    def _confirm_restart(self) -> None:
        """Execute a confirmed restart for either an active/ended match or setup board."""
        self._close_restart_confirm(immediate=True)
        if self._game_started:
            self._begin_new_game()
        else:
            assert self._game is not None
            self._game.reset()
            self._board.attach_game(
                self._game,
                flipped=self._selected_side == "Black",
            )
            self._sync_move_state(auto_scroll=True)

    def _open_resign_confirm(self) -> None:
        """Open the resign confirmation popover when a match is active."""
        if not self._is_game_active:
            return
        self._close_restart_confirm(immediate=True)
        self._board.cancel_drag()
        self._board.cancel_annotation_drag()
        self._show_resign_confirm = True
        self._resign_confirm_anim = 1.0 if self._reduced_motion else 0.0

    def _close_resign_confirm(self, *, immediate: bool = False) -> None:
        """Dismiss the resign confirmation popover (smoothly unless immediate=True)."""
        self._show_resign_confirm = False
        if immediate or self._reduced_motion:
            self._resign_confirm_anim = 0.0

    def _resign(self) -> None:
        if not self._is_game_active:
            return
        self._close_resign_confirm()
        assert self._game is not None
        self._game.resign("white" if self._player_color == chess.WHITE else "black")
        self._sound_manager.play("game_end")
        self._invalidate_pending_search()
        self._refresh_result()

    def _offer_draw(self) -> None:
        if not self._is_game_active:
            return
        assert self._game is not None
        if self._game.can_claim_draw:
            self._game.agree_draw()
            self._sound_manager.play("game_end")
            self._invalidate_pending_search()
            self._refresh_result()
        else:
            self._show_notice("Draw declined")

    def _handle_match_event(self, event: pygame.event.Event) -> None:
        if self._show_endgame_popup:
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self._show_endgame_popup = False
                    return
                if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    self._begin_new_game()
                    return
            if self._btn_popup_rematch.handle_event(event):
                self._begin_new_game()
                return
            if self._btn_popup_bots.handle_event(event):
                self.next_screen = "opponent_select"
                return
            if self._btn_popup_close.handle_event(event):
                self._show_endgame_popup = False
                return
            if event.type in (
                pygame.MOUSEBUTTONDOWN,
                pygame.MOUSEBUTTONUP,
                pygame.MOUSEMOTION,
            ):
                if self._popup_rect.collidepoint(event.pos):
                    return
                if (
                    event.type == pygame.MOUSEBUTTONDOWN
                    and event.button in (1, 3)
                    and self._popup_overlay_rect.collidepoint(event.pos)
                ):
                    return

        if self._show_resign_confirm:
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self._close_resign_confirm()
                    return
                return
            if self._btn_resign_cancel.handle_event(event):
                self._close_resign_confirm()
                return
            if self._btn_resign_confirm.handle_event(event):
                self._resign()
                return
            if event.type == pygame.MOUSEMOTION:
                return
            if event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 3):
                if not self._resign_confirm_rect.collidepoint(event.pos):
                    self._close_resign_confirm()
                return
            if event.type == pygame.MOUSEBUTTONUP:
                return

        if self._handle_sidebar_match_event(event):
            return

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_LEFT:
                self.step_review(-1)
                return
            if event.key == pygame.K_RIGHT:
                self.step_review(1)
                return
            if event.key in (pygame.K_HOME, pygame.K_UP):
                if self._game is not None and self._game.move_history:
                    self.set_review_ply(-1)
                return
            if event.key in (pygame.K_END, pygame.K_DOWN):
                self.exit_review()
                return
            if event.key == pygame.K_ESCAPE:
                if self._board.is_dragging:
                    self._board.cancel_drag()
                    return
                if self._board.is_annotating:
                    self._board.cancel_annotation_drag()
                    return
                if self._board.promotion_pending:
                    self._board.cancel_promotion()
                    return
                if self.is_reviewing:
                    self.exit_review()
                    return
                if self._board.has_premoves or self._board.premove_selected is not None:
                    self._board.clear_premove()
                    return
                if self._board.has_annotations:
                    self._board.clear_annotations()
                    return

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
            if self._show_endgame_popup:
                return
            cancelled_active = False
            if self._board.is_dragging or self._board._drag_origin is not None:
                self._board.cancel_drag()
                cancelled_active = True
            if self._board.promotion_pending:
                self._board.cancel_promotion()
                cancelled_active = True
            if self._board.has_premoves or self._board.premove_selected is not None:
                self._board.clear_premove()
                cancelled_active = True
            if cancelled_active:
                return
            local = self._screen_to_board(event.pos)
            if local is not None:
                self._board.begin_annotation_drag(local[0], local[1])
            return

        if event.type == pygame.MOUSEMOTION:
            if self._board.is_annotating:
                local = self._screen_to_board(event.pos)
                if local is not None:
                    self._board.update_annotation_drag(local[0], local[1])
                else:
                    self._board.update_annotation_drag(-1, -1)
            if self._board.promotion_pending:
                local = self._screen_to_board(event.pos)
                if local is not None:
                    self._board.update_promotion_hover(local[0], local[1])
                else:
                    self._board._promotion_hover = None
            if self._board._drag_origin is not None:
                local = self._screen_to_board(event.pos)
                if local is not None:
                    self._board.update_drag(local[0], local[1])
            return

        if event.type == pygame.MOUSEBUTTONUP and event.button == 3:
            if self._board.is_annotating:
                local = self._screen_to_board(event.pos)
                if local is not None:
                    self._board.end_annotation_drag(local[0], local[1])
                else:
                    self._board.cancel_annotation_drag()
            return

        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self._board._drag_origin is not None:
                local = self._screen_to_board(event.pos)
                if local is None:
                    self._board.cancel_drag()
                else:
                    kind, payload = self._board.end_drag(
                        local[0],
                        local[1],
                        self._player_color,
                        can_play_live=self._can_accept_input(),
                        can_premove=self._can_accept_premove(),
                    )
                    if kind == "move" and payload is not None:
                        self._apply_player_move(*payload, animate=False)
            return

        if not (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1):
            return
        if self._board.is_annotating:
            self._board.cancel_annotation_drag()
            return
        if self._show_endgame_popup:
            return

        if self._can_accept_input():
            local = self._screen_to_board(event.pos)
            if local is None:
                # Click outside the board: cancel promotion first, else deselect.
                if self._board.promotion_pending:
                    self._board.cancel_promotion()
                else:
                    self._board.clear_selection()
                return

            self._board.clear_annotations()
            move = self._board.handle_click(local[0], local[1], self._player_color)
            if move is not None:
                self._apply_player_move(*move)
            elif not self._board.promotion_pending:
                self._board.begin_drag(
                    local[0], local[1], self._player_color, is_premove=False
                )
            return

        if self._can_accept_premove():
            local = self._screen_to_board(event.pos)
            if local is None:
                if self._board.promotion_pending:
                    self._board.cancel_promotion()
                else:
                    self._board.clear_premove()
                return
            self._board.clear_annotations()
            queued = self._board.handle_premove_click(
                local[0], local[1], self._player_color
            )
            if (
                queued is None
                and not self._board.promotion_pending
                and self._board.premove_selected is not None
            ):
                self._board.begin_drag(
                    local[0], local[1], self._player_color, is_premove=True
                )

    def _handle_sidebar_match_event(self, event: pygame.event.Event) -> bool:
        scroll_step = max(24, self._move_row_h)
        list_rect = pygame.Rect(
            self._moves_rect.left,
            self._moves_rect.top,
            self._moves_rect.width,
            self._moves_list_h,
        )
        if event.type == pygame.MOUSEWHEEL:
            if list_rect.collidepoint(pygame.mouse.get_pos()):
                self._move_scroll_y = max(
                    0,
                    min(self._move_scroll_y - event.y * scroll_step, self._max_move_scroll()),
                )
                return True
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button in (4, 5):
            if list_rect.collidepoint(event.pos):
                delta = -scroll_step if event.button == 4 else scroll_step
                self._move_scroll_y = max(
                    0,
                    min(self._move_scroll_y + delta, self._max_move_scroll()),
                )
                return True
        elif event.type == pygame.MOUSEMOTION:
            self._hovered_move_ply = self._ply_at_pos(event.pos)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            clicked_ply = self._ply_at_pos(event.pos)
            if clicked_ply is not None:
                self.set_review_ply(clicked_ply)
                return True

        for key, button in self._review_buttons.items():
            if button.handle_event(event):
                if key == "first":
                    if self._game is not None and self._game.move_history:
                        self.set_review_ply(-1)
                elif key == "prev":
                    self.step_review(-1)
                elif key == "next":
                    self.step_review(1)
                elif key == "last":
                    self.exit_review()
                return True

        if (
            self._analysis_state == "revealed"
            and event.type == pygame.MOUSEBUTTONDOWN
            and event.button == 1
            and self._summary_hide_rect.collidepoint(event.pos)
        ):
            self.hide_analysis()
            return True

        if (
            self._can_show_analysis
            and self._analysis_state == "idle"
            and self._analyze_bar_rect.height >= 16
            and self._btn_analyze.handle_event(event)
        ):
            self.start_analysis()
            return True

        if self._sidebar_show_pgn:
            if self._btn_sidebar_copy_pgn.handle_event(event):
                copied = copy_text_to_clipboard(self.export_pgn())
                if copied:
                    self._sidebar_copy_timer = 1.8
                    self._show_notice("PGN copied")
                else:
                    self._show_notice("Clipboard unavailable")
                return True
            if self._btn_sidebar_save_pgn.handle_event(event):
                try:
                    saved = self.save_pgn_to_disk()
                    self._sidebar_save_timer = 1.8
                    self._show_notice(f"Saved {saved.name}")
                except OSError as exc:
                    logger.warning("Failed to save PGN: %s", exc)
                    self._show_notice("Could not save PGN")
                return True

        if self._btn_resign.handle_event(event):
            if self._game is not None and self._game.is_game_over:
                self._begin_new_game()
            elif self._confirm_actions:
                self._open_resign_confirm()
            else:
                self._resign()
            return True
        return False

    # ------------------------------------------------------------------
    # Chess.com / Lichess-style Move History Review
    # ------------------------------------------------------------------

    @property
    def is_reviewing(self) -> bool:
        """True when inspecting an earlier historical position (not live latest)."""
        return self._review_ply is not None

    @property
    def viewed_ply(self) -> int:
        """Index of the currently displayed ply (`-1` = start, `0..N-1` = after ply k)."""
        if self._game is None:
            return -1
        total = len(self._game.move_history)
        if self._review_ply is None:
            return total - 1
        return max(-1, min(self._review_ply, total - 1))

    def set_review_ply(self, ply: int | None, *, play_sound: bool = True) -> None:
        """Jump the board display to historical ply *ply* (`-1` = start, `None` = live)."""
        if self._game is None:
            return
        history = self._game.move_history
        total = len(history)
        if total == 0 or ply is None or ply >= total - 1:
            changed = self._review_ply is not None
            self._review_ply = None
            self._board.set_review_position(None)
            self._current_eco, self._current_opening = identify_opening_with_eco(
                self._game.san_moves, self._game.initial_fen
            )
            if changed and total > 0:
                self._scroll_ply_into_view(total - 1)
                if play_sound:
                    last_info = history[-1]
                    self._sound_manager.play_for_move(
                        chess.Board(last_info.fen_before),
                        last_info.move,
                        chess.Board(last_info.fen_after),
                        is_player_move=True,
                    )
            return

        clamped = max(-1, min(ply, total - 1))
        if clamped == self._review_ply:
            return
        self._review_ply = clamped
        if clamped < 0:
            review_board = chess.Board(self._game.initial_fen)
            review_move = None
            self._current_eco, self._current_opening = identify_opening_with_eco(
                [], self._game.initial_fen
            )
            self._move_scroll_y = 0
        else:
            review_move = history[clamped]
            review_board = chess.Board(review_move.fen_after)
            self._current_eco, self._current_opening = identify_opening_with_eco(
                self._game.san_moves[: clamped + 1], self._game.initial_fen
            )
            self._scroll_ply_into_view(clamped)
            if play_sound:
                self._sound_manager.play_for_move(
                    chess.Board(review_move.fen_before),
                    review_move.move,
                    review_board,
                    is_player_move=True,
                )
        self._board.set_review_position(review_board, review_move)

    def step_review(self, delta: int) -> None:
        """Step backward (`delta < 0`) or forward (`delta > 0`) through move history."""
        if self._game is None or not self._game.move_history:
            return
        target = self.viewed_ply + delta
        total = len(self._game.move_history)
        if target >= total - 1:
            self.set_review_ply(None)
        else:
            self.set_review_ply(max(-1, target))

    def exit_review(self) -> None:
        """Return cleanly to the latest live game position."""
        self.set_review_ply(None, play_sound=False)

    def _scroll_ply_into_view(self, ply: int) -> None:
        """Adjust `_move_scroll_y` so the row containing *ply* is fully visible."""
        if ply < 0:
            self._move_scroll_y = 0
            return
        pair_idx = ply // 2
        row_top_content = self._moves_pad_y + pair_idx * self._move_row_h
        row_bot_content = row_top_content + self._move_row_h
        view_h = self._moves_list_h
        if row_top_content < self._move_scroll_y:
            self._move_scroll_y = max(0, row_top_content - self._moves_pad_y)
        elif row_bot_content > self._move_scroll_y + view_h:
            self._move_scroll_y = row_bot_content - view_h + self._moves_pad_y
        self._move_scroll_y = max(
            0, min(self._move_scroll_y, self._max_move_scroll())
        )

    def _move_cell_rect(self, ply: int) -> pygame.Rect:
        """Return screen-space rect of SAN move cell *ply* (shared by draw & click hit-test)."""
        rect = self._moves_rect
        compact = rect.width < 200
        pad_x = 5 if compact else max(10, round(12 * self._scale))
        num_w = 22 if compact else max(28, round(34 * self._scale))
        col_gap = 2 if compact else max(6, round(8 * self._scale))
        right_scroll_pad = 8 if compact else max(14, round(16 * self._scale))
        avail_w = max(40, rect.width - pad_x - num_w - col_gap - right_scroll_pad)
        col_w = avail_w // 2
        white_x = rect.left + pad_x + num_w + (2 if compact else max(4, round(6 * self._scale)))
        black_x = white_x + col_w + (col_gap // 2)
        pair_idx = ply // 2
        row_y = (
            rect.top
            + self._moves_pad_y
            + pair_idx * self._move_row_h
            - self._move_scroll_y
        )
        cell_x = white_x if (ply % 2 == 0) else black_x
        v_inset = 2 if compact else 3
        return pygame.Rect(
            cell_x,
            row_y + v_inset,
            max(20, col_w - (2 if compact else 4)),
            max(16, self._move_row_h - v_inset * 2),
        )

    def _ply_at_pos(self, pos: tuple[int, int]) -> int | None:
        """Return the clickable ply index under screen coordinate *pos*, or None."""
        list_rect = pygame.Rect(
            self._moves_rect.left,
            self._moves_rect.top,
            self._moves_rect.width,
            self._moves_list_h,
        )
        if self._game is None or not list_rect.inflate(-2, -2).collidepoint(pos):
            return None
        total = len(self._game.san_moves)
        if total == 0:
            return None
        for ply in range(total):
            cell = self._move_cell_rect(ply)
            if cell.bottom < list_rect.top or cell.top > list_rect.bottom:
                continue
            if cell.collidepoint(pos):
                return ply
        return None

    def _screen_to_board(self, pos: tuple[int, int]) -> tuple[int, int] | None:
        """Convert screen coordinates to board-surface coordinates."""
        if not self._board_area.collidepoint(pos):
            return None
        return pos[0] - self._board_area.left, pos[1] - self._board_area.top

    @property
    def premove_enabled(self) -> bool:
        """Whether premoving during the opponent's turn is enabled."""
        return self._premove_enabled

    def set_premove_enabled(self, enabled: bool) -> None:
        """Enable or disable premoves; clears any queued premoves when turned off."""
        self._premove_enabled = bool(enabled)
        if not self._premove_enabled:
            self._board.clear_premove()

    def _can_accept_input(self) -> bool:
        return (
            self._is_game_active
            and not self.is_reviewing
            and self._game is not None
            and self._game.turn_color == self._player_color
            and not self._board.is_animating
            and not self._bot_thinking
        )

    def _can_accept_premove(self) -> bool:
        if (
            not self._premove_enabled
            or self.is_reviewing
            or not self._is_game_active
            or self._show_endgame_popup
            or self._game is None
        ):
            return False
        # Allow queueing a premove during the opponent's turn OR while the bot's reply is sliding
        return (
            self._game.turn_color != self._player_color
            or self._board.is_animating
        )

    def _try_execute_premove(self) -> None:
        """Execute the next queued premove (or promote premove selection) once bot slide lands."""
        if (
            not self._is_game_active
            or self._show_endgame_popup
            or self._game is None
            or self._game.turn_color != self._player_color
            or self._board.is_animating
        ):
            return

        # If the player selected a piece or opened the premove promotion picker before the bot moved,
        # seamlessly promote it to a live selection/picker so their next click plays immediately.
        if not self._board.has_premoves:
            if self._board.premove_selected is not None or self._board.promotion_pending:
                self._board.promote_premove_selection(self._player_color)
            return

        if not self._premove_enabled:
            self._board.clear_premove()
            return

        queued = self._board.pop_premove()
        if queued is None:
            return
        from_sq, to_sq, promotion = queued
        played = self._apply_player_move(
            from_sq,
            to_sq,
            promotion,
            duration_override=PREMOVE_ANIMATION_DURATION,
        )
        if not played:
            # Illegal on the real position: clear the ENTIRE remaining queue with a brief cue
            self._board.clear_premove(
                flash_cancel=True, extra_flash_squares=(from_sq, to_sq)
            )
            return
        if self._is_game_active:
            self._board.revalidate_premove_selection(self._player_color)

    def _apply_player_move(
        self,
        from_sq: int,
        to_sq: int,
        promotion: str | None,
        *,
        animate: bool = True,
        duration_override: float | None = None,
    ) -> bool:
        assert self._game is not None
        if self.is_reviewing:
            self.exit_review()
        board_before = self._game.board.copy(stack=False)
        prev_info = self._game.last_move
        info = self._game.make_move(from_sq, to_sq, promotion)
        if info is None:
            self._board.clear_selection()
            return False
        self._sound_manager.play_for_move(
            board_before, info.move, self._game.board, is_player_move=True
        )
        if self._game.is_game_over:
            self._clock.pause()
        else:
            self._clock.apply_increment(info.color)
        if animate:
            self._board.animate_move(info, duration_override=duration_override)
        else:
            self._board.clear_selection()
        self._player_move_count += 1
        if self._game.is_game_over and info.is_checkmate:
            self._record_player_move_eval(
                PlayerMoveEvaluation(
                    generation=self._match_generation,
                    move_ply=len(self._game.move_history),
                    player_move_number=self._player_move_count,
                    event=None,
                    cp_loss=0,
                    move_uci=info.uci,
                    board_before_fen=board_before.fen(),
                )
            )
        if not self._game.is_game_over:
            self._pending_player_eval_ctx = {
                "generation": self._match_generation,
                "move_ply": len(self._game.move_history),
                "player_move_number": self._player_move_count,
                "board_before_fen": board_before.fen(),
                "move_uci": info.move.uci(),
                "mover_color": board_before.turn,
                "is_recapture": bool(
                    prev_info is not None
                    and prev_info.is_capture
                    and info.is_capture
                    and prev_info.to_square == info.to_square
                ),
            }
            self._pending_player_eval_result = None
        else:
            self._pending_player_eval_ctx = None
            self._pending_player_eval_result = None
        self._sync_move_state(auto_scroll=True)
        self._refresh_result()
        return True

    def _request_idle_player_pre_eval(self) -> None:
        """Silently pre-evaluate the human's turn in the background thread while idle."""
        if (
            not self._is_game_active
            or self._game is None
            or self._bot_worker is None
            or self._game.turn_color != self._player_color
        ):
            return
        pre_eval_fn = getattr(self._bot_worker, "request_position_eval", None)
        if callable(pre_eval_fn):
            try:
                pre_eval_fn(self._game.board)
            except Exception:
                pass

    def _eval_matches_current_move(self, res: object) -> bool:
        """Verify an async player-move eval strictly matches the current game & move."""
        if (
            not self._is_game_active
            or self._game is None
            or getattr(res, "generation", None) != self._match_generation
        ):
            return False
        history = self._game.move_history
        move_ply = getattr(res, "move_ply", -1)
        if move_ply != len(history) or move_ply <= 0:
            return False
        last_info = history[move_ply - 1]
        res_uci = str(getattr(res, "move_uci", "") or "")
        if res_uci and last_info.uci != res_uci:
            return False
        res_fen = str(getattr(res, "board_before_fen", "") or "")
        if res_fen and last_info.fen_before and last_info.fen_before != res_fen:
            return False
        return True

    def _eval_belongs_to_current_game(self, res: object) -> bool:
        """Return True if *res* evaluates a real ply in the current match (even after fast bot reply)."""
        if (
            self._game is None
            or getattr(res, "generation", None) != self._match_generation
        ):
            return False
        history = self._game.move_history
        move_ply = getattr(res, "move_ply", -1)
        if not isinstance(move_ply, int) or move_ply <= 0 or move_ply > len(history):
            return False
        move_info = history[move_ply - 1]
        res_uci = str(getattr(res, "move_uci", "") or "")
        if res_uci and move_info.uci != res_uci:
            return False
        res_fen = str(getattr(res, "board_before_fen", "") or "")
        if res_fen and move_info.fen_before and move_info.fen_before != res_fen:
            return False
        return True

    def _record_player_move_eval(self, evaluation: PlayerMoveEvaluation) -> None:
        """Record a non-stale player move evaluation once per ply for the sidebar move review."""
        ply = int(evaluation.move_ply)
        if ply in self._evaluated_plies:
            return
        self._evaluated_plies.add(ply)
        bucket = classify_summary_move(evaluation.event, evaluation.cp_loss)
        had_brilliant = self._move_quality_counts.get("PLAYER_BRILLIANT", 0) > 0
        self._move_quality_counts[bucket] = self._move_quality_counts.get(bucket, 0) + 1
        self._ply_quality[ply] = bucket
        if (
            bucket == "PLAYER_BRILLIANT"
            and not had_brilliant
            and self._game is not None
            and self._game.is_game_over
        ):
            self._sync_started_panel_layout(auto_scroll=False)

    def _poll_player_eval_results(self) -> None:
        """Drain background move-quality evaluations and fire reaction once player slide ends."""
        if self._bot_worker is not None:
            poll_fn = getattr(self._bot_worker, "poll_player_eval", None)
            if callable(poll_fn):
                while True:
                    res = poll_fn()
                    if res is None:
                        break
                    if self._eval_belongs_to_current_game(res):
                        self._record_player_move_eval(res)
                    if self._eval_matches_current_move(res):
                        self._pending_player_eval_result = res

        # Fire reaction only after the player's move animation lands (and before bot moves)
        pending = self._pending_player_eval_result
        if pending is None or self._board.is_animating:
            return
        self._pending_player_eval_result = None
        if not self._eval_matches_current_move(pending):
            return
        self._record_player_move_eval(pending)
        if pending.event is None or self._voice_mode == "off":
            return
        fired = self._speech.trigger_event(
            pending.event,
            move_ply=pending.move_ply,
            player_move_number=pending.player_move_number,
            auto_dismiss=True,
            visible_duration=BUBBLE_VISIBLE_DURATION,
        )
        if fired is not None:
            self._chat_text = fired.text
            self._last_bubble_msg = fired.text

    # ------------------------------------------------------------------
    # Bot turn (background thread via BotWorker + natural perceived pacing)
    # ------------------------------------------------------------------

    def _pick_bot_think_target(self, is_book: bool) -> float:
        """Select a randomized minimum total perceived thinking duration for this bot."""
        tier = (
            self._bot.profile.tier
            if self._bot is not None
            else get_profile(self._opponent_name).tier
        )
        lo, hi = get_bot_think_range(tier, is_book=is_book)
        return random.uniform(lo, hi)

    def _update_bot(self, dt: float) -> None:
        # Advance perceived thinking timer only after the player's own animation lands
        if self._match_generation in self._pending_requests and not self._board.is_animating:
            self._bot_think_elapsed += max(0.0, dt)

        # Drain finished worker moves and player move-quality evaluations non-blockingly
        self._poll_bot_results()
        self._poll_player_eval_results()

        # Wait asynchronously for remaining minimum perceived thinking time AFTER player anim lands
        if self._ready_bot_move is not None:
            if not self._board.is_animating and self._bot_wait_remaining > 0.0:
                self._bot_wait_remaining = max(
                    0.0, self._bot_wait_remaining - max(0.0, dt)
                )
            # Never start bot animation while the player's animation is still running
            if not self._board.is_animating and self._bot_wait_remaining <= 0.0:
                move, _ = self._ready_bot_move
                self._ready_bot_move = None
                self._bot_think_elapsed = 0.0
                if (
                    self._is_game_active
                    and self._game is not None
                    and self._game.turn_color != self._player_color
                ):
                    self._apply_bot_move(move)
            return

        if self._should_request_bot_move():
            assert self._bot_worker is not None and self._game is not None
            # Start background thinking immediately (even while player animation runs)
            self._bot_think_elapsed = 0.0
            eval_ctx = self._pending_player_eval_ctx
            self._pending_player_eval_ctx = None
            try:
                self._bot_worker.request_move(
                    self._game.board, player_move_context=eval_ctx
                )
            except TypeError:
                # Backward compatibility for simple test doubles without player_move_context
                self._bot_worker.request_move(self._game.board)
            self._pending_requests.append(self._match_generation)

    def _should_request_bot_move(self) -> bool:
        return (
            self._bot_worker is not None
            and self._is_game_active
            and self._game is not None
            and self._game.turn_color != self._player_color
            and not self._bot_thinking
        )

    def _poll_bot_results(self) -> None:
        """Drain finished bot results without blocking; discard stale ones."""
        if self._bot_worker is None:
            return
        while self._pending_requests:
            failed = False
            try:
                move = self._bot_worker.poll_move()
            except Exception:
                logger.exception("Bot search failed; using fallback heuristic.")
                move, failed = None, True
            if move is None and not failed:
                return

            generation = self._pending_requests.popleft()
            if (
                generation != self._match_generation
                or not self._is_game_active
                or self._game is None
                or self._game.turn_color == self._player_color
            ):
                continue

            source = str(getattr(self._bot_worker, "last_move_source", ""))
            if (failed or source == "fallback") and not self._fallback_notified:
                self._fallback_notified = True
                self._show_notice("Stockfish unavailable — fallback bot active")
            is_book = source == "book"
            compute_s = float(getattr(self._bot_worker, "last_compute_seconds", 0.0))
            actual_think = max(self._bot_think_elapsed, compute_s)
            target_think = self._pick_bot_think_target(is_book=is_book)
            self._bot_wait_remaining = max(0.0, target_think - actual_think)
            self._ready_bot_move = (move, failed)

    def _apply_bot_move(self, move: chess.Move | None) -> None:
        """Validate and apply the bot's move, falling back to the heuristic if needed."""
        assert self._game is not None
        if self.is_reviewing:
            self.exit_review()
        board_before = self._game.board.copy(stack=False)
        info = self._game.make_uci(move.uci()) if move is not None else None
        if info is None:
            logger.warning("Bot returned illegal move %r; using fallback heuristic.", move)
            profile = self._bot.profile if self._bot is not None else get_profile(self._opponent_name)
            fallback = fallback_heuristic_move(self._game.board, profile)
            info = self._game.make_uci(fallback.uci())
        if info is None:
            return
        self._sound_manager.play_for_move(
            board_before, info.move, self._game.board, is_player_move=False
        )
        if self._game.is_game_over:
            self._clock.pause()
        else:
            self._clock.apply_increment(info.color)
        self._board.animate_move(info)
        self._sync_move_state(auto_scroll=True)
        if not self._game.is_game_over:
            self._pending_bot_move_speech = (
                self._match_generation,
                info,
                len(self._game.move_history),
            )
            if not self._board.is_animating:
                self._flush_pending_bot_move_speech()
        else:
            self._pending_bot_move_speech = None
        self._refresh_result()
        # Pre-evaluate the resulting human-to-move position silently while human thinks
        self._request_idle_player_pre_eval()

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def draw(self) -> None:
        self.screen.fill(_BG)
        self._board.draw(self._board_surface)
        self._draw_player_bars()

        pygame.draw.rect(self.screen, _SIDEBAR, self._sidebar_rect)
        pygame.draw.line(
            self.screen,
            _BORDER,
            self._sidebar_rect.topleft,
            self._sidebar_rect.bottomleft,
            width=max(1, int(2 * self._scale)),
        )
        self._draw_profile()

        if self._game_started:
            self._draw_started_panel()
            if (
                (self._show_resign_confirm or self._resign_confirm_anim > 0.01)
                and not self._show_endgame_popup
                and not self._show_restart_confirm
                and not self._menu.is_open
            ):
                self._draw_resign_confirm_popover()
        else:
            self._draw_setup_panel()
        if (
            (self._show_restart_confirm or self._restart_confirm_anim > 0.01)
            and not self._menu.is_open
        ):
            self._draw_restart_confirm_popover()
        self._menu.draw(self.screen)
        if (
            self._game_started
            and self._show_endgame_popup
            and not self._show_restart_confirm
            and not self._menu.is_open
        ):
            self._draw_endgame_popup()
        if self._show_shortcuts_modal:
            self._draw_shortcuts_modal()

    def _draw_player_bars(self) -> None:
        """Draw the Top Opponent Bar and Bottom Player Bar aligned to the board."""
        board_rect = self._board.board_rect
        gap = max(6, int(10 * self._scale))
        diff = self._cached_material_diff if self._game is not None else 0
        player_is_white = self._player_color == chess.WHITE
        bot_adv = -diff if player_is_white else diff
        player_adv = diff if player_is_white else -diff
        bot_color = chess.BLACK if player_is_white else chess.WHITE

        # Top Opponent Bar
        top_cy = max(self._bar_avatar_size // 2 + 4, board_rect.top // 2)
        bot_av_rect = self._bar_bot_avatar.get_rect(midleft=(board_rect.left, top_cy))
        self.screen.blit(self._bar_bot_avatar, bot_av_rect)
        pygame.draw.circle(
            self.screen,
            _ACCENT if self._bot_thinking else _BORDER,
            bot_av_rect.center,
            self._bar_avatar_size // 2,
            width=max(1, int(2 * self._scale)),
        )
        opp_label_rect = self._bar_opp_label.get_rect(
            midleft=(bot_av_rect.right + gap, top_cy)
        )
        self.screen.blit(self._bar_opp_label, opp_label_rect)

        top_flag_rect = self._bar_flag_image.get_rect(
            midleft=(opp_label_rect.right + gap, top_cy)
        )
        self.screen.blit(self._bar_flag_image, top_flag_rect)
        cursor_x = top_flag_rect.right + gap

        clock_reserve = 0
        if self._game_started and self._clock.is_timed:
            clock_reserve = max(int(96 * self._scale), int(108 * self._scale)) + gap
        top_max_x = board_rect.right - clock_reserve
        if self._bot_thinking:
            top_max_x -= max(78, int(92 * self._scale))

        cap_by_white, cap_by_black = self._get_viewed_captured_pieces()
        bot_captured = cap_by_black if player_is_white else cap_by_white
        player_captured = cap_by_white if player_is_white else cap_by_black
        bot_adv_w = (
            self._get_cached_text(self._font_small, f"+{bot_adv}", _MUTED).get_width() + gap
            if bot_adv > 0
            else 0
        )
        if bot_captured:
            cursor_x = self._draw_captured_strip(
                bot_captured,
                captured_is_white=player_is_white,
                start_x=cursor_x,
                center_y=top_cy,
                max_x=top_max_x - bot_adv_w,
            )

        if bot_adv > 0:
            adv_surf = self._get_cached_text(self._font_small, f"+{bot_adv}", _MUTED)
            if cursor_x + adv_surf.get_width() <= top_max_x:
                self.screen.blit(adv_surf, adv_surf.get_rect(midleft=(cursor_x, top_cy)))
                cursor_x += adv_surf.get_width() + gap

        if self._bot_thinking:
            self._draw_thinking_pill((cursor_x, top_cy))

        if self._game_started and self._clock.is_timed:
            self._draw_clock_badge(
                bot_color,
                midright=(board_rect.right, top_cy),
            )

        # Bottom Player Bar
        bot_cy = board_rect.bottom + (self.height - board_rect.bottom) // 2
        pl_av_rect = self._bar_player_avatar.get_rect(midleft=(board_rect.left, bot_cy))
        self.screen.blit(self._bar_player_avatar, pl_av_rect)
        pygame.draw.circle(
            self.screen,
            _BORDER,
            pl_av_rect.center,
            self._bar_avatar_size // 2,
            width=max(1, int(2 * self._scale)),
        )
        pl_label_rect = self._bar_player_label.get_rect(
            midleft=(pl_av_rect.right + gap, bot_cy)
        )
        self.screen.blit(self._bar_player_label, pl_label_rect)

        bot_flag_rect = self._bar_flag_image.get_rect(
            midleft=(pl_label_rect.right + gap, bot_cy)
        )
        self.screen.blit(self._bar_flag_image, bot_flag_rect)
        pl_cursor_x = bot_flag_rect.right + gap
        bot_max_x = board_rect.right - clock_reserve
        pl_adv_w = (
            self._get_cached_text(self._font_small, f"+{player_adv}", _MUTED).get_width() + gap
            if player_adv > 0
            else 0
        )
        if player_captured:
            pl_cursor_x = self._draw_captured_strip(
                player_captured,
                captured_is_white=not player_is_white,
                start_x=pl_cursor_x,
                center_y=bot_cy,
                max_x=bot_max_x - pl_adv_w,
            )

        if player_adv > 0:
            adv_surf = self._get_cached_text(
                self._font_small, f"+{player_adv}", _MUTED
            )
            if pl_cursor_x + adv_surf.get_width() <= bot_max_x:
                self.screen.blit(
                    adv_surf, adv_surf.get_rect(midleft=(pl_cursor_x, bot_cy))
                )

        if self._game_started and self._clock.is_timed:
            self._draw_clock_badge(
                self._player_color,
                midright=(board_rect.right, bot_cy),
            )

    def _draw_clock_badge(
        self, color: chess.Color, midright: tuple[int, int]
    ) -> None:
        """Render a Chess.com-style digital clock pill for *color*."""
        remaining = self._clock.remaining(color)
        time_str = format_clock_seconds(remaining)
        is_active = (
            self._is_game_active
            and self._game is not None
            and self._game.turn_color == color
            and not self._clock.paused
        )
        is_low = remaining < 10.0 and is_active

        if is_low:
            bg_color = THEME_CLOCK_LOW_BG
            text_color = THEME_CLOCK_LOW_TEXT
            border_col = THEME_CLOCK_LOW_TEXT
        elif is_active:
            bg_color = THEME_CLOCK_ACTIVE_BG
            text_color = THEME_CLOCK_ACTIVE_TEXT
            border_col = THEME_GREEN
        else:
            bg_color = THEME_CLOCK_INACTIVE_BG
            text_color = THEME_CLOCK_INACTIVE_TEXT
            border_col = THEME_BORDER

        text_surf = self._get_cached_text(self._font_clock, time_str, text_color)
        pad_x = max(10, int(SPACE_SM * self._scale))
        pad_y = max(4, int(6 * self._scale))
        badge_w = max(int(82 * self._scale), text_surf.get_width() + pad_x * 2)
        badge_h = max(int(30 * self._scale), text_surf.get_height() + pad_y * 2)
        badge_rect = pygame.Rect(0, 0, badge_w, badge_h)
        badge_rect.midright = midright
        radius = max(5, int(RADIUS_SM * self._scale))

        pygame.draw.rect(self.screen, bg_color, badge_rect, border_radius=radius)
        pygame.draw.rect(
            self.screen,
            border_col,
            badge_rect,
            width=max(1, int(2 * self._scale)) if is_active else 1,
            border_radius=radius,
        )
        self.screen.blit(text_surf, text_surf.get_rect(center=badge_rect.center))

    def _draw_thinking_pill(self, midleft: tuple[int, int]) -> pygame.Rect:
        dots = "." * ((pygame.time.get_ticks() // 350) % 3 + 1)
        surf = self._get_cached_text(self._font_small, f"thinking{dots}", _ACCENT)
        pad_x = max(7, int(8 * self._scale))
        pad_y = max(3, int(4 * self._scale))
        pill = pygame.Rect(
            midleft[0],
            midleft[1] - (surf.get_height() + pad_y * 2) // 2,
            surf.get_width() + pad_x * 2,
            surf.get_height() + pad_y * 2,
        )
        pygame.draw.rect(
            self.screen, THEME_PANEL_ALT, pill, border_radius=max(6, int(8 * self._scale))
        )
        pygame.draw.rect(
            self.screen,
            _ACCENT,
            pill,
            width=1,
            border_radius=max(6, int(8 * self._scale)),
        )
        self.screen.blit(surf, surf.get_rect(center=pill.center))
        return pill

    def _draw_profile(self) -> None:
        if self._game_started:
            self.screen.blit(self._header_play_surf, self._header_pos)
        else:
            for index, header_line in enumerate(self._header_setup_lines):
                self.screen.blit(
                    header_line,
                    (
                        self._header_pos[0],
                        self._header_pos[1]
                        + index * self._font_setup_header.get_linesize(),
                    ),
                )
        # Draw speech bubble BEFORE avatar so roll-left dismissal tucks smoothly behind avatar
        if self._speech.is_visible:
            self._draw_speech_bubble(self._speech.text)

        self.screen.blit(self._avatar, self._avatar_rect)
        pygame.draw.circle(
            self.screen,
            _ACCENT if self._bot_thinking else _BORDER,
            self._avatar_rect.center,
            self._avatar_size // 2,
            width=max(1, int(2 * self._scale)),
        )
        if not self._game_started:
            self.screen.blit(self._name_surface, self._name_pos)
            self.screen.blit(self._elo_surface, self._elo_pos)
            self.screen.blit(self._flag_image, self._flag_rect)
        elif self._bot_thinking:
            self._draw_thinking_pill(
                (
                    self._avatar_rect.left,
                    (self._sidebar_thinking_top + self._sidebar_thinking_bottom) // 2,
                )
            )

    def _speech_bubble_progress(self) -> tuple[float, float]:
        """Return `(bubble_t, text_t)` animation progress values in [0.0, 1.0]."""
        appear_t, text_t, _dismiss_t = self._speech.animation_values()
        if self._reduced_motion:
            return appear_t, text_t
        change_text_t = min(
            1.0,
            max(
                0.0,
                self._bubble_text_anim_elapsed
                / max(0.01, BUBBLE_TEXT_CHANGE_DURATION),
            ),
        )
        return appear_t, min(text_t, change_text_t)

    def _get_cached_bubble_surface(
        self, bubble_msg: str
    ) -> tuple[pygame.Surface, pygame.Surface, pygame.Rect, int, int, int]:
        """Build and cache both full-opacity and body-only speech bubble surfaces."""
        inner_w = max(1, self._tagline_rect.width - self._bubble_padding_x * 2)
        cache_key = (bubble_msg, inner_w, round(self._scale, 3))
        cached = self._bubble_render_cache.get(cache_key)
        if cached is not None:
            return cached

        bubble_lines = self._get_wrapped_lines(
            bubble_msg,
            self._font_setup_bubble,
            THEME_BUBBLE_TEXT,
            inner_w,
        )
        line_h = self._font_setup_bubble.get_linesize()
        bubble_rect = self._tagline_rect.copy()
        bubble_rect.height = (
            max(1, len(bubble_lines)) * line_h + self._bubble_padding_y * 2
        )
        bubble_rect.top = self._avatar_rect.top

        tail_y = self._avatar_rect.centery
        tail_width = max(4, bubble_rect.left - self._avatar_rect.right)
        tail_half_h = max(
            SPACE_XS, round(SETUP_BUBBLE_TAIL_HALF_HEIGHT * self._scale)
        )
        bubble_rad = max(10, round((RADIUS_BUBBLE + 2) * self._scale))

        shadow_pad = max(3, round(4 * self._scale))
        canvas_w = tail_width + bubble_rect.width + shadow_pad * 2
        canvas_h = bubble_rect.height + shadow_pad * 2
        body_canvas = pygame.Surface((canvas_w, canvas_h), pygame.SRCALPHA)

        local_rect = pygame.Rect(
            shadow_pad + tail_width,
            shadow_pad,
            bubble_rect.width,
            bubble_rect.height,
        )
        local_tail_y = max(
            local_rect.top + tail_half_h + 2,
            min(local_rect.bottom - tail_half_h - 2, shadow_pad + (tail_y - bubble_rect.top)),
        )
        tail_poly = (
            (local_rect.left + SETUP_BUBBLE_TAIL_INSET + 2, local_tail_y - tail_half_h),
            (shadow_pad, local_tail_y),
            (local_rect.left + SETUP_BUBBLE_TAIL_INSET + 2, local_tail_y + tail_half_h),
        )

        # Subtle soft drop shadow + seamless white rounded bubble & tail
        shadow_rect = local_rect.move(0, max(2, round(2 * self._scale)))
        pygame.draw.rect(
            body_canvas, (14, 13, 12, 46), shadow_rect, border_radius=bubble_rad
        )
        pygame.draw.polygon(body_canvas, (*_BUBBLE, 255), tail_poly)
        pygame.draw.rect(
            body_canvas, (*_BUBBLE, 255), local_rect, border_radius=bubble_rad
        )

        canvas = body_canvas.copy()
        text_block_h = len(bubble_lines) * line_h
        avail_h = max(1, local_rect.height - self._bubble_padding_y * 2)
        base_y = local_rect.top + self._bubble_padding_y + max(0, (avail_h - text_block_h) // 2)
        for idx, line_surf in enumerate(bubble_lines):
            canvas.blit(
                line_surf,
                (local_rect.left + self._bubble_padding_x, base_y + idx * line_h),
            )

        if pygame.display.get_surface() is not None:
            try:
                body_canvas = body_canvas.convert_alpha()
                canvas = canvas.convert_alpha()
            except pygame.error:
                pass

        if len(self._bubble_render_cache) >= 48:
            self._bubble_render_cache.clear()
        packed = (canvas, body_canvas, bubble_rect, local_tail_y, tail_width, shadow_pad)
        self._bubble_render_cache[cache_key] = packed
        return packed

    def _draw_speech_bubble(self, bubble_msg: str) -> None:
        """Render the opponent speech bubble: spring pop-in, cached static hold, and smooth roll-left exit."""
        appear_t, text_t, dismiss_t = self._speech.animation_values()
        if not self._reduced_motion:
            change_t = min(
                1.0,
                max(
                    0.0,
                    self._bubble_text_anim_elapsed / max(0.01, BUBBLE_TEXT_CHANGE_DURATION),
                ),
            )
            text_t = min(text_t, change_t)

        if appear_t <= 0.005 or dismiss_t >= 0.999:
            return

        full_canvas, body_canvas, bubble_rect, local_tail_y, tail_width, shadow_pad = (
            self._get_cached_bubble_surface(bubble_msg)
        )
        canvas_w, canvas_h = full_canvas.get_size()
        base_left = bubble_rect.left - tail_width - shadow_pad
        base_top = bubble_rect.top - shadow_pad

        # ── Phase 3: DISMISSING — Smooth rounded roll / slide-left retraction into the avatar ──
        if dismiss_t > 0.001:
            e = dismiss_t * dismiss_t * dismiss_t  # smooth cubic ease-in roll
            bubble_rad = max(10, round((RADIUS_BUBBLE + 2) * self._scale))
            roll_body_w = max(4, round(bubble_rect.width * (1.0 - e)))
            roll_w = tail_width + roll_body_w + shadow_pad * 2
            if (
                self._bubble_work_canvas is None
                or self._bubble_work_canvas.get_size() != (canvas_w, canvas_h)
            ):
                self._bubble_work_canvas = pygame.Surface((canvas_w, canvas_h), pygame.SRCALPHA)
            roll_surf = self._bubble_work_canvas.subsurface((0, 0, min(roll_w, canvas_w), canvas_h))
            roll_surf.fill((0, 0, 0, 0))
            body_rect = pygame.Rect(
                shadow_pad + tail_width, shadow_pad, roll_body_w, bubble_rect.height
            )
            # Keep soft drop shadow + crisp rounded bubble pill shape as it rolls leftward
            shadow_r = body_rect.move(0, max(2, round(2 * self._scale)))
            pygame.draw.rect(
                roll_surf, (14, 13, 12, 42), shadow_r, border_radius=min(bubble_rad, roll_body_w // 2)
            )
            tail_half_h = max(SPACE_XS, round(SETUP_BUBBLE_TAIL_HALF_HEIGHT * self._scale))
            tail_poly = (
                (body_rect.left + min(SETUP_BUBBLE_TAIL_INSET + 2, roll_body_w // 2), local_tail_y - tail_half_h),
                (shadow_pad, local_tail_y),
                (body_rect.left + min(SETUP_BUBBLE_TAIL_INSET + 2, roll_body_w // 2), local_tail_y + tail_half_h),
            )
            pygame.draw.polygon(roll_surf, (*_BUBBLE, 255), tail_poly)

            # Slide the bubble interior smoothly leftward inside the shrinking rounded pill mask
            if (
                self._bubble_text_canvas is None
                or self._bubble_text_canvas.get_size() != (canvas_w, canvas_h)
            ):
                self._bubble_text_canvas = pygame.Surface((canvas_w, canvas_h), pygame.SRCALPHA)
            interior = self._bubble_text_canvas.subsurface((0, 0, roll_body_w, bubble_rect.height))
            interior.fill((0, 0, 0, 0))
            slide_dx = bubble_rect.width - roll_body_w
            src_body_x = shadow_pad + tail_width + slide_dx
            interior.blit(
                full_canvas,
                (0, 0),
                area=pygame.Rect(src_body_x, shadow_pad, roll_body_w, bubble_rect.height),
            )
            # Subtle opaque cylinder shading along the rolling right edge (before pill mask)
            curl_w = min(roll_body_w, max(6, round(12 * self._scale)))
            if curl_w >= 6 and roll_body_w > curl_w + 4:
                for step in range(curl_w):
                    frac = step / max(1, curl_w - 1)
                    dim = round(28 * math.sin(frac * math.pi))
                    col = (255 - dim, 255 - dim, 253 - dim, 255)
                    pygame.draw.line(
                        interior,
                        col,
                        (roll_body_w - curl_w + step, 0),
                        (roll_body_w - curl_w + step, bubble_rect.height - 1),
                    )
            pill_mask = pygame.Surface((roll_body_w, bubble_rect.height), pygame.SRCALPHA)
            pygame.draw.rect(
                pill_mask,
                (255, 255, 255, 255),
                (0, 0, roll_body_w, bubble_rect.height),
                border_radius=min(bubble_rad, max(2, roll_body_w // 2)),
            )
            interior.blit(pill_mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
            roll_surf.blit(interior, body_rect.topleft)

            alpha = max(0, min(255, round(255 * min(1.0, (1.0 - e) * 1.9))))
            roll_surf.set_alpha(alpha)
            tuck_x = round(min(tail_width + shadow_pad, self._avatar_size * 0.25) * e)
            self.screen.blit(roll_surf, (base_left - tuck_x, base_top))
            roll_surf.set_alpha(255)
            return

        # ── Phase 2: VISIBLE — single cached blit (zero per-frame allocations) ──
        if appear_t >= 0.999 and text_t >= 0.999:
            self.screen.blit(full_canvas, (base_left, base_top))
            return

        # ── Phase 1: APPEARING — spring emergence from tail tip + staggered text reveal ──
        if (
            self._bubble_work_canvas is None
            or self._bubble_work_canvas.get_size() != (canvas_w, canvas_h)
        ):
            self._bubble_work_canvas = pygame.Surface((canvas_w, canvas_h), pygame.SRCALPHA)
        canvas = self._bubble_work_canvas
        canvas.fill((0, 0, 0, 0))
        canvas.blit(body_canvas, (0, 0))

        local_rect = pygame.Rect(
            shadow_pad + tail_width, shadow_pad, bubble_rect.width, bubble_rect.height
        )
        if text_t > 0.01:
            inner_w = max(1, self._tagline_rect.width - self._bubble_padding_x * 2)
            bubble_lines = self._get_wrapped_lines(
                bubble_msg,
                self._font_setup_bubble,
                THEME_BUBBLE_TEXT,
                inner_w,
            )
            line_h = self._font_setup_bubble.get_linesize()
            text_ease = ease_progress(text_t, "ease_out_cubic")
            text_alpha = int(255 * text_ease)
            text_slide_y = round(BUBBLE_TEXT_SLIDE_PX * (1.0 - text_ease) * self._scale)
            text_block_h = len(bubble_lines) * line_h
            avail_h = max(1, local_rect.height - self._bubble_padding_y * 2)
            base_y = (
                local_rect.top
                + self._bubble_padding_y
                + max(0, (avail_h - text_block_h) // 2)
                + text_slide_y
            )
            if (
                self._bubble_text_canvas is None
                or self._bubble_text_canvas.get_size() != (canvas_w, canvas_h)
            ):
                self._bubble_text_canvas = pygame.Surface((canvas_w, canvas_h), pygame.SRCALPHA)
            text_layer = self._bubble_text_canvas
            text_layer.fill((0, 0, 0, 0))
            clip_rect = local_rect.inflate(
                -self._bubble_padding_x, -max(2, self._bubble_padding_y // 2)
            )
            text_layer.set_clip(clip_rect)
            for idx, line_surf in enumerate(bubble_lines):
                text_layer.blit(
                    line_surf,
                    (local_rect.left + self._bubble_padding_x, base_y + idx * line_h),
                )
            text_layer.set_clip(None)
            text_layer.set_alpha(text_alpha)
            canvas.blit(text_layer, (0, 0))
            text_layer.set_alpha(255)

        pivot_x = bubble_rect.left - tail_width
        pivot_y = bubble_rect.top + (local_tail_y - shadow_pad)
        if appear_t < 0.999:
            spring = _ease_out_back_soft(appear_t)
            scale = max(0.05, BUBBLE_SCALE_START + (1.0 - BUBBLE_SCALE_START) * spring)
            opacity = min(1.0, ease_progress(min(1.0, appear_t * 1.55), "ease_out_cubic"))
            sw = max(2, round(canvas_w * scale))
            sh = max(2, round(canvas_h * scale))
            scaled = pygame.transform.smoothscale(canvas, (sw, sh))
            scaled.set_alpha(int(255 * opacity))
            draw_x = round(pivot_x - shadow_pad * scale)
            draw_y = round(pivot_y - local_tail_y * scale)
            self.screen.blit(scaled, (draw_x, draw_y))
        else:
            self.screen.blit(canvas, (base_left, base_top))

    def _draw_setup_panel(self) -> None:
        padding = max(SPACE_SM, int(18 * self._scale))
        content_left = self._sidebar_rect.left + padding

        # Modern TIME CONTROL heading (subtle timer icon + tracked uppercase label)
        self.screen.blit(
            self._tc_heading_surf,
            (content_left, self._no_timer_label_y),
        )
        self._draw_time_dropdown_trigger()

        # Resolve dropdown animation progress (renders immediately if toggled without update)
        anim_t = (
            self._time_dropdown_anim
            if (self._time_dropdown_anim > 0.01 or not self._time_dropdown_open)
            else 1.0
        )

        # Draw lower controls underneath while closed or mid-transition
        if not self._time_dropdown_open or anim_t < 0.99:
            self._draw_label(
                "PLAY AS",
                (content_left, self._side_label_y),
                font=self._font_setup_label,
            )
            for button in self._side_buttons.values():
                button.draw(self.screen)

            self._btn_play.draw(self.screen)

        if self._time_dropdown_open or self._time_dropdown_anim > 0.01:
            self._draw_time_dropdown_menu(anim_t)

    def _draw_time_dropdown_trigger(self) -> None:
        btn = self._btn_time_dropdown
        btn.accent = self._time_dropdown_open
        rect = btn.base_rect
        press_offset = round(btn._pressed_t) if btn.press_feedback else 0
        draw_rect = rect.move(0, press_offset)
        radius = self._tc_panel_radius

        anim_t = (
            self._time_dropdown_anim
            if (self._time_dropdown_anim > 0.01 or not self._time_dropdown_open)
            else 1.0
        )

        # Soft diffused elevation shadow (Chess.com warm charcoal card depth)
        self.screen.blit(
            self._tc_trigger_shadow,
            self._tc_trigger_shadow.get_rect(center=draw_rect.center),
        )

        # Warm charcoal fill matching Chess.com reference (#3A3835 -> #44413D hover)
        base_fill = _lerp_tc_rgb(THEME_PANEL, TC_TRIGGER_HOVER, btn._hover_t * 0.90)
        fill_col = _lerp_tc_rgb(base_fill, TC_TRIGGER_OPEN, anim_t * 0.55)
        pygame.draw.rect(self.screen, fill_col, draw_rect, border_radius=radius)

        # Subtle warm top edge highlight
        if draw_rect.width > radius * 2 + 4:
            pygame.draw.line(
                self.screen,
                _lerp_tc_rgb(TC_TRIGGER_SPECULAR, TC_ACCENT, 0.18 * anim_t),
                (draw_rect.left + radius, draw_rect.top + 1),
                (draw_rect.right - radius, draw_rect.top + 1),
                width=1,
            )

        # Clean subtle resting border; highlights cleanly in emerald when expanded
        border_col = _lerp_tc_rgb(
            _lerp_tc_rgb(TC_TRIGGER_BORDER_IDLE, TC_BTN_BORDER_HOVER, btn._hover_t),
            TC_ACCENT,
            anim_t,
        )
        border_w = 2 if (self._time_dropdown_open or anim_t > 0.5) else 1
        btn.border_color = border_col
        pygame.draw.rect(
            self.screen, border_col, draw_rect, width=border_w, border_radius=radius
        )

        # Chess.com-style centered [icon + bold label (Category)] with crisp right chevron
        pad_x = max(10, round(16 * self._scale))
        cy = draw_rect.centery
        category = get_time_control_category(self._selected_time_control)
        chevron_r = max(5, round(7 * self._scale))
        chevron_cx = draw_rect.right - pad_x - chevron_r
        left_limit = draw_rect.left + pad_x
        right_limit = chevron_cx - chevron_r - max(8, round(10 * self._scale))

        if category in self._trigger_icons:
            icon = self._trigger_icons[category]
        else:
            icon = self._tc_trigger_no_timer_icon

        icon_w = icon.get_width()
        icon_gap = max(7, round(10 * self._scale))
        max_label_w = max(1, (right_limit - left_limit) - icon_w - icon_gap)
        label_text = self._ellipsize(
            format_time_control_label(self._selected_time_control),
            self._font_tc_trigger,
            max_label_w,
        )
        label_surf = self._get_cached_text(
            self._font_tc_trigger, label_text, TC_TEXT_PRIMARY
        )

        group_w = icon_w + icon_gap + label_surf.get_width()
        group_left = draw_rect.centerx - group_w // 2
        # Clamp safely between left padding and right chevron on narrow screens
        if group_left + group_w > right_limit:
            group_left = max(left_limit, right_limit - group_w)
        elif group_left < left_limit:
            group_left = left_limit

        self.screen.blit(icon, icon.get_rect(midleft=(group_left, cy)))
        self.screen.blit(
            label_surf,
            label_surf.get_rect(midleft=(group_left + icon_w + icon_gap, cy)),
        )

        # Clean bold Chess.com-style right chevron (rotates smoothly when expanded)
        chevron_col = _lerp_tc_rgb(TC_TEXT_SECONDARY, TC_TEXT_PRIMARY, max(anim_t, btn._hover_t * 0.5))
        self._draw_tc_chevron(self.screen, (chevron_cx, cy), chevron_r, chevron_col, anim_t)

    def _draw_time_dropdown_menu(self, anim_t: float = 1.0) -> None:
        panel = self._time_dropdown_panel_rect
        eased = ease_progress(anim_t, "ease_out_cubic")
        if eased <= 0.01:
            return

        # Reuse a single cached panel canvas (zero per-frame surface allocations)
        w, h = panel.size
        if self._tc_dropdown_canvas is None or self._tc_dropdown_canvas.get_size() != (w, h):
            self._tc_dropdown_canvas = pygame.Surface((w, h), pygame.SRCALPHA)
        panel_surf = self._tc_dropdown_canvas
        panel_surf.fill((0, 0, 0, 0))
        panel_surf.blit(self._tc_panel_card, (0, 0))

        ox, oy = panel.left, panel.top

        # Subtle divider separating No Timer from timed categories
        div_y = self._tc_divider_y - oy
        pygame.draw.line(
            panel_surf,
            TC_DIVIDER_COLOR,
            (self._dropdown_inner_left - ox, div_y),
            (self._dropdown_inner_left - ox + self._tc_grid_width, div_y),
            width=1,
        )

        # Category headers (aligned left with icons vertically centered)
        selected_cat = get_time_control_category(self._selected_time_control)
        icon_gap = max(6, round(8 * self._scale))
        for group_key, y in self._group_label_positions.items():
            local_y = y - oy
            row_cy = local_y + self._tc_header_row_h // 2
            icon = self._group_icons[group_key]
            icon_rect = icon.get_rect(midleft=(self._dropdown_inner_left - ox, row_cy))
            panel_surf.blit(icon, icon_rect)

            is_active_cat = group_key == selected_cat
            lbl_col = TC_TEXT_PRIMARY if is_active_cat else TC_TEXT_SECONDARY
            lbl_surf = self._get_cached_text(
                self._font_tc_category, group_key.title(), lbl_col
            )
            panel_surf.blit(
                lbl_surf,
                lbl_surf.get_rect(midleft=(icon_rect.right + icon_gap, row_cy)),
            )

        # Draw No Timer + all 9 timer preset buttons with sleek dark-emerald styling
        for value, button in self._time_buttons.items():
            self._draw_tc_option_button(panel_surf, value, button, ox, oy)

        # Apply smooth expand/collapse reveal (slide + height clip + fade)
        slide_y = round(-6.0 * (1.0 - eased) * self._scale)
        vis_h = max(1, round(h * (0.28 + 0.72 * eased)))

        shadow = self._tc_panel_shadow
        shadow_rect = shadow.get_rect(center=(panel.centerx, panel.centery + slide_y))
        if eased < 0.99:
            shadow.set_alpha(int(255 * eased))
            clip_shadow = pygame.Rect(
                shadow_rect.left,
                shadow_rect.top,
                shadow_rect.width,
                min(shadow_rect.height, vis_h + 28),
            )
            prev_clip = self.screen.get_clip()
            self.screen.set_clip(clip_shadow)
            self.screen.blit(shadow, shadow_rect.topleft)
            self.screen.set_clip(prev_clip)
            shadow.set_alpha(255)

            panel_surf.set_alpha(int(255 * min(1.0, eased * 1.15)))
            self.screen.blit(
                panel_surf,
                (panel.left, panel.top + slide_y),
                area=pygame.Rect(0, 0, w, vis_h),
            )
            panel_surf.set_alpha(255)
        else:
            self.screen.blit(shadow, shadow_rect.topleft)
            self.screen.blit(panel_surf, panel.topleft)

    def _draw_tc_option_button(
        self,
        surface: pygame.Surface,
        value: str,
        button: Button,
        ox: int,
        oy: int,
    ) -> None:
        """Render a single sleek Time Control option button onto the panel surface."""
        sel_t = self._time_btn_select_t.get(
            value, 1.0 if value == self._selected_time_control else 0.0
        )
        # Ensure immediate state reflection when drawn without intermediate update()
        if value == self._selected_time_control and sel_t < 0.05 and not self._time_dropdown_anim:
            sel_t = 1.0

        rect = button.base_rect.move(-ox, -oy)
        press_y = round(button._pressed_t) if button.press_feedback else 0
        if press_y:
            rect = rect.move(0, press_y)

        radius = min(self._tc_btn_radius, max(4, rect.height // 2))
        hover_t = button._hover_t

        # Layered fill: secondary dark panel -> subtle emerald tint when selected
        idle_fill = _lerp_tc_rgb(TC_BTN_BG, TC_BTN_HOVER, hover_t)
        active_fill = _lerp_tc_rgb(TC_SELECTED_BG, TC_SELECTED_HOVER, hover_t)
        fill_col = _lerp_tc_rgb(idle_fill, active_fill, sel_t)
        pygame.draw.rect(surface, fill_col, rect, border_radius=radius)

        # Subtle warm inner top specular edge
        if rect.width > radius * 2 + 2:
            top_line_col = _lerp_tc_rgb(
                (70, 67, 63), (48, 128, 98), sel_t
            )
            pygame.draw.line(
                surface,
                top_line_col,
                (rect.left + radius, rect.top + 1),
                (rect.right - radius, rect.top + 1),
                width=1,
            )

        # Refined warm border -> crisp emerald (#10B981) on active selection
        idle_border = _lerp_tc_rgb(TC_BTN_BORDER, TC_BTN_BORDER_HOVER, hover_t)
        border_col = _lerp_tc_rgb(idle_border, TC_ACCENT, sel_t)
        border_w = 2 if sel_t > 0.35 else 1
        pygame.draw.rect(surface, border_col, rect, width=border_w, border_radius=radius)

        # Label text + non-color selection indicator
        txt_col = _lerp_tc_rgb(TC_TEXT_PRIMARY, TC_TEXT_SELECTED, sel_t)
        lbl_surf = self._get_cached_text(self._font_tc_choice, value, txt_col)

        if value == "No Timer":
            # Centered icon + label; adds crisp check icon on right when selected
            icon = self._tc_no_timer_icon_active if sel_t > 0.45 else self._tc_no_timer_icon_idle
            gap = max(6, round(8 * self._scale))
            total_w = icon.get_width() + gap + lbl_surf.get_width()
            sx = rect.centerx - total_w // 2
            surface.blit(icon, icon.get_rect(midleft=(sx, rect.centery)))
            surface.blit(
                lbl_surf,
                lbl_surf.get_rect(midleft=(sx + icon.get_width() + gap, rect.centery)),
            )
            if sel_t > 0.05:
                chk = self._tc_check_icon.copy()
                chk.set_alpha(int(255 * sel_t))
                pad_r = max(9, round(12 * self._scale))
                surface.blit(
                    chk, chk.get_rect(midright=(rect.right - pad_r, rect.centery))
                )
        else:
            # Show non-color emerald indicator bar + checkmark/dot on selected preset
            if sel_t > 0.05:
                # Subtle left emerald accent pill bar (works cleanly even on narrow buttons)
                bar_h = max(12, int(rect.height * 0.48))
                bar_w = max(3, round(3 * self._scale))
                bar_rect = pygame.Rect(
                    rect.left + max(4, round(5 * self._scale)),
                    rect.centery - bar_h // 2,
                    bar_w,
                    bar_h,
                )
                bar_surf = pygame.Surface(bar_rect.size, pygame.SRCALPHA)
                pygame.draw.rect(
                    bar_surf,
                    (*TC_ACCENT, int(255 * sel_t)),
                    bar_surf.get_rect(),
                    border_radius=bar_w,
                )
                surface.blit(bar_surf, bar_rect.topleft)

                # If button has enough horizontal room, also render crisp emerald checkmark
                chk = self._tc_check_icon
                if rect.width >= lbl_surf.get_width() + chk.get_width() + 26:
                    chk_copy = chk.copy()
                    chk_copy.set_alpha(int(255 * sel_t))
                    pad_r = max(7, round(9 * self._scale))
                    surface.blit(
                        chk_copy,
                        chk_copy.get_rect(midright=(rect.right - pad_r, rect.centery)),
                    )

            surface.blit(lbl_surf, lbl_surf.get_rect(center=rect.center))

    def _build_tc_heading_surface(self) -> pygame.Surface:
        """Build cached 'TIME CONTROL' heading using custom transparent stopwatch icon."""
        # Crisp icon sized to scale (transparent background, never inside a square box)
        icon_sz = max(28, min(38, round(32 * max(0.9, self._scale))))
        icon_surf = self._load_tc_stopwatch_icon(icon_sz)
        tracking = max(1, round(1.5 * self._scale))
        text = "TIME CONTROL"
        glyphs = [
            self._font_tc_heading.render(ch, True, TC_TEXT_SECONDARY) for ch in text
        ]
        txt_w = sum(g.get_width() for g in glyphs) + tracking * max(0, len(glyphs) - 1)
        txt_h = max(g.get_height() for g in glyphs)
        gap = max(8, round(10 * self._scale))
        total_w = icon_surf.get_width() + gap + txt_w
        total_h = max(icon_surf.get_height(), txt_h)

        # Optically align text slightly below geometric center to balance the top stopwatch ring
        text_cy = min(
            total_h - txt_h // 2,
            total_h // 2 + max(1, round(icon_surf.get_height() * 0.08)),
        )
        surf = pygame.Surface((total_w, total_h), pygame.SRCALPHA)
        surf.blit(icon_surf, icon_surf.get_rect(midleft=(0, total_h // 2)))
        x = icon_surf.get_width() + gap
        for g in glyphs:
            surf.blit(g, g.get_rect(midleft=(x, text_cy)))
            x += g.get_width() + tracking
        return surf

    @staticmethod
    def _strip_white_stopwatch_background(surface: pygame.Surface) -> None:
        """Remove opaque white backdrop (outer + ring hole) with smooth edge defringing."""
        w, h = surface.get_size()
        corners = (
            surface.get_at((0, 0)),
            surface.get_at((w - 1, 0)),
            surface.get_at((0, h - 1)),
            surface.get_at((w - 1, h - 1)),
        )
        # Only strip when the source has an opaque white background
        if not all(c[3] >= 240 and min(c[0], c[1], c[2]) >= 245 for c in corners):
            return

        rgb = pygame.surfarray.array3d(surface).astype(np.float32)
        src_alpha = pygame.surfarray.array_alpha(surface).astype(np.float32)
        min_ch = np.min(rgb, axis=2)

        # Pure white background (outer corners + inner top hanging ring)
        white_bg = (min_ch >= 248.0) & (src_alpha >= 240.0)
        if not np.any(white_bg):
            return

        # 2-pixel neighborhood around pure white captures only anti-aliased edge pixels
        # (never touching interior cream clock face or metallic highlights).
        padded = np.pad(white_bg, 2, mode="constant", constant_values=False)
        near_white = np.zeros_like(white_bg)
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                near_white |= padded[2 + dx : 2 + dx + w, 2 + dy : 2 + dy + h]
        edge_zone = near_white & (~white_bg) & (min_ch > 180.0)

        new_alpha = src_alpha.copy()
        new_alpha[white_bg] = 0.0

        # Smoothly feather and defringe anti-aliased white-blended border pixels
        if np.any(edge_zone):
            edge_factor = np.clip((248.0 - min_ch[edge_zone]) / (248.0 - 180.0), 0.0, 1.0)
            new_alpha[edge_zone] = np.minimum(new_alpha[edge_zone], edge_factor * 255.0)
            safe_a = np.maximum(edge_factor, 0.15)[:, None]
            unpremul = (rgb[edge_zone] - (1.0 - safe_a) * 255.0) / safe_a
            rgb[edge_zone] = np.clip(unpremul, 0.0, 255.0)

        px_rgb = pygame.surfarray.pixels3d(surface)
        px_rgb[:, :, :] = rgb.astype(np.uint8)
        del px_rgb
        px_alpha = pygame.surfarray.pixels_alpha(surface)
        px_alpha[:, :] = new_alpha.astype(np.uint8)
        del px_alpha

    @classmethod
    def _load_tc_stopwatch_icon(cls, size: int) -> pygame.Surface:
        """Load assets/timecontrol.png preserving transparency with crisp multi-step scaling."""
        cache = getattr(cls, "_tc_stopwatch_cache", None)
        if cache is None:
            cache = {}
            cls._tc_stopwatch_cache = cache
        if size in cache:
            return cache[size]

        pre = cls._prepare_stopwatch_source()
        if pre is not None:
            try:
                raw = pre.convert_alpha() if pygame.display.get_surface() is not None else pre
                # Preserve exact aspect ratio and downsample in crisp halving steps
                rw, rh = raw.get_size()
                scale = size / max(1, max(rw, rh))
                tw = max(1, round(rw * scale))
                th = max(1, round(rh * scale))
                cur = raw
                while cur.get_width() > tw * 2 and cur.get_height() > th * 2:
                    cur = pygame.transform.smoothscale(
                        cur, (max(tw, cur.get_width() // 2), max(th, cur.get_height() // 2))
                    )
                final = pygame.transform.smoothscale(cur, (tw, th))
                if pygame.display.get_surface() is not None:
                    try:
                        final = final.convert_alpha()
                    except pygame.error:
                        pass
                cache[size] = final
                return final
            except Exception as exc:
                logger.warning("Failed to scale %s: %s", TC_STOPWATCH_ICON_FILE, exc)

        fallback = cls._build_tc_clock_icon(size)
        cache[size] = fallback
        return fallback

    @staticmethod
    def _build_tc_clock_icon(size: int) -> pygame.Surface:
        """Create a crisp 2x-supersampled minimalist stopwatch icon for the heading."""
        hi = max(24, size * 2)
        surf = pygame.Surface((hi, hi), pygame.SRCALPHA)
        cx, cy = hi // 2, int(hi * 0.56)
        r = int(hi * 0.36)
        stroke = max(2, hi // 11)
        # Top stopwatch crown
        pygame.draw.line(
            surf, TC_TEXT_SECONDARY, (cx - r // 2, cy - r - stroke), (cx + r // 2, cy - r - stroke), stroke
        )
        pygame.draw.line(
            surf, TC_TEXT_SECONDARY, (cx, cy - r - stroke), (cx, cy - r + 1), stroke
        )
        # Dial ring + crisp emerald minute hand
        pygame.draw.circle(surf, TC_TEXT_SECONDARY, (cx, cy), r, width=stroke)
        pygame.draw.line(surf, TC_ACCENT, (cx, cy), (cx, cy - int(r * 0.54)), stroke)
        pygame.draw.line(
            surf, TC_ACCENT, (cx, cy), (cx + int(r * 0.42), cy + int(r * 0.12)), stroke
        )
        return pygame.transform.smoothscale(surf, (size, size))

    @staticmethod
    def _build_tc_no_timer_icon(
        size: int, color: tuple[int, int, int]
    ) -> pygame.Surface:
        """Create a crisp 2x-supersampled untimed clock-slash icon."""
        hi = max(28, size * 2)
        surf = pygame.Surface((hi, hi), pygame.SRCALPHA)
        cx, cy = hi // 2, hi // 2
        r = int(hi * 0.38)
        stroke = max(2, hi // 10)
        pygame.draw.circle(surf, color, (cx, cy), r, width=stroke)
        pygame.draw.line(surf, color, (cx, cy), (cx, cy - int(r * 0.52)), stroke)
        pygame.draw.line(surf, color, (cx, cy), (cx + int(r * 0.44), cy), stroke)
        slash = int(r * 0.88)
        pygame.draw.line(
            surf, color, (cx - slash, cy + slash), (cx + slash, cy - slash), stroke
        )
        return pygame.transform.smoothscale(surf, (size, size))

    @staticmethod
    def _build_tc_check_icon(size: int) -> pygame.Surface:
        """Create a crisp 2x-supersampled emerald checkmark icon for selected presets."""
        hi = max(22, size * 2)
        surf = pygame.Surface((hi, hi), pygame.SRCALPHA)
        stroke = max(3, hi // 7)
        pts = (
            (int(hi * 0.16), int(hi * 0.54)),
            (int(hi * 0.40), int(hi * 0.78)),
            (int(hi * 0.84), int(hi * 0.24)),
        )
        pygame.draw.lines(surf, TC_ACCENT, False, pts, stroke)
        return pygame.transform.smoothscale(surf, (size, size))

    @staticmethod
    def _build_tc_panel_surfaces(
        size: tuple[int, int], radius: int, shadow_pad: int = 12
    ) -> tuple[pygame.Surface, pygame.Surface]:
        """Build cached soft warm-charcoal shadow + rounded layered dark panel surface."""
        w, h = max(1, size[0]), max(1, size[1])
        shadow = pygame.Surface((w + shadow_pad * 2, h + shadow_pad * 2), pygame.SRCALPHA)
        for spread, alpha, dy in ((8, 14, 5), (4, 24, 4), (1, 38, 2)):
            if spread > shadow_pad:
                continue
            pygame.draw.rect(
                shadow,
                (*TC_SHADOW_RGB, alpha),
                (
                    shadow_pad - spread,
                    shadow_pad - spread + dy,
                    w + spread * 2,
                    h + spread * 2,
                ),
                border_radius=radius + spread,
            )

        card = pygame.Surface((w, h), pygame.SRCALPHA)
        for y in range(h):
            t = y / max(1, h - 1)
            col = _lerp_tc_rgb(TC_PANEL_TOP, TC_PANEL_BG, t)
            pygame.draw.line(card, (*col, 250), (0, y), (w - 1, y))
        mask = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.rect(mask, (255, 255, 255, 255), (0, 0, w, h), border_radius=radius)
        card.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)

        # Delicate warm top edge specular highlight + refined warm border
        if w > radius * 2 + 4:
            pygame.draw.line(
                card, TC_PANEL_SPECULAR, (radius, 1), (w - radius, 1), width=1
            )
        pygame.draw.rect(
            card, TC_BORDER_SUBTLE, (0, 0, w, h), width=1, border_radius=radius
        )
        return shadow, card

    _tc_chevron_cache: dict[tuple[int, tuple[int, int, int], int], pygame.Surface] = {}

    @classmethod
    def _draw_tc_chevron(
        cls,
        surf: pygame.Surface,
        center: tuple[int, int],
        r: int,
        color: tuple[int, int, int],
        open_t: float,
    ) -> None:
        """Draw a cached antialiased chevron smoothly interpolating between closed (v) and open (^)."""
        eased = ease_progress(open_t, "ease_out_cubic")
        hi = max(24, r * 4)
        half_h = int(hi * 0.17 * (1.0 - 2.0 * eased))
        key = (r, color, half_h)
        scaled = cls._tc_chevron_cache.get(key)
        if scaled is None:
            tmp = pygame.Surface((hi, hi), pygame.SRCALPHA)
            cx, cy = hi // 2, hi // 2
            span = int(hi * 0.34)
            pts = (
                (cx - span, cy - half_h),
                (cx, cy + half_h),
                (cx + span, cy - half_h),
            )
            stroke = max(4, hi // 7)
            pygame.draw.lines(tmp, color, False, pts, stroke)
            for px, py in pts:
                pygame.draw.circle(tmp, color, (px, py), stroke // 2)
            out_sz = max(14, r * 2 + 2)
            scaled = pygame.transform.smoothscale(tmp, (out_sz, out_sz))
            if pygame.display.get_surface() is not None:
                try:
                    scaled = scaled.convert_alpha()
                except pygame.error:
                    pass
            if len(cls._tc_chevron_cache) >= 96:
                cls._tc_chevron_cache.clear()
            cls._tc_chevron_cache[key] = scaled
        surf.blit(scaled, scaled.get_rect(center=center))

    def _get_aa_rounded_rect(
        self,
        size: tuple[int, int],
        radius: int,
        fill_rgba: tuple[int, int, int, int] | None,
        border_rgba: tuple[int, int, int, int] | None = None,
        border_width: int = 1,
    ) -> pygame.Surface:
        """Render and cache a 2x-supersampled anti-aliased rounded box or mask."""
        w = max(1, int(size[0]))
        h = max(1, int(size[1]))
        rad = max(0, int(radius))
        bw = max(1, int(border_width))
        key = (w, h, rad, fill_rgba, border_rgba, bw)
        cached = self._ui_shape_cache.get(key)
        if cached is not None:
            return cached

        hi_w, hi_h = w * 2, h * 2
        hi_rad = max(0, min(rad * 2, min(w, h)))
        base_col = fill_rgba if fill_rgba is not None else border_rgba
        hi_surf = pygame.Surface((hi_w, hi_h), pygame.SRCALPHA)
        if base_col is not None:
            hi_surf.fill((base_col[0], base_col[1], base_col[2], 0))

        if fill_rgba is not None:
            pygame.draw.rect(
                hi_surf,
                fill_rgba,
                (0, 0, hi_w, hi_h),
                border_radius=hi_rad,
            )
        if border_rgba is not None:
            stroke = max(2, bw * 2)
            if fill_rgba is not None and border_rgba[3] < 255:
                border_surf = pygame.Surface((hi_w, hi_h), pygame.SRCALPHA)
                border_surf.fill((border_rgba[0], border_rgba[1], border_rgba[2], 0))
                pygame.draw.rect(
                    border_surf,
                    border_rgba,
                    (0, 0, hi_w, hi_h),
                    width=stroke,
                    border_radius=hi_rad,
                )
                hi_surf.blit(border_surf, (0, 0))
            else:
                pygame.draw.rect(
                    hi_surf,
                    border_rgba,
                    (0, 0, hi_w, hi_h),
                    width=stroke,
                    border_radius=hi_rad,
                )

        scaled = pygame.transform.smoothscale(hi_surf, (w, h))
        if pygame.display.get_surface() is not None:
            try:
                scaled = scaled.convert_alpha()
            except pygame.error:
                pass
        if len(self._ui_shape_cache) >= 128:
            self._ui_shape_cache.pop(next(iter(self._ui_shape_cache)))
        self._ui_shape_cache[key] = scaled
        return scaled

    def _get_scroll_fade(self, width: int, height: int, from_top: bool) -> pygame.Surface:
        """Return cached vertical edge fade overlay for the scrolled move list."""
        w = max(1, int(width))
        h = max(1, int(height))
        key = (w, h, bool(from_top))
        cached = self._scroll_fade_cache.get(key)
        if cached is not None:
            return cached

        strip = pygame.Surface((1, h), pygame.SRCALPHA)
        denom = max(1, h - 1)
        for y in range(h):
            frac = (y / denom) if from_top else ((h - 1 - y) / denom)
            alpha = max(0, min(255, round(235 * ((1.0 - frac) ** 1.6))))
            strip.set_at((0, y), (REV_PANEL_BG[0], REV_PANEL_BG[1], REV_PANEL_BG[2], alpha))
        scaled = pygame.transform.scale(strip, (w, h))
        if pygame.display.get_surface() is not None:
            try:
                scaled = scaled.convert_alpha()
            except pygame.error:
                pass
        if len(self._scroll_fade_cache) >= 16:
            self._scroll_fade_cache.pop(next(iter(self._scroll_fade_cache)))
        self._scroll_fade_cache[key] = scaled
        return scaled

    def _draw_started_panel(self) -> None:
        # 1. Quiet opening banner (typographic ECO separation, no boxed chip clutter)
        op_rad = max(8, round(10 * self._scale))
        opening_bg = self._get_aa_rounded_rect(
            self._opening_rect.size,
            op_rad,
            REV_OPENING_BG + (255,),
            REV_OPENING_BORDER + (255,),
            1,
        )
        self.screen.blit(opening_bg, self._opening_rect.topleft)

        pad_x = max(9, round(13 * self._scale))
        avail_w = max(40, self._opening_rect.width - pad_x * 2)

        def _fit_opening_lines(
            font: pygame.font.Font, text: str, color: tuple[int, int, int], max_w: int
        ) -> list[pygame.Surface]:
            lines = self._get_wrapped_lines(text, font, color, max_w)
            if len(lines) <= 2:
                return lines
            words = text.split()
            first_str = ""
            rest_idx = 0
            for idx, word in enumerate(words):
                cand = f"{first_str} {word}".strip()
                if first_str and font.size(cand)[0] > max_w:
                    rest_idx = idx
                    break
                first_str = cand
                rest_idx = idx + 1
            second_str = self._ellipsize(" ".join(words[rest_idx:]), font, max_w)
            return [
                self._get_cached_text(font, first_str, color),
                self._get_cached_text(font, second_str, color),
            ]

        op_font = self._font_opening
        if self._current_eco:
            eco_gap = max(8, round(10 * self._scale))
            eco_surf = self._get_cached_text(op_font, self._current_eco, REV_ECO_TEXT)
            title_avail_w = max(24, avail_w - eco_surf.get_width() - eco_gap)
            op_lines = self._get_wrapped_lines(
                self._current_opening, op_font, REV_OPENING_TEXT, title_avail_w
            )
            if len(op_lines) > 2:
                op_font = self._font_opening_compact
                eco_surf = self._get_cached_text(op_font, self._current_eco, REV_ECO_TEXT)
                title_avail_w = max(24, avail_w - eco_surf.get_width() - eco_gap)
                op_lines = _fit_opening_lines(
                    op_font, self._current_opening, REV_OPENING_TEXT, title_avail_w
                )
            title_x = self._opening_rect.left + pad_x + eco_surf.get_width() + eco_gap
            if len(op_lines) == 1:
                self.screen.blit(
                    eco_surf,
                    eco_surf.get_rect(
                        midleft=(self._opening_rect.left + pad_x, self._opening_rect.centery)
                    ),
                )
                self.screen.blit(
                    op_lines[0],
                    op_lines[0].get_rect(midleft=(title_x, self._opening_rect.centery)),
                )
            else:
                line_h = op_font.get_linesize()
                total_op_h = len(op_lines) * line_h
                start_y = self._opening_rect.top + max(
                    3, (self._opening_rect.height - total_op_h) // 2
                )
                first_cy = start_y + line_h // 2
                self.screen.blit(
                    eco_surf,
                    eco_surf.get_rect(midleft=(self._opening_rect.left + pad_x, first_cy)),
                )
                for idx, line_surf in enumerate(op_lines):
                    self.screen.blit(line_surf, (title_x, start_y + idx * line_h))
        else:
            op_lines = self._get_wrapped_lines(
                self._current_opening, op_font, REV_TEXT_MUTED, avail_w
            )
            if len(op_lines) > 2:
                op_font = self._font_opening_compact
                op_lines = _fit_opening_lines(
                    op_font, self._current_opening, REV_TEXT_MUTED, avail_w
                )
            if len(op_lines) == 1:
                self.screen.blit(
                    op_lines[0],
                    op_lines[0].get_rect(
                        midleft=(self._opening_rect.left + pad_x, self._opening_rect.centery)
                    ),
                )
            else:
                line_h = op_font.get_linesize()
                total_op_h = len(op_lines) * line_h
                start_y = self._opening_rect.top + max(
                    3, (self._opening_rect.height - total_op_h) // 2
                )
                for idx, line_surf in enumerate(op_lines):
                    self.screen.blit(
                        line_surf,
                        (self._opening_rect.left + pad_x, start_y + idx * line_h),
                    )

        # 2. Scrollable two-column SAN move list (clickable to review any ply)
        self._draw_move_list()

        # 2b. Unified matte 4-segment move-review dock (|<  <  >  >|)
        self._draw_review_bar()

        # 2c. On-demand post-game Analyze trigger (smoothly collapses as Move review opens)
        if self._can_show_analysis and self._analyze_bar_rect.height >= 4:
            self._draw_analyze_button()

        # 2d. Post-game two-segment PGN export dock directly beneath the notation board
        if self._sidebar_show_pgn:
            self._draw_pgn_export_bar()

        # 3. Quiet footer status / temporary notice
        if self._notice_text and self._notice_timer > 0:
            footer_text, footer_color = self._notice_text, REV_STATUS_ACCENT
        else:
            footer_text = self._status_text()
            if self._result_text:
                footer_color = REV_STATUS_ACCENT
            elif "Check" in footer_text:
                footer_color = REV_STATUS_CHECK
            else:
                footer_color = REV_STATUS_TEXT
        if footer_text:
            footer_pad_x = max(2, round(3 * self._scale))
            footer_surf = self._get_cached_text(
                self._font_small,
                self._ellipsize(
                    footer_text,
                    self._font_small,
                    max(20, self._footer_rect.width - footer_pad_x),
                ),
                footer_color,
            )
            self.screen.blit(
                footer_surf,
                footer_surf.get_rect(
                    midleft=(self._footer_rect.left + footer_pad_x, self._footer_rect.centery)
                ),
            )

        # 4. Lower control button (Resign during match, New Game when over)
        if self._game is not None and self._game.is_game_over:
            self._draw_labeled_icon_button(
                self._btn_resign, "New Game", icon_surface=self._action_icons["newgame"]
            )
        else:
            self._draw_labeled_icon_button(
                self._btn_resign, "Resign", icon_surface=self._action_icons["resign"]
            )

    def _draw_move_list(self) -> None:
        rect = self._moves_rect
        w = max(1, rect.width)
        h = max(1, rect.height)
        list_h = max(1, min(h, self._moves_list_h))
        radius = max(9, round(11 * self._scale))
        is_over = bool(self._game is not None and self._game.is_game_over)
        san_moves = self._game.san_moves if self._game is not None else []

        if self._moves_layer is None or self._moves_layer.get_size() != (w, h):
            self._moves_layer = pygame.Surface((w, h), pygame.SRCALPHA)
        layer = self._moves_layer
        layer.fill(REV_PANEL_BG + (255,))

        if not san_moves:
            hint = self._get_cached_text(
                self._font_move_num, "Make a move to start notation", REV_TEXT_MUTED
            )
            layer.blit(hint, hint.get_rect(center=(w // 2, list_h // 2)))
            max_scroll = 0
            total_pairs = 0
        else:
            compact = w < 200
            pad_x = 5 if compact else max(10, round(12 * self._scale))
            num_w = 22 if compact else max(28, round(34 * self._scale))
            num_right = pad_x + num_w - (2 if compact else max(4, round(6 * self._scale)))
            active_ply = self.viewed_ply
            reviewing = self.is_reviewing
            layer.set_clip(pygame.Rect(0, 0, w, list_h))

            total_pairs = (len(san_moves) + 1) // 2
            for pair_idx in range(total_pairs):
                local_row_y = (
                    self._moves_pad_y + pair_idx * self._move_row_h - self._move_scroll_y
                )
                if local_row_y + self._move_row_h <= 0 or local_row_y >= list_h:
                    continue

                local_row_rect = pygame.Rect(0, local_row_y, w, self._move_row_h)
                if pair_idx % 2 == 1:
                    pygame.draw.rect(layer, REV_ROW_ALT + (255,), local_row_rect)

                num_surf = self._get_cached_text(
                    self._font_move_num, f"{pair_idx + 1}.", REV_TEXT_MUTED
                )
                layer.blit(
                    num_surf,
                    num_surf.get_rect(midright=(num_right, local_row_rect.centery)),
                )

                show_badges = is_over and not compact and self._analysis_state == "revealed"
                badge_alpha = (
                    round(255 * ease_progress(min(1.0, self._analysis_reveal_t * 1.45), "ease_out_cubic"))
                    if show_badges
                    else 0
                )
                w_ply = pair_idx * 2
                w_key = self._ply_quality.get(w_ply + 1) if badge_alpha > 4 else None
                self._draw_san_cell(
                    san_moves[w_ply],
                    self._move_cell_rect(w_ply).move(-rect.left, -rect.top),
                    is_white=True,
                    active=(w_ply == active_ply),
                    hovered=(w_ply == self._hovered_move_ply),
                    review=(reviewing and w_ply == active_ply),
                    quality_key=w_key,
                    quality_alpha=badge_alpha,
                    target=layer,
                )

                b_ply = w_ply + 1
                if b_ply < len(san_moves):
                    b_key = self._ply_quality.get(b_ply + 1) if badge_alpha > 4 else None
                    self._draw_san_cell(
                        san_moves[b_ply],
                        self._move_cell_rect(b_ply).move(-rect.left, -rect.top),
                        is_white=False,
                        active=(b_ply == active_ply),
                        hovered=(b_ply == self._hovered_move_ply),
                        review=(reviewing and b_ply == active_ply),
                        quality_key=b_key,
                        quality_alpha=badge_alpha,
                        target=layer,
                    )

            max_scroll = self._max_move_scroll()
            if max_scroll > 0:
                fade_h = min(max(12, round(16 * self._scale)), max(1, list_h // 4))
                if self._move_scroll_y > 0:
                    layer.blit(self._get_scroll_fade(w, fade_h, True), (0, 0))
                if self._move_scroll_y < max_scroll:
                    layer.blit(self._get_scroll_fade(w, fade_h, False), (0, list_h - fade_h))
            layer.set_clip(None)

        if self._sidebar_show_summary and self._summary_rect.height > 0:
            local_sum = self._summary_rect.move(-rect.left, -rect.top)
            self._draw_sidebar_move_summary(layer, local_sum)

        mask = self._get_aa_rounded_rect((w, h), radius, (255, 255, 255, 255))
        layer.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        self.screen.blit(layer, rect.topleft)

        if max_scroll > 0:
            track_w = max(4, round(4 * self._scale))
            right_inset = max(5, round(6 * self._scale))
            v_inset = max(8, round(10 * self._scale))
            track_h = max(24, list_h - v_inset * 2)
            total_h = total_pairs * self._move_row_h + self._moves_pad_y * 2
            thumb_h = max(22, min(track_h, int(track_h * (list_h / max(1, total_h)))))
            ratio = self._move_scroll_y / max_scroll
            thumb_y = rect.top + v_inset + int((track_h - thumb_h) * ratio)
            thumb_x = rect.right - track_w - right_inset
            list_hit = pygame.Rect(rect.left, rect.top, w, list_h)
            thumb_col = (
                REV_SCROLL_THUMB_HOVER
                if list_hit.collidepoint(pygame.mouse.get_pos())
                else REV_SCROLL_THUMB
            )
            thumb_surf = self._get_aa_rounded_rect(
                (track_w, thumb_h), max(2, track_w // 2), thumb_col + (255,)
            )
            self.screen.blit(thumb_surf, (thumb_x, thumb_y))

        border_surf = self._get_aa_rounded_rect(
            (w, h), radius, None, REV_PANEL_BORDER + (255,), 1
        )
        self.screen.blit(border_surf, rect.topleft)

    def _get_quality_badge_icon(self, key: str, size: int) -> pygame.Surface:
        """Render and cache a crisp 4x-supersampled Chess.com-style circular classification badge."""
        d = max(10, int(size))
        cache_key = (key, d)
        cached = self._quality_badge_cache.get(cache_key)
        if cached is not None:
            return cached

        bg = _MOVE_QUALITY_COLORS.get(key, (129, 182, 76))
        rim = _MOVE_QUALITY_RIMS.get(key, (168, 214, 120))
        hi = max(84, d * 4)
        surf = pygame.Surface((hi, hi), pygame.SRCALPHA)
        surf.fill((*bg, 0))
        c = hi * 0.5
        rad = round(hi * 0.468)
        pygame.draw.circle(surf, (*bg, 255), (round(c), round(c)), rad)
        # Subtle inner lighting sheen on upper edge for modern medallion depth
        rim_w = max(3, round(hi * 0.042))
        pygame.draw.circle(surf, (*rim, 215), (round(c), round(c)), rad, width=rim_w)

        white = (252, 252, 250, 255)

        def _bang(nx: float, top_n: float, bot_n: float, cap_n: float) -> None:
            px = hi * nx
            cap_r = max(2, round(hi * cap_n))
            top_y = hi * top_n + cap_r
            dot_y = hi * bot_n - cap_r
            stem_bot = max(top_y + 1, dot_y - cap_r * 3.15)
            self._draw_aa_round_segment(surf, (px, top_y), (px, stem_bot), cap_r, white)
            pygame.draw.circle(surf, white, (round(px), round(dot_y)), max(2, round(cap_r * 1.05)))

        def _qmark(nx: float, top_n: float, bot_n: float, scale_w: float, cap_n: float) -> None:
            cx = hi * nx
            cap_r = max(2, round(hi * cap_n))
            top_y = hi * top_n + cap_r
            dot_y = hi * bot_n - cap_r
            rx = hi * 0.132 * scale_w
            ry = hi * 0.112
            cy_arc = top_y + ry
            start_deg = 196.0
            end_deg = 416.0
            steps = 28
            last_x, last_y = cx, cy_arc
            for i in range(steps + 1):
                ang = math.radians(start_deg + (end_deg - start_deg) * (i / steps))
                last_x = cx + math.cos(ang) * rx
                last_y = cy_arc + math.sin(ang) * ry
                pygame.draw.circle(surf, white, (round(last_x), round(last_y)), cap_r)
            stem_top_y = last_y + hi * 0.068
            stem_bot_y = max(stem_top_y, dot_y - cap_r * 3.1)
            ctrl_x, ctrl_y = cx, last_y + hi * 0.032
            for i in range(13):
                t = i / 12
                mt = 1.0 - t
                bx = mt * mt * last_x + 2 * mt * t * ctrl_x + t * t * cx
                by = mt * mt * last_y + 2 * mt * t * ctrl_y + t * t * stem_top_y
                pygame.draw.circle(surf, white, (round(bx), round(by)), cap_r)
            if stem_bot_y > stem_top_y:
                self._draw_aa_round_segment(surf, (cx, stem_top_y), (cx, stem_bot_y), cap_r, white)
            pygame.draw.circle(surf, white, (round(cx), round(dot_y)), max(2, round(cap_r * 1.05)))

        if key == "PLAYER_BRILLIANT":
            _bang(0.39, 0.23, 0.78, 0.056)
            _bang(0.61, 0.23, 0.78, 0.056)
        elif key == "PLAYER_GREAT":
            _bang(0.50, 0.21, 0.80, 0.070)
        elif key == "PLAYER_BEST":
            outer_r = hi * 0.315
            inner_r = hi * 0.142
            star_cy = hi * 0.518
            pts = []
            for i in range(10):
                ang = math.radians(-90.0 + i * 36.0)
                rr = outer_r if i % 2 == 0 else inner_r
                pts.append((c + math.cos(ang) * rr, star_cy + math.sin(ang) * rr))
            pygame.draw.polygon(surf, white, pts)
        elif key == "PLAYER_GOOD":
            cap_r = max(2, round(hi * 0.064))
            p0 = (hi * 0.28, hi * 0.52)
            p1 = (hi * 0.435, hi * 0.675)
            p2 = (hi * 0.725, hi * 0.345)
            self._draw_aa_round_segment(surf, p0, p1, cap_r, white)
            self._draw_aa_round_segment(surf, p1, p2, cap_r, white)
        elif key == "PLAYER_DUBIOUS":
            _qmark(0.39, 0.24, 0.77, 0.80, 0.050)
            _bang(0.665, 0.24, 0.77, 0.050)
        elif key == "PLAYER_MISTAKE":
            _qmark(0.50, 0.22, 0.79, 1.06, 0.062)
        else:  # PLAYER_BLUNDER
            _qmark(0.36, 0.25, 0.77, 0.76, 0.047)
            _qmark(0.64, 0.25, 0.77, 0.76, 0.047)

        out = pygame.transform.smoothscale(surf, (d, d))
        if pygame.display.get_surface() is not None:
            try:
                out = out.convert_alpha()
            except pygame.error:
                pass
        if len(self._quality_badge_cache) >= 64:
            self._quality_badge_cache.clear()
        self._quality_badge_cache[cache_key] = out
        return out

    @classmethod
    def _make_analyze_icon(cls, size: int, color: tuple[int, int, int]) -> pygame.Surface:
        """Create and cache a crisp 4x-supersampled magnifying-glass + sparkle icon."""
        cache_key = ("analyze_icon", size, color)
        if cache_key in cls._asset_cache:
            return cls._asset_cache[cache_key]
        hi = max(60, size * 4)
        surf = pygame.Surface((hi, hi), pygame.SRCALPHA)
        surf.fill((*color, 0))
        rgba = (*color, 255)
        stroke = max(4, round(hi * 0.082))
        cap_r = max(2, stroke // 2)
        cx, cy = hi * 0.44, hi * 0.44
        r = hi * 0.255
        pygame.draw.circle(surf, rgba, (round(cx), round(cy)), round(r), width=stroke)
        h0 = (cx + r * 0.70, cy + r * 0.70)
        h1 = (hi * 0.80, hi * 0.80)
        cls._draw_aa_round_segment(surf, h0, h1, cap_r, rgba)
        # Subtle 4-point star sparkle inside the lens
        sr_out = hi * 0.125
        sr_in = hi * 0.042
        pts = []
        for i in range(8):
            ang = math.radians(-90.0 + i * 45.0)
            rr = sr_out if i % 2 == 0 else sr_in
            pts.append((cx + math.cos(ang) * rr, cy + math.sin(ang) * rr))
        pygame.draw.polygon(surf, rgba, pts)
        out = pygame.transform.smoothscale(surf, (size, size))
        cls._asset_cache[cache_key] = out
        return out

    def _draw_analyze_button(self) -> None:
        """Draw the muted olive-sage on-demand Analyze button (fades out as review opens)."""
        rect = self._analyze_bar_rect
        alpha_f = max(0.0, min(1.0, 1.0 - ease_progress(self._analysis_expand_t, "ease_out_cubic") * 1.45))
        if alpha_f <= 0.02 or rect.height < 6:
            return
        rad = max(7, min(round(9 * self._scale), rect.height // 2))
        canvas = pygame.Surface(rect.size, pygame.SRCALPHA)
        local_btn = Button(
            pygame.Rect(0, 0, rect.width, rect.height),
            "",
            self._font_pgn_btn,
            color=(122, 160, 90),
            hover_color=(136, 174, 103),
            press_feedback=False,
        )
        local_btn._hover_t = self._btn_analyze._hover_t
        local_btn._pressed_t = self._btn_analyze._pressed_t
        icon_sz = max(13, min(rect.height - 10, round(15.5 * self._scale)))
        icon = self._make_analyze_icon(icon_sz, (248, 250, 245))
        prev_font = self._font_dlg_btn
        self._font_dlg_btn = self._font_pgn_btn
        self._draw_modern_dialog_button(
            canvas, local_btn, "Analyze", icon, primary=True, radius=rad
        )
        self._font_dlg_btn = prev_font
        if alpha_f < 0.995:
            canvas.set_alpha(round(255 * alpha_f))
        self.screen.blit(canvas, rect.topleft)

    def _draw_sidebar_move_summary(
        self, layer: pygame.Surface, area: pygame.Rect
    ) -> None:
        """Draw the animated post-game Move review drawer inside the notation board."""
        s = self._scale
        prev_clip = layer.get_clip()
        layer.set_clip(area)
        pygame.draw.rect(layer, (34, 32, 29, 255), area)
        pygame.draw.line(
            layer,
            REV_PANEL_BORDER + (255,),
            (area.left, area.top),
            (area.right, area.top),
            1,
        )

        pad_x = max(11, round(14 * s))
        expand_eased = ease_progress(self._analysis_expand_t, "ease_out_cubic")

        if self._analysis_state == "analyzing":
            scan_eased = ease_progress(self._analysis_scan_t, "ease_out_cubic")
            pct = min(100, round(scan_eased * 100))
            inner_w = max(80, area.width - pad_x * 2)
            bar_h = max(6, round(7 * s))
            cy = area.top + max(area.height // 2, self._target_summary_h // 2)
            lbl_y = cy - max(16, round(19 * s))
            icon_sz = max(13, round(15 * s))
            lens = self._make_analyze_icon(icon_sz, (164, 200, 130))
            lbl = self._get_cached_text(
                self._font_summary_hdr, "Analyzing moves...", (226, 221, 213)
            )
            layer.blit(lens, lens.get_rect(midleft=(area.left + pad_x, lbl_y)))
            layer.blit(
                lbl,
                lbl.get_rect(midleft=(area.left + pad_x + icon_sz + 7, lbl_y)),
            )
            pct_surf = self._get_cached_text(
                self._font_summary_num, f"{pct}%", (164, 200, 130)
            )
            layer.blit(pct_surf, pct_surf.get_rect(midright=(area.right - pad_x, lbl_y)))

            track_rect = pygame.Rect(area.left + pad_x, cy + 2, inner_w, bar_h)
            track_surf = self._get_aa_rounded_rect(
                track_rect.size, bar_h // 2, (48, 45, 41, 255), (66, 62, 56, 255), 1
            )
            layer.blit(track_surf, track_rect.topleft)
            fill_w = max(bar_h, round(inner_w * scan_eased))
            fill_surf = self._get_aa_rounded_rect(
                (min(inner_w, fill_w), bar_h), bar_h // 2, (129, 182, 76, 255)
            )
            layer.blit(fill_surf, track_rect.topleft)
            # Soft glowing sweep highlight along the leading edge of the scan bar
            glint_w = min(36, fill_w)
            glint_x = track_rect.left + min(inner_w, fill_w) - glint_w
            glint = self._get_aa_rounded_rect(
                (max(4, glint_w), bar_h), bar_h // 2, (194, 228, 154, 135)
            )
            layer.blit(glint, (glint_x, track_rect.top))
            layer.set_clip(prev_clip)
            return

        # Revealed (or smoothly collapsing) state
        hdr_alpha = (
            round(255 * ease_progress(min(1.0, self._analysis_reveal_t * 3.0), "ease_out_cubic"))
            if self._analysis_state == "revealed"
            else round(255 * expand_eased)
        )
        y = area.top + self._summary_pad_top
        hdr_surf = self._get_cached_text(
            self._font_summary_hdr, "Move review", (226, 221, 213)
        ).copy()
        hdr_surf.set_alpha(hdr_alpha)
        layer.blit(hdr_surf, (area.left + pad_x, y))

        hide_hovered = self._summary_hide_rect.collidepoint(pygame.mouse.get_pos())
        hide_col = (224, 219, 211) if hide_hovered else (142, 137, 129)
        hide_surf = self._get_cached_text(self._font_summary_lbl, "Hide", hide_col).copy()
        hide_surf.set_alpha(hdr_alpha)
        hdr_cy = y + hdr_surf.get_height() // 2
        hide_rect_local = hide_surf.get_rect(midright=(area.right - pad_x, hdr_cy))
        layer.blit(hide_surf, hide_rect_local)

        checked = len(self._evaluated_plies)
        if checked > 0:
            meta_txt = f"{checked} moves  ·  "
            meta_surf = self._get_cached_text(
                self._font_summary_lbl, meta_txt, (124, 119, 111)
            ).copy()
            meta_surf.set_alpha(hdr_alpha)
            if hide_rect_local.left - meta_surf.get_width() > area.left + pad_x + hdr_surf.get_width() + 8:
                layer.blit(meta_surf, meta_surf.get_rect(midright=(hide_rect_local.left, hdr_cy)))

        grid_top = y + hdr_surf.get_height() + self._summary_hdr_gap
        col_gap = max(14, round(20 * s))
        inner_w = max(80, area.width - pad_x * 2)
        col_w = (inner_w - col_gap) // 2
        left_x = area.left + pad_x
        right_x = left_x + col_w + col_gap
        right_w = area.right - pad_x - right_x

        has_brilliant = self._move_quality_counts.get("PLAYER_BRILLIANT", 0) > 0
        left_keys: tuple[tuple[str, str], ...] = (
            (
                ("PLAYER_BRILLIANT", "Brilliant"),
                ("PLAYER_GREAT", "Great"),
                ("PLAYER_BEST", "Best"),
                ("PLAYER_GOOD", "Good"),
            )
            if has_brilliant
            else (
                ("PLAYER_GREAT", "Great"),
                ("PLAYER_BEST", "Best"),
                ("PLAYER_GOOD", "Good"),
            )
        )
        right_keys: tuple[tuple[str, str], ...] = (
            ("PLAYER_DUBIOUS", "Inaccuracy"),
            ("PLAYER_MISTAKE", "Mistake"),
            ("PLAYER_BLUNDER", "Blunder"),
        )
        badge_sz = max(15, round(17.5 * s))
        badge_gap = max(6, round(8 * s))
        row_h = self._summary_row_h
        max_rows = max(len(left_keys), len(right_keys))

        for col_idx, (col_x, cw, items) in enumerate(
            ((left_x, col_w, left_keys), (right_x, right_w, right_keys))
        ):
            for row_idx, (key, label) in enumerate(items):
                if self._analysis_state == "revealed":
                    stagger = (row_idx * 0.11 + col_idx * 0.06)
                    raw_t = (self._analysis_reveal_t - stagger) / max(0.25, 1.0 - max_rows * 0.11)
                    rt = max(0.0, min(1.0, raw_t))
                    eased = ease_progress(rt, "ease_out_cubic")
                    # Gentle overshoot pop on the circular badge icon
                    pop_scale = 0.72 + 0.28 * eased + (0.09 * math.sin(rt * math.pi) if rt < 1.0 else 0.0)
                    slide_y = round((1.0 - eased) * 8.0 * s)
                else:
                    eased = expand_eased
                    pop_scale = 1.0
                    slide_y = 0

                if eased <= 0.01:
                    continue
                cy = grid_top + row_idx * row_h + row_h // 2 + slide_y
                target_count = int(self._move_quality_counts.get(key, 0))
                shown_count = (
                    round(target_count * eased)
                    if self._analysis_state == "revealed"
                    else target_count
                )
                has_any = target_count > 0

                base_badge = self._get_quality_badge_icon(key, badge_sz)
                draw_sz = max(8, round(badge_sz * pop_scale))
                badge = (
                    pygame.transform.smoothscale(base_badge, (draw_sz, draw_sz))
                    if draw_sz != badge_sz
                    else base_badge.copy()
                )
                badge_alpha = round((255 if has_any else 108) * eased)
                badge.set_alpha(badge_alpha)
                layer.blit(badge, badge.get_rect(center=(col_x + badge_sz // 2, cy)))

                lbl_col = (212, 207, 198) if has_any else (128, 123, 115)
                num_col = (242, 238, 230) if has_any else (106, 102, 95)
                txt_alpha = round(255 * eased)

                num_surf = self._get_cached_text(
                    self._font_summary_num, str(shown_count), num_col
                )
                if txt_alpha < 255:
                    num_surf = num_surf.copy()
                    num_surf.set_alpha(txt_alpha)
                layer.blit(num_surf, num_surf.get_rect(midright=(col_x + cw, cy)))

                max_lbl_w = max(24, cw - badge_sz - badge_gap - num_surf.get_width() - 6)
                lbl_surf = self._get_cached_text(
                    self._font_summary_lbl,
                    self._ellipsize(label, self._font_summary_lbl, max_lbl_w),
                    lbl_col,
                )
                if txt_alpha < 255:
                    lbl_surf = lbl_surf.copy()
                    lbl_surf.set_alpha(txt_alpha)
                layer.blit(
                    lbl_surf,
                    lbl_surf.get_rect(midleft=(col_x + badge_sz + badge_gap, cy)),
                )
        layer.set_clip(prev_clip)

    def _draw_pgn_export_bar(self) -> None:
        """Draw the unified matte two-segment Copy PGN / Save PGN dock below notation."""
        dock_r = max(8, round(10 * self._scale))
        dock_surf = self._get_aa_rounded_rect(
            self._pgn_bar_rect.size,
            dock_r,
            REV_DOCK_BG + (255,),
            REV_BTN_BORDER + (255,),
            1,
        )
        self.screen.blit(dock_surf, self._pgn_bar_rect.topleft)

        seg_r = max(5, round(7 * self._scale))
        icon_sz = max(13, round(14.5 * self._scale))
        icon_gap = max(5, round(7 * self._scale))
        compact = self._pgn_bar_rect.width < 200
        specs = (
            (
                self._btn_sidebar_copy_pgn,
                "copy",
                "Copied" if self._sidebar_copy_timer > 0.0 else ("Copy" if compact else "Copy PGN"),
                self._sidebar_copy_timer > 0.0,
            ),
            (
                self._btn_sidebar_save_pgn,
                "save",
                "Saved" if self._sidebar_save_timer > 0.0 else ("Save" if compact else "Save PGN"),
                self._sidebar_save_timer > 0.0,
            ),
        )
        for button, kind, label, confirmed in specs:
            rect = button.base_rect
            if confirmed:
                fill_col = REV_SEL_BG
                fg_col = (182, 212, 152)
            else:
                fill_col = _lerp_tc_rgb(REV_BTN_BG, REV_BTN_HOVER, button._hover_t)
                if button._pressed_t > 0.0:
                    fill_col = _lerp_tc_rgb(
                        fill_col, REV_BTN_PRESSED, min(1.0, button._pressed_t)
                    )
                fg_col = _lerp_tc_rgb(REV_ICON_ENABLED, REV_ICON_HOVER, button._hover_t)
            seg_surf = self._get_aa_rounded_rect(rect.size, seg_r, fill_col + (255,))
            self.screen.blit(seg_surf, rect.topleft)

            icon = self._make_pgn_icon("check" if confirmed else kind, icon_sz, fg_col)
            txt = self._get_cached_text(self._font_pgn_btn, label, fg_col)
            total_w = icon.get_width() + icon_gap + txt.get_width()
            sx = rect.centerx - total_w // 2
            self.screen.blit(icon, icon.get_rect(midleft=(sx, rect.centery)))
            self.screen.blit(
                txt, txt.get_rect(midleft=(sx + icon.get_width() + icon_gap, rect.centery))
            )

    @classmethod
    def _load_notation_piece_icon(
        cls,
        piece_letter: str,
        is_white: bool,
        size: int,
        color: tuple[int, int, int],
    ) -> pygame.Surface | None:
        """Render a crisp 3x-supersampled SVG piece figurine for move-list notation."""
        key = (f"san_piece:{piece_letter}:{'w' if is_white else 'b'}:{color}", (size, size))
        if key in cls._asset_cache:
            return cls._asset_cache[key]

        svg_name = f"{'w' if is_white else 'b'}{piece_letter.upper()}.svg"
        svg_path = ASSETS_DIR / svg_name
        if not svg_path.is_file():
            return None

        try:
            hi = max(44, size * 3)
            raw = _load_svg_at_size(svg_path, hi)
            alpha = pygame.surfarray.array_alpha(raw).astype(np.float32)
            rgb = pygame.surfarray.array3d(raw).astype(np.float32)
            lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

            tinted = pygame.Surface(raw.get_size(), pygame.SRCALPHA)
            dst_rgb = pygame.surfarray.pixels3d(tinted)
            dst_a = pygame.surfarray.pixels_alpha(tinted)

            if is_white:
                dst_rgb[:, :, 0] = color[0]
                dst_rgb[:, :, 1] = color[1]
                dst_rgb[:, :, 2] = color[2]
                dst_a[:, :] = np.clip(alpha, 0, 255).astype(np.uint8)
            else:
                is_detail = lum > 110.0
                body = (76, 73, 68)
                if color == REV_SEL_TEXT:
                    edge = (204, 210, 196)
                elif color == REV_REVIEW_TEXT:
                    edge = (208, 200, 186)
                else:
                    edge = (180, 175, 166)

                a_mask = alpha > 40.0
                inner1 = (
                    np.roll(a_mask, 1, axis=0)
                    & np.roll(a_mask, -1, axis=0)
                    & np.roll(a_mask, 1, axis=1)
                    & np.roll(a_mask, -1, axis=1)
                    & np.roll(a_mask, (1, 1), axis=(0, 1))
                    & np.roll(a_mask, (-1, 1), axis=(0, 1))
                    & np.roll(a_mask, (1, -1), axis=(0, 1))
                    & np.roll(a_mask, (-1, -1), axis=(0, 1))
                )
                inner2 = (
                    np.roll(a_mask, 2, axis=0)
                    & np.roll(a_mask, -2, axis=0)
                    & np.roll(a_mask, 2, axis=1)
                    & np.roll(a_mask, -2, axis=1)
                )
                rim1 = a_mask & (~inner1)
                rim2 = inner1 & (~inner2)
                mix = np.where(is_detail | rim1, 1.0, np.where(rim2, 0.45, 0.0))
                dst_rgb[:, :, 0] = np.round(body[0] + (edge[0] - body[0]) * mix).astype(np.uint8)
                dst_rgb[:, :, 1] = np.round(body[1] + (edge[1] - body[1]) * mix).astype(np.uint8)
                dst_rgb[:, :, 2] = np.round(body[2] + (edge[2] - body[2]) * mix).astype(np.uint8)
                dst_a[:, :] = np.clip(alpha, 0, 255).astype(np.uint8)

            del dst_rgb
            del dst_a

            bounds = tinted.get_bounding_rect(min_alpha=24)
            if bounds.width > 0 and bounds.height > 0:
                tinted = tinted.subsurface(bounds).copy()
            bw, bh = tinted.get_size()
            fit = size / max(1, max(bw, bh))
            tw = max(1, round(bw * fit))
            th = max(1, round(bh * fit))
            icon = pygame.transform.smoothscale(tinted, (tw, th))
            cls._asset_cache[key] = icon
            return icon
        except Exception:
            return None

    def _get_san_surface(
        self, san: str, active: bool, is_white: bool = True, review: bool = False
    ) -> pygame.Surface:
        """Render soft, naturally kerned SAN with 3x-supersampled SVG piece figurines."""
        state = "review" if (active and review) else ("live" if active else "idle")
        key = (san, is_white, state)
        cached = self._san_surface_cache.get(key)
        if cached is not None:
            return cached

        text_color = (
            REV_REVIEW_TEXT
            if state == "review"
            else (REV_SEL_TEXT if state == "live" else REV_TEXT_PRIMARY)
        )
        compact = self._moves_rect.width < 200
        icon_size = 11 if compact else max(13, round(14.5 * self._scale))
        icon_gap = 2 if compact else max(3, round(4 * self._scale))

        # Split SAN into ordered parts: ("icon", piece_letter) or ("text", substring)
        parts: list[tuple[str, str]] = []
        rest = san
        if rest and rest[0] in _PIECE_FIGURINES:
            parts.append(("icon", rest[0]))
            rest = rest[1:]
        if "=" in rest:
            head, tail = rest.split("=", 1)
            if head:
                parts.append(("text", head + "="))
            else:
                parts.append(("text", "="))
            if tail and tail[0] in _PIECE_FIGURINES:
                parts.append(("icon", tail[0]))
                if len(tail) > 1:
                    parts.append(("text", tail[1:]))
            elif tail:
                parts.append(("text", tail))
        elif rest:
            parts.append(("text", rest))

        rendered: list[tuple[str, pygame.Surface]] = []
        for kind, val in parts:
            if kind == "icon":
                icon = self._load_notation_piece_icon(val, is_white, icon_size, text_color)
                if icon is not None:
                    rendered.append(("icon", icon))
                    continue
                glyph = self._font_symbol.render(
                    _PIECE_FIGURINES.get(val, val), True, text_color
                )
                rendered.append(("text", glyph))
            else:
                rendered.append(("text", self._font_moves.render(val, True, text_color)))

        total_w = 0
        max_h = self._font_moves.get_height()
        for idx, (kind, s) in enumerate(rendered):
            total_w += s.get_width()
            if kind == "icon" and idx + 1 < len(rendered):
                total_w += icon_gap
            max_h = max(max_h, s.get_height())

        surf = pygame.Surface((max(1, total_w), max(1, max_h)), pygame.SRCALPHA)
        x = 0
        for idx, (kind, s) in enumerate(rendered):
            y = (max_h - s.get_height()) // 2
            surf.blit(s, (x, y))
            x += s.get_width()
            if kind == "icon" and idx + 1 < len(rendered):
                x += icon_gap

        self._san_surface_cache[key] = surf
        return surf

    def _draw_san_cell(
        self,
        san: str,
        cell_rect: pygame.Rect,
        active: bool,
        hovered: bool = False,
        is_white: bool = True,
        review: bool = False,
        quality_key: str | None = None,
        quality_alpha: int = 255,
        target: pygame.Surface | None = None,
    ) -> None:
        dest = target if target is not None else self.screen
        pill_r = max(5, round(7 * self._scale))
        pad_x = 4 if self._moves_rect.width < 200 else max(7, round(9 * self._scale))
        text_surf = self._get_san_surface(
            san, active, is_white=is_white, review=review
        )

        if active:
            fill, border = (
                (REV_REVIEW_BG, REV_REVIEW_BORDER)
                if review
                else (REV_SEL_BG, REV_SEL_BORDER)
            )
            pill_surf = self._get_aa_rounded_rect(
                cell_rect.size, pill_r, fill + (255,), border + (185,), 1
            )
            dest.blit(pill_surf, cell_rect.topleft)
        elif hovered:
            hover_surf = self._get_aa_rounded_rect(
                cell_rect.size, pill_r, REV_ROW_HOVER + (255,)
            )
            dest.blit(hover_surf, cell_rect.topleft)

        badge_sz = max(12, round(13.5 * self._scale))
        badge_reserve = (badge_sz + 5) if quality_key is not None else 0
        max_w = max(1, cell_rect.width - pad_x * 2 - badge_reserve)
        if text_surf.get_width() > max_w:
            area = pygame.Rect(0, 0, max_w, text_surf.get_height())
            dest.blit(
                text_surf,
                (cell_rect.left + pad_x, cell_rect.centery - text_surf.get_height() // 2),
                area=area,
            )
        else:
            dest.blit(
                text_surf,
                text_surf.get_rect(midleft=(cell_rect.left + pad_x, cell_rect.centery)),
            )
        if quality_key is not None and quality_alpha > 4:
            badge = self._get_quality_badge_icon(quality_key, badge_sz)
            if quality_alpha < 255:
                badge = badge.copy()
                badge.set_alpha(quality_alpha)
            badge_cx = cell_rect.right - pad_x - badge_sz // 2 + 2
            dest.blit(badge, badge.get_rect(center=(badge_cx, cell_rect.centery)))

    def _draw_review_bar(self) -> None:
        """Draw unified matte 4-segment review dock (first, prev, next, last)."""
        total = len(self._game.move_history) if self._game is not None else 0
        viewed = self.viewed_ply
        can_back = total > 0 and viewed >= 0
        can_fwd = total > 0 and viewed < total - 1
        enabled_map = {
            "first": can_back,
            "prev": can_back,
            "next": can_fwd,
            "last": can_fwd,
        }
        dock_r = max(8, round(10 * self._scale))
        dock_surf = self._get_aa_rounded_rect(
            self._review_bar_rect.size,
            dock_r,
            REV_DOCK_BG + (255,),
            REV_BTN_BORDER + (255,),
            1,
        )
        self.screen.blit(dock_surf, self._review_bar_rect.topleft)

        seg_r = max(5, round(7 * self._scale))
        icon_sz = max(14, round(16.5 * self._scale))

        for key, button in self._review_buttons.items():
            enabled = enabled_map[key]
            rect = button.base_rect
            if not enabled:
                icon_col = REV_ICON_DISABLED
            else:
                fill_col = _lerp_tc_rgb(REV_BTN_BG, REV_BTN_HOVER, button._hover_t)
                if button._pressed_t > 0.0:
                    fill_col = _lerp_tc_rgb(
                        fill_col, REV_BTN_PRESSED, min(1.0, button._pressed_t)
                    )
                seg_surf = self._get_aa_rounded_rect(rect.size, seg_r, fill_col + (255,))
                self.screen.blit(seg_surf, rect.topleft)
                icon_col = _lerp_tc_rgb(REV_ICON_ENABLED, REV_ICON_HOVER, button._hover_t)

            icon_surf = self._get_review_nav_icon(key, icon_sz, icon_col)
            self.screen.blit(icon_surf, icon_surf.get_rect(center=rect.center))

    def _get_review_nav_icon(
        self,
        kind: str,
        size: int,
        color: tuple[int, int, int],
    ) -> pygame.Surface:
        """Render and cache a crisp 4x-supersampled symmetrically centered review icon."""
        cache_key = (kind, size, color)
        cached = self._review_icon_cache.get(cache_key)
        if cached is not None:
            return cached

        hi = max(48, size * 4)
        surf = pygame.Surface((hi, hi), pygame.SRCALPHA)
        cx, cy = hi // 2, hi // 2
        stroke = max(4, round(hi * 0.105))
        cap_r = max(2, stroke // 2)
        h = int(hi * 0.30)
        w = int(hi * 0.22)
        gap = int(hi * 0.10)

        def draw_rounded_chevron(tip_x: int, back_x: int) -> None:
            pts = ((back_x, cy - h), (tip_x, cy), (back_x, cy + h))
            pygame.draw.lines(surf, color, False, pts, stroke)
            for px, py in pts:
                pygame.draw.circle(surf, color, (px, py), cap_r)

        if kind == "prev":
            draw_rounded_chevron(cx - w // 2, cx + w - w // 2)
        elif kind == "next":
            draw_rounded_chevron(cx + w // 2, cx - w + w // 2)
        elif kind == "first":
            span = gap + w
            bar_x = cx - span // 2
            pygame.draw.line(surf, color, (bar_x, cy - h), (bar_x, cy + h), stroke)
            pygame.draw.circle(surf, color, (bar_x, cy - h), cap_r)
            pygame.draw.circle(surf, color, (bar_x, cy + h), cap_r)
            draw_rounded_chevron(bar_x + gap, bar_x + span)
        elif kind == "last":
            span = gap + w
            bar_x = cx + span // 2
            pygame.draw.line(surf, color, (bar_x, cy - h), (bar_x, cy + h), stroke)
            pygame.draw.circle(surf, color, (bar_x, cy - h), cap_r)
            pygame.draw.circle(surf, color, (bar_x, cy + h), cap_r)
            draw_rounded_chevron(bar_x - gap, bar_x - span)

        final = pygame.transform.smoothscale(surf, (size, size))
        if len(self._review_icon_cache) >= 96:
            self._review_icon_cache.pop(next(iter(self._review_icon_cache)))
        self._review_icon_cache[cache_key] = final
        return final

    # ------------------------------------------------------------------
    # Modern Game Over Dialog — fonts, icons, responsive layout & draw
    # ------------------------------------------------------------------

    @classmethod
    def _load_dialog_font(cls, size: int, weight: str = "regular") -> pygame.font.Font:
        """Load crisp UI typography using true system font-weight files when available."""
        size = max(10, size)
        if weight not in cls._dialog_font_path_cache:
            resolved: str | None = None
            if weight == "bold":
                resolved = pygame.font.match_font("Segoe UI", bold=True)
            elif weight == "semibold":
                resolved = pygame.font.match_font("Segoe UI Semibold")
            else:
                reg_path = pygame.font.match_font("Segoe UI")
                if reg_path and reg_path.lower().endswith("segoeuil.ttf"):
                    alt = Path(reg_path).with_name("segoeui.ttf")
                    if alt.is_file():
                        reg_path = str(alt)
                resolved = reg_path
            cls._dialog_font_path_cache[weight] = resolved

        font_path = cls._dialog_font_path_cache[weight]
        if font_path:
            return pygame.font.Font(font_path, size)
        return pygame.font.SysFont(UI_FONT_FAMILY, size, bold=(weight != "regular"))

    @classmethod
    def _make_dialog_result_icon(cls, category: str, size: int) -> pygame.Surface:
        """Create and cache a crisp 4x-supersampled minimalist result emblem."""
        cache_key = (f"dialog_result_v2:{category}", (size, size))
        if cache_key in cls._asset_cache:
            return cls._asset_cache[cache_key]

        hi = max(128, size * 4)
        surf = pygame.Surface((hi, hi), pygame.SRCALPHA)
        cx, cy = hi // 2, hi // 2
        radius = hi // 2 - 4

        if category == "win":
            ring_rgb = (146, 186, 108)
            fg = (226, 190, 104, 255)
            surf.fill((*ring_rgb, 0))
            pygame.draw.circle(surf, (*ring_rgb, 26), (cx, cy), radius)
            pygame.draw.circle(surf, (*ring_rgb, 78), (cx, cy), radius, width=max(3, hi // 44))
            top_y = hi * 0.275
            bot_y = hi * 0.565
            half_top = hi * 0.175
            pts: list[tuple[float, float]] = [(cx - half_top, top_y), (cx + half_top, top_y)]
            steps = 20
            for i in range(steps + 1):
                ang = (i / steps) * math.pi
                pts.append((cx + math.cos(ang) * half_top, top_y + (math.sin(ang) ** 0.78) * (bot_y - top_y)))
            pygame.draw.polygon(surf, fg, pts)
            sw = max(4, round(hi * 0.040))
            for side in (-1, 1):
                h_pts = []
                for i in range(15):
                    ang = -math.pi * 0.48 + (i / 14) * math.pi * 0.96
                    hx = cx + side * (half_top - sw * 0.25 + math.cos(ang) * hi * 0.095)
                    hy = top_y + hi * 0.115 + math.sin(ang) * hi * 0.088
                    h_pts.append((hx, hy))
                pygame.draw.lines(surf, fg, False, h_pts, sw)
            stem = (
                (cx - hi * 0.032, bot_y - 2),
                (cx + hi * 0.032, bot_y - 2),
                (cx + hi * 0.046, hi * 0.675),
                (cx - hi * 0.046, hi * 0.675),
            )
            pygame.draw.polygon(surf, fg, stem)
            base_w = round(hi * 0.27)
            base_h = max(6, round(hi * 0.056))
            pygame.draw.rect(
                surf,
                fg,
                (cx - base_w // 2, round(hi * 0.672), base_w, base_h),
                border_radius=base_h // 2,
            )
        elif category == "loss":
            ring_rgb = (212, 110, 102)
            fg = (222, 124, 116, 255)
            surf.fill((*ring_rgb, 0))
            pygame.draw.circle(surf, (*ring_rgb, 26), (cx, cy), radius)
            pygame.draw.circle(surf, (*ring_rgb, 78), (cx, cy), radius, width=max(3, hi // 44))
            sw = max(4, round(hi * 0.044))
            pole_x0 = round(hi * 0.35)
            pole_top = round(hi * 0.27)
            pole_bot = round(hi * 0.73)
            pygame.draw.line(surf, fg, (pole_x0, pole_top), (pole_x0, pole_bot), sw)
            pygame.draw.circle(surf, fg, (pole_x0, pole_top), sw // 2)
            pygame.draw.circle(surf, fg, (pole_x0, pole_bot), sw // 2)
            flag_pts = (
                (pole_x0 + sw // 2 - 1, pole_top + round(hi * 0.015)),
                (round(hi * 0.68), pole_top + round(hi * 0.075)),
                (round(hi * 0.61), pole_top + round(hi * 0.165)),
                (round(hi * 0.68), pole_top + round(hi * 0.255)),
                (pole_x0 + sw // 2 - 1, pole_top + round(hi * 0.295)),
            )
            pygame.draw.polygon(surf, fg, flag_pts)
        else:
            ring_rgb = (158, 174, 192)
            fg = (182, 196, 212, 255)
            surf.fill((*ring_rgb, 0))
            pygame.draw.circle(surf, (*ring_rgb, 24), (cx, cy), radius)
            pygame.draw.circle(surf, (*ring_rgb, 74), (cx, cy), radius, width=max(3, hi // 44))
            bar_w = round(hi * 0.38)
            bar_h = max(6, round(hi * 0.064))
            gap = round(hi * 0.088)
            pygame.draw.rect(
                surf, fg, (cx - bar_w // 2, cy - gap // 2 - bar_h, bar_w, bar_h), border_radius=bar_h // 2
            )
            pygame.draw.rect(
                surf, fg, (cx - bar_w // 2, cy + gap // 2, bar_w, bar_h), border_radius=bar_h // 2
            )

        final = pygame.transform.smoothscale(surf, (size, size))
        cls._asset_cache[cache_key] = final
        return final

    @classmethod
    def _make_crown_badge(cls, size: int) -> pygame.Surface:
        """Create and cache a sleek 4x-supersampled champagne-gold crown emblem."""
        cache_key = ("dialog_crown_v2", (size, size))
        if cache_key in cls._asset_cache:
            return cls._asset_cache[cache_key]

        hi = max(64, size * 4)
        gold = (228, 192, 104)
        surf = pygame.Surface((hi, hi), pygame.SRCALPHA)
        surf.fill((*gold, 0))
        left_x = hi * 0.18
        right_x = hi * 0.82
        base_y = hi * 0.78
        l_tip = (hi * 0.14, hi * 0.38)
        m_tip = (hi * 0.50, hi * 0.24)
        r_tip = (hi * 0.86, hi * 0.38)
        pts = (
            (left_x, base_y),
            l_tip,
            (hi * 0.34, hi * 0.55),
            m_tip,
            (hi * 0.66, hi * 0.55),
            r_tip,
            (right_x, base_y),
        )
        pygame.draw.polygon(surf, (*gold, 255), pts)
        band_h = max(4, round(hi * 0.085))
        pygame.draw.rect(
            surf,
            (*gold, 255),
            (round(left_x), round(base_y - band_h * 0.4), round(right_x - left_x), band_h),
            border_radius=band_h // 2,
        )
        dot_r = max(3, round(hi * 0.048))
        for tx, ty in (l_tip, m_tip, r_tip):
            pygame.draw.circle(surf, (*gold, 255), (round(tx), round(ty)), dot_r)
        final = pygame.transform.smoothscale(surf, (size, size))
        cls._asset_cache[cache_key] = final
        return final

    @classmethod
    def _draw_aa_round_segment(
        cls,
        surf: pygame.Surface,
        p0: tuple[float, float],
        p1: tuple[float, float],
        radius: int,
        rgba: tuple[int, int, int, int],
    ) -> None:
        dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        steps = max(4, int(dist))
        for k in range(steps + 1):
            t = k / steps
            px = round(p0[0] + (p1[0] - p0[0]) * t)
            py = round(p0[1] + (p1[1] - p0[1]) * t)
            pygame.draw.circle(surf, rgba, (px, py), radius)

    @classmethod
    def _make_replay_icon(cls, size: int, color: tuple[int, int, int]) -> pygame.Surface:
        """Create and cache a crisp 4x-supersampled circular refresh arrow stroke icon."""
        cache_key = ("dialog_replay_v2", size, color)
        if cache_key in cls._asset_cache:
            return cls._asset_cache[cache_key]

        hi = max(64, size * 4)
        surf = pygame.Surface((hi, hi), pygame.SRCALPHA)
        surf.fill((*color, 0))
        cx, cy = hi * 0.5, hi * 0.5
        r = hi * 0.31
        cap_r = max(2, round(hi * 0.042))
        rgba = (*color, 255)
        start_deg = 32.0
        end_deg = 316.0
        steps = 56
        for i in range(steps + 1):
            ang = math.radians(start_deg + (end_deg - start_deg) * (i / steps))
            pygame.draw.circle(surf, rgba, (round(cx + math.cos(ang) * r), round(cy + math.sin(ang) * r)), cap_r)
        tip_ang = math.radians(end_deg)
        tx = cx + math.cos(tip_ang) * r
        ty = cy + math.sin(tip_ang) * r
        # Backward unit tangent along clockwise sweep in y-down screen coordinates
        bx = math.sin(tip_ang)
        by = -math.cos(tip_ang)
        arm = hi * 0.145
        for spread in (-0.72, 0.72):
            cs, sn = math.cos(spread), math.sin(spread)
            ex = tx + (bx * cs - by * sn) * arm
            ey = ty + (bx * sn + by * cs) * arm
            cls._draw_aa_round_segment(surf, (tx, ty), (ex, ey), cap_r, rgba)
        final = pygame.transform.smoothscale(surf, (size, size))
        cls._asset_cache[cache_key] = final
        return final

    @classmethod
    def _make_bot_icon(cls, size: int, color: tuple[int, int, int]) -> pygame.Surface:
        """Load and cache the user's 'New Bot' icon asset with crisp multi-stage downscaling."""
        cache_key = (f"dialog_bot_icon:{DIALOG_ROBOT_ICON_FILE}", (size, size))
        if cache_key in cls._asset_cache:
            return cls._asset_cache[cache_key]

        path = ASSETS_DIR / DIALOG_ROBOT_ICON_FILE
        if path.is_file():
            raw = cls._get_raw_image(DIALOG_ROBOT_ICON_FILE)
            image = raw.convert_alpha() if pygame.display.get_surface() is not None else raw.copy()
            w, h = image.get_size()
            corner_alpha = min(
                image.get_at((0, 0))[3],
                image.get_at((w - 1, 0))[3],
                image.get_at((0, h - 1))[3],
                image.get_at((w - 1, h - 1))[3],
            )
            if corner_alpha >= 240:
                side = min(w, h)
                crop_side = max(1, round(side * 0.78))
                crop_x = (w - crop_side) // 2
                crop_y = min(h - crop_side, max(0, round((h - side) // 2 + side * 0.04)))
                image = image.subsurface(pygame.Rect(crop_x, crop_y, crop_side, crop_side)).copy()

                hi = max(96, size * 4)
                cur = crop_side
                while cur > hi * 2:
                    cur //= 2
                    image = pygame.transform.smoothscale(image, (cur, cur))
                hi_img = pygame.transform.smoothscale(image, (hi, hi))

                center = (hi // 2, hi // 2)
                radius = hi // 2
                mask = pygame.Surface((hi, hi), pygame.SRCALPHA)
                pygame.draw.circle(mask, (255, 255, 255, 255), center, radius)
                hi_img.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)

                rim_w = max(3, round(hi * 0.05))
                pygame.draw.circle(
                    hi_img, (86, 178, 140, 200), center, radius - 1, width=rim_w
                )
                icon = pygame.transform.smoothscale(hi_img, (size, size))
                cls._asset_cache[cache_key] = icon
                return icon

            bounds = image.get_bounding_rect(min_alpha=8)
            if bounds.width > 0 and bounds.height > 0:
                image = image.subsurface(bounds).copy()
            bw, bh = image.get_size()
            mid_side = max(128, size * 4)
            if max(bw, bh) > mid_side:
                mid_scale = mid_side / max(bw, bh)
                image = pygame.transform.smoothscale(
                    image,
                    (max(1, round(bw * mid_scale)), max(1, round(bh * mid_scale))),
                )
                bw, bh = image.get_size()
            fit_scale = min(size / max(1, bw), size / max(1, bh))
            scaled = pygame.transform.smoothscale(
                image,
                (
                    max(1, min(size, round(bw * fit_scale))),
                    max(1, min(size, round(bh * fit_scale))),
                ),
            )
            icon = pygame.Surface((size, size), pygame.SRCALPHA)
            icon.blit(scaled, scaled.get_rect(center=(size // 2, size // 2)))
            cls._asset_cache[cache_key] = icon
            return icon

        hi = max(24, size * 2)
        surf = pygame.Surface((hi, hi), pygame.SRCALPHA)
        cx = hi // 2
        stroke = max(3, hi // 14)
        pygame.draw.line(surf, color, (cx, int(hi * 0.14)), (cx, int(hi * 0.30)), stroke)
        pygame.draw.circle(surf, color, (cx, int(hi * 0.14)), max(3, hi // 12))
        head = pygame.Rect(int(hi * 0.16), int(hi * 0.30), int(hi * 0.68), int(hi * 0.56))
        pygame.draw.rect(surf, color, head, width=stroke, border_radius=max(6, hi // 6))
        final = pygame.transform.smoothscale(surf, (size, size))
        cls._asset_cache[cache_key] = final
        return final

    @classmethod
    def _make_pgn_icon(
        cls, kind: str, size: int, color: tuple[int, int, int]
    ) -> pygame.Surface:
        """Create and cache crisp 4x-supersampled copy, save/download, or check icons."""
        cache_key = (f"pgn_icon:{kind}", size, color)
        if cache_key in cls._asset_cache:
            return cls._asset_cache[cache_key]

        hi = max(56, size * 4)
        surf = pygame.Surface((hi, hi), pygame.SRCALPHA)
        surf.fill((*color, 0))
        stroke = max(4, round(hi * 0.082))
        cap_r = max(2, stroke // 2)
        col = (*color, 255)
        if kind == "copy":
            front = pygame.Rect(round(hi * 0.34), round(hi * 0.34), round(hi * 0.46), round(hi * 0.48))
            pygame.draw.rect(surf, col, front, width=stroke, border_radius=round(hi * 0.09))
            bx0, by0 = hi * 0.20, hi * 0.18
            bx1, by1 = hi * 0.63, hi * 0.64
            back_col = (*color, 205)
            cls._draw_aa_round_segment(surf, (bx0, by1), (bx0, by0), cap_r, back_col)
            cls._draw_aa_round_segment(surf, (bx0, by0), (bx1, by0), cap_r, back_col)
        elif kind == "save":
            cx = hi * 0.50
            top_y = hi * 0.18
            mid_y = hi * 0.58
            arm = hi * 0.145
            cls._draw_aa_round_segment(surf, (cx, top_y), (cx, mid_y), cap_r, col)
            cls._draw_aa_round_segment(surf, (cx - arm, mid_y - arm), (cx, mid_y), cap_r, col)
            cls._draw_aa_round_segment(surf, (cx + arm, mid_y - arm), (cx, mid_y), cap_r, col)
            tx0, tx1 = hi * 0.20, hi * 0.80
            ty0, ty1 = hi * 0.64, hi * 0.80
            cls._draw_aa_round_segment(surf, (tx0, ty0), (tx0, ty1), cap_r, col)
            cls._draw_aa_round_segment(surf, (tx0, ty1), (tx1, ty1), cap_r, col)
            cls._draw_aa_round_segment(surf, (tx1, ty1), (tx1, ty0), cap_r, col)
        else:
            p0 = (hi * 0.21, hi * 0.52)
            p1 = (hi * 0.42, hi * 0.73)
            p2 = (hi * 0.79, hi * 0.29)
            cls._draw_aa_round_segment(surf, p0, p1, cap_r, col)
            cls._draw_aa_round_segment(surf, p1, p2, cap_r, col)
        final = pygame.transform.smoothscale(surf, (size, size))
        cls._asset_cache[cache_key] = final
        return final

    @classmethod
    def _make_close_icon(cls, size: int, color: tuple[int, int, int]) -> pygame.Surface:
        """Create and cache a crisp 4x-supersampled slender 'x' icon."""
        cache_key = ("dialog_close_v2", size, color)
        if cache_key in cls._asset_cache:
            return cls._asset_cache[cache_key]

        hi = max(56, size * 4)
        surf = pygame.Surface((hi, hi), pygame.SRCALPHA)
        surf.fill((*color, 0))
        pad = hi * 0.24
        cap_r = max(2, round(hi * 0.042))
        rgba = (*color, 255)
        cls._draw_aa_round_segment(surf, (pad, pad), (hi - pad, hi - pad), cap_r, rgba)
        cls._draw_aa_round_segment(surf, (hi - pad, pad), (pad, hi - pad), cap_r, rgba)
        final = pygame.transform.smoothscale(surf, (size, size))
        cls._asset_cache[cache_key] = final
        return final

    def _get_endgame_card_bg(
        self, size: tuple[int, int], radius: int, category: str
    ) -> pygame.Surface:
        """Render and cache a matte warm-walnut dialog card with soft ambient crest glow."""
        key = (size[0], size[1], radius, category)
        cached = self._dialog_card_bg_cache.get(key)
        if cached is not None:
            return cached
        w, h = max(4, size[0]), max(4, size[1])
        card = pygame.Surface((w, h), pygame.SRCALPHA)
        top_rgb = (44, 42, 38)
        bot_rgb = (33, 31, 28)
        if category == "win":
            glow_rgb = (132, 174, 96)
        elif category == "loss":
            glow_rgb = (206, 102, 94)
        else:
            glow_rgb = (154, 170, 188)

        ny = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        nx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        r = top_rgb[0] + (bot_rgb[0] - top_rgb[0]) * ny
        g = top_rgb[1] + (bot_rgb[1] - top_rgb[1]) * ny
        b = top_rgb[2] + (bot_rgb[2] - top_rgb[2]) * ny

        dx = (nx - 0.5) * 1.65
        dy = (ny - 0.14) * 2.35
        bloom = np.exp(-3.6 * (dx * dx + dy * dy)) * 0.115
        r = np.clip(r + (glow_rgb[0] - r) * bloom, 0, 255).astype(np.uint8)
        g = np.clip(g + (glow_rgb[1] - g) * bloom, 0, 255).astype(np.uint8)
        b = np.clip(b + (glow_rgb[2] - b) * bloom, 0, 255).astype(np.uint8)
        rgb = np.stack([r, g, b], axis=2)
        arr = pygame.surfarray.pixels3d(card)
        arr[:, :, :] = np.transpose(rgb, (1, 0, 2))
        del arr
        alpha_arr = pygame.surfarray.pixels_alpha(card)
        alpha_arr[:, :] = 252
        del alpha_arr

        if w > radius * 2 + 6:
            pygame.draw.line(
                card,
                (255, 250, 242, 20),
                (radius + 2, 1),
                (w - radius - 2, 1),
                1,
            )
        mask = self._get_aa_rounded_rect((w, h), radius, (255, 255, 255, 255))
        card.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        border = self._get_aa_rounded_rect((w, h), radius, None, (72, 68, 62, 255), 1)
        card.blit(border, (0, 0))
        if len(self._dialog_card_bg_cache) >= 12:
            self._dialog_card_bg_cache.clear()
        self._dialog_card_bg_cache[key] = card
        return card

    def _get_aa_avatar_ring(
        self, diameter: int, color: tuple[int, int, int], width: int, glow: bool
    ) -> pygame.Surface:
        """Render and cache a fringe-free 2x-supersampled circular avatar border ring."""
        key = (diameter, color, width, glow)
        cached = self._avatar_ring_cache.get(key)
        if cached is not None:
            return cached
        pad = 10 if glow else 4
        out_d = diameter + pad * 2
        hi = out_d * 2
        surf = pygame.Surface((hi, hi), pygame.SRCALPHA)
        surf.fill((*color, 0))
        c = hi // 2
        r = diameter
        if glow:
            for extra, alpha in ((11, 14), (7, 26), (3, 44)):
                pygame.draw.circle(surf, (*color, alpha), (c, c), r + extra, width=4)
        pygame.draw.circle(surf, (*color, 235), (c, c), r + 1, width=max(2, width * 2))
        out = pygame.transform.smoothscale(surf, (out_d, out_d))
        if len(self._avatar_ring_cache) >= 24:
            self._avatar_ring_cache.clear()
        self._avatar_ring_cache[key] = out
        return out

    def _draw_modern_dialog_button(
        self,
        target: pygame.Surface,
        button: Button,
        label: str,
        icon: pygame.Surface,
        *,
        primary: bool,
        radius: int,
        ox: int = 0,
        oy: int = 0,
    ) -> None:
        """Paint a flat, tactile, anti-aliased matte action button (zero chunky 3D shadow)."""
        press_y = round(button._pressed_t) if button.press_feedback else 0
        rect = button.base_rect.move(-ox, -oy + press_y)
        ht = max(0.0, min(1.0, float(button._hover_t)))
        if primary:
            top_col = _lerp_tc_rgb((122, 160, 90), (136, 174, 103), ht)
            bot_col = _lerp_tc_rgb((99, 134, 71), (112, 149, 82), ht)
            border_col = _lerp_tc_rgb((142, 180, 109), (160, 198, 126), ht)
            text_col = (248, 250, 245)
        else:
            top_col = _lerp_tc_rgb((55, 52, 48), (68, 64, 59), ht)
            bot_col = _lerp_tc_rgb((47, 45, 41), (59, 56, 51), ht)
            border_col = _lerp_tc_rgb((76, 72, 66), (94, 89, 82), ht)
            text_col = (232, 227, 219)

        grad_key = (rect.width, rect.height, top_col, bot_col, radius)
        surf = self._resign_btn_grad_cache.get(grad_key)
        if surf is None:
            w, h = max(2, rect.width), max(2, rect.height)
            surf = pygame.Surface((w, h), pygame.SRCALPHA)
            strip = pygame.Surface((1, h), pygame.SRCALPHA)
            for y in range(h):
                c = _lerp_tc_rgb(top_col, bot_col, y / max(1, h - 1))
                strip.set_at((0, y), (*c, 255))
            surf.blit(pygame.transform.scale(strip, (w, h)), (0, 0))
            if w > radius * 2 + 4:
                sheen_a = 36 if primary else 16
                pygame.draw.line(surf, (255, 255, 255, sheen_a), (radius, 1), (w - radius, 1), 1)
            mask = self._get_aa_rounded_rect((w, h), radius, (255, 255, 255, 255))
            surf.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
            if len(self._resign_btn_grad_cache) >= 48:
                self._resign_btn_grad_cache.clear()
            self._resign_btn_grad_cache[grad_key] = surf
        target.blit(surf, rect.topleft)
        border = self._get_aa_rounded_rect(rect.size, radius, None, (*border_col, 255), 1)
        target.blit(border, rect.topleft)

        gap = max(6, round(8 * self._scale))
        max_lbl_w = max(24, rect.width - icon.get_width() - gap - 16)
        txt = self._get_cached_text(
            self._font_dlg_btn,
            self._ellipsize(label, self._font_dlg_btn, max_lbl_w),
            text_col,
        )
        total_w = icon.get_width() + gap + txt.get_width()
        sx = rect.centerx - total_w // 2
        target.blit(icon, icon.get_rect(midleft=(sx, rect.centery)))
        target.blit(txt, txt.get_rect(midleft=(sx + icon.get_width() + gap, rect.centery)))

    @staticmethod
    def _make_dialog_shadow(size: tuple[int, int], radius: int) -> pygame.Surface:
        """Pre-render a soft wide layered elevation shadow behind the Game Over card."""
        pad = 28
        w, h = size
        shadow = pygame.Surface((w + pad * 2, h + pad * 2), pygame.SRCALPHA)
        for spread, alpha, dy in ((24, 12, 12), (16, 22, 9), (10, 34, 6), (5, 48, 3), (2, 62, 1)):
            rect = pygame.Rect(
                pad - spread,
                pad - spread + dy,
                w + spread * 2,
                h + spread * 2,
            )
            pygame.draw.rect(
                shadow, (6, 5, 4, alpha), rect, border_radius=radius + spread
            )
        return shadow

    def _build_endgame_dialog_layout(self) -> None:
        """Compute sleek, responsive Game Over dialog geometry (Play Again + New Bot only)."""
        use_full_screen = self._board_area.width < 340 or self.width <= 560
        container = (
            pygame.Rect(0, 0, self.width, self.height)
            if use_full_screen
            else self._board_area.copy()
        )
        self._popup_overlay_rect = container
        self._popup_overlay = pygame.Surface(container.size, pygame.SRCALPHA)
        self._popup_overlay.fill((11, 10, 9, DIALOG_OVERLAY_ALPHA))

        margin_x = 12 if container.width <= 480 else 24
        margin_y = 10 if container.height <= 460 else 20
        avail_w = max(DIALOG_MIN_WIDTH, container.width - margin_x * 2)
        avail_h = max(260, container.height - margin_y * 2)

        max_w = 404
        desired_w = round(max_w * max(0.88, min(1.06, self._scale)))
        card_w = max(DIALOG_MIN_WIDTH, min(max_w, avail_w, desired_w))
        if container.width <= 520:
            card_w = min(max_w, avail_w)

        h_ratio = min(1.0, avail_h / 420.0)
        w_ratio = min(1.0, card_w / 390.0)
        d_scale = max(0.68, min(1.0, min(h_ratio, w_ratio)))

        pad_x = max(16, round(28 * d_scale))
        pad_y = max(14, round(26 * h_ratio))
        section_gap = max(10, round(20 * h_ratio))
        btn_gap = max(9, round(11 * w_ratio))

        self._font_dlg_title = self._load_dialog_font(max(21, round(29 * d_scale)), "bold")
        self._font_dlg_sub = self._load_dialog_font(max(12, round(14.5 * d_scale)), "regular")
        self._font_dlg_meta = self._load_dialog_font(max(11, round(12.5 * d_scale)), "regular")
        self._font_dlg_player = self._load_dialog_font(max(13, round(15.5 * d_scale)), "semibold")
        self._font_dlg_elo = self._load_dialog_font(max(11, round(12.5 * d_scale)), "regular")
        self._font_dlg_vs = self._load_dialog_font(max(11, round(12.5 * d_scale)), "semibold")
        self._font_dlg_btn = self._load_dialog_font(max(13, round(14.5 * d_scale)), "semibold")

        result_icon_sz = max(34, round(50 * h_ratio))
        avatar_sz = max(46, round(74 * min(h_ratio, w_ratio)))
        crown_sz = max(16, round(21 * d_scale))
        btn_h = max(38, round(46 * h_ratio))
        btn_icon_sz = max(15, round(17 * d_scale))

        inner_w = card_w - pad_x * 2
        stack_buttons = inner_w < 252

        title_h = self._font_dlg_title.get_linesize()
        sub_h = self._font_dlg_sub.get_linesize()
        meta_h = self._font_dlg_meta.get_linesize()
        name_h = self._font_dlg_player.get_linesize()
        elo_h = self._font_dlg_elo.get_linesize()

        crown_gap = max(1, round(2 * h_ratio))
        name_gap = max(6, round(9 * h_ratio))
        title_gap = max(7, round(10 * h_ratio))
        sub_gap = max(2, round(3 * h_ratio))
        meta_gap = max(2, round(4 * h_ratio))

        def _compute_total_h(icon_s: int, av_s: int, py: int, s_gap: int, bh: int) -> int:
            b_block = (bh * 2 + btn_gap) if stack_buttons else bh
            return (
                py
                + icon_s
                + title_gap
                + title_h
                + sub_gap
                + sub_h
                + meta_gap
                + meta_h
                + s_gap
                + crown_sz
                + crown_gap
                + av_s
                + name_gap
                + name_h
                + 2
                + elo_h
                + round(s_gap * 1.15)
                + b_block
                + py
            )

        total_h = _compute_total_h(result_icon_sz, avatar_sz, pad_y, section_gap, btn_h)
        if total_h > avail_h:
            shrink = avail_h / max(1, total_h)
            result_icon_sz = max(28, int(result_icon_sz * shrink))
            avatar_sz = max(40, int(avatar_sz * shrink))
            pad_y = max(10, int(pad_y * shrink))
            section_gap = max(6, int(section_gap * shrink))
            btn_h = max(34, int(btn_h * shrink))
            total_h = _compute_total_h(result_icon_sz, avatar_sz, pad_y, section_gap, btn_h)

        card_h = min(avail_h, max(total_h, 240))
        self._popup_rect = pygame.Rect(0, 0, card_w, card_h)
        if use_full_screen:
            self._popup_rect.center = container.center
        else:
            self._popup_rect.center = self._board.board_rect.center
            self._popup_rect.clamp_ip(container.inflate(-margin_x * 2, -margin_y * 2))

        self._popup_radius = max(12, round(16 * d_scale))
        self._popup_btn_radius = max(8, round(10 * d_scale))
        self._popup_pad_x = pad_x
        self._popup_pad_y = pad_y
        self._popup_avatar_size = avatar_sz
        self._popup_result_icon_size = result_icon_sz
        self._popup_crown_size = crown_sz

        self._popup_player_avatar = self._load_avatar(PLAYER_AVATAR_IMAGE, avatar_sz)
        self._popup_bot_avatar = self._load_avatar(self._opponent_image, avatar_sz)
        self._popup_result_icons = {
            "win": self._make_dialog_result_icon("win", result_icon_sz),
            "loss": self._make_dialog_result_icon("loss", result_icon_sz),
            "draw": self._make_dialog_result_icon("draw", result_icon_sz),
        }
        self._popup_crown_icon = self._make_crown_badge(crown_sz)
        self._popup_replay_icon = self._load_action_icon(
            "restart.jpg", btn_icon_sz, (248, 250, 245)
        )
        bot_icon_sz = max(22, min(btn_h - 14, round(26 * d_scale)))
        self._popup_bot_icon = self._make_bot_icon(bot_icon_sz, (232, 227, 219))
        close_icon_sz = max(14, round(15 * d_scale))
        self._popup_close_icon = self._make_close_icon(close_icon_sz, (166, 160, 151))
        self._popup_close_icon_hover = self._make_close_icon(close_icon_sz, (238, 234, 226))
        self._popup_shadow_surface = self._make_dialog_shadow(
            self._popup_rect.size, self._popup_radius
        )

        y = self._popup_rect.top + pad_y
        self._popup_icon_cy = y + result_icon_sz // 2
        y += result_icon_sz + title_gap
        self._popup_title_cy = y + title_h // 2
        y += title_h + sub_gap
        self._popup_sub_cy = y + sub_h // 2
        y += sub_h + meta_gap
        self._popup_meta_cy = y + meta_h // 2
        y += meta_h + section_gap

        self._popup_crown_cy = y + crown_sz // 2
        y += crown_sz + crown_gap
        self._popup_avatar_cy = y + avatar_sz // 2
        y += avatar_sz + name_gap
        self._popup_name_top = y
        self._popup_elo_top = y + name_h + 2

        vs_w = max(36, round(46 * d_scale))
        col_w = max(avatar_sz + 8, (inner_w - vs_w - 8) // 2)
        self._popup_col_w = col_w
        self._popup_player_cx = self._popup_rect.left + pad_x + col_w // 2
        self._popup_bot_cx = self._popup_rect.right - pad_x - col_w // 2

        close_s = DIALOG_CLOSE_SIZE
        close_inset = max(8, min(12, pad_x // 2))
        self._btn_popup_close = Button(
            pygame.Rect(
                self._popup_rect.right - close_s - close_inset,
                self._popup_rect.top + close_inset,
                close_s,
                close_s,
            ),
            "",
            self._font_dlg_btn,
            color=(40, 38, 35),
            hover_color=(58, 55, 50),
            text_color=THEME_TEXT,
            border_radius=max(8, close_s // 4),
            press_feedback=True,
        )

        primary_bottom = self._popup_rect.bottom - pad_y
        if stack_buttons:
            rematch_rect = pygame.Rect(
                self._popup_rect.left + pad_x,
                primary_bottom - btn_h * 2 - btn_gap,
                inner_w,
                btn_h,
            )
            bots_rect = pygame.Rect(
                self._popup_rect.left + pad_x,
                primary_bottom - btn_h,
                inner_w,
                btn_h,
            )
        else:
            btn_w = (inner_w - btn_gap) // 2
            btn_y = primary_bottom - btn_h
            rematch_rect = pygame.Rect(
                self._popup_rect.left + pad_x, btn_y, btn_w, btn_h
            )
            bots_rect = pygame.Rect(
                rematch_rect.right + btn_gap, btn_y, inner_w - btn_w - btn_gap, btn_h
            )

        self._btn_popup_rematch = Button(
            rematch_rect,
            "",
            self._font_dlg_btn,
            color=(122, 160, 90),
            hover_color=(136, 174, 103),
            text_color=(248, 250, 245),
            border_radius=self._popup_btn_radius,
            press_feedback=True,
        )
        self._btn_popup_bots = Button(
            bots_rect,
            "",
            self._font_dlg_btn,
            color=(55, 52, 48),
            hover_color=(68, 64, 59),
            text_color=(232, 227, 219),
            border_radius=self._popup_btn_radius,
            press_feedback=True,
        )
        self._popup_card_surface = pygame.Surface(self._popup_rect.size, pygame.SRCALPHA)

    def _render_endgame_card_contents(
        self, target: pygame.Surface, ox: int, oy: int
    ) -> None:
        """Draw the clean, matte editorial Game Over card interior onto *target*."""
        assert self._game is not None
        outcome = self._game.outcome
        category, headline, subtitle = format_endgame_dialog_text(
            outcome, self._player_color, self._opponent_name
        )

        if category == "win":
            title_color = (164, 202, 130)
            win_ring = (138, 178, 102)
        elif category == "loss":
            title_color = (224, 130, 122)
            win_ring = (212, 114, 106)
        else:
            title_color = (222, 224, 226)
            win_ring = (146, 162, 180)
        neutral_ring = (76, 72, 66)

        r = self._popup_rect.move(-ox, -oy)
        card_bg = self._get_endgame_card_bg(r.size, self._popup_radius, category)
        target.blit(card_bg, r.topleft)

        res_icon = self._popup_result_icons[category]
        target.blit(res_icon, res_icon.get_rect(center=(r.centerx, self._popup_icon_cy - oy)))

        max_text_w = max(80, r.width - self._popup_pad_x * 2 - 16)
        title_surf = self._get_cached_text(
            self._font_dlg_title,
            self._ellipsize(headline, self._font_dlg_title, max_text_w),
            title_color,
        )
        target.blit(title_surf, title_surf.get_rect(center=(r.centerx, self._popup_title_cy - oy)))

        sub_surf = self._get_cached_text(
            self._font_dlg_sub,
            self._ellipsize(subtitle, self._font_dlg_sub, max_text_w),
            (204, 199, 190),
        )
        target.blit(sub_surf, sub_surf.get_rect(center=(r.centerx, self._popup_sub_cy - oy)))

        num_plies = len(self._game.san_moves)
        full_moves = (num_plies + 1) // 2
        move_lbl = f"{full_moves} move" if full_moves == 1 else f"{full_moves} moves"
        meta_surf = self._get_cached_text(
            self._font_dlg_meta,
            self._ellipsize(
                f"{move_lbl}  ·  {self._selected_time_control}", self._font_dlg_meta, max_text_w
            ),
            (138, 132, 124),
        )
        target.blit(meta_surf, meta_surf.get_rect(center=(r.centerx, self._popup_meta_cy - oy)))

        av_cy = self._popup_avatar_cy - oy
        pl_cx = self._popup_player_cx - ox
        bot_cx = self._popup_bot_cx - ox
        av_sz = self._popup_avatar_size

        if category == "win":
            target.blit(
                self._popup_crown_icon,
                self._popup_crown_icon.get_rect(center=(pl_cx, self._popup_crown_cy - oy)),
            )
        elif category == "loss":
            target.blit(
                self._popup_crown_icon,
                self._popup_crown_icon.get_rect(center=(bot_cx, self._popup_crown_cy - oy)),
            )

        pl_ring = self._get_aa_avatar_ring(
            av_sz,
            win_ring if category in ("win", "draw") else neutral_ring,
            2,
            glow=(category == "win"),
        )
        bot_ring = self._get_aa_avatar_ring(
            av_sz,
            win_ring if category in ("loss", "draw") else neutral_ring,
            2,
            glow=(category == "loss"),
        )
        target.blit(self._popup_player_avatar, self._popup_player_avatar.get_rect(center=(pl_cx, av_cy)))
        target.blit(pl_ring, pl_ring.get_rect(center=(pl_cx, av_cy)))
        target.blit(self._popup_bot_avatar, self._popup_bot_avatar.get_rect(center=(bot_cx, av_cy)))
        target.blit(bot_ring, bot_ring.get_rect(center=(bot_cx, av_cy)))

        vs_surf = self._get_cached_text(self._font_dlg_vs, "vs", (128, 123, 116))
        vs_rect = vs_surf.get_rect(center=(r.centerx, av_cy))
        line_gap = 6
        line_span = max(0, min(14, (bot_cx - av_sz // 2 - vs_rect.right) - line_gap * 2))
        if line_span >= 4:
            pygame.draw.line(
                target,
                (64, 60, 55),
                (vs_rect.left - line_gap - line_span, av_cy),
                (vs_rect.left - line_gap, av_cy),
                1,
            )
            pygame.draw.line(
                target,
                (64, 60, 55),
                (vs_rect.right + line_gap, av_cy),
                (vs_rect.right + line_gap + line_span, av_cy),
                1,
            )
        target.blit(vs_surf, vs_rect)

        col_max_w = max(48, self._popup_col_w - 4)
        name_top = self._popup_name_top - oy
        elo_top = self._popup_elo_top - oy

        you_display = self._player_name if self._player_name != PLAYER_USERNAME else "You"
        you_surf = self._get_cached_text(
            self._font_dlg_player,
            self._ellipsize(you_display, self._font_dlg_player, col_max_w),
            (236, 232, 224),
        )
        target.blit(you_surf, you_surf.get_rect(midtop=(pl_cx, name_top)))
        side_lbl = "White" if self._player_color == chess.WHITE else "Black"
        side_surf = self._get_cached_text(self._font_dlg_elo, side_lbl, (142, 136, 128))
        target.blit(side_surf, side_surf.get_rect(midtop=(pl_cx, elo_top)))

        bot_name_surf = self._get_cached_text(
            self._font_dlg_player,
            self._ellipsize(self._opponent_name, self._font_dlg_player, col_max_w),
            (236, 232, 224),
        )
        target.blit(bot_name_surf, bot_name_surf.get_rect(midtop=(bot_cx, name_top)))
        elo_surf = self._get_cached_text(
            self._font_dlg_elo,
            self._ellipsize(f"{self._opponent_elo} ELO", self._font_dlg_elo, col_max_w),
            (142, 136, 128),
        )
        target.blit(elo_surf, elo_surf.get_rect(midtop=(bot_cx, elo_top)))

        close_r = self._btn_popup_close.base_rect.move(-ox, -oy)
        close_ht = max(0.0, min(1.0, float(self._btn_popup_close._hover_t)))
        if close_ht > 0.02:
            ghost = self._get_aa_rounded_rect(
                close_r.size, max(8, close_r.width // 4), (60, 56, 51, round(210 * close_ht))
            )
            target.blit(ghost, close_r.topleft)
        x_icon = self._popup_close_icon_hover if close_ht > 0.45 else self._popup_close_icon
        target.blit(x_icon, x_icon.get_rect(center=close_r.center))

        self._draw_modern_dialog_button(
            target,
            self._btn_popup_rematch,
            "Play Again",
            self._popup_replay_icon,
            primary=True,
            radius=self._popup_btn_radius,
            ox=ox,
            oy=oy,
        )
        self._draw_modern_dialog_button(
            target,
            self._btn_popup_bots,
            "New Bot",
            self._popup_bot_icon,
            primary=False,
            radius=self._popup_btn_radius,
            ox=ox,
            oy=oy,
        )

    def _create_confirm_popover_surfaces(
        self, size: tuple[int, int]
    ) -> tuple[pygame.Surface, pygame.Surface, pygame.Surface]:
        """Pre-render layered shadow, warm gradient card, and reusable canvas for confirm popovers."""
        w, h = size
        rad = self._resign_confirm_radius
        shadow_pad = 16
        shadow = pygame.Surface((w + shadow_pad * 2, h + shadow_pad * 2), pygame.SRCALPHA)
        for spread, alpha, dy in ((12, 18, 6), (7, 30, 4), (3, 46, 2), (1, 64, 1)):
            pygame.draw.rect(
                shadow,
                (10, 9, 8, alpha),
                (
                    shadow_pad - spread,
                    shadow_pad - spread + dy,
                    w + spread * 2,
                    h + spread * 2,
                ),
                border_radius=rad + spread,
            )

        card_bg = pygame.Surface((w, h), pygame.SRCALPHA)
        for y in range(h):
            t = y / max(1, h - 1)
            col = _lerp_tc_rgb(RESIGN_CONFIRM_BG_TOP, RESIGN_CONFIRM_BG_BOT, t)
            pygame.draw.line(card_bg, (*col, 252), (0, y), (w - 1, y))
        mask = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.rect(mask, (255, 255, 255, 255), (0, 0, w, h), border_radius=rad)
        card_bg.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        if w > rad * 2 + 4:
            pygame.draw.line(
                card_bg, RESIGN_CONFIRM_SPECULAR, (rad, 1), (w - rad, 1), width=1
            )
        pygame.draw.rect(
            card_bg,
            RESIGN_CONFIRM_BORDER,
            (0, 0, w, h),
            width=1,
            border_radius=rad,
        )
        canvas = pygame.Surface((w, h), pygame.SRCALPHA)
        return shadow, card_bg, canvas

    def _make_confirm_popover_buttons(
        self,
        card_rect: pygame.Rect,
        pad_x: int,
        pad_y: int,
        inner_w: int,
        btn_gap: int,
        btn_h: int,
        confirm_label: str,
    ) -> tuple[Button, Button]:
        """Build equal-split Cancel and Danger Confirm buttons for a confirmation popover."""
        btn_w = (inner_w - btn_gap) // 2
        btn_y = card_rect.bottom - pad_y - btn_h
        cancel_rect = pygame.Rect(card_rect.left + pad_x, btn_y, btn_w, btn_h)
        confirm_rect = pygame.Rect(
            cancel_rect.right + btn_gap, btn_y, inner_w - btn_w - btn_gap, btn_h
        )
        cancel_btn = Button(
            cancel_rect,
            "Cancel",
            self._font_resign_btn,
            color=RESIGN_CANCEL_TOP,
            hover_color=RESIGN_CANCEL_HOVER_TOP,
            text_color=RESIGN_CANCEL_TEXT,
            border_radius=self._resign_confirm_btn_radius,
            border_color=RESIGN_CANCEL_BORDER,
            border_width=1,
            press_feedback=True,
        )
        confirm_btn = Button(
            confirm_rect,
            confirm_label,
            self._font_resign_btn,
            color=RESIGN_DANGER_TOP,
            hover_color=RESIGN_DANGER_HOVER_TOP,
            text_color=RESIGN_DANGER_TEXT,
            border_radius=self._resign_confirm_btn_radius,
            accent=True,
            border_color=RESIGN_DANGER_BORDER,
            border_width=1,
            press_feedback=True,
        )
        return cancel_btn, confirm_btn

    def _build_resign_confirm_layout(self) -> None:
        """Compute responsive Chess.com-style Resign Confirmation popover geometry & surfaces."""
        margin = max(8, round(10 * self._scale))
        anchor = self._btn_resign.base_rect
        max_w = max(210, self.width - margin * 2)
        card_w = min(max_w, max(250, anchor.width))

        self._font_resign_title = _load_tc_font(max(13, round(15 * self._scale)), "bold")
        self._font_resign_btn = _load_tc_font(max(12, round(14 * self._scale)), "bold")

        pad_x = max(12, round(18 * self._scale))
        pad_y = max(12, round(18 * self._scale))
        text_btn_gap = max(12, round(16 * self._scale))
        btn_gap = max(8, round(11 * self._scale))
        btn_h = max(36, round(42 * self._scale))
        inner_w = max(120, card_w - pad_x * 2)

        title_lines = self._get_wrapped_lines(
            "Are you sure you want to resign?",
            self._font_resign_title,
            RESIGN_CONFIRM_TEXT,
            inner_w,
        )
        title_h = len(title_lines) * self._font_resign_title.get_linesize()
        card_h = pad_y + title_h + text_btn_gap + btn_h + pad_y

        gap_above = max(8, round(10 * self._scale))
        card_rect = pygame.Rect(0, 0, card_w, card_h)
        card_rect.midbottom = (anchor.centerx, anchor.top - gap_above)
        card_rect.clamp_ip(
            pygame.Rect(margin, margin, self.width - margin * 2, self.height - margin * 2)
        )
        self._resign_confirm_rect = card_rect
        self._resign_confirm_pad_x = pad_x
        self._resign_confirm_pad_y = pad_y
        self._resign_confirm_radius = max(10, round(12 * self._scale))
        self._resign_confirm_btn_radius = max(7, round(9 * self._scale))

        self._btn_resign_cancel, self._btn_resign_confirm = self._make_confirm_popover_buttons(
            card_rect, pad_x, pad_y, inner_w, btn_gap, btn_h, "Resign"
        )
        (
            self._resign_confirm_shadow,
            self._resign_confirm_card_bg,
            self._resign_confirm_canvas,
        ) = self._create_confirm_popover_surfaces(card_rect.size)

    def _build_restart_confirm_layout(self) -> None:
        """Compute responsive Restart Confirmation popover anchored beneath the hamburger menu."""
        margin = max(8, round(10 * self._scale))
        anchor = self._btn_resign.base_rect
        max_w = max(210, self.width - margin * 2)
        card_w = min(max_w, max(250, anchor.width))

        pad_x = self._resign_confirm_pad_x
        pad_y = self._resign_confirm_pad_y
        text_btn_gap = max(12, round(16 * self._scale))
        btn_gap = max(8, round(11 * self._scale))
        btn_h = max(36, round(42 * self._scale))
        inner_w = max(120, card_w - pad_x * 2)

        title_lines = self._get_wrapped_lines(
            "Are you sure you want to restart?",
            self._font_resign_title,
            RESIGN_CONFIRM_TEXT,
            inner_w,
        )
        title_h = len(title_lines) * self._font_resign_title.get_linesize()
        card_h = pad_y + title_h + text_btn_gap + btn_h + pad_y

        gap_below = max(8, round(10 * self._scale))
        card_rect = pygame.Rect(0, 0, card_w, card_h)
        card_rect.midtop = (anchor.centerx, self._menu.toggle_rect.bottom + gap_below)
        card_rect.clamp_ip(
            pygame.Rect(margin, margin, self.width - margin * 2, self.height - margin * 2)
        )
        self._restart_confirm_rect = card_rect
        self._btn_restart_cancel, self._btn_restart_confirm = self._make_confirm_popover_buttons(
            card_rect, pad_x, pad_y, inner_w, btn_gap, btn_h, "Restart"
        )
        (
            self._restart_confirm_shadow,
            self._restart_confirm_card_bg,
            self._restart_confirm_canvas,
        ) = self._create_confirm_popover_surfaces(card_rect.size)

    def _draw_resign_confirm_button(
        self,
        target: pygame.Surface,
        button: Button,
        label: str,
        *,
        is_danger: bool,
        ox: int,
        oy: int,
    ) -> None:
        """Render a crisp modern gradient & beveled action button inside a confirmation popover."""
        press_y = round(button._pressed_t) if button.press_feedback else 0
        rect = button.base_rect.move(-ox, -oy + press_y)
        rad = self._resign_confirm_btn_radius
        ht = button._hover_t

        if is_danger:
            top_col = _lerp_tc_rgb(RESIGN_DANGER_TOP, RESIGN_DANGER_HOVER_TOP, ht)
            bot_col = _lerp_tc_rgb(RESIGN_DANGER_BOT, RESIGN_DANGER_HOVER_BOT, ht)
            shadow_col = RESIGN_DANGER_SHADOW
            border_col = _lerp_tc_rgb((228, 72, 62), RESIGN_DANGER_BORDER, ht)
            spec_col = (255, 134, 124)
            text_col = RESIGN_DANGER_TEXT
        else:
            top_col = _lerp_tc_rgb(RESIGN_CANCEL_TOP, RESIGN_CANCEL_HOVER_TOP, ht)
            bot_col = _lerp_tc_rgb(RESIGN_CANCEL_BOT, RESIGN_CANCEL_HOVER_BOT, ht)
            shadow_col = RESIGN_CANCEL_SHADOW
            border_col = _lerp_tc_rgb((82, 78, 74), RESIGN_CANCEL_BORDER, ht)
            spec_col = (102, 98, 92)
            text_col = RESIGN_CANCEL_TEXT

        # Subtle bottom depth lip (tactile Chess.com 3D button feel)
        lip_h = max(2, round(2 * self._scale))
        pygame.draw.rect(
            target, shadow_col, rect.move(0, lip_h), border_radius=rad
        )

        # Cached smooth vertical gradient fill clipped cleanly to rounded corners
        grad_key = (rect.width, rect.height, top_col, bot_col, rad)
        btn_surf = self._resign_btn_grad_cache.get(grad_key)
        if btn_surf is None:
            btn_surf = pygame.Surface(rect.size, pygame.SRCALPHA)
            bh = max(1, rect.height)
            for y in range(bh):
                t = y / max(1, bh - 1)
                pygame.draw.line(
                    btn_surf, _lerp_tc_rgb(top_col, bot_col, t), (0, y), (rect.width - 1, y)
                )
            mask = pygame.Surface(rect.size, pygame.SRCALPHA)
            pygame.draw.rect(mask, (255, 255, 255, 255), (0, 0, *rect.size), border_radius=rad)
            btn_surf.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
            if pygame.display.get_surface() is not None:
                try:
                    btn_surf = btn_surf.convert_alpha()
                except pygame.error:
                    pass
            if len(self._resign_btn_grad_cache) >= 48:
                self._resign_btn_grad_cache.clear()
            self._resign_btn_grad_cache[grad_key] = btn_surf
        target.blit(btn_surf, rect.topleft)

        # Delicate top edge specular glint & crisp 1px outline
        if rect.width > rad * 2 + 4:
            pygame.draw.line(
                target,
                spec_col,
                (rect.left + rad, rect.top + 1),
                (rect.right - rad, rect.top + 1),
                width=1,
            )
        pygame.draw.rect(target, border_col, rect, width=1, border_radius=rad)

        text_surf = self._get_cached_text(self._font_resign_btn, label, text_col)
        target.blit(text_surf, text_surf.get_rect(center=rect.center))

    def _render_confirm_popover(
        self,
        r: pygame.Rect,
        anim: float,
        is_open: bool,
        title: str,
        confirm_label: str,
        cancel_btn: Button,
        confirm_btn: Button,
        shadow: pygame.Surface,
        card_bg: pygame.Surface,
        canvas: pygame.Surface,
        slide_dir: int,
    ) -> None:
        """Render a floating confirmation popover with crisp entrance scale & slide."""
        raw_t = anim if (anim > 0.01 or not is_open) else 1.0
        if raw_t <= 0.01:
            return
        eased = ease_progress(raw_t, "ease_out_cubic")

        canvas.fill((0, 0, 0, 0))
        canvas.blit(card_bg, (0, 0))

        inner_w = max(80, r.width - self._resign_confirm_pad_x * 2)
        title_lines = self._get_wrapped_lines(
            title,
            self._font_resign_title,
            RESIGN_CONFIRM_TEXT,
            inner_w,
        )
        line_h = self._font_resign_title.get_linesize()
        for idx, line_surf in enumerate(title_lines):
            canvas.blit(
                line_surf,
                line_surf.get_rect(
                    midtop=(r.width // 2, self._resign_confirm_pad_y + idx * line_h)
                ),
            )

        self._draw_resign_confirm_button(
            canvas, cancel_btn, "Cancel", is_danger=False, ox=r.left, oy=r.top
        )
        self._draw_resign_confirm_button(
            canvas, confirm_btn, confirm_label, is_danger=True, ox=r.left, oy=r.top
        )

        if eased >= 0.999:
            shadow.set_alpha(255)
            self.screen.blit(shadow, shadow.get_rect(center=r.center))
            self.screen.blit(canvas, r.topleft)
            return

        slide_y = round(RESIGN_CONFIRM_SLIDE_PX * (1.0 - eased) * self._scale) * slide_dir
        scale_f = RESIGN_CONFIRM_SCALE_START + (1.0 - RESIGN_CONFIRM_SCALE_START) * eased
        sw = max(2, round(r.width * scale_f))
        sh = max(2, round(r.height * scale_f))
        scaled = pygame.transform.smoothscale(canvas, (sw, sh))
        alpha = max(0, min(255, round(255 * eased)))
        scaled.set_alpha(alpha)

        shadow_copy = shadow.copy()
        shadow_copy.set_alpha(alpha)
        dest_center = (r.centerx, r.centery + slide_y)
        self.screen.blit(shadow_copy, shadow_copy.get_rect(center=dest_center))
        self.screen.blit(scaled, scaled.get_rect(center=dest_center))

    def _draw_resign_confirm_popover(self) -> None:
        """Draw the floating Chess.com-style 'Are you sure you want to resign?' popover."""
        self._render_confirm_popover(
            self._resign_confirm_rect,
            self._resign_confirm_anim,
            self._show_resign_confirm,
            "Are you sure you want to resign?",
            "Resign",
            self._btn_resign_cancel,
            self._btn_resign_confirm,
            self._resign_confirm_shadow,
            self._resign_confirm_card_bg,
            self._resign_confirm_canvas,
            slide_dir=1,
        )

    def _draw_restart_confirm_popover(self) -> None:
        """Draw the floating 'Are you sure you want to restart?' popover."""
        self._render_confirm_popover(
            self._restart_confirm_rect,
            self._restart_confirm_anim,
            self._show_restart_confirm,
            "Are you sure you want to restart?",
            "Restart",
            self._btn_restart_cancel,
            self._btn_restart_confirm,
            self._restart_confirm_shadow,
            self._restart_confirm_card_bg,
            self._restart_confirm_canvas,
            slide_dir=-1,
        )

    def _draw_endgame_popup(self) -> None:
        t = self.popup_entrance_progress
        eased = ease_progress(t, "ease_out_cubic")

        # 1. Dimmed translucent backdrop fading in cleanly
        overlay_alpha = round(DIALOG_OVERLAY_ALPHA * eased)
        self._popup_overlay.fill((12, 11, 10, overlay_alpha))
        self.screen.blit(self._popup_overlay, self._popup_overlay_rect.topleft)

        # 2. Soft drop shadow + card (subtle scale 0.96->1.0 + slide + fade during entrance)
        r = self._popup_rect
        if eased >= 0.999:
            if self._popup_shadow_surface is not None:
                self._popup_shadow_surface.set_alpha(255)
                self.screen.blit(
                    self._popup_shadow_surface,
                    self._popup_shadow_surface.get_rect(center=r.center),
                )
            self._render_endgame_card_contents(self.screen, 0, 0)
            return

        assert self._popup_card_surface is not None
        self._popup_card_surface.fill((0, 0, 0, 0))
        self._render_endgame_card_contents(self._popup_card_surface, r.left, r.top)

        scale_f = DIALOG_ENTRANCE_SCALE_START + (1.0 - DIALOG_ENTRANCE_SCALE_START) * eased
        slide_y = round(DIALOG_ENTRANCE_SLIDE_PX * (1.0 - eased))
        scaled_w = max(1, round(r.width * scale_f))
        scaled_h = max(1, round(r.height * scale_f))
        anim_card = pygame.transform.smoothscale(
            self._popup_card_surface, (scaled_w, scaled_h)
        )
        anim_card.set_alpha(max(0, min(255, round(255 * eased))))
        dest_center = (r.centerx, r.centery + slide_y)

        if self._popup_shadow_surface is not None:
            self._popup_shadow_surface.set_alpha(max(0, min(255, round(255 * eased))))
            self.screen.blit(
                self._popup_shadow_surface,
                self._popup_shadow_surface.get_rect(center=dest_center),
            )
        self.screen.blit(anim_card, anim_card.get_rect(center=dest_center))

    # ── PGN / FEN export, captured silhouettes, quality summary & F1 guide ─

    @property
    def is_shortcuts_modal_open(self) -> bool:
        """True while the in-app F1 keyboard shortcuts overlay is visible."""
        return self._show_shortcuts_modal

    @property
    def move_quality_counts(self) -> dict[str, int]:
        """Return a copy of the evaluated player move-quality tallies for this match."""
        return dict(self._move_quality_counts)

    def _get_viewed_board(self) -> chess.Board:
        if self._game is None:
            return chess.Board()
        if self._review_ply is not None:
            if self._review_ply < 0:
                return chess.Board(self._game.initial_fen)
            history = self._game.move_history
            if 0 <= self._review_ply < len(history):
                return chess.Board(history[self._review_ply].fen_after)
        return self._game.board

    def current_viewed_fen(self) -> str:
        """Return the FEN string for the currently displayed (live or reviewed) board."""
        return self._get_viewed_board().fen()

    def export_pgn(self) -> str:
        """Build a clean standard PGN string for the current match."""
        pgn_game = chess.pgn.Game()
        player_is_white = self._player_color == chess.WHITE
        white_name = self._player_name if player_is_white else self._opponent_name
        black_name = self._opponent_name if player_is_white else self._player_name
        pgn_game.headers["Event"] = "Chess Ken Match"
        pgn_game.headers["Site"] = "Local"
        pgn_game.headers["Date"] = datetime.date.today().strftime("%Y.%m.%d")
        pgn_game.headers["Round"] = "-"
        pgn_game.headers["White"] = white_name
        pgn_game.headers["Black"] = black_name
        pgn_game.headers["WhiteElo"] = "?" if player_is_white else str(self._opponent_elo)
        pgn_game.headers["BlackElo"] = str(self._opponent_elo) if player_is_white else "?"
        if self._selected_preset is None or self._selected_preset.base_seconds <= 0:
            pgn_game.headers["TimeControl"] = "-"
        else:
            pgn_game.headers["TimeControl"] = (
                f"{int(self._selected_preset.base_seconds)}+"
                f"{int(self._selected_preset.increment_seconds)}"
            )
        if self._game is not None and self._game.is_game_over:
            winner = self._game.outcome.winner
            if winner == "white":
                result_str = "1-0"
            elif winner == "black":
                result_str = "0-1"
            else:
                result_str = "1/2-1/2"
        else:
            result_str = "*"
        pgn_game.headers["Result"] = result_str
        if self._current_eco:
            pgn_game.headers["ECO"] = self._current_eco
        if self._current_opening and self._current_opening != "Starting Position":
            pgn_game.headers["Opening"] = self._current_opening

        if self._game is not None:
            if self._game.initial_fen != chess.STARTING_FEN:
                pgn_game.setup(chess.Board(self._game.initial_fen))
            node: chess.pgn.GameNode = pgn_game
            for info in self._game.move_history:
                node = node.add_variation(info.move)

        exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
        return pgn_game.accept(exporter) + "\n"

    def save_pgn_to_disk(self, directory: Path | None = None) -> Path:
        """Save the current match PGN into *directory* (default: per-user saved_games/)."""
        target_dir = directory if directory is not None else get_saved_games_dir()
        target_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_bot = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in self._bot_id)
        candidate = target_dir / f"chessken_{stamp}_vs_{safe_bot or 'bot'}.pgn"
        suffix = 1
        while candidate.exists():
            candidate = target_dir / f"chessken_{stamp}_vs_{safe_bot or 'bot'}_{suffix}.pgn"
            suffix += 1
        candidate.write_text(self.export_pgn(), encoding="utf-8")
        return candidate

    def _get_viewed_captured_pieces(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        board = self._get_viewed_board()
        key = board.board_fen()
        cached_key, by_w, by_b = self._captured_cache
        if key == cached_key:
            return by_w, by_b
        by_w, by_b = compute_captured_pieces(board)
        self._captured_cache = (key, by_w, by_b)
        return by_w, by_b

    def _draw_captured_strip(
        self,
        pieces: tuple[str, ...],
        *,
        captured_is_white: bool,
        start_x: int,
        center_y: int,
        max_x: int,
    ) -> int:
        """Draw grouped mini SVG silhouettes of captured pieces and return next cursor x."""
        if not pieces or start_x >= max_x - 10:
            return start_x
        icon_size = max(13, min(18, round(15.5 * self._scale)))
        same_step = max(6, round(icon_size * 0.56))
        group_gap = max(3, round(icon_size * 0.28))
        tint = (224, 219, 210) if captured_is_white else (206, 200, 190)
        x = start_x
        prev_letter: str | None = None
        drew_any = False
        for letter in pieces:
            if prev_letter is not None:
                x += same_step if letter == prev_letter else (same_step + group_gap)
            if x + icon_size > max_x:
                break
            icon = self._load_notation_piece_icon(letter, captured_is_white, icon_size, tint)
            if icon is not None:
                self.screen.blit(icon, icon.get_rect(midleft=(x, center_y)))
                drew_any = True
                prev_letter = letter
        if not drew_any:
            return start_x
        return x + icon_size + max(4, round(6 * self._scale))

    def _draw_shortcuts_modal(self) -> None:
        """Render the warm matte keyboard shortcuts cheat-sheet overlay (toggled with F1)."""
        s = max(0.72, min(1.15, self._scale))
        overlay = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        overlay.fill((12, 11, 10, 178))
        self.screen.blit(overlay, (0, 0))

        margin_x = 16 if self.width <= 540 else 28
        margin_y = 16 if self.height <= 540 else 28
        card_w = min(round(470 * s), max(260, self.width - margin_x * 2))
        pad_x = max(16, round(24 * s))
        pad_y = max(14, round(20 * s))
        font_eb = _load_tc_font(max(10, round(11 * s)), "bold")
        font_title = _load_tc_font(max(18, round(21 * s)), "bold")
        font_row = _load_tc_font(max(11, round(13 * s)), "regular")
        font_key = _load_tc_font(max(10, round(11.5 * s)), "semibold")

        header_h = font_eb.get_linesize() + font_title.get_linesize() + max(10, round(14 * s))
        footer_h = font_key.get_linesize() + max(10, round(12 * s))
        avail_rows_h = max(160, self.height - margin_y * 2 - pad_y * 2 - header_h - footer_h)
        row_h = max(21, min(round(32 * s), avail_rows_h // len(_SHORTCUT_ITEMS)))
        card_h = min(
            self.height - margin_y * 2,
            pad_y * 2 + header_h + row_h * len(_SHORTCUT_ITEMS) + footer_h,
        )
        card = pygame.Rect(0, 0, card_w, card_h)
        card.center = (self.width // 2, self.height // 2)
        self._shortcuts_card_rect = card

        rad = max(12, round(14 * s))
        card_bg = self._get_aa_rounded_rect(
            card.size, rad, (47, 45, 41, 252), (74, 70, 64, 255), 1
        )
        self.screen.blit(card_bg, card.topleft)

        eb_surf = self._get_cached_text(font_eb, "CONTROLS", (166, 188, 147))
        self.screen.blit(eb_surf, (card.left + pad_x, card.top + pad_y))
        title_surf = self._get_cached_text(font_title, "Keyboard shortcuts", (242, 240, 236))
        self.screen.blit(
            title_surf, (card.left + pad_x, card.top + pad_y + font_eb.get_linesize() + 1)
        )

        close_sz = max(28, round(30 * s))
        close_rect = pygame.Rect(
            card.right - pad_x - close_sz, card.top + pad_y, close_sz, close_sz
        )
        self._shortcuts_close_rect = close_rect
        close_bg = self._get_aa_rounded_rect(
            close_rect.size,
            max(6, close_sz // 4),
            (35, 33, 30, 255),
            (66, 62, 57, 255),
            1,
        )
        self.screen.blit(close_bg, close_rect.topleft)
        x_surf = self._get_cached_text(font_row, "X", (206, 200, 190))
        self.screen.blit(x_surf, x_surf.get_rect(center=close_rect.center))

        y = card.top + pad_y + header_h
        cap_pad_x = max(7, round(9 * s))
        cap_h = max(17, min(row_h - 6, font_key.get_linesize() + 4))
        for idx, (desc, key_txt) in enumerate(_SHORTCUT_ITEMS):
            if idx > 0:
                pygame.draw.line(
                    self.screen,
                    (59, 56, 51),
                    (card.left + pad_x, y),
                    (card.right - pad_x, y),
                    1,
                )
            cy = y + row_h // 2
            key_surf = self._get_cached_text(font_key, key_txt, (226, 232, 218))
            cap_w = key_surf.get_width() + cap_pad_x * 2
            cap_rect = pygame.Rect(card.right - pad_x - cap_w, cy - cap_h // 2, cap_w, cap_h)
            cap_bg = self._get_aa_rounded_rect(
                cap_rect.size, max(4, round(6 * s)), (35, 33, 30, 255), (66, 62, 57, 255), 1
            )
            self.screen.blit(cap_bg, cap_rect.topleft)
            self.screen.blit(key_surf, key_surf.get_rect(center=cap_rect.center))

            max_desc_w = max(80, cap_rect.left - (card.left + pad_x) - 10)
            desc_surf = self._get_cached_text(
                font_row, self._ellipsize(desc, font_row, max_desc_w), (222, 217, 208)
            )
            self.screen.blit(desc_surf, desc_surf.get_rect(midleft=(card.left + pad_x, cy)))
            y += row_h

        foot_surf = self._get_cached_text(
            font_key, "Press F1, Esc, or click outside to close", (148, 142, 134)
        )
        self.screen.blit(
            foot_surf, foot_surf.get_rect(midbottom=(card.centerx, card.bottom - max(10, pad_y - 4)))
        )

    def _draw_labeled_icon_button(
        self,
        button: Button,
        label: str,
        icon_drawer=None,
        icon_surface: pygame.Surface | None = None,
        text_color: tuple[int, int, int] = _TEXT,
        font: pygame.font.Font | None = None,
        surface: pygame.Surface | None = None,
    ) -> None:
        target = surface if surface is not None else self.screen
        button.draw(target)
        rect = button.base_rect
        gap = max(6, int(8 * self._scale))
        active_font = font or self._font_choice
        max_lbl_w = max(20, rect.width - (icon_surface.get_width() if icon_surface else 14) - gap - 16)
        label_txt = self._ellipsize(label, active_font, max_lbl_w)
        text_surf = self._get_cached_text(active_font, label_txt, text_color)
        press_y = round(button._pressed_t) if button.press_feedback else 0
        cy = rect.centery + press_y
        if icon_surface is not None:
            icon_w = icon_surface.get_width()
            total_w = icon_w + gap + text_surf.get_width()
            start_x = rect.centerx - total_w // 2
            target.blit(
                icon_surface,
                icon_surface.get_rect(midleft=(start_x, cy)),
            )
            target.blit(
                text_surf,
                text_surf.get_rect(midleft=(start_x + icon_w + gap, cy)),
            )
        elif icon_drawer is not None:
            icon_r = max(6, int(7 * self._scale))
            total_w = icon_r * 2 + gap + text_surf.get_width()
            start_x = rect.centerx - total_w // 2
            icon_drawer(target, (start_x + icon_r, cy), icon_r, text_color)
            target.blit(
                text_surf,
                text_surf.get_rect(midleft=(start_x + icon_r * 2 + gap, cy)),
            )

    # ── vector icon helpers ───────────────────────────────────────────

    @staticmethod
    def _draw_flag_icon(
        surf: pygame.Surface,
        center: tuple[int, int],
        r: int,
        color: tuple[int, int, int],
    ) -> None:
        cx, cy = center
        x0 = cx - r // 2
        pygame.draw.line(surf, color, (x0, cy - r), (x0, cy + r), 2)
        pygame.draw.polygon(
            surf,
            color,
            ((x0 + 1, cy - r), (x0 + r + 2, cy - r // 2), (x0 + 1, cy + 1)),
        )

    @staticmethod
    def _draw_restart_icon(
        surf: pygame.Surface,
        center: tuple[int, int],
        r: int,
        color: tuple[int, int, int],
    ) -> None:
        cx, cy = center
        pygame.draw.arc(
            surf,
            color,
            pygame.Rect(cx - r + 1, cy - r + 1, r * 2 - 2, r * 2 - 2),
            0.4,
            math.pi * 1.85,
            2,
        )
        tip = (cx + r - 1, cy - 2)
        pygame.draw.polygon(
            surf, color, (tip, (tip[0] - 5, tip[1] - 4), (tip[0] - 5, tip[1] + 2))
        )

    @staticmethod
    def _draw_no_timer_icon(
        surf: pygame.Surface,
        center: tuple[int, int],
        r: int,
        color: tuple[int, int, int],
    ) -> None:
        """Draw a clean infinity / untimed clock symbol for the 'No Timer' option."""
        cx, cy = center
        pygame.draw.circle(surf, color, (cx, cy), r, width=2)
        pygame.draw.line(surf, color, (cx, cy), (cx, cy - max(2, r - 3)), 2)
        pygame.draw.line(surf, color, (cx, cy), (cx + max(2, r - 4), cy), 2)
        slash = max(2, int(r * 0.72))
        pygame.draw.line(
            surf, color, (cx - slash, cy + slash), (cx + slash, cy - slash), 2
        )

    @staticmethod
    def _draw_chevron_icon(
        surf: pygame.Surface,
        center: tuple[int, int],
        r: int,
        color: tuple[int, int, int],
        is_open: bool,
    ) -> None:
        """Draw a crisp up ('^') or down ('v') chevron for the dropdown trigger."""
        cx, cy = center
        half_h = max(2, r // 2)
        if is_open:
            p_left = (cx - r, cy + half_h)
            p_mid = (cx, cy - half_h)
            p_right = (cx + r, cy + half_h)
        else:
            p_left = (cx - r, cy - half_h)
            p_mid = (cx, cy + half_h)
            p_right = (cx + r, cy - half_h)
        pygame.draw.lines(surf, color, False, (p_left, p_mid, p_right), 2)

    def _status_text(self) -> str:
        if self.is_reviewing:
            return ""
        if self._result_text:
            return self._result_text
        if self._game is None:
            return ""
        if self._bot_thinking:
            return f"{self._opponent_name} is thinking..."
        if self._game.turn_color == self._player_color:
            return "Your move — Check!" if self._game.is_check else "Your move"
        return f"{self._opponent_name} to move"

    def _draw_label(
        self,
        text: str,
        position: tuple[int, int],
        color: tuple[int, int, int] = THEME_MUTED,
        font: pygame.font.Font | None = None,
    ) -> None:
        surf = self._get_cached_text(font or self._font_label, text, color)
        self.screen.blit(surf, position)

    def _draw_time_group_icon(
        self, label: str, position: tuple[int, int]
    ) -> None:
        icon = self._group_icons[label]
        rect = icon.get_rect(
            midleft=(
                position[0],
                position[1] + self._font_label.get_linesize() // 2,
            )
        )
        self.screen.blit(icon, rect)

    @staticmethod
    def _ellipsize(text: str, font: pygame.font.Font, max_width: int) -> str:
        if font.size(text)[0] <= max_width:
            return text
        ellipsis = "..."
        trimmed = text
        while trimmed and font.size(trimmed + ellipsis)[0] > max_width:
            trimmed = trimmed[:-1]
        return trimmed + ellipsis

    def _draw_wrapped(
        self,
        text: str,
        font: pygame.font.Font,
        color: tuple[int, int, int],
        position: tuple[int, int],
        max_width: int,
        center_height: int | None = None,
    ) -> None:
        rendered_lines = self._get_wrapped_lines(text, font, color, max_width)
        line_height = font.get_linesize()
        if center_height is not None:
            position = (
                position[0],
                position[1]
                + max(0, (center_height - len(rendered_lines) * line_height) // 2),
            )
        for index, surf in enumerate(rendered_lines):
            self.screen.blit(
                surf,
                (round(position[0]), round(position[1] + index * line_height)),
            )

    def _get_wrapped_lines(
        self,
        text: str,
        font: pygame.font.Font,
        color: tuple[int, int, int],
        max_width: int,
    ) -> list[pygame.Surface]:
        """Return cached, antialiased lines that fit within the requested width."""
        max_width = max(1, max_width)
        cache_key = (id(font), text, max_width, color)
        rendered_lines = self._wrapped_lines_cache.get(cache_key)
        if rendered_lines is None:
            lines: list[str] = []
            current = ""
            for word in text.split():
                candidate = f"{current} {word}".strip()
                if current and font.size(candidate)[0] > max_width:
                    lines.append(current)
                    current = ""
                while font.size(word)[0] > max_width:
                    split_at = 1
                    while (
                        split_at < len(word)
                        and font.size(word[: split_at + 1])[0] <= max_width
                    ):
                        split_at += 1
                    if current:
                        lines.append(current)
                        current = ""
                    lines.append(word[:split_at])
                    word = word[split_at:]
                if word:
                    current = f"{current} {word}".strip()
            if current:
                lines.append(current)
            if not lines:
                lines.append("")
            rendered_lines = [font.render(line, True, color) for line in lines]
            self._wrapped_lines_cache[cache_key] = rendered_lines
        return rendered_lines

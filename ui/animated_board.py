"""Animated chessboard: opening-demo backdrop and interactive game board.

Demo mode (default) renders a Lichess-inspired green board that replays the
opening LINES with smooth piece movement and fade transitions.

Interactive mode (after attach_game()) renders a live ChessGame position with
selection, legal-target markers, last-move / check highlights, distance-based
eased move animation with queue support, capture fade-out, an optional flipped
orientation, resize support, and a pawn-promotion selector.
All timing uses delta-time; no blocking calls.
"""

from __future__ import annotations

from collections import deque
import io
import math
from pathlib import Path
from xml.dom import minidom

import chess
import pygame

from chess_logic.chess_game import ChessGame, MoveInfo
from others.config import ASSETS_DIR, SYMBOL_FONT_FAMILY, UI_FONT_FAMILY
from ui.chess_rules import Position, START_FEN, LINES, PIECE_NAMES


# ── Centralized animation & bot-pacing constants ────────────────────
# Animation timing (seconds)
ANIMATION_BASE_DURATION: float = 0.17
ANIMATION_DURATION_PER_SQUARE: float = 0.022
ANIMATION_MAX_DURATION: float = 0.32
ANIMATION_KNIGHT_DISTANCE: float = 2.0  # crisp medium distance for knight hops
PREMOVE_ANIMATION_DURATION: float = 0.13  # snappy, smooth glide for premoves
MAX_PREMOVE_QUEUE: int = 5  # maximum number of sequential premoves queued
PREMOVE_CANCEL_FLASH_DURATION: float = 0.28  # brief visual cue when illegal premove clears queue

# Frame timing clamp (prevents pieces from teleporting after a frame hitch)
MAX_ANIMATION_DT: float = 1.0 / 20.0

# Easing curve ("ease_out_cubic" | "ease_in_out_cubic")
ANIMATION_EASING: str = "ease_in_out_cubic"

# Subtle lift while traveling (pre-cached scaled surfaces; no per-frame rescaling)
ANIMATION_SCALE_START: float = 1.00
ANIMATION_SCALE_PEAK: float = 1.03

# Captured piece fade-out after moving piece lands (seconds)
CAPTURE_FADE_DURATION: float = 0.10
PROMOTION_FADE_DURATION: float = 0.14

# Bot pacing: minimum total perceived thinking time ranges (seconds)
# Measured AFTER the player's piece finishes sliding so bot replies never feel instant.
# Sick Ken: faster and more impulsive
SICK_BOOK_THINK_RANGE: tuple[float, float] = (0.55, 0.90)
SICK_ENGINE_THINK_RANGE: tuple[float, float] = (0.75, 1.20)

# Focus Ken: balanced thinking
FOCUS_BOOK_THINK_RANGE: tuple[float, float] = (0.65, 1.05)
FOCUS_ENGINE_THINK_RANGE: tuple[float, float] = (0.95, 1.45)

# Condition Ken: slower and more deliberate
CONDITION_BOOK_THINK_RANGE: tuple[float, float] = (0.85, 1.35)
CONDITION_ENGINE_THINK_RANGE: tuple[float, float] = (1.20, 1.95)

BOT_THINK_RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "sick": {"book": SICK_BOOK_THINK_RANGE, "engine": SICK_ENGINE_THINK_RANGE},
    "focus": {"book": FOCUS_BOOK_THINK_RANGE, "engine": FOCUS_ENGINE_THINK_RANGE},
    "condition": {"book": CONDITION_BOOK_THINK_RANGE, "engine": CONDITION_ENGINE_THINK_RANGE},
}

# Dashboard demo timing (seconds)
_MOVE_DURATION = 0.55             # demo piece slide
_PAUSE_BETWEEN_MOVES = 0.70       # dwell after a demo move lands
_PAUSE_BETWEEN_OPENINGS = 2.0     # dwell after final move of a demo opening
_FADE_DURATION = 1.0              # cross-fade between demo openings


# ── Pure animation & pacing math helpers ────────────────────────────


def ease_progress(t: float, mode: str = ANIMATION_EASING) -> float:
    """Map normalized linear progress *t* in [0, 1] to eased progress in [0, 1]."""
    clamped = 0.0 if t <= 0.0 else (1.0 if t >= 1.0 else t)
    if mode == "ease_in_out_cubic":
        if clamped < 0.5:
            return 4.0 * clamped * clamped * clamped
        p = 2.0 * clamped - 2.0
        return 0.5 * p * p * p + 1.0
    # Default: cubic ease-out (fast, responsive start; smooth deceleration into square)
    inv = 1.0 - clamped
    return 1.0 - inv * inv * inv


def move_distance_in_squares(
    from_sq: int,
    to_sq: int,
    piece_symbol: str = "",
) -> float:
    """Return effective board distance in squares for timing a move."""
    if piece_symbol.upper() == "N":
        return ANIMATION_KNIGHT_DISTANCE
    df = chess.square_file(to_sq) - chess.square_file(from_sq)
    dr = chess.square_rank(to_sq) - chess.square_rank(from_sq)
    return math.hypot(df, dr)


def compute_move_duration(
    from_sq: int,
    to_sq: int,
    piece_symbol: str = "",
) -> float:
    """Compute distance-based animation duration capped at ANIMATION_MAX_DURATION."""
    dist = move_distance_in_squares(from_sq, to_sq, piece_symbol)
    raw = ANIMATION_BASE_DURATION + dist * ANIMATION_DURATION_PER_SQUARE
    return min(raw, ANIMATION_MAX_DURATION)


def get_bot_think_range(tier: str, is_book: bool) -> tuple[float, float]:
    """Return (min_seconds, max_seconds) perceived thinking range for a bot tier."""
    tier_ranges = BOT_THINK_RANGES.get(tier.strip().lower(), BOT_THINK_RANGES["focus"])
    return tier_ranges["book" if is_book else "engine"]


def _convert_surface(surf: pygame.Surface, alpha: bool = True) -> pygame.Surface:
    """Convert surface to active display pixel format when a display exists."""
    if pygame.display.get_surface() is not None:
        try:
            return surf.convert_alpha() if alpha else surf.convert()
        except pygame.error:
            return surf
    return surf


_SVG_XML_CACHE: dict[str, str] = {}
_SVG_SURFACE_CACHE: dict[tuple[str, int], pygame.Surface] = {}
_SVG_SURFACE_CACHE_MAX: int = 128


def _load_svg_at_size(svg_path: Path, size: int) -> pygame.Surface:
    key_path = str(svg_path)
    cache_key = (key_path, size)
    cached = _SVG_SURFACE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    raw_xml = _SVG_XML_CACHE.get(key_path)
    if raw_xml is None:
        raw_xml = svg_path.read_text(encoding="utf-8")
        _SVG_XML_CACHE[key_path] = raw_xml
    document = minidom.parseString(raw_xml)
    root = document.documentElement
    root.setAttribute("width", f"{size}px")
    root.setAttribute("height", f"{size}px")
    svg_data = document.toxml(encoding="utf-8")
    surf = _convert_surface(pygame.image.load(io.BytesIO(svg_data), key_path), alpha=True)
    if len(_SVG_SURFACE_CACHE) >= _SVG_SURFACE_CACHE_MAX:
        oldest = next(iter(_SVG_SURFACE_CACHE))
        _SVG_SURFACE_CACHE.pop(oldest, None)
    _SVG_SURFACE_CACHE[cache_key] = surf
    return surf


# ── board themes ────────────────────────────────────────────────────
# Default design is Lichess green.
# Colours sampled pixel-perfect from the reference screenshot:
#   Light squares: #ffffdd  Dark squares: #86a666
#   Border:        #211e1a  Coord-on-dark: #e4f0c6  Coord-on-light: #9ca989
BOARD_THEMES: dict[str, dict[str, tuple[int, ...]]] = {
    "lichess_green": {
        "light_sq": (255, 255, 221),       # #ffffdd
        "dark_sq": (134, 166, 102),        # #86a666
        "border": (33, 30, 26),            # #211e1a
        "highlight": (205, 210, 106, 160), # lichess last-move yellow-green
        "highlight_border": (170, 162, 58, 200),
        "coord_on_light": (156, 169, 137), # #9ca989 (muted green on light sq)
        "coord_on_dark": (228, 240, 198),  # #e4f0c6 (pale cream on dark sq)
    },
    "wood": {
        "light_sq": (237, 217, 189),       # #edd9bd
        "dark_sq": (174, 139, 112),        # #ae8b70
        "border": (18, 18, 26),            # #12121a
        "highlight": (114, 182, 93, 115),
        "highlight_border": (114, 182, 93, 220),
        "coord_on_light": (174, 139, 112),
        "coord_on_dark": (237, 217, 189),
    },
    "green": {
        "light_sq": (238, 238, 210),       # #eeeed2
        "dark_sq": (118, 150, 86),         # #769656
        "border": (18, 18, 26),
        "highlight": (186, 202, 68, 115),
        "highlight_border": (186, 202, 68, 220),
        "coord_on_light": (118, 150, 86),
        "coord_on_dark": (238, 238, 210),
    },
}
DEFAULT_THEME = "lichess_green"

_BG = (23, 23, 23)                # #171717

# ── SVG piece asset mapping ─────────────────────────────────────────
_PIECE_SVG_MAP: dict[str, str] = {
    "K": "wK.svg", "Q": "wQ.svg", "R": "wR.svg",
    "B": "wB.svg", "N": "wN.svg", "P": "wP.svg",
    "k": "bK.svg", "q": "bQ.svg", "r": "bR.svg",
    "b": "bB.svg", "n": "bN.svg", "p": "bP.svg",
}

# ── piece unicode glyphs (fallback if SVG cannot be loaded) ─────────
_WHITE_GLYPHS = {"K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙"}
_BLACK_GLYPHS = {"K": "♚", "Q": "♛", "R": "♜", "B": "♝", "N": "♞", "P": "♟"}

# ── interactive overlay colours ─────────────────────────────────────
_SELECT_COLOR = (20, 85, 30, 120)
_MARKER_COLOR = (20, 85, 30, 110)
_PREMOVE_COLOR = (224, 72, 64, 150)
_PREMOVE_QUEUED_COLOR = (224, 72, 64, 105)
_PREMOVE_DOT_COLOR = (224, 72, 64, 125)
_PREMOVE_CANCEL_FLASH_COLOR: tuple[int, int, int, int] = (239, 68, 68, 180)
_SINGLE_ARROW_CACHE_MAX: int = 96
_CHECK_COLOR = (230, 30, 30)
_PROMO_DIM = (0, 0, 0, 140)
_PROMO_TILE = (240, 240, 240)
_PROMO_TILE_BORDER = (60, 60, 60)
_PROMOTION_CHOICES: tuple[str, ...] = ("q", "r", "b", "n")

# ── Chess.com / Lichess-style right-click board annotations ─────────
# Chess.com-style palette. Each name maps to (square_fill_rgb, arrow_rgb).
# The default (plain right-click) is a coral-red square with an amber-orange arrow.
ANNOTATION_COLOR_RED: tuple[int, int, int] = (235, 97, 80)        # #EB6150 square (default)
ANNOTATION_COLOR_ORANGE: tuple[int, int, int] = (255, 170, 0)     # #FFAA00 arrow (default)
ANNOTATION_COLOR_GREEN: tuple[int, int, int] = (21, 120, 27)      # #15781B (Shift + RMB)
ANNOTATION_COLOR_BLUE: tuple[int, int, int] = (52, 133, 216)      # #3485D8 (Ctrl + RMB)
ANNOTATION_COLOR_YELLOW: tuple[int, int, int] = (227, 197, 66)    # #E3C542 (Alt + RMB)

ANNOTATION_COLORS: dict[str, tuple[int, int, int]] = {
    "red": ANNOTATION_COLOR_RED,
    "green": ANNOTATION_COLOR_GREEN,
    "blue": ANNOTATION_COLOR_BLUE,
    "yellow": ANNOTATION_COLOR_YELLOW,
}
# Arrow body colour per annotation name (square tiles use ANNOTATION_COLORS).
ANNOTATION_ARROW_COLORS: dict[str, tuple[int, int, int]] = {
    "red": ANNOTATION_COLOR_ORANGE,
    "green": ANNOTATION_COLOR_GREEN,
    "blue": ANNOTATION_COLOR_BLUE,
    "yellow": ANNOTATION_COLOR_YELLOW,
}
DEFAULT_ANNOTATION_COLOR: str = "red"

# Geometry / opacity (ratios are relative to the square size)
ANNOTATION_SQUARE_ALPHA: int = 200            # strong, flat square fill like Chess.com
ANNOTATION_SQUARE_BORDER_ALPHA: int = 0       # no border: clean flat tile
ANNOTATION_ARROW_BODY_ALPHA: int = 190        # ~78% opacity
ANNOTATION_ARROW_HEAD_ALPHA: int = 215        # slightly stronger at the arrowhead
ANNOTATION_ARROW_PREVIEW_SCALE: float = 0.78  # softer preview while dragging
ANNOTATION_ARROW_SHAFT_RATIO: float = 0.15
ANNOTATION_ARROW_HEAD_WIDTH_RATIO: float = 0.42
ANNOTATION_ARROW_HEAD_LENGTH_RATIO: float = 0.36
ANNOTATION_ARROW_START_OFFSET_RATIO: float = 0.0
ANNOTATION_ARROW_TIP_INSET_RATIO: float = 0.06
_ANNOTATION_TAIL_ARC_STEPS: int = 10


def resolve_annotation_color(mods: int | None = None) -> str:
    """Resolve annotation color name from keyboard modifiers (Shift/Ctrl/Alt)."""
    active_mods = pygame.key.get_mods() if mods is None else int(mods)
    if active_mods & pygame.KMOD_SHIFT:
        return "green"
    if active_mods & pygame.KMOD_CTRL:
        return "blue"
    if active_mods & pygame.KMOD_ALT:
        return "yellow"
    return DEFAULT_ANNOTATION_COLOR


def premove_targets_from(
    board: chess.Board, square: int, player_color: chess.Color
) -> list[int]:
    """Return candidate destination squares for a premove from *square*.

    Follows standard Chess.com / Lichess premove geometry: rays ignore current
    blockers, pawns may premove diagonally even onto empty/friendly squares,
    and kings may premove castling when castling rights remain.
    """
    piece = board.piece_at(square)
    if piece is None or piece.color != player_color:
        return []

    targets: set[int] = set()
    ptype = piece.piece_type
    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)

    if ptype == chess.PAWN:
        step = 1 if player_color == chess.WHITE else -1
        start_rank = 1 if player_color == chess.WHITE else 6
        next_rank = rank_idx + step
        if 0 <= next_rank <= 7:
            targets.add(chess.square(file_idx, next_rank))
            if file_idx > 0:
                targets.add(chess.square(file_idx - 1, next_rank))
            if file_idx < 7:
                targets.add(chess.square(file_idx + 1, next_rank))
        if rank_idx == start_rank:
            two_rank = rank_idx + 2 * step
            if 0 <= two_rank <= 7:
                targets.add(chess.square(file_idx, two_rank))
    elif ptype == chess.KNIGHT:
        targets.update(chess.SquareSet(chess.BB_KNIGHT_ATTACKS[square]))
    elif ptype == chess.BISHOP:
        targets.update(chess.SquareSet(chess.BB_DIAG_ATTACKS[square][0]))
    elif ptype == chess.ROOK:
        targets.update(
            chess.SquareSet(
                chess.BB_RANK_ATTACKS[square][0] | chess.BB_FILE_ATTACKS[square][0]
            )
        )
    elif ptype == chess.QUEEN:
        targets.update(
            chess.SquareSet(
                chess.BB_DIAG_ATTACKS[square][0]
                | chess.BB_RANK_ATTACKS[square][0]
                | chess.BB_FILE_ATTACKS[square][0]
            )
        )
    elif ptype == chess.KING:
        targets.update(chess.SquareSet(chess.BB_KING_ATTACKS[square]))
        if player_color == chess.WHITE and square == chess.E1:
            if board.has_kingside_castling_rights(chess.WHITE):
                targets.add(chess.G1)
            if board.has_queenside_castling_rights(chess.WHITE):
                targets.add(chess.C1)
        elif player_color == chess.BLACK and square == chess.E8:
            if board.has_kingside_castling_rights(chess.BLACK):
                targets.add(chess.G8)
            if board.has_queenside_castling_rights(chess.BLACK):
                targets.add(chess.C8)

    targets.discard(square)
    return sorted(targets)


_PROMO_PIECE_MAP: dict[str, chess.PieceType] = {
    "q": chess.QUEEN,
    "r": chess.ROOK,
    "b": chess.BISHOP,
    "n": chess.KNIGHT,
}


def build_virtual_premove_board(
    board: chess.Board,
    premoves: list[tuple[int, int, str | None]] | tuple[tuple[int, int, str | None], ...] | deque[tuple[int, int, str | None]],
    player_color: chess.Color,
) -> chess.Board:
    """Return a virtual copy of *board* with queued *premoves* applied in order.

    Opponent replies are unknown, so only the player's own queued moves are
    projected onto the virtual position. Handles normal moves, captures,
    promotions, castling rook movement, and castling-right updates.
    """
    vboard = board.copy(stack=False)
    for from_sq, to_sq, promo in premoves:
        piece = vboard.piece_at(from_sq)
        if piece is None or piece.color != player_color:
            break
        vboard.remove_piece_at(from_sq)

        # Update castling rook placement and castling rights virtually
        if piece.piece_type == chess.KING:
            if abs(chess.square_file(to_sq) - chess.square_file(from_sq)) == 2:
                rank = chess.square_rank(from_sq)
                if chess.square_file(to_sq) == 6:
                    rook_from, rook_to = chess.square(7, rank), chess.square(5, rank)
                else:
                    rook_from, rook_to = chess.square(0, rank), chess.square(3, rank)
                rook = vboard.piece_at(rook_from)
                if (
                    rook is not None
                    and rook.color == player_color
                    and rook.piece_type == chess.ROOK
                ):
                    vboard.remove_piece_at(rook_from)
                    vboard.set_piece_at(rook_to, rook)
            if player_color == chess.WHITE:
                vboard.castling_rights &= ~(chess.BB_H1 | chess.BB_A1)
            else:
                vboard.castling_rights &= ~(chess.BB_H8 | chess.BB_A8)
        elif piece.piece_type == chess.ROOK:
            if from_sq == chess.H1:
                vboard.castling_rights &= ~chess.BB_H1
            elif from_sq == chess.A1:
                vboard.castling_rights &= ~chess.BB_A1
            elif from_sq == chess.H8:
                vboard.castling_rights &= ~chess.BB_H8
            elif from_sq == chess.A8:
                vboard.castling_rights &= ~chess.BB_A8

        placed = piece
        if piece.piece_type == chess.PAWN and promo in _PROMO_PIECE_MAP:
            placed = chess.Piece(_PROMO_PIECE_MAP[promo], player_color)
        vboard.set_piece_at(to_sq, placed)
    return vboard


class AnimatedBoard:
    """Self-contained animated chessboard that draws onto a parent surface.

    Parameters
    ----------
    width, height : int
        Size of the area available for drawing.
    scale : float
        UI scale factor from the dashboard or game screen.
    """

    def __init__(
        self,
        width: int,
        height: int,
        scale: float,
        theme: str = DEFAULT_THEME,
        square_scale: float = 0.115,
        show_legal_moves: bool = True,
        show_coordinates: bool = True,
        auto_queen: bool = False,
    ) -> None:
        self._w = width
        self._h = height
        self._scale = scale
        self._square_scale = square_scale
        self._theme_name = theme if theme in BOARD_THEMES else DEFAULT_THEME
        self._theme = BOARD_THEMES[self._theme_name]
        self._show_legal_moves: bool = bool(show_legal_moves)
        self._show_coordinates: bool = bool(show_coordinates)
        self._auto_queen: bool = bool(auto_queen)

        # orientation: False = White at the bottom, True = Black at the bottom
        self._flipped = False

        # pre-rendered caches (populated in _rebuild_geometry)
        self._piece_cache: dict[str, pygame.Surface] = {}
        self._piece_lift_mid_cache: dict[str, pygame.Surface] = {}
        self._piece_lift_peak_cache: dict[str, pygame.Surface] = {}
        self._annot_sq_surfs: dict[str, pygame.Surface] = {}
        self._annot_arrows_surf: pygame.Surface | None = None
        self._annot_arrows_dirty: bool = True
        self._annot_preview_cache: tuple[
            tuple[int, int, str] | None, pygame.Surface | None, tuple[int, int]
        ] = (None, None, (0, 0))
        self._single_arrow_cache: dict[
            tuple[int, int, tuple[int, int, int], int, int, int, bool, int],
            tuple[pygame.Surface, tuple[int, int]],
        ] = {}
        self._fade_old_surf: pygame.Surface | None = None
        self._fade_new_surf: pygame.Surface | None = None
        self._rebuild_geometry(width, height, scale)

        # ── demo animation state ─────────────────────────────────────
        self._line_idx = 0
        self._move_idx = 0
        self._position = Position(LINES[0].get("fen", START_FEN))

        # phase: "move", "pause", "opening_pause", "fade"
        self._phase = "pause"
        self._timer: float = 0.0
        self._phase_dur: float = 0.8  # initial pause before first move

        # demo move animation temps
        self._anim_piece: str = ""
        self._anim_from: tuple[int, int] = (0, 0)
        self._anim_to: tuple[int, int] = (0, 0)
        self._anim_rook_piece: str = ""
        self._anim_rook_from: tuple[int, int] = (0, 0)
        self._anim_rook_to: tuple[int, int] = (0, 0)
        self._anim_castle: bool = False
        self._last_to: tuple[int, int] | None = None

        # demo fade state
        self._fade_alpha: float = 0.0
        self._next_position: Position | None = None

        # ── interactive state (active only after attach_game) ────────
        self._game: ChessGame | None = None
        self._selected: int | None = None
        self._legal_targets: list[int] = []
        self._capture_targets: set[int] = set()
        self._promotion: tuple[int, int] | None = None
        self._promotion_is_premove: bool = False
        self._promotion_color: chess.Color | None = None
        self._promotion_hover: str | None = None
        self._promo_anim_elapsed: float = 0.0
        self._promo_anim_started: bool = False
        self._hint_squares: tuple[int, int] | None = None
        self._premove_selected: int | None = None
        self._premove_targets: list[int] = []
        self._premove_queue: deque[tuple[int, int, str | None]] = deque()
        self._premove_cancel_squares: list[int] = []
        self._premove_cancel_elapsed: float = 0.0
        # Smooth click-and-drag state (supports both live moves and premoves)
        self._drag_origin: int | None = None
        self._drag_start_pos: tuple[int, int] = (0, 0)
        self._drag_pos: tuple[int, int] = (0, 0)
        self._drag_active: bool = False
        self._drag_is_premove: bool = False
        self._drag_piece_symbol: str | None = None
        self._drag_origin_is_real_piece: bool = True
        # Historical move review overlay (read-only snapshot; None = live board)
        self._review_board: chess.Board | None = None
        self._review_last_move: MoveInfo | None = None
        self._move_anim: MoveInfo | None = None
        self._move_anim_base_board: chess.Board | None = None
        self._move_anim_elapsed: float = 0.0
        self._move_anim_duration: float = ANIMATION_BASE_DURATION
        self._anim_queue: deque[tuple[MoveInfo, float | None]] = deque()
        # Cosmetic captured-piece fade: (symbol, square, elapsed, cached_surface)
        self._capture_fade: tuple[str, int, float, pygame.Surface] | None = None

        # ── right-click visual annotations (purely visual, never alters game) ─
        self._square_annotations: dict[int, str] = {}
        self._arrow_annotations: dict[tuple[int, int], str] = {}
        self._annot_drag_start: int | None = None
        self._annot_drag_current: int | None = None
        self._annot_drag_color: str = DEFAULT_ANNOTATION_COLOR

    def _rebuild_geometry(self, width: int, height: int, scale: float) -> None:
        """Compute board layout and build cached board, piece, and overlay surfaces."""
        self._w = width
        self._h = height
        self._scale = scale
        self._sq = max(40, int(min(width, height) * self._square_scale))
        board_px = self._sq * 8
        self._ox = (width - board_px) // 2
        self._oy = (height - board_px) // 2
        self._border_w = max(3, int(self._sq * 0.06))

        coord_size = max(10, int(self._sq * 0.18))
        self._coord_font = pygame.font.SysFont(UI_FONT_FAMILY, coord_size, bold=True)

        piece_size = max(24, int(self._sq * 0.78))
        self._piece_font = pygame.font.SysFont(SYMBOL_FONT_FAMILY, piece_size)

        self._board_surf = self._render_empty_board()
        self._piece_cache.clear()
        self._piece_lift_mid_cache.clear()
        self._piece_lift_peak_cache.clear()
        self._build_piece_cache()

        self._hl_surf = _convert_surface(
            pygame.Surface((self._sq, self._sq), pygame.SRCALPHA), alpha=True
        )
        self._update_highlight_surf()
        self._build_marker_surfaces()
        self._annot_arrows_surf = None
        self._annot_arrows_dirty = True
        self._annot_preview_cache = (None, None, (0, 0))
        self._single_arrow_cache.clear()
        self._fade_old_surf = None
        self._fade_new_surf = None

    def resize(self, width: int, height: int, scale: float) -> None:
        """Resize board surfaces safely without interrupting active animations."""
        if width <= 0 or height <= 0:
            return
        self._rebuild_geometry(width, height, scale)
        if self._capture_fade is not None:
            sym, sq, elapsed, _ = self._capture_fade
            self._capture_fade = (sym, sq, elapsed, self._get_piece_surface(sym).copy())

    # ------------------------------------------------------------------
    # Theme Management
    # ------------------------------------------------------------------

    @property
    def board_rect(self) -> pygame.Rect:
        """Outer bounding rectangle of the 8x8 board including its border."""
        board_px = self._sq * 8
        return pygame.Rect(
            self._ox - self._border_w,
            self._oy - self._border_w,
            board_px + self._border_w * 2,
            board_px + self._border_w * 2,
        )

    @property
    def theme(self) -> str:
        """Name of the active board theme."""
        return self._theme_name

    def set_theme(self, theme_name: str) -> None:
        """Switch board theme at runtime and re-render board cache."""
        if theme_name in BOARD_THEMES and theme_name != self._theme_name:
            self._theme_name = theme_name
            self._theme = BOARD_THEMES[theme_name]
            self._board_surf = self._render_empty_board()
            self._update_highlight_surf()

    @property
    def show_legal_moves(self) -> bool:
        """Whether legal move dots and capture rings are displayed."""
        return self._show_legal_moves

    def set_show_legal_moves(self, enabled: bool) -> None:
        """Toggle visibility of legal move destination markers."""
        self._show_legal_moves = bool(enabled)

    @property
    def show_coordinates(self) -> bool:
        """Whether algebraic rank and file labels are drawn along the edges."""
        return self._show_coordinates

    def set_show_coordinates(self, enabled: bool) -> None:
        """Toggle rank/file edge labels and refresh the cached board surface."""
        flag = bool(enabled)
        if flag != self._show_coordinates:
            self._show_coordinates = flag
            self._board_surf = self._render_empty_board()

    @property
    def auto_queen(self) -> bool:
        """Whether pawn promotions default straight to queen (unless Alt is held)."""
        return self._auto_queen

    def set_auto_queen(self, enabled: bool) -> None:
        """Enable or disable automatic queen promotion (hold Alt to open picker)."""
        self._auto_queen = bool(enabled)

    def _should_auto_queen(self) -> bool:
        if not self._auto_queen:
            return False
        try:
            return not bool(pygame.key.get_mods() & pygame.KMOD_ALT)
        except pygame.error:
            return True

    def _update_highlight_surf(self) -> None:
        """Re-render move highlight tile matching theme accent."""
        self._hl_surf.fill((0, 0, 0, 0))
        self._hl_surf.fill(self._theme["highlight"])
        pygame.draw.rect(
            self._hl_surf,
            self._theme["highlight_border"],
            (0, 0, self._sq, self._sq),
            width=max(2, int(self._sq * 0.04)),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, dt: float) -> None:
        """Advance the animation by *dt* seconds (clamped against frame hitches)."""
        clamped_dt = min(max(0.0, dt), MAX_ANIMATION_DT)
        if self._game is not None:
            self._update_move_animation(clamped_dt)
            return

        self._timer += clamped_dt

        if self._phase == "pause":
            if self._timer >= self._phase_dur:
                self._start_next_move()

        elif self._phase == "move":
            if self._timer >= self._phase_dur:
                self._finish_move()

        elif self._phase == "opening_pause":
            if self._timer >= self._phase_dur:
                self._start_fade()

        elif self._phase == "fade":
            self._fade_alpha = min(self._timer / _FADE_DURATION, 1.0)
            if self._fade_alpha >= 1.0:
                self._finish_fade()

    def draw(self, surface: pygame.Surface) -> None:
        """Draw the board and pieces onto *surface*."""
        if self._game is not None:
            self._draw_interactive(surface)
            return

        rect = self.board_rect
        if self._phase == "fade" and self._next_position is not None:
            if self._fade_old_surf is None or self._fade_old_surf.get_size() != rect.size:
                self._fade_old_surf = _convert_surface(pygame.Surface(rect.size), alpha=False)
                self._fade_new_surf = _convert_surface(pygame.Surface(rect.size), alpha=False)
            assert self._fade_old_surf is not None and self._fade_new_surf is not None
            self._render_demo_into(self._fade_old_surf, self._position, None, rect.topleft)
            self._render_demo_into(self._fade_new_surf, self._next_position, None, rect.topleft)
            self._fade_old_surf.set_alpha(int(255 * (1.0 - self._fade_alpha)))
            surface.blit(self._fade_old_surf, rect.topleft)
            self._fade_new_surf.set_alpha(int(255 * self._fade_alpha))
            surface.blit(self._fade_new_surf, rect.topleft)
        elif self._phase == "move":
            t = min(self._timer / max(self._phase_dur, 1e-6), 1.0)
            self._draw_with_animation(surface, t)
        else:
            surface.blit(self._board_surf, rect.topleft)
            if self._last_to is not None:
                hf, hr = self._last_to
                surface.blit(self._hl_surf, self._file_rank_to_pixel(hf, hr))
            for rank in range(8):
                for file in range(8):
                    piece = self._position.piece_at(file, rank)
                    if piece == ".":
                        continue
                    self._blit_piece_centered(
                        surface, piece, self._file_rank_center(file, rank)
                    )

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _render_empty_board(self) -> pygame.Surface:
        """Render the cached opaque empty board tightly cropped to `board_rect`.

        Layout preserves the exact Lichess green reference design:
        - Solid dark border around the 8x8 grid, sharp corners, flat design
        - File letters (a-h) bottom-left on the visually bottom rank
        - Rank numbers (8-1) top-right on the visually right file
        """
        rect = self.board_rect
        surf = pygame.Surface(rect.size)
        surf.fill(self._theme["border"])

        light_color = self._theme["light_sq"]
        dark_color = self._theme["dark_sq"]
        label_file = 0 if self._flipped else 7
        label_rank = 7 if self._flipped else 0

        for rank in range(8):
            for file in range(8):
                gx, gy = self._file_rank_to_pixel(file, rank)
                x = gx - rect.left
                y = gy - rect.top
                light = (file + rank) % 2 != 0
                color = light_color if light else dark_color
                pygame.draw.rect(surf, color, (x, y, self._sq, self._sq))

                if self._show_coordinates and file == label_file:
                    coord_color = (
                        self._theme["coord_on_light"] if light
                        else self._theme["coord_on_dark"]
                    )
                    lbl = self._coord_font.render(str(rank + 1), True, coord_color)
                    cx = x + self._sq - lbl.get_width() - max(2, int(self._sq * 0.05))
                    cy = y + max(1, int(self._sq * 0.04))
                    surf.blit(lbl, (cx, cy))

                if self._show_coordinates and rank == label_rank:
                    coord_color = (
                        self._theme["coord_on_light"] if light
                        else self._theme["coord_on_dark"]
                    )
                    lbl = self._coord_font.render(
                        chr(ord("a") + file), True, coord_color
                    )
                    cx = x + max(2, int(self._sq * 0.05))
                    cy = y + self._sq - lbl.get_height() - max(1, int(self._sq * 0.03))
                    surf.blit(lbl, (cx, cy))

        return _convert_surface(surf, alpha=False)

    def _render_demo_into(
        self,
        target: pygame.Surface,
        pos: Position,
        highlight: tuple[int, int] | None,
        offset: tuple[int, int],
    ) -> None:
        """Render a demo position into a board_rect-sized target surface."""
        ox, oy = offset
        target.blit(self._board_surf, (0, 0))
        if highlight is not None:
            hx, hy = self._file_rank_to_pixel(*highlight)
            target.blit(self._hl_surf, (hx - ox, hy - oy))
        for rank in range(8):
            for file in range(8):
                piece = pos.piece_at(file, rank)
                if piece == ".":
                    continue
                cx, cy = self._file_rank_center(file, rank)
                self._blit_piece_centered(target, piece, (cx - ox, cy - oy))

    def _draw_with_animation(self, surface: pygame.Surface, t: float) -> None:
        """Draw the demo board with one piece smoothly sliding (zero surface copies)."""
        surface.blit(self._board_surf, self.board_rect.topleft)
        surface.blit(self._hl_surf, self._file_rank_to_pixel(*self._anim_to))

        for rank in range(8):
            for file in range(8):
                piece = self._position.piece_at(file, rank)
                if piece == ".":
                    continue
                if (file, rank) == self._anim_from:
                    continue
                if self._anim_castle and (file, rank) == self._anim_rook_from:
                    continue
                self._blit_piece_centered(surface, piece, self._file_rank_center(file, rank))

        s = ease_progress(t, "ease_in_out_cubic")

        fx, fy = self._file_rank_center(*self._anim_from)
        tx, ty = self._file_rank_center(*self._anim_to)
        self._blit_piece_centered(
            surface, self._anim_piece, (fx + (tx - fx) * s, fy + (ty - fy) * s)
        )

        if self._anim_castle:
            rfx, rfy = self._file_rank_center(*self._anim_rook_from)
            rtx, rty = self._file_rank_center(*self._anim_rook_to)
            self._blit_piece_centered(
                surface,
                self._anim_rook_piece,
                (rfx + (rtx - rfx) * s, rfy + (rty - rfy) * s),
            )

    # ------------------------------------------------------------------
    # Orientation mapping (single source of truth for square <-> pixel)
    # ------------------------------------------------------------------

    @property
    def flipped(self) -> bool:
        """True when the board is drawn from Black's side (rank 1 at the top)."""
        return self._flipped

    def set_flipped(self, flipped: bool) -> None:
        """Change orientation, clear queued premoves, and re-render the cached empty board."""
        if flipped != self._flipped:
            self._flipped = flipped
            self.clear_premove()
            self._board_surf = self._render_empty_board()
            self._annot_arrows_dirty = True
            self._annot_preview_cache = (None, None, (0, 0))
            self._single_arrow_cache.clear()

    def _file_rank_to_pixel(self, file: int, rank: int) -> tuple[int, int]:
        """Top-left pixel of (file, rank) on the board surface, honouring orientation."""
        col = 7 - file if self._flipped else file
        row = rank if self._flipped else 7 - rank
        return self._ox + col * self._sq, self._oy + row * self._sq

    def _file_rank_center(self, file: int, rank: int) -> tuple[float, float]:
        x, y = self._file_rank_to_pixel(file, rank)
        half = self._sq * 0.5
        return x + half, y + half

    def square_to_pixel(self, square: int) -> tuple[int, int]:
        """Top-left pixel (board-surface coordinates) of a chess square 0..63."""
        if not 0 <= square < 64:
            raise ValueError(f"Square out of range: {square}")
        return self._file_rank_to_pixel(chess.square_file(square), chess.square_rank(square))

    def _square_center(self, square: int) -> tuple[float, float]:
        x, y = self.square_to_pixel(square)
        half = self._sq * 0.5
        return x + half, y + half

    def pixel_to_square(self, x: int, y: int) -> int | None:
        """Chess square under board-surface pixel (x, y), or None if off the grid."""
        dx = x - self._ox
        dy = y - self._oy
        if dx < 0 or dy < 0:
            return None
        col = dx // self._sq
        row = dy // self._sq
        if col > 7 or row > 7:
            return None
        file = 7 - col if self._flipped else col
        rank = row if self._flipped else 7 - row
        return chess.square(file, rank)

    # ------------------------------------------------------------------
    # Interactive mode — state & input
    # ------------------------------------------------------------------

    def attach_game(self, game: ChessGame, flipped: bool = False) -> None:
        """Switch to interactive mode, rendering *game* in the given orientation."""
        self._game = game
        self.set_flipped(flipped)
        self.clear_interaction()

    @property
    def is_animating(self) -> bool:
        """True while an interactive move slide (or queued slides) is in progress."""
        return self._move_anim is not None or bool(self._anim_queue)

    @property
    def animation_progress(self) -> float:
        """Normalized [0.0, 1.0] progress of the active interactive move animation."""
        if self._move_anim is None or self._move_anim_duration <= 0.0:
            return 0.0
        return min(1.0, max(0.0, self._move_anim_elapsed / self._move_anim_duration))

    @property
    def animation_queue_length(self) -> int:
        """Number of moves currently waiting behind the active animation."""
        return len(self._anim_queue)

    @property
    def selected_square(self) -> int | None:
        return self._selected

    @property
    def legal_targets(self) -> list[int]:
        return list(self._legal_targets)

    @property
    def promotion_pending(self) -> bool:
        """True while the promotion selector overlay is open."""
        return self._promotion is not None

    @property
    def hint_squares(self) -> tuple[int, int] | None:
        """Currently highlighted hint squares (from_sq, to_sq), or None."""
        return self._hint_squares

    @property
    def premove(self) -> tuple[int, int, str | None] | None:
        """First queued premove `(from_sq, to_sq, promotion)`, or None."""
        return self._premove_queue[0] if self._premove_queue else None

    @property
    def premove_queue(self) -> tuple[tuple[int, int, str | None], ...]:
        """Ordered tuple of all currently queued premoves."""
        return tuple(self._premove_queue)

    @property
    def has_premoves(self) -> bool:
        """True when at least one premove is queued."""
        return bool(self._premove_queue)

    @property
    def premove_count(self) -> int:
        """Number of currently queued premoves."""
        return len(self._premove_queue)

    def virtual_premove_board(self, player_color: chess.Color) -> chess.Board | None:
        """Return virtual board reflecting live position plus all queued premoves."""
        if self._game is None:
            return None
        return build_virtual_premove_board(
            self._game.board, self._premove_queue, player_color
        )

    @property
    def premove_selected(self) -> int | None:
        """Currently selected origin square for premove planning, or None."""
        return self._premove_selected

    @property
    def is_dragging(self) -> bool:
        """True while the user is actively dragging a piece across the board."""
        return self._drag_active and self._drag_origin is not None

    @property
    def is_reviewing(self) -> bool:
        """True when displaying a historical move-review board snapshot."""
        return self._review_board is not None

    @property
    def square_annotations(self) -> dict[int, str]:
        """Shallow copy of highlighted squares mapping `square -> color_name`."""
        return dict(self._square_annotations)

    @property
    def arrow_annotations(self) -> dict[tuple[int, int], str]:
        """Shallow copy of drawn arrows mapping `(from_sq, to_sq) -> color_name`."""
        return dict(self._arrow_annotations)

    @property
    def has_annotations(self) -> bool:
        """True when at least one square highlight or arrow annotation is present."""
        return bool(self._square_annotations or self._arrow_annotations)

    @property
    def is_annotating(self) -> bool:
        """True while the right mouse button is held for an annotation gesture."""
        return self._annot_drag_start is not None

    @property
    def annotation_preview(self) -> tuple[int, int, str] | None:
        """Active drag preview `(from_sq, to_sq, color)` when dragging across squares."""
        if (
            self._annot_drag_start is not None
            and self._annot_drag_current is not None
            and self._annot_drag_current != self._annot_drag_start
        ):
            return (
                self._annot_drag_start,
                self._annot_drag_current,
                self._annot_drag_color,
            )
        return None

    def toggle_square_annotation(
        self, square: int, color: str = DEFAULT_ANNOTATION_COLOR
    ) -> bool:
        """Toggle or recolor a right-click square highlight.

        Returns True when the square is highlighted afterward, False if toggled off.
        """
        if not 0 <= square < 64:
            return False
        norm_color = color if color in ANNOTATION_COLORS else DEFAULT_ANNOTATION_COLOR
        if self._square_annotations.get(square) == norm_color:
            del self._square_annotations[square]
            return False
        self._square_annotations[square] = norm_color
        return True

    def toggle_arrow_annotation(
        self, from_sq: int, to_sq: int, color: str = DEFAULT_ANNOTATION_COLOR
    ) -> bool:
        """Toggle or recolor a right-click arrow between two distinct squares.

        Repeating the same arrow with the same color toggles it off; repeating it
        with a different color updates its color. Returns True if present afterward.
        """
        if not (0 <= from_sq < 64 and 0 <= to_sq < 64) or from_sq == to_sq:
            return False
        norm_color = color if color in ANNOTATION_COLORS else DEFAULT_ANNOTATION_COLOR
        key = (from_sq, to_sq)
        self._annot_arrows_dirty = True
        if self._arrow_annotations.get(key) == norm_color:
            del self._arrow_annotations[key]
            return False
        self._arrow_annotations[key] = norm_color
        return True

    def begin_annotation_drag(
        self, x: int, y: int, color: str | None = None
    ) -> bool:
        """Begin a right-click annotation gesture at board-surface `(x, y)`."""
        square = self.pixel_to_square(x, y)
        if square is None:
            self.cancel_annotation_drag()
            return False
        resolved = color if color in ANNOTATION_COLORS else resolve_annotation_color()
        self._annot_drag_start = square
        self._annot_drag_current = square
        self._annot_drag_color = resolved
        self._annot_preview_cache = (None, None, (0, 0))
        return True

    def update_annotation_drag(self, x: int, y: int) -> None:
        """Track cursor square during a right-click annotation drag."""
        if self._annot_drag_start is None:
            return
        self._annot_drag_current = self.pixel_to_square(x, y)

    def end_annotation_drag(self, x: int, y: int) -> str:
        """Commit square highlight or arrow on right-button release.

        Returns `"square"`, `"arrow"`, `"cancelled"` (released outside board), or `"none"`.
        """
        if self._annot_drag_start is None:
            return "none"
        start_sq = self._annot_drag_start
        color = self._annot_drag_color
        self.cancel_annotation_drag()
        end_sq = self.pixel_to_square(x, y)
        if end_sq is None:
            return "cancelled"
        if end_sq == start_sq:
            self.toggle_square_annotation(start_sq, color)
            return "square"
        self.toggle_arrow_annotation(start_sq, end_sq, color)
        return "arrow"

    def cancel_annotation_drag(self) -> None:
        """Abort an in-progress right-click drag without mutating committed annotations."""
        self._annot_drag_start = None
        self._annot_drag_current = None
        self._annot_preview_cache = (None, None, (0, 0))

    def clear_annotations(self) -> bool:
        """Remove all square highlights, arrows, and active preview drag."""
        had_any = self.has_annotations or self.is_annotating
        self._square_annotations.clear()
        self._arrow_annotations.clear()
        self.cancel_annotation_drag()
        self._annot_arrows_dirty = True
        return had_any

    def set_review_position(
        self,
        board: chess.Board | None,
        last_move: MoveInfo | None = None,
    ) -> None:
        """Display a read-only historical position (or pass None to return to live)."""
        self._review_board = board
        self._review_last_move = last_move
        if board is not None:
            self.clear_selection()
            self.cancel_drag()

    def cancel_drag(self) -> None:
        """Abort any in-progress piece drag cleanly."""
        self._drag_origin = None
        self._drag_active = False
        self._drag_is_premove = False
        self._drag_piece_symbol = None
        self._drag_origin_is_real_piece = True

    def clear_premove(
        self,
        *,
        flash_cancel: bool = False,
        extra_flash_squares: tuple[int, ...] | list[int] = (),
    ) -> None:
        """Cancel all queued premoves and premove piece selection."""
        if flash_cancel:
            seen: set[int] = set()
            flash_sqs: list[int] = []
            for sq in extra_flash_squares:
                if 0 <= sq < 64 and sq not in seen:
                    seen.add(sq)
                    flash_sqs.append(sq)
            for from_sq, to_sq, _promo in self._premove_queue:
                for sq in (from_sq, to_sq):
                    if sq not in seen:
                        seen.add(sq)
                        flash_sqs.append(sq)
            if flash_sqs:
                self._premove_cancel_squares = flash_sqs
                self._premove_cancel_elapsed = 0.0
        self._premove_queue.clear()
        self._premove_selected = None
        self._premove_targets = []
        if self._promotion_is_premove:
            self._promotion = None
            self._promotion_is_premove = False
            self._promotion_color = None
            self._promotion_hover = None
        if self._drag_is_premove:
            self.cancel_drag()

    def pop_premove(self) -> tuple[int, int, str | None] | None:
        """Pop and return the first queued premove, preserving any subsequent queued premoves."""
        if not self._premove_queue:
            return None
        return self._premove_queue.popleft()

    def revalidate_premove_selection(self, player_color: chess.Color) -> None:
        """Refresh or clear an in-progress premove selection against the current virtual board."""
        if self._game is None:
            return
        vboard = self.virtual_premove_board(player_color)
        if vboard is None:
            return
        if self._promotion is not None and self._promotion_is_premove:
            from_sq, to_sq = self._promotion
            piece = vboard.piece_at(from_sq)
            promo_rank = 7 if player_color == chess.WHITE else 0
            if (
                piece is None
                or piece.color != player_color
                or piece.piece_type != chess.PAWN
                or chess.square_rank(to_sq) != promo_rank
                or to_sq not in premove_targets_from(vboard, from_sq, player_color)
            ):
                self._promotion = None
                self._promotion_is_premove = False
                self._promotion_color = None
                self._promotion_hover = None
        if self._premove_selected is not None:
            piece = vboard.piece_at(self._premove_selected)
            if piece is not None and piece.color == player_color:
                self._premove_targets = premove_targets_from(
                    vboard, self._premove_selected, player_color
                )
            else:
                self._premove_selected = None
                self._premove_targets = []
                if self._drag_is_premove:
                    self.cancel_drag()

    def promote_premove_selection(self, player_color: chess.Color) -> None:
        """Convert an in-progress premove selection or promotion picker into live state."""
        if self._game is None or self._premove_queue:
            return
        if self._promotion is not None and self._promotion_is_premove:
            from_sq, to_sq = self._promotion
            if self._game.is_promotion_move(from_sq, to_sq):
                self._promotion_is_premove = False
                self._promotion_color = player_color
                self._premove_selected = None
                self._premove_targets = []
                self.select_square(from_sq)
                self._promotion = (from_sq, to_sq)
            else:
                self._promotion = None
                self._promotion_is_premove = False
                self._promotion_color = None
                self._promotion_hover = None
                self._premove_selected = None
                self._premove_targets = []
            return
        if self._premove_selected is None:
            return
        sq = self._premove_selected
        self._premove_selected = None
        self._premove_targets = []
        piece = self._game.piece_at(sq)
        if piece is not None and piece.color == player_color:
            self.select_square(sq)
            if self._drag_origin == sq:
                self._drag_is_premove = False
                self._drag_origin_is_real_piece = True
        else:
            if self._drag_origin == sq:
                self.cancel_drag()

    def set_hint(self, squares: tuple[int, int] | None) -> None:
        """Set or clear the (from_sq, to_sq) hint highlight."""
        self._hint_squares = squares

    def select_square(self, square: int) -> None:
        """Select a square and cache its legal targets from the attached game."""
        if self._game is None:
            return
        self._hint_squares = None
        self._selected = square
        self._legal_targets = self._game.legal_moves_from(square)
        self._capture_targets = {
            target for target in self._legal_targets
            if self._game.is_capture_move(square, target)
        }

    def clear_selection(self) -> None:
        """Deselect and close any live promotion overlay."""
        self._selected = None
        self._legal_targets = []
        self._capture_targets = set()
        if not self._promotion_is_premove:
            self._promotion = None
            self._promotion_color = None
            self._promotion_hover = None
        self._hint_squares = None

    def clear_interaction(self) -> None:
        """Reset selection, premove, drag, review snapshot, promotion overlay, and animations."""
        self._promotion = None
        self._promotion_is_premove = False
        self._promotion_color = None
        self._promotion_hover = None
        self.clear_selection()
        self.clear_premove()
        self._premove_cancel_squares = []
        self._premove_cancel_elapsed = 0.0
        self.cancel_drag()
        self.clear_annotations()
        self._review_board = None
        self._review_last_move = None
        self._move_anim = None
        self._move_anim_base_board = None
        self._move_anim_elapsed = 0.0
        self._move_anim_duration = ANIMATION_BASE_DURATION
        self._anim_queue.clear()
        self._capture_fade = None

    def cancel_promotion(self) -> None:
        """Close the promotion overlay, keeping the pawn selected."""
        self._promotion = None
        self._promotion_is_premove = False
        self._promotion_color = None
        self._promotion_hover = None

    def update_promotion_hover(self, x: int, y: int) -> None:
        """Highlight whichever promotion piece tile is under board-surface `(x, y)`."""
        if self._promotion is None:
            self._promotion_hover = None
            return
        self._promotion_hover = self.promotion_choice_at(x, y)

    def animate_move(
        self, info: MoveInfo, duration_override: float | None = None
    ) -> None:
        """Slide a move smoothly (or queue it if another animation is currently active).

        Human and bot moves both enter this exact same pipeline.
        """
        self.clear_selection()
        self._hint_squares = None
        if self._move_anim is not None:
            self._anim_queue.append((info, duration_override))
            return
        self._begin_move_animation(info, duration_override=duration_override)

    def _begin_move_animation(
        self, info: MoveInfo, duration_override: float | None = None
    ) -> None:
        """Initialize timing and base visual state for a single MoveInfo slide."""
        self._move_anim = info
        self._move_anim_elapsed = 0.0
        if duration_override is not None:
            self._move_anim_duration = max(0.06, duration_override)
        else:
            self._move_anim_duration = compute_move_duration(
                info.from_square, info.to_square, info.piece
            )
        # Snapshot the pre-move board so queued/future logical moves never leak early
        if info.fen_before:
            self._move_anim_base_board = chess.Board(info.fen_before)
        else:
            self._move_anim_base_board = None

    def promotion_rects(self) -> list[tuple[str, pygame.Rect]]:
        """Overlay tiles (choice, rect) stacked from the promotion square inwards."""
        if self._promotion is None:
            return []
        x, y = self.square_to_pixel(self._promotion[1])
        step = self._sq if y < self._oy + 4 * self._sq else -self._sq
        return [
            (choice, pygame.Rect(x, y + index * step, self._sq, self._sq))
            for index, choice in enumerate(_PROMOTION_CHOICES)
        ]

    def promotion_choice_at(self, x: int, y: int) -> str | None:
        """Promotion piece ('q', 'r', 'b', 'n') under (x, y), or None."""
        for choice, rect in self.promotion_rects():
            if rect.collidepoint(x, y):
                return choice
        return None

    def handle_click(
        self, x: int, y: int, player_color: chess.Color
    ) -> tuple[int, int, str | None] | None:
        """Process a left click at board-surface (x, y).

        Returns (from_square, to_square, promotion) when a move is complete,
        otherwise None. The caller is responsible for turn / game-over gating.
        """
        if self._game is None or self.is_animating:
            return None

        if self._promotion is not None:
            choice = self.promotion_choice_at(x, y)
            if choice is None:
                self.cancel_promotion()
                return None
            from_sq, to_sq = self._promotion
            self.clear_selection()
            return from_sq, to_sq, choice

        square = self.pixel_to_square(x, y)
        if square is None:
            self.clear_selection()
            return None

        if self._selected is not None and square in self._legal_targets:
            from_sq = self._selected
            if self._game.is_promotion_move(from_sq, square):
                if self._should_auto_queen():
                    self.clear_selection()
                    return from_sq, square, "q"
                self._promotion = (from_sq, square)
                self._promotion_is_premove = False
                self._promotion_color = player_color
                self._promotion_hover = None
                self._promo_anim_elapsed = 0.0
                self._promo_anim_started = False
                return None
            self.clear_selection()
            return from_sq, square, None

        piece = self._game.piece_at(square)
        if piece is not None and piece.color == player_color and square != self._selected:
            self.select_square(square)
        else:
            self.clear_selection()
        return None

    def _queue_premove_step(
        self, from_sq: int, to_sq: int, promotion: str | None
    ) -> tuple[int, int, str | None] | None:
        """Append a validated premove to the queue up to MAX_PREMOVE_QUEUE."""
        if len(self._premove_queue) >= MAX_PREMOVE_QUEUE:
            self._premove_selected = None
            self._premove_targets = []
            return None
        step = (from_sq, to_sq, promotion)
        self._premove_queue.append(step)
        self._premove_selected = None
        self._premove_targets = []
        return step

    def handle_premove_click(
        self, x: int, y: int, player_color: chess.Color
    ) -> tuple[int, int, str | None] | None:
        """Process a left click during the opponent's turn to queue or cancel premoves.

        Validates each new premove against the virtual board (current position
        with all earlier queued premoves applied). Opens the Q/R/B/N promotion
        picker whenever a virtual pawn premoves to the back rank.
        """
        if self._game is None:
            return None

        if self._promotion is not None and self._promotion_is_premove:
            choice = self.promotion_choice_at(x, y)
            if choice is None:
                self.cancel_promotion()
                return None
            from_sq, to_sq = self._promotion
            self._promotion = None
            self._promotion_is_premove = False
            self._promotion_color = None
            self._promotion_hover = None
            return self._queue_premove_step(from_sq, to_sq, choice)

        square = self.pixel_to_square(x, y)
        if square is None:
            self.clear_premove()
            return None

        vboard = self.virtual_premove_board(player_color)
        assert vboard is not None

        if self._premove_selected is not None and square in self._premove_targets:
            if len(self._premove_queue) >= MAX_PREMOVE_QUEUE:
                self._premove_selected = None
                self._premove_targets = []
                return None
            from_sq = self._premove_selected
            piece = vboard.piece_at(from_sq)
            if piece is not None and piece.piece_type == chess.PAWN:
                promo_rank = 7 if player_color == chess.WHITE else 0
                if chess.square_rank(square) == promo_rank:
                    if self._should_auto_queen():
                        return self._queue_premove_step(from_sq, square, "q")
                    self._promotion = (from_sq, square)
                    self._promotion_is_premove = True
                    self._promotion_color = player_color
                    self._promotion_hover = None
                    self._promo_anim_elapsed = 0.0
                    self._promo_anim_started = False
                    return None
            return self._queue_premove_step(from_sq, square, None)

        piece = vboard.piece_at(square)
        if piece is not None and piece.color == player_color:
            if square == self._premove_selected:
                # Clicking the already-selected square deselects without wiping queued moves
                self._premove_selected = None
                self._premove_targets = []
                return None
            if len(self._premove_queue) >= MAX_PREMOVE_QUEUE:
                self._premove_selected = None
                self._premove_targets = []
                return None
            self._premove_selected = square
            self._premove_targets = premove_targets_from(vboard, square, player_color)
            return None

        self.clear_premove()
        return None

    def begin_drag(
        self, x: int, y: int, player_color: chess.Color, is_premove: bool
    ) -> None:
        """Track a potential drag starting on a player's piece (activates after 6px move).

        For premove drags, looks up pieces on the virtual premove board so a
        player can drag either a different piece or chain another move with a
        piece already moved by an earlier queued premove.
        """
        self.cancel_drag()
        if self._game is None or self._promotion is not None:
            return
        if is_premove and len(self._premove_queue) >= MAX_PREMOVE_QUEUE:
            return
        square = self.pixel_to_square(x, y)
        if square is None:
            return

        if is_premove:
            vboard = self.virtual_premove_board(player_color)
            piece = vboard.piece_at(square) if vboard is not None else None
            real_piece = self._game.piece_at(square)
            origin_is_real = (
                piece is not None
                and real_piece is not None
                and real_piece.color == player_color
                and real_piece.piece_type == piece.piece_type
                and all(
                    from_sq != square and to_sq != square
                    for from_sq, to_sq, _ in self._premove_queue
                )
            )
        else:
            piece = self._game.piece_at(square)
            origin_is_real = True

        if piece is not None and piece.color == player_color:
            self._drag_origin = square
            self._drag_start_pos = (x, y)
            self._drag_pos = (x, y)
            self._drag_active = False
            self._drag_is_premove = is_premove
            self._drag_piece_symbol = piece.symbol()
            self._drag_origin_is_real_piece = origin_is_real

    def update_drag(self, x: int, y: int) -> None:
        """Update cursor position during a press; activates smooth drag once moved >= 4px."""
        if self._drag_origin is None:
            return
        self._drag_pos = (x, y)
        if not self._drag_active:
            dx = x - self._drag_start_pos[0]
            dy = y - self._drag_start_pos[1]
            if dx * dx + dy * dy >= 16:
                self._drag_active = True

    def end_drag(
        self,
        x: int,
        y: int,
        player_color: chess.Color,
        can_play_live: bool,
        can_premove: bool,
    ) -> tuple[str, tuple[int, int, str | None] | None]:
        """Finish a drag on mouse-up.

        Returns `("move", (from, to, promo))`, `("premove", (from, to, promo))`,
        `("promotion", None)`, or `("none", None)`.
        """
        if self._drag_origin is None:
            return "none", None
        origin = self._drag_origin
        was_active = self._drag_active
        self.cancel_drag()
        if not was_active or self._game is None:
            return "none", None

        drop_sq = self.pixel_to_square(x, y)
        if drop_sq is None or drop_sq == origin:
            return "none", None

        if can_play_live:
            legal = self._game.legal_moves_from(origin)
            if drop_sq in legal:
                if self._game.is_promotion_move(origin, drop_sq):
                    if self._should_auto_queen():
                        self.clear_selection()
                        return "move", (origin, drop_sq, "q")
                    self._selected = origin
                    self._promotion = (origin, drop_sq)
                    self._promotion_is_premove = False
                    self._promotion_color = player_color
                    self._promotion_hover = None
                    return "promotion", None
                self.clear_selection()
                return "move", (origin, drop_sq, None)
            return "none", None

        if can_premove:
            if len(self._premove_queue) >= MAX_PREMOVE_QUEUE:
                self._premove_selected = None
                self._premove_targets = []
                return "none", None
            vboard = self.virtual_premove_board(player_color)
            assert vboard is not None
            targets = premove_targets_from(vboard, origin, player_color)
            if drop_sq in targets:
                piece = vboard.piece_at(origin)
                if piece is not None and piece.piece_type == chess.PAWN:
                    promo_rank = 7 if player_color == chess.WHITE else 0
                    if chess.square_rank(drop_sq) == promo_rank:
                        if self._should_auto_queen():
                            queued = self._queue_premove_step(origin, drop_sq, "q")
                            if queued is not None:
                                return "premove", queued
                            return "none", None
                        self._premove_selected = origin
                        self._promotion = (origin, drop_sq)
                        self._promotion_is_premove = True
                        self._promotion_color = player_color
                        self._promotion_hover = None
                        return "promotion", None
                queued = self._queue_premove_step(origin, drop_sq, None)
                if queued is not None:
                    return "premove", queued
            else:
                self._premove_selected = None
                self._premove_targets = []
        return "none", None

    # ------------------------------------------------------------------
    # Interactive mode — animation & rendering
    # ------------------------------------------------------------------

    def _update_move_animation(self, clamped_dt: float) -> None:
        # Advance promotion overlay entrance fade when open
        if self._promotion is not None:
            self._promo_anim_started = True
            if self._promo_anim_elapsed < PROMOTION_FADE_DURATION:
                self._promo_anim_elapsed = min(
                    PROMOTION_FADE_DURATION, self._promo_anim_elapsed + clamped_dt
                )
        else:
            self._promo_anim_elapsed = 0.0
            self._promo_anim_started = False

        # Advance cosmetic premove-cancel flash fade-out
        if self._premove_cancel_squares:
            self._premove_cancel_elapsed += clamped_dt
            if self._premove_cancel_elapsed >= PREMOVE_CANCEL_FLASH_DURATION:
                self._premove_cancel_squares = []
                self._premove_cancel_elapsed = 0.0

        # Advance cosmetic capture fade-out
        if self._capture_fade is not None:
            sym, sq, elapsed, surf = self._capture_fade
            elapsed += clamped_dt
            if elapsed >= CAPTURE_FADE_DURATION:
                self._capture_fade = None
            else:
                self._capture_fade = (sym, sq, elapsed, surf)

        if self._move_anim is None:
            if self._anim_queue:
                next_info, next_dur = self._anim_queue.popleft()
                self._begin_move_animation(next_info, duration_override=next_dur)
            return

        self._move_anim_elapsed = min(
            self._move_anim_elapsed + clamped_dt, self._move_anim_duration
        )
        if self._move_anim_elapsed >= self._move_anim_duration:
            finished = self._move_anim
            # Trigger smooth captured-piece fade-out once the moving piece lands
            if (
                CAPTURE_FADE_DURATION > 0.0
                and finished.captured_piece
                and finished.captured_square is not None
            ):
                mover_white = finished.color == "white"
                cap_sym = (
                    finished.captured_piece.lower()
                    if mover_white
                    else finished.captured_piece.upper()
                )
                self._capture_fade = (
                    cap_sym,
                    finished.captured_square,
                    0.0,
                    self._get_piece_surface(cap_sym).copy(),
                )

            if self._anim_queue:
                next_info, next_dur = self._anim_queue.popleft()
                self._begin_move_animation(next_info, duration_override=next_dur)
            else:
                self._move_anim = None
                self._move_anim_base_board = None
                self._move_anim_elapsed = 0.0

    @staticmethod
    def _castling_rook_squares(info: MoveInfo) -> tuple[int, int] | None:
        """(rook_from, rook_to) for a castling move, else None."""
        if not info.is_castling:
            return None
        rank = chess.square_rank(info.from_square)
        if info.castling_side == "kingside":
            return chess.square(7, rank), chess.square(5, rank)
        return chess.square(0, rank), chess.square(3, rank)

    def _animation_hidden_squares(self) -> set[int]:
        """Destination squares whose (already-moved) pieces must not be drawn yet."""
        info = self._move_anim
        if info is None:
            return set()
        hidden = {info.to_square}
        rook = self._castling_rook_squares(info)
        if rook is not None:
            hidden.add(rook[1])
        return hidden

    def _animation_source_hidden_squares(self, info: MoveInfo) -> set[int]:
        """Origin squares hidden on `fen_before` while their pieces are mid-flight."""
        hidden = {info.from_square}
        rook = self._castling_rook_squares(info)
        if rook is not None:
            hidden.add(rook[0])
        return hidden

    def _build_marker_surfaces(self) -> None:
        """Pre-render selection, check, legal-target, shadow, and overlay tiles once."""
        sq = self._sq
        self._select_surf = _convert_surface(
            pygame.Surface((sq, sq), pygame.SRCALPHA), alpha=True
        )
        self._select_surf.fill(_SELECT_COLOR)

        self._premove_surf = _convert_surface(
            pygame.Surface((sq, sq), pygame.SRCALPHA), alpha=True
        )
        self._premove_surf.fill(_PREMOVE_COLOR)

        self._premove_queued_surf = _convert_surface(
            pygame.Surface((sq, sq), pygame.SRCALPHA), alpha=True
        )
        self._premove_queued_surf.fill(_PREMOVE_QUEUED_COLOR)

        self._premove_cancel_surf = _convert_surface(
            pygame.Surface((sq, sq), pygame.SRCALPHA), alpha=True
        )
        self._premove_cancel_surf.fill(_PREMOVE_CANCEL_FLASH_COLOR)

        self._premove_dot_surf = _convert_surface(
            pygame.Surface((sq, sq), pygame.SRCALPHA), alpha=True
        )
        pygame.draw.circle(
            self._premove_dot_surf,
            _PREMOVE_DOT_COLOR,
            (sq // 2, sq // 2),
            max(4, int(sq * 0.16)),
        )

        self._check_surf = _convert_surface(
            pygame.Surface((sq, sq), pygame.SRCALPHA), alpha=True
        )
        steps = 8
        for index in range(steps):
            radius = int(sq * 0.5 * (1.0 - index / steps))
            alpha = int(40 + 160 * index / steps)
            pygame.draw.circle(
                self._check_surf, (*_CHECK_COLOR, alpha), (sq // 2, sq // 2), max(1, radius)
            )

        self._dot_surf = _convert_surface(
            pygame.Surface((sq, sq), pygame.SRCALPHA), alpha=True
        )
        pygame.draw.circle(
            self._dot_surf, _MARKER_COLOR, (sq // 2, sq // 2), max(4, int(sq * 0.16))
        )

        self._ring_surf = _convert_surface(
            pygame.Surface((sq, sq), pygame.SRCALPHA), alpha=True
        )
        pygame.draw.circle(
            self._ring_surf,
            _MARKER_COLOR,
            (sq // 2, sq // 2),
            sq // 2,
            width=max(3, int(sq * 0.09)),
        )

        self._promo_dim_surf = _convert_surface(
            pygame.Surface((sq * 8, sq * 8), pygame.SRCALPHA), alpha=True
        )
        self._promo_dim_surf.fill(_PROMO_DIM)

        self._hint_surf = _convert_surface(
            pygame.Surface((sq, sq), pygame.SRCALPHA), alpha=True
        )
        self._hint_surf.fill((16, 185, 129, 95))
        pygame.draw.rect(
            self._hint_surf,
            (16, 185, 129, 230),
            (0, 0, sq, sq),
            width=max(3, int(sq * 0.05)),
        )

        # Pre-render translucent square annotation tiles for all supported colors
        self._annot_sq_surfs = {}
        annot_border_w = max(2, int(sq * 0.045))
        for color_name, rgb in ANNOTATION_COLORS.items():
            tile = _convert_surface(
                pygame.Surface((sq, sq), pygame.SRCALPHA), alpha=True
            )
            tile.fill((*rgb, ANNOTATION_SQUARE_ALPHA))
            if ANNOTATION_SQUARE_BORDER_ALPHA > 0:
                pygame.draw.rect(
                    tile,
                    (*rgb, ANNOTATION_SQUARE_BORDER_ALPHA),
                    (0, 0, sq, sq),
                    width=annot_border_w,
                )
            self._annot_sq_surfs[color_name] = tile

        # Subtle soft ground shadow cached once for lifted sliding pieces
        sh_w = max(16, int(sq * 0.66))
        sh_h = max(8, int(sq * 0.24))
        self._lift_shadow_surf = _convert_surface(
            pygame.Surface((sh_w, sh_h), pygame.SRCALPHA), alpha=True
        )
        pygame.draw.ellipse(self._lift_shadow_surf, (0, 0, 0, 65), (0, 0, sh_w, sh_h))

    def _blit_piece_centered(
        self,
        surface: pygame.Surface,
        symbol: str,
        center: tuple[float, float],
        lift_level: int = 0,
    ) -> None:
        """Blit a cached piece surface rounded once to stable screen pixel coords."""
        if lift_level >= 2 and symbol in self._piece_lift_peak_cache:
            glyph = self._piece_lift_peak_cache[symbol]
        elif lift_level == 1 and symbol in self._piece_lift_mid_cache:
            glyph = self._piece_lift_mid_cache[symbol]
        else:
            glyph = self._get_piece_surface(symbol)
        surface.blit(glyph, glyph.get_rect(center=(round(center[0]), round(center[1]))))

    def _render_arrow_rgba(
        self,
        from_sq: int,
        to_sq: int,
        rgb: tuple[int, int, int],
        body_alpha: int,
        head_alpha: int,
        *,
        supersample: int = 2,
    ) -> tuple[pygame.Surface, tuple[int, int]] | None:
        """Rasterize and cache one anti-aliased arrow clipped strictly to the 8x8 board."""
        if from_sq == to_sq:
            return None
        sq = self._sq
        cache_key = (
            from_sq,
            to_sq,
            rgb,
            body_alpha,
            head_alpha,
            sq,
            self._flipped,
            supersample,
        )
        cached = self._single_arrow_cache.get(cache_key)
        if cached is not None:
            return cached

        board_px = sq * 8
        fx, fy = self._square_center(from_sq)
        tx, ty = self._square_center(to_sq)
        x0, y0 = fx - self._ox, fy - self._oy
        x1, y1 = tx - self._ox, ty - self._oy

        dist = math.hypot(x1 - x0, y1 - y0)
        if dist < 1e-3:
            return None

        # Knight moves use a Chess.com-style L: long leg first, then the short leg.
        d_file = abs(chess.square_file(to_sq) - chess.square_file(from_sq))
        d_rank = abs(chess.square_rank(to_sq) - chess.square_rank(from_sq))
        is_knight = sorted((d_file, d_rank)) == [1, 2]
        path: list[tuple[float, float]] = [(x0, y0)]
        if is_knight:
            if abs(x1 - x0) > abs(y1 - y0):
                path.append((x1, y0))
            else:
                path.append((x0, y1))
        path.append((x1, y1))

        shaft_r = sq * ANNOTATION_ARROW_SHAFT_RATIO * 0.5
        head_half_w = sq * ANNOTATION_ARROW_HEAD_WIDTH_RATIO * 0.5
        tip_inset = sq * ANNOTATION_ARROW_TIP_INSET_RATIO
        start_off = sq * ANNOTATION_ARROW_START_OFFSET_RATIO

        # Direction of the final leg decides the arrowhead orientation.
        lx, ly = path[-1][0] - path[-2][0], path[-1][1] - path[-2][1]
        last_len = math.hypot(lx, ly)
        ux, uy = lx / last_len, ly / last_len
        px, py = -uy, ux
        head_len = min(sq * ANNOTATION_ARROW_HEAD_LENGTH_RATIO, last_len * 0.6)
        ex, ey = path[-1][0] - ux * tip_inset, path[-1][1] - uy * tip_inset
        nx, ny = ex - ux * head_len, ey - uy * head_len

        # Optional small start offset along the first leg.
        fx0, fy0 = path[1][0] - path[0][0], path[1][1] - path[0][1]
        first_len = math.hypot(fx0, fy0)
        if start_off > 0 and first_len > 1e-3:
            path[0] = (
                path[0][0] + fx0 / first_len * start_off,
                path[0][1] + fy0 / first_len * start_off,
            )

        # Shaft = one flat-ended quad per leg (square mitre at the knight corner).
        shaft_polys: list[list[tuple[float, float]]] = []
        pts = path[:-1] + [(nx, ny)]
        for i in range(len(pts) - 1):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            sx_, sy_ = bx - ax, by - ay
            seg = math.hypot(sx_, sy_)
            if seg < 1e-3:
                continue
            sux, suy = sx_ / seg, sy_ / seg
            spx, spy = -suy, sux
            if i > 0:  # extend into the corner so the mitre is filled
                ax -= sux * shaft_r
                ay -= suy * shaft_r
            if i < len(pts) - 2:
                bx += sux * shaft_r
                by += suy * shaft_r
            shaft_polys.append(
                [
                    (ax + spx * shaft_r, ay + spy * shaft_r),
                    (bx + spx * shaft_r, by + spy * shaft_r),
                    (bx - spx * shaft_r, by - spy * shaft_r),
                    (ax - spx * shaft_r, ay - spy * shaft_r),
                ]
            )
        shaft_pts = [pt for poly in shaft_polys for pt in poly]

        head_pts: list[tuple[float, float]] = [
            (nx + px * head_half_w, ny + py * head_half_w),
            (ex, ey),
            (nx - px * head_half_w, ny - py * head_half_w),
        ]

        all_pts = shaft_pts + head_pts
        pad = 3
        min_x = max(0, int(math.floor(min(p[0] for p in all_pts))) - pad)
        min_y = max(0, int(math.floor(min(p[1] for p in all_pts))) - pad)
        max_x = min(board_px, int(math.ceil(max(p[0] for p in all_pts))) + pad)
        max_y = min(board_px, int(math.ceil(max(p[1] for p in all_pts))) + pad)
        bw = max_x - min_x
        bh = max_y - min_y
        if bw <= 0 or bh <= 0:
            return None

        ss = max(1, supersample)
        if ss > 1:
            hi_surf = pygame.Surface((bw * ss, bh * ss), pygame.SRCALPHA)
            hi_shafts = [
                [((pt[0] - min_x) * ss, (pt[1] - min_y) * ss) for pt in poly]
                for poly in shaft_polys
            ]
            hi_head = [((pt[0] - min_x) * ss, (pt[1] - min_y) * ss) for pt in head_pts]
            for hi_shaft in hi_shafts:
                pygame.draw.polygon(hi_surf, (*rgb, body_alpha), hi_shaft)
            pygame.draw.polygon(hi_surf, (*rgb, head_alpha), hi_head)
            arrow_surf = _convert_surface(
                pygame.transform.smoothscale(hi_surf, (bw, bh)), alpha=True
            )
        else:
            raw_surf = pygame.Surface((bw, bh), pygame.SRCALPHA)
            lo_shafts = [
                [(pt[0] - min_x, pt[1] - min_y) for pt in poly]
                for poly in shaft_polys
            ]
            lo_head = [(pt[0] - min_x, pt[1] - min_y) for pt in head_pts]
            for lo_shaft in lo_shafts:
                pygame.draw.polygon(raw_surf, (*rgb, body_alpha), lo_shaft)
            pygame.draw.polygon(raw_surf, (*rgb, head_alpha), lo_head)
            arrow_surf = _convert_surface(raw_surf, alpha=True)

        packed = (arrow_surf, (min_x, min_y))
        if len(self._single_arrow_cache) >= _SINGLE_ARROW_CACHE_MAX:
            oldest = next(iter(self._single_arrow_cache))
            self._single_arrow_cache.pop(oldest, None)
        self._single_arrow_cache[cache_key] = packed
        return packed

    def _render_single_arrow(
        self,
        from_sq: int,
        to_sq: int,
        color_name: str,
        *,
        is_preview: bool = False,
    ) -> tuple[pygame.Surface, tuple[int, int]] | None:
        """Rasterize one annotation arrow clipped strictly to the 8x8 board."""
        rgb = ANNOTATION_ARROW_COLORS.get(color_name, ANNOTATION_COLOR_ORANGE)
        alpha_scale = ANNOTATION_ARROW_PREVIEW_SCALE if is_preview else 1.0
        body_alpha = max(1, min(255, int(round(ANNOTATION_ARROW_BODY_ALPHA * alpha_scale))))
        head_alpha = max(1, min(255, int(round(ANNOTATION_ARROW_HEAD_ALPHA * alpha_scale))))
        return self._render_arrow_rgba(
            from_sq,
            to_sq,
            rgb,
            body_alpha,
            head_alpha,
            supersample=1 if is_preview else 2,
        )

    def _draw_square_annotations(self, surface: pygame.Surface) -> None:
        """Blit cached translucent square highlight overlays."""
        if not self._square_annotations:
            return
        default_tile = self._annot_sq_surfs[DEFAULT_ANNOTATION_COLOR]
        for sq, color_name in self._square_annotations.items():
            tile = self._annot_sq_surfs.get(color_name, default_tile)
            surface.blit(tile, self.square_to_pixel(sq))

    def _draw_arrow_annotations(self, surface: pygame.Surface) -> None:
        """Blit cached committed arrows plus any active drag-preview arrow."""
        board_px = self._sq * 8
        if self._arrow_annotations:
            if (
                self._annot_arrows_dirty
                or self._annot_arrows_surf is None
                or self._annot_arrows_surf.get_size() != (board_px, board_px)
            ):
                if (
                    self._annot_arrows_surf is None
                    or self._annot_arrows_surf.get_size() != (board_px, board_px)
                ):
                    self._annot_arrows_surf = _convert_surface(
                        pygame.Surface((board_px, board_px), pygame.SRCALPHA), alpha=True
                    )
                else:
                    self._annot_arrows_surf.fill((0, 0, 0, 0))
                for (from_sq, to_sq), color_name in self._arrow_annotations.items():
                    rendered = self._render_single_arrow(
                        from_sq, to_sq, color_name, is_preview=False
                    )
                    if rendered is not None:
                        arrow_surf, pos = rendered
                        self._annot_arrows_surf.blit(arrow_surf, pos)
                self._annot_arrows_dirty = False
            assert self._annot_arrows_surf is not None
            surface.blit(self._annot_arrows_surf, (self._ox, self._oy))
        else:
            self._annot_arrows_dirty = False

        # Temporary drag-preview arrow (re-rendered only when hovered square changes)
        preview = self.annotation_preview
        if preview is not None:
            cached_key, cached_surf, cached_pos = self._annot_preview_cache
            if cached_key != preview:
                rendered = self._render_single_arrow(
                    preview[0], preview[1], preview[2], is_preview=True
                )
                if rendered is not None:
                    cached_surf, cached_pos = rendered
                    self._annot_preview_cache = (preview, cached_surf, cached_pos)
                else:
                    cached_surf = None
                    self._annot_preview_cache = (preview, None, (0, 0))
            if cached_surf is not None:
                surface.blit(
                    cached_surf,
                    (self._ox + cached_pos[0], self._oy + cached_pos[1]),
                )

    def _draw_interactive(self, surface: pygame.Surface) -> None:
        """Render the attached game: highlights, annotations, pieces, markers, animation, overlay."""
        game = self._game
        assert game is not None
        surface.blit(self._board_surf, self.board_rect.topleft)

        # Read-only historical review mode (Chess.com / Lichess move inspection)
        if self._review_board is not None:
            if self._review_last_move is not None:
                surface.blit(
                    self._hl_surf,
                    self.square_to_pixel(self._review_last_move.from_square),
                )
                surface.blit(
                    self._hl_surf,
                    self.square_to_pixel(self._review_last_move.to_square),
                )
            self._draw_square_annotations(surface)
            if self._review_board.is_check():
                king_sq = self._review_board.king(self._review_board.turn)
                if king_sq is not None:
                    surface.blit(self._check_surf, self.square_to_pixel(king_sq))
            for square in chess.SQUARES:
                piece = self._review_board.piece_at(square)
                if piece is not None:
                    self._blit_piece_centered(
                        surface, piece.symbol(), self._square_center(square)
                    )
            self._draw_arrow_annotations(surface)
            return

        # Highlight matches active animating move so queued moves never flash prematurely
        active_hl = self._move_anim if self._move_anim is not None else game.last_move
        if active_hl is not None:
            surface.blit(self._hl_surf, self.square_to_pixel(active_hl.from_square))
            surface.blit(self._hl_surf, self.square_to_pixel(active_hl.to_square))

        self._draw_square_annotations(surface)

        # Check highlight only when not showing an earlier pre-move board snapshot
        if self._move_anim is None:
            king_sq = game.checked_king_square()
            if king_sq is not None:
                surface.blit(self._check_surf, self.square_to_pixel(king_sq))

        if self._selected is not None:
            surface.blit(self._select_surf, self.square_to_pixel(self._selected))

        if self._premove_cancel_squares:
            ct = min(
                1.0,
                self._premove_cancel_elapsed / max(PREMOVE_CANCEL_FLASH_DURATION, 1e-6),
            )
            eased_ct = ease_progress(ct, "ease_out_cubic")
            self._premove_cancel_surf.set_alpha(max(0, round(255 * (1.0 - eased_ct))))
            for sq in self._premove_cancel_squares:
                surface.blit(self._premove_cancel_surf, self.square_to_pixel(sq))

        if self._premove_queue:
            drawn_pm_squares: set[int] = set()
            for idx, (pm_from, pm_to, _pm_promo) in enumerate(self._premove_queue):
                tile = self._premove_surf if idx == 0 else self._premove_queued_surf
                for sq in (pm_from, pm_to):
                    if sq not in drawn_pm_squares:
                        drawn_pm_squares.add(sq)
                        surface.blit(tile, self.square_to_pixel(sq))

        if self._premove_selected is not None:
            surface.blit(
                self._premove_surf, self.square_to_pixel(self._premove_selected)
            )

        if self._hint_squares is not None:
            surface.blit(self._hint_surf, self.square_to_pixel(self._hint_squares[0]))
            surface.blit(self._hint_surf, self.square_to_pixel(self._hint_squares[1]))

        # Draw static pieces from pre-move snapshot while animating, else live board
        if self._move_anim is not None and self._move_anim_base_board is not None:
            static_board = self._move_anim_base_board
            hidden = self._animation_source_hidden_squares(self._move_anim)
        else:
            static_board = game.board
            hidden = self._animation_hidden_squares()

        # Draw fading captured piece cleanly underneath (even if a premove starts sliding)
        if self._capture_fade is not None:
            _, cap_sq, cap_elapsed, cap_surf = self._capture_fade
            if self._move_anim is None or cap_sq != self._move_anim.from_square:
                fade_t = min(1.0, cap_elapsed / max(CAPTURE_FADE_DURATION, 1e-6))
                fade_e = ease_progress(fade_t, "ease_out_cubic")
                cap_surf.set_alpha(max(0, round(255 * (1.0 - fade_e))))
                cx, cy = self._square_center(cap_sq)
                surface.blit(cap_surf, cap_surf.get_rect(center=(round(cx), round(cy))))

        drag_hide_sq = (
            self._drag_origin
            if (self.is_dragging and self._drag_origin_is_real_piece)
            else None
        )
        for square in chess.SQUARES:
            if square in hidden or square == drag_hide_sq:
                continue
            piece = static_board.piece_at(square)
            if piece is not None:
                self._blit_piece_centered(surface, piece.symbol(), self._square_center(square))

        if self._show_legal_moves:
            for target in self._legal_targets:
                marker = self._ring_surf if target in self._capture_targets else self._dot_surf
                surface.blit(marker, self.square_to_pixel(target))

        for target in self._premove_targets:
            surface.blit(self._premove_dot_surf, self.square_to_pixel(target))

        if self._move_anim is not None:
            self._draw_move_animation(surface, self._move_anim)

        if self.is_dragging and self._drag_origin is not None:
            drag_sym = self._drag_piece_symbol
            if drag_sym is None:
                drag_piece = game.board.piece_at(self._drag_origin)
                drag_sym = drag_piece.symbol() if drag_piece is not None else None
            if drag_sym is not None:
                dx, dy = self._drag_pos
                self._lift_shadow_surf.set_alpha(120)
                surface.blit(
                    self._lift_shadow_surf,
                    self._lift_shadow_surf.get_rect(
                        center=(dx, dy + round(self._sq * 0.34))
                    ),
                )
                self._blit_piece_centered(surface, drag_sym, (dx, dy))

        self._draw_arrow_annotations(surface)

        if self._promotion is not None:
            self._draw_promotion_overlay(surface)

    def _draw_move_animation(self, surface: pygame.Surface, info: MoveInfo) -> None:
        mover_white = info.color == "white"

        # If base snapshot wasn't available, keep captured piece visible under sliding piece
        if (
            self._move_anim_base_board is None
            and info.captured_piece
            and info.captured_square is not None
        ):
            captured = info.captured_piece.lower() if mover_white else info.captured_piece.upper()
            self._blit_piece_centered(surface, captured, self._square_center(info.captured_square))

        t = self.animation_progress
        s = ease_progress(t, ANIMATION_EASING)
        arc = math.sin(math.pi * t)  # 0 at endpoints, 1 at midpoint
        # Smooth continuous shadow & gentle 2px lift — no discrete bitmap scale-popping
        shadow_alpha = int(115 * arc)
        shadow_offset_y = round(self._sq * 0.34)
        lift_y = 2.0 * arc

        def slide(symbol: str, from_sq: int, to_sq: int) -> None:
            fx, fy = self._square_center(from_sq)
            tx, ty = self._square_center(to_sq)
            cx = fx + (tx - fx) * s
            cy = fy + (ty - fy) * s
            if shadow_alpha > 6:
                self._lift_shadow_surf.set_alpha(shadow_alpha)
                surface.blit(
                    self._lift_shadow_surf,
                    self._lift_shadow_surf.get_rect(
                        center=(round(cx), round(cy) + shadow_offset_y)
                    ),
                )
            self._blit_piece_centered(surface, symbol, (cx, cy - lift_y), lift_level=0)

        rook = self._castling_rook_squares(info)
        if rook is not None:
            slide("R" if mover_white else "r", rook[0], rook[1])
        piece = info.piece if mover_white else info.piece.lower()
        slide(piece, info.from_square, info.to_square)

    def _draw_promotion_overlay(self, surface: pygame.Surface) -> None:
        assert self._game is not None and self._promotion is not None
        if self._promo_anim_started and self._promo_anim_elapsed < PROMOTION_FADE_DURATION:
            eased = ease_progress(
                self._promo_anim_elapsed / max(PROMOTION_FADE_DURATION, 1e-6),
                "ease_out_cubic",
            )
            self._promo_dim_surf.set_alpha(max(0, min(255, round(255 * eased))))
            surface.blit(self._promo_dim_surf, (self._ox, self._oy))
            self._promo_dim_surf.set_alpha(255)
        else:
            surface.blit(self._promo_dim_surf, (self._ox, self._oy))
        if self._promotion_color is not None:
            white = self._promotion_color == chess.WHITE
        else:
            pawn = self._game.piece_at(self._promotion[0])
            white = pawn is None or pawn.color == chess.WHITE
        for choice, rect in self.promotion_rects():
            hovered = choice == self._promotion_hover
            tile, pad = self._promo_tile_surface(rect.width, rect.height, hovered)
            surface.blit(tile, (rect.x - pad, rect.y - pad))
            symbol = choice.upper() if white else choice
            self._blit_piece_centered(surface, symbol, rect.center)

    def _promo_tile_surface(
        self, width: int, height: int, hovered: bool
    ) -> tuple[pygame.Surface, int]:
        """Anti-aliased rounded promotion tile with soft shadow, cached per size/state."""
        cache = self.__dict__.setdefault("_promo_tile_cache", {})
        key = (width, height, hovered)
        hit = cache.get(key)
        if hit is not None:
            return hit
        ss = 4
        pad = max(6, int(self._sq * 0.12))
        radius = max(8, int(self._sq * 0.2))
        w, h = width + 2 * pad, height + 2 * pad
        hi = pygame.Surface((w * ss, h * ss), pygame.SRCALPHA)

        # Soft drop shadow (drawn small-then-blown-up to get a blur)
        shadow = pygame.Surface((w * ss, h * ss), pygame.SRCALPHA)
        pygame.draw.rect(
            shadow,
            (0, 0, 0, 120 if hovered else 90),
            (pad * ss, (pad + max(2, pad // 3)) * ss, width * ss, height * ss),
            border_radius=radius * ss,
        )
        blur_w, blur_h = max(1, w // 4), max(1, h // 4)
        shadow = pygame.transform.smoothscale(
            pygame.transform.smoothscale(shadow, (blur_w, blur_h)), (w * ss, h * ss)
        )
        hi.blit(shadow, (0, 0))

        card = pygame.Rect(pad * ss, pad * ss, width * ss, height * ss)
        if hovered:
            top, bottom, border = (236, 253, 245), (209, 250, 229), (16, 185, 129)
        else:
            top, bottom, border = (250, 250, 248), (232, 232, 228), (206, 206, 200)
        pygame.draw.rect(hi, border, card, border_radius=radius * ss)
        bw = (3 if hovered else 1) * ss + ss // 2
        inner = card.inflate(-2 * bw, -2 * bw)
        grad = pygame.Surface(inner.size, pygame.SRCALPHA)
        for row in range(inner.height):
            f = row / max(1, inner.height - 1)
            colour = tuple(int(top[i] + (bottom[i] - top[i]) * f) for i in range(3))
            pygame.draw.line(grad, colour, (0, row), (inner.width, row))
        mask = pygame.Surface(inner.size, pygame.SRCALPHA)
        pygame.draw.rect(
            mask, (255, 255, 255, 255), mask.get_rect(), border_radius=max(1, radius * ss - bw)
        )
        grad.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
        hi.blit(grad, inner.topleft)

        tile = _convert_surface(pygame.transform.smoothscale(hi, (w, h)), alpha=True)
        cache[key] = (tile, pad)
        return cache[key]

    # ------------------------------------------------------------------
    # Piece cache
    # ------------------------------------------------------------------

    def _build_piece_cache(self) -> None:
        """Load SVG pieces at board square resolution and pre-cache subtle lift scales."""
        target_size = max(24, int(self._sq * 0.96))
        mid_scale = 0.5 * (ANIMATION_SCALE_START + ANIMATION_SCALE_PEAK)
        mid_size = max(target_size, round(target_size * mid_scale))
        peak_size = max(target_size, round(target_size * ANIMATION_SCALE_PEAK))

        for piece_char, svg_filename in _PIECE_SVG_MAP.items():
            svg_path = ASSETS_DIR / svg_filename
            loaded = False

            if svg_path.is_file():
                try:
                    base_surf = _load_svg_at_size(svg_path, target_size)
                    self._piece_cache[piece_char] = base_surf
                    loaded = True
                except Exception:
                    loaded = False

            if not loaded:
                is_white = piece_char.isupper()
                glyph = _WHITE_GLYPHS[piece_char] if is_white else _BLACK_GLYPHS[piece_char.upper()]
                color = (250, 248, 238) if is_white else (34, 36, 42)
                outline_color = (20, 22, 26) if is_white else (205, 210, 215)
                base_surf = self._render_piece_glyph(glyph, color, outline_color)
                self._piece_cache[piece_char] = base_surf

            # Pre-cache subtle 1.015x and 1.03x surfaces so animation never rescales per frame
            base = self._piece_cache[piece_char]
            if mid_size != base.get_width():
                self._piece_lift_mid_cache[piece_char] = _convert_surface(
                    pygame.transform.smoothscale(base, (mid_size, mid_size)), alpha=True
                )
            else:
                self._piece_lift_mid_cache[piece_char] = base
            if peak_size != base.get_width():
                self._piece_lift_peak_cache[piece_char] = _convert_surface(
                    pygame.transform.smoothscale(base, (peak_size, peak_size)), alpha=True
                )
            else:
                self._piece_lift_peak_cache[piece_char] = base

    @staticmethod
    def _apply_piece_palette(surface: pygame.Surface, piece: str) -> None:
        """Use solid black pieces and white pieces with dark outlines."""
        if piece.islower():
            surface.fill((0, 0, 0, 255), special_flags=pygame.BLEND_RGBA_MULT)
            return

        for x in range(surface.get_width()):
            for y in range(surface.get_height()):
                red, green, blue, alpha = surface.get_at((x, y))
                if alpha == 0:
                    continue
                color = (0, 0, 0) if (red + green + blue) // 3 < 100 else (255, 255, 255)
                surface.set_at((x, y), (*color, alpha))

    def _render_piece_glyph(
        self,
        glyph: str,
        color: tuple[int, int, int],
        outline_color: tuple[int, int, int],
    ) -> pygame.Surface:
        main = self._piece_font.render(glyph, True, color)
        outline = self._piece_font.render(glyph, True, outline_color)
        w = main.get_width() + 4
        h = main.get_height() + 4
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            surf.blit(outline, (2 + dx, 2 + dy))
        surf.blit(main, (2, 2))
        return _convert_surface(surf, alpha=True)

    def _get_piece_surface(self, piece: str) -> pygame.Surface:
        return self._piece_cache[piece]

    # ------------------------------------------------------------------
    # Demo animation state machine
    # ------------------------------------------------------------------

    def _start_next_move(self) -> None:
        """Begin animating the next move in the current opening."""
        line = LINES[self._line_idx]
        moves = line["moves"]

        if self._move_idx >= len(moves):
            self._phase = "opening_pause"
            self._timer = 0.0
            self._phase_dur = _PAUSE_BETWEEN_OPENINGS
            return

        uci = moves[self._move_idx]

        f1, r1 = ord(uci[0]) - 97, int(uci[1]) - 1
        f2, r2 = ord(uci[2]) - 97, int(uci[3]) - 1
        self._anim_piece = self._position.piece_at(f1, r1)
        self._anim_from = (f1, r1)
        self._anim_to = (f2, r2)

        piece = self._position.piece_at(f1, r1)
        self._anim_castle = False
        if piece.upper() == "K" and abs(f2 - f1) == 2:
            self._anim_castle = True
            if f2 == 6:
                self._anim_rook_from = (7, r1)
                self._anim_rook_to = (5, r1)
            else:
                self._anim_rook_from = (0, r1)
                self._anim_rook_to = (3, r1)
            self._anim_rook_piece = self._position.piece_at(
                self._anim_rook_from[0], self._anim_rook_from[1]
            )

        self._phase = "move"
        self._timer = 0.0
        self._phase_dur = _MOVE_DURATION

    def _finish_move(self) -> None:
        """Land the piece and apply the move to the position."""
        line = LINES[self._line_idx]
        uci = line["moves"][self._move_idx]
        self._position.push_uci(uci)
        self._last_to = self._anim_to
        self._move_idx += 1

        self._phase = "pause"
        self._timer = 0.0
        self._phase_dur = _PAUSE_BETWEEN_MOVES

    def _start_fade(self) -> None:
        """Begin cross-fade to the next opening."""
        self._line_idx = (self._line_idx + 1) % len(LINES)
        next_line = LINES[self._line_idx]
        self._next_position = Position(next_line.get("fen", START_FEN))

        self._phase = "fade"
        self._timer = 0.0
        self._phase_dur = _FADE_DURATION
        self._fade_alpha = 0.0

    def _finish_fade(self) -> None:
        """Complete the cross-fade; reset for the new opening."""
        self._position = self._next_position  # type: ignore[assignment]
        self._next_position = None
        self._move_idx = 0
        self._last_to = None

        self._phase = "pause"
        self._timer = 0.0
        self._phase_dur = 0.8

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _ease_in_out(t: float) -> float:
        """Cubic ease-in-out for smooth piece sliding."""
        return ease_progress(t, "ease_in_out_cubic")

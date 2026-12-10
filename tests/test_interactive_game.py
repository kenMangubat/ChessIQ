"""Tests for the interactive board (orientation, selection, promotion, animation)
and GameScreen bot integration (stale results, fallback, cleanup).

Runs headless via SDL_VIDEODRIVER=dummy.
"""

import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import chess
import pygame

from bots.ken_bot import (
    BLUNDER_CP_LOSS,
    KenBot,
    PlayerMoveEvaluation,
    classify_blunder,
    classify_player_move,
)
from chess_logic import ChessGame
from chess_logic.chess_game import (
    GameOutcome,
    MatchClock,
    TimeControlPreset,
    format_clock_seconds,
)
from screens.game import (
    BUBBLE_ANIM_DURATION,
    BUBBLE_TEXT_CHANGE_DURATION,
    BUBBLE_TEXT_DELAY,
    BUBBLE_TEXT_DURATION,
    DIALOG_CLOSE_SIZE,
    DIALOG_ENTRANCE_DURATION,
    GameScreen,
    NO_TIMER_PRESET,
    PLAYER_USERNAME,
    PRESET_BY_LABEL,
    TC_BTN_BG,
    TC_PANEL_BG,
    TC_TRIGGER_BG,
    TIME_CONTROL_GROUPS,
    TIME_CONTROL_PRESETS,
    format_endgame_dialog_text,
    format_san_figurine,
    format_time_control_label,
    get_time_control_category,
    identify_opening,
    identify_opening_with_eco,
)
from screens.opponent_select import OpponentSelectScreen, _BOTS
from screens.settings import SettingsScreen
from ui.sound_manager import SoundManager
from ui.speech_bubble import (
    BLUNDER_MAX_PER_GAME,
    BLUNDER_MIN_PLAYER_MOVES_BETWEEN,
    BUBBLE_APPEAR_DURATION,
    BUBBLE_AUDIO_TAIL_DELAY,
    BUBBLE_DISMISS_DURATION,
    BUBBLE_GLOBAL_COOLDOWN,
    BUBBLE_VISIBLE_DURATION,
    BubblePhase,
    SpeechBubbleController,
    SpeechLine,
    VOICE_INTERRUPT_MIN_PRIORITY,
    compute_visible_duration,
    get_lines_for_event,
    load_speech_lines,
)
from ui.animated_board import (
    ANIMATION_BASE_DURATION,
    ANIMATION_KNIGHT_DISTANCE,
    ANIMATION_MAX_DURATION,
    CAPTURE_FADE_DURATION,
    MAX_ANIMATION_DT,
    MAX_PREMOVE_QUEUE,
    PREMOVE_CANCEL_FLASH_DURATION,
    AnimatedBoard,
    build_virtual_premove_board,
    compute_move_duration,
    ease_progress,
    get_bot_think_range,
    move_distance_in_squares,
    premove_targets_from,
)

_OPPONENT = {
    "name": "Sick Ken",
    "elo": 1350,
    "image": "sickken.png",
    "tagline": "test",
}


def _board(game: ChessGame, flipped: bool = False) -> AnimatedBoard:
    pygame.init()
    board = AnimatedBoard(800, 720, 1.0)
    board.attach_game(game, flipped=flipped)
    return board


def _click(board: AnimatedBoard, square: int, color: chess.Color):
    x, y = board.square_to_pixel(square)
    return board.handle_click(x + 5, y + 5, color)


class FakeWorker:
    """Stand-in for BotWorker: records requests, returns queued results on poll."""

    def __init__(self) -> None:
        self.requests: list[str] = []
        self.results: list[chess.Move | None] = []
        self.stopped = False
        self.last_move_source: str = "book"
        self.last_compute_seconds: float = 0.0

    def request_move(self, board: chess.Board, delay_seconds: float = 0.0) -> None:
        self.requests.append(board.fen())

    def poll_move(self) -> chess.Move | None:
        return self.results.pop(0) if self.results else None

    def stop(self) -> None:
        self.stopped = True


def _game_screen(side: str) -> tuple[GameScreen, FakeWorker]:
    pygame.init()
    surface = pygame.display.set_mode((1280, 720))
    screen = GameScreen(surface, _OPPONENT)
    worker = FakeWorker()
    screen._bot = KenBot("Sick Ken", log_provenance=False)
    screen._bot_worker = worker
    screen._selected_side = side
    screen._start_match()
    return screen, worker


def _finish_animation(screen: GameScreen) -> None:
    for _ in range(40):
        screen.update(1 / 60)


def _advance_bot_pacing(screen: GameScreen, max_steps: int = 160) -> None:
    """Advance simulated 60 FPS frames until any pending bot thinking pause elapses."""
    for _ in range(max_steps):
        if screen._ready_bot_move is None and not screen._pending_requests:
            break
        screen.update(1 / 60)


# ── orientation ─────────────────────────────────────────────────────


def test_orientation_round_trip():
    game = ChessGame()
    for flipped in (False, True):
        board = _board(game, flipped)
        for square in chess.SQUARES:
            x, y = board.square_to_pixel(square)
            assert board.pixel_to_square(x, y) == square
            assert board.pixel_to_square(x + board._sq - 1, y + board._sq - 1) == square


def test_orientation_corners_and_off_board():
    game = ChessGame()
    white = _board(game, flipped=False)
    black = _board(game, flipped=True)
    ox, oy, sq = white._ox, white._oy, white._sq
    # White view: a8 top-left, a1 bottom-left
    assert white.square_to_pixel(chess.A8) == (ox, oy)
    assert white.square_to_pixel(chess.A1) == (ox, oy + 7 * sq)
    # Black view: h1 top-left, a1 top-right
    assert black.square_to_pixel(chess.H1) == (ox, oy)
    assert black.square_to_pixel(chess.A1) == (ox + 7 * sq, oy)
    for board in (white, black):
        assert board.pixel_to_square(ox - 1, oy) is None
        assert board.pixel_to_square(ox, oy + 8 * sq) is None


# ── selection & move completion ─────────────────────────────────────


def test_selection_flow():
    game = ChessGame()
    board = _board(game)
    assert _click(board, chess.E2, chess.WHITE) is None
    assert board.selected_square == chess.E2
    assert sorted(board.legal_targets) == [chess.E3, chess.E4]

    # Clicking another own piece switches the selection
    assert _click(board, chess.G1, chess.WHITE) is None
    assert board.selected_square == chess.G1

    # Clicking an illegal empty square deselects
    assert _click(board, chess.E5, chess.WHITE) is None
    assert board.selected_square is None

    # Opponent pieces cannot be selected
    assert _click(board, chess.E7, chess.WHITE) is None
    assert board.selected_square is None

    # Clicking off the grid deselects
    _click(board, chess.E2, chess.WHITE)
    assert board.handle_click(0, 0, chess.WHITE) is None
    assert board.selected_square is None

    _click(board, chess.E2, chess.WHITE)
    assert _click(board, chess.E4, chess.WHITE) == (chess.E2, chess.E4, None)
    assert board.selected_square is None


def test_capture_markers():
    game = ChessGame()
    for san in ("e4", "d5"):
        game.make_san(san)
    board = _board(game)
    _click(board, chess.E4, chess.WHITE)
    assert board._capture_targets == {chess.D5}


def test_promotion_flow_white_and_flipped_black():
    for flipped, fen, from_sq, to_sq, color in (
        (False, "8/P6k/8/8/8/8/8/K7 w - - 0 1", chess.A7, chess.A8, chess.WHITE),
        (True, "k7/8/8/8/8/8/p6K/8 b - - 0 1", chess.A2, chess.A1, chess.BLACK),
    ):
        game = ChessGame(fen)
        board = _board(game, flipped)
        _click(board, from_sq, color)
        assert _click(board, to_sq, color) is None
        assert board.promotion_pending

        # The overlay opens on the promotion square and stacks inward
        rects = board.promotion_rects()
        assert [choice for choice, _ in rects] == ["q", "r", "b", "n"]
        assert rects[0][1].topleft == board.square_to_pixel(to_sq)

        # Clicking outside cancels but keeps the pawn selected
        far = board.square_to_pixel(chess.H4)
        assert board.handle_click(far[0] + 5, far[1] + 5, color) is None
        assert not board.promotion_pending
        assert board.selected_square == from_sq

        # Re-open and pick each piece type
        for choice, _ in rects:
            board.select_square(from_sq)
            _click(board, to_sq, color)
            rect = dict(board.promotion_rects())[choice]
            assert board.handle_click(rect.centerx, rect.centery, color) == (from_sq, to_sq, choice)
            assert not board.promotion_pending


# ── animation ───────────────────────────────────────────────────────


def test_animation_hides_destination_until_landed():
    game = ChessGame("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    board = _board(game)
    info = game.make_san("O-O")
    board.animate_move(info)
    assert board.is_animating
    assert board._animation_hidden_squares() == {chess.G1, chess.F1}
    # Clicks are ignored during animation
    assert _click(board, chess.A1, chess.WHITE) is None
    assert board.selected_square is None

    surf = pygame.Surface((800, 720), pygame.SRCALPHA)
    for _ in range(30):
        board.update(1 / 60)
        board.draw(surf)
    assert not board.is_animating
    assert board._animation_hidden_squares() == set()


# ── GameScreen integration ──────────────────────────────────────────


def test_player_black_bot_moves_first_and_board_flipped():
    screen, worker = _game_screen("Black")
    assert screen._board.flipped is True
    screen.update(1 / 60)
    assert len(worker.requests) == 1
    assert screen._bot_thinking
    assert not screen._can_accept_input()

    worker.results.append(chess.Move.from_uci("e2e4"))
    screen.update(1 / 60)
    # Bot enters natural perceived thinking pause before sliding the piece
    assert screen._bot_thinking
    _advance_bot_pacing(screen)
    assert screen._game.uci_moves == ["e2e4"]
    _finish_animation(screen)
    assert screen._can_accept_input()
    screen.close()


def test_stale_bot_result_discarded_after_restart():
    screen, worker = _game_screen("Black")
    screen.update(1 / 60)
    assert len(worker.requests) == 1

    screen._handle_menu_action("restart")
    assert screen.is_restart_confirm_open is True
    assert len(worker.requests) == 1
    screen.handle_events(
        [
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN,
                button=1,
                pos=screen._btn_restart_confirm.base_rect.center,
            )
        ]
    )
    assert screen.is_restart_confirm_open is False
    screen.update(1 / 60)
    assert len(worker.requests) == 2  # new search for the fresh game

    worker.results.append(chess.Move.from_uci("e2e4"))  # answer to the old search
    screen.update(1 / 60)
    assert screen._game.uci_moves == []
    assert screen._bot_thinking

    worker.results.append(chess.Move.from_uci("d2d4"))  # answer to the new search
    screen.update(1 / 60)
    _advance_bot_pacing(screen)
    assert screen._game.uci_moves == ["d2d4"]
    screen.close()


def test_illegal_bot_move_falls_back():
    screen, worker = _game_screen("Black")
    screen.update(1 / 60)
    worker.results.append(chess.Move.from_uci("e2e5"))  # illegal
    screen.update(1 / 60)
    _advance_bot_pacing(screen)
    assert len(screen._game.uci_moves) == 1
    assert screen._game.turn_color == chess.BLACK
    screen.close()


def test_resign_draw_offer_and_close():
    screen, worker = _game_screen("White")
    assert screen._board.flipped is False
    screen._handle_menu_action("offer_draw")
    assert screen._notice_text == "Draw declined"
    assert not screen._game.is_game_over

    screen._handle_menu_action("resign")
    assert screen.is_resign_confirm_open is True
    assert not screen._game.is_game_over
    confirm_pos = screen._btn_resign_confirm.base_rect.center
    screen.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=confirm_pos)]
    )
    assert screen.is_resign_confirm_open is False
    assert screen._game.is_game_over
    assert screen._result_text == "Resignation — Sick Ken wins."
    assert not screen._can_accept_input()

    screen.close()
    assert worker.stopped is True
    assert screen._bot_worker is None
    screen.close()  # idempotent


def test_escape_captured_only_during_promotion():
    screen, _ = _game_screen("White")
    assert screen.captures_escape() is False
    screen._game.reset("8/P6k/8/8/8/8/8/K7 w - - 0 1")
    screen._board.select_square(chess.A7)
    x, y = screen._board.square_to_pixel(chess.A8)
    screen._board.handle_click(x + 5, y + 5, chess.WHITE)
    assert screen.captures_escape() is True
    screen.handle_events([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)])
    assert screen.captures_escape() is False
    assert screen._board.selected_square == chess.A7
    screen.close()


def test_board_backed_by_chess_game_and_bars_layout():
    pygame.init()
    assert PLAYER_USERNAME == "Player"
    for resolution in ((1280, 720), (1920, 1080)):
        surface = pygame.display.set_mode(resolution)
        screen = GameScreen(surface, _OPPONENT)
        # Immediately backed by ChessGame (not demo replay)
        assert screen._board._game is screen._game
        board_rect = screen._board.board_rect
        assert board_rect.top >= screen._bar_avatar_size + 8
        assert resolution[1] - board_rect.bottom >= screen._bar_avatar_size + 8
        assert screen._opening_rect.top > screen._tagline_rect.bottom
        assert screen._sidebar_thinking_top > screen._avatar_rect.bottom
        assert screen._opening_rect.top > screen._sidebar_thinking_bottom
        drawn_pill = screen._draw_thinking_pill(
            (
                screen._avatar_rect.left,
                (screen._sidebar_thinking_top + screen._sidebar_thinking_bottom) // 2,
            )
        )
        assert not drawn_pill.colliderect(screen._avatar_rect)
        assert not drawn_pill.colliderect(screen._opening_rect)
        assert screen._moves_rect.top > screen._opening_rect.bottom
        assert screen._moves_rect.bottom < screen._footer_rect.top
        assert screen._footer_rect.bottom < screen._btn_resign.base_rect.top
        assert screen._btn_resign.base_rect.width == screen._moves_rect.width
        assert screen._btn_resign.base_rect.bottom <= resolution[1]
        for removed in (
            "_btn_takeback",
            "_btn_hint",
            "_btn_share",
            "_btn_download",
            "_btn_sidebar_settings",
            "_btn_board_settings",
            "_btn_restart_bar",
        ):
            assert not hasattr(screen, removed)
        screen.draw()
        screen.close()


def test_opening_banner_and_figurine_formatting():
    assert identify_opening([]) == "Starting Position"
    assert identify_opening_with_eco([]) == ("", "Starting Position")
    assert identify_opening_with_eco(["e4", "c5"]) == ("B20", "Sicilian Defense")
    assert identify_opening(["e4", "c5", "d4"]) == "Sicilian Defense: Smith-Morra Gambit"
    assert (
        identify_opening(["e4", "c5", "d4", "cxd4", "c3"])
        == "Sicilian Defense: Smith-Morra Gambit"
    )
    assert (
        identify_opening(["e4", "c5", "d4", "cxd4", "c3", "dxc3", "Nxc3"])
        == "Sicilian Defense: Smith-Morra Gambit Accepted"
    )
    assert (
        identify_opening(["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "a6"])
        == "Sicilian Defense: Najdorf Variation"
    )
    assert (
        identify_opening(
            ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "a6", "Be3"]
        )
        == "Sicilian Defense: Najdorf Variation, English Attack"
    )
    assert identify_opening(["e4", "c6"]) == "Caro-Kann Defense"
    assert (
        identify_opening(["e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4", "Nf6", "Ng5"])
        == "Caro-Kann Defense: Alien Gambit"
    )
    assert identify_opening(["d4", "Nf6", "c4", "g6"]) == "Indian Defense: West Indian Defense"
    assert identify_opening(["d4", "Nf6", "c4", "g6", "Nc3", "Bg7"]) == "King's Indian Defense"
    assert (
        identify_opening(
            [
                "e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6",
                "O-O", "Be7", "Re1", "b5", "Bb3", "O-O", "c3", "d5",
            ]
        )
        == "Ruy Lopez: Marshall Attack"
    )

    # Multi-opening transposition checks (exact board EPD regardless of move order)
    # 1. Indian -> QGD Three Knights Variation
    assert (
        identify_opening_with_eco(["d4", "Nf6", "c4", "e6", "Nf3", "d5"])
        == ("D37", "Queen's Gambit Declined: Three Knights Variation")
    )
    assert (
        identify_opening_with_eco(["d4", "d5", "c4", "e6", "Nf3", "Nf6"])
        == ("D37", "Queen's Gambit Declined: Three Knights Variation")
    )
    # 2. Reti (1. Nf3 d6) -> King's Indian Defense: Orthodox Variation
    assert (
        identify_opening_with_eco(
            ["Nf3", "d6", "d4", "Nf6", "c4", "g6", "Nc3", "Bg7", "e4", "O-O", "Be2", "e5"]
        )
        == ("E92", "King's Indian Defense: Orthodox Variation")
    )
    # 3. Symmetrical English -> Sicilian Accelerated Dragon, Maroczy Bind
    assert (
        identify_opening_with_eco(["c4", "c5", "Nf3", "Nc6", "d4", "cxd4", "Nxd4", "g6", "e4"])
        == ("B36", "Sicilian Defense: Accelerated Dragon, Maróczy Bind")
    )
    # 4. Modern Defense -> Pirc Defense: Classical Variation
    assert (
        identify_opening_with_eco(["e4", "g6", "d4", "Bg7", "Nc3", "d6", "Nf3", "Nf6"])
        == ("B08", "Pirc Defense: Classical Variation")
    )
    # 5. Horwitz Defense (1. d4 e6) -> French Defense: Winawer Variation
    assert (
        identify_opening_with_eco(["d4", "e6", "e4", "d5", "Nc3", "Bb4"])
        == ("C15", "French Defense: Winawer Variation")
    )
    # 6. London System via multiple move orders
    assert (
        identify_opening(["Nf3", "d5", "d4", "Nf6", "Bf4"])
        == "Queen's Pawn Game: London System"
    )
    assert (
        identify_opening(["d4", "Nf6", "Bf4", "d5", "Nf3"])
        == "Queen's Pawn Game: London System"
    )
    # 7. Reti -> Closed Catalan
    assert (
        identify_opening(["Nf3", "d5", "g3", "Nf6", "Bg2", "e6", "O-O", "Be7", "c4", "O-O", "d4"])
        == "Catalan Opening: Closed"
    )
    # 8. Delayed Alapin -> Alapin Barmen Defense & Smith-Morra -> Open Sicilian
    assert (
        identify_opening(["e4", "c5", "Nf3", "d6", "c3", "Nf6"])
        == "Sicilian Defense: Alapin Variation, Barmen Defense"
    )
    assert (
        identify_opening(["e4", "c5", "d4", "cxd4", "Nf3", "d6", "Nxd4"])
        == "Sicilian Defense: Open"
    )

    # Out-of-book continuation retains deepest matched repertoire opening name
    assert (
        identify_opening(["e4", "c5", "d4", "cxd4", "c3", "h6", "h4"])
        == "Sicilian Defense: Smith-Morra Gambit"
    )

    pirc = ["e4", "d6", "d4", "Nf6", "Nc3", "g6", "Bc4"]
    assert identify_opening(pirc) == "Pirc Defense: Kholmov System"
    assert format_san_figurine("Nf6") == "♘f6"
    assert format_san_figurine("e8=Q") == "e8=♕"
    assert format_san_figurine("O-O") == "O-O"

    # Verify live updates + transposition progression on GameScreen
    screen, _ = _game_screen("White")
    expected_progression = [
        ("Nf3", "Zukertort Opening"),
        ("d5", "Zukertort Opening"),
        ("c4", "Réti Opening"),
        ("e6", "English Opening: Agincourt Defense"),
        ("d4", "Queen's Gambit Declined"),
        ("Nf6", "Queen's Gambit Declined: Three Knights Variation"),
    ]
    for idx, (san, expected_opening) in enumerate(expected_progression):
        move = screen._game.board.parse_san(san)
        if idx % 2 == 0:
            screen._apply_player_move(move.from_square, move.to_square, None)
        else:
            screen._apply_bot_move(move)
        _finish_animation(screen)
        assert screen._current_opening == expected_opening
    assert screen._current_eco == "D37"
    screen.draw()
    screen.close()


def test_move_list_scroll_and_clamping():
    screen, _ = _game_screen("White")
    # Play 30 half-moves (15 full moves) to exceed visible move list height
    moves = ["Nf3", "Nf6", "Ng1", "Ng8"] * 7 + ["e4", "e5"]
    for idx, san in enumerate(moves):
        move = screen._game.board.parse_san(san)
        if idx % 2 == 0:
            screen._apply_player_move(move.from_square, move.to_square, None)
        else:
            screen._apply_bot_move(move)
        _finish_animation(screen)
    max_scroll = screen._max_move_scroll()
    assert max_scroll > 0
    assert screen._move_scroll_y == max_scroll

    # Scroll up via legacy wheel button 4 inside move list rect
    screen.handle_events(
        [
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, button=4, pos=screen._moves_rect.center
            )
        ]
    )
    assert 0 <= screen._move_scroll_y < max_scroll

    # Clamp at 0 when scrolling far up
    for _ in range(30):
        screen.handle_events(
            [
                pygame.event.Event(
                    pygame.MOUSEBUTTONDOWN, button=4, pos=screen._moves_rect.center
                )
            ]
        )
    assert screen._move_scroll_y == 0
    screen.draw()
    screen.close()


def test_sidebar_resign_becomes_new_game_when_over():
    screen, _ = _game_screen("White")
    resign_pos = screen._btn_resign.base_rect.center

    # 1. Clicking Resign opens the Chess.com-style confirmation popover instead of resigning immediately
    screen.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=resign_pos)]
    )
    assert screen.is_resign_confirm_open is True
    assert screen.captures_escape() is True
    assert not screen._game.is_game_over
    for _ in range(15):
        screen.update(1 / 60.0)
    screen.draw()

    # Verify responsive layout bounds: card floats cleanly above Resign button with equal Cancel/Resign buttons
    card = screen._resign_confirm_rect
    assert card.bottom < screen._btn_resign.base_rect.top
    assert card.contains(screen._btn_resign_cancel.base_rect)
    assert card.contains(screen._btn_resign_confirm.base_rect)
    assert screen._btn_resign_cancel.base_rect.right < screen._btn_resign_confirm.base_rect.left

    # 2. Clicking Cancel dismisses popover and keeps the game running
    cancel_pos = screen._btn_resign_cancel.base_rect.center
    screen.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=cancel_pos)]
    )
    assert screen.is_resign_confirm_open is False
    assert not screen._game.is_game_over

    # 3. Pressing Escape or clicking outside also dismisses cleanly
    screen.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=resign_pos)]
    )
    assert screen.is_resign_confirm_open is True
    screen.handle_events([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)])
    assert screen.is_resign_confirm_open is False

    screen.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=resign_pos)]
    )
    assert screen.is_resign_confirm_open is True
    screen.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(20, 20))]
    )
    assert screen.is_resign_confirm_open is False
    assert not screen._game.is_game_over

    # 4. Clicking Resign -> confirming red Resign button ends the game
    screen.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=resign_pos)]
    )
    assert screen.is_resign_confirm_open is True
    confirm_pos = screen._btn_resign_confirm.base_rect.center
    screen.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=confirm_pos)]
    )
    assert screen.is_resign_confirm_open is False
    assert screen._game.is_game_over
    assert screen._result_text == "Resignation — Sick Ken wins."
    screen.draw()

    # 5. Clicking the bottom button again (now "New Game") starts a New Game directly
    screen.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=resign_pos)]
    )
    assert screen.is_resign_confirm_open is False
    assert not screen._game.is_game_over
    assert screen._show_endgame_popup is False
    assert screen._game.san_moves == []
    screen.close()

    # 6. Verify resign confirmation popover stays within viewport across desktop/tablet/narrow sizes
    for res in ((1280, 720), (1024, 600), (800, 600), (455, 720)):
        surf = pygame.display.set_mode(res)
        gs = GameScreen(surf, _OPPONENT)
        gs._selected_side = "White"
        gs._start_match()
        gs._bot_worker.stop()
        gs._bot_worker = None
        gs._open_resign_confirm()
        gs.update(0.25)
        r = gs._resign_confirm_rect
        assert 0 <= r.left and r.right <= res[0], f"Horizontal overflow at {res}: {r}"
        assert 0 <= r.top and r.bottom <= res[1], f"Vertical overflow at {res}: {r}"
        assert r.contains(gs._btn_resign_cancel.base_rect)
        assert r.contains(gs._btn_resign_confirm.base_rect)
        gs.draw()
        gs.close()


def test_endgame_popup_and_rematch_flow():
    screen, _ = _game_screen("White")
    # Play Fool's Mate against White (player loses on Checkmate)
    screen._apply_player_move(chess.F2, chess.F3, None)
    _finish_animation(screen)
    screen._apply_bot_move(chess.Move.from_uci("e7e5"))
    _finish_animation(screen)
    screen._apply_player_move(chess.G2, chess.G4, None)
    _finish_animation(screen)
    screen._apply_bot_move(chess.Move.from_uci("d8h4"))
    _finish_animation(screen)

    assert screen._game.is_checkmate
    assert screen._show_endgame_popup is True
    assert screen._result_text == "Checkmate — Sick Ken wins."
    assert not screen._can_accept_input()
    screen.draw()

    # Clicking Play Again restarts cleanly with the same settings
    rematch_pos = screen._btn_popup_rematch.base_rect.center
    screen.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=rematch_pos)]
    )
    assert screen._show_endgame_popup is False
    assert screen._game.san_moves == []
    assert not screen._game.is_game_over
    assert screen._can_accept_input()
    screen.close()


def test_time_control_presets_and_exclusions():
    """Verify the 9 structured presets + No Timer and exclusion of Daily/Rated/Standard."""
    assert NO_TIMER_PRESET is None
    assert PRESET_BY_LABEL["No Timer"] is None
    assert len(TIME_CONTROL_PRESETS) == 9

    expected = [
        ("Bullet", 60, 0, "1 min"),
        ("Bullet", 60, 1, "1 + 1"),
        ("Bullet", 120, 1, "2 + 1"),
        ("Blitz", 180, 0, "3 min"),
        ("Blitz", 180, 2, "3 + 2"),
        ("Blitz", 300, 0, "5 min"),
        ("Rapid", 600, 0, "10 min"),
        ("Rapid", 600, 5, "10 + 5"),
        ("Rapid", 900, 10, "15 + 10"),
    ]
    actual = [
        (p.category, p.base_seconds, p.increment_seconds, p.label)
        for p in TIME_CONTROL_PRESETS
    ]
    assert actual == expected

    categories = {g[0].upper() for g in TIME_CONTROL_GROUPS}
    assert categories == {"BULLET", "BLITZ", "RAPID"}
    assert "DAILY" not in categories

    pygame.init()
    for res in ((1280, 720), (1024, 600), (1920, 1080)):
        surface = pygame.display.set_mode(res)
        screen = GameScreen(surface, _OPPONENT)
        assert not hasattr(screen, "_mode_rect")
        assert not hasattr(screen, "_btn_rated")
        assert set(screen._time_buttons.keys()) == {
            "No Timer",
            *(p.label for p in TIME_CONTROL_PRESETS),
        }
        assert screen._time_dropdown_panel_rect.bottom <= res[1]
        screen.close()


def test_time_control_dropdown():
    pygame.init()
    surface = pygame.display.set_mode((1280, 720))
    screen = GameScreen(surface, _OPPONENT)

    # 1. Default state and label formatting
    assert screen._selected_time_control == "5 min"
    assert screen.selected_time_control == TimeControlPreset("Blitz", 300, 0, "5 min")
    assert format_time_control_label(screen._selected_time_control) == "5 min (Blitz)"
    assert screen._time_buttons["5 min"].accent is True
    assert screen._time_buttons["No Timer"].accent is False
    assert screen._time_dropdown_open is False
    assert screen.captures_escape() is False
    assert get_time_control_category("No Timer") == "NO TIMER"
    assert get_time_control_category("1 min") == "BULLET"
    assert get_time_control_category("3 min") == "BLITZ"
    assert get_time_control_category("5 min") == "BLITZ"
    assert get_time_control_category("10 min") == "RAPID"
    assert format_time_control_label("No Timer") == "No Timer"
    assert format_time_control_label("1 min") == "1 min (Bullet)"
    assert format_time_control_label("3 + 2") == "3 + 2 (Blitz)"
    assert format_time_control_label("5 min") == "5 min (Blitz)"
    assert format_time_control_label("10 min") == "10 min (Rapid)"

    # Clicking a hidden time option (not overlapping Play) while dropdown is closed must NOT select it
    bullet_btn_pos = screen._time_buttons["1 min"].base_rect.center
    assert not screen._btn_play.base_rect.collidepoint(bullet_btn_pos)
    screen.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=bullet_btn_pos)]
    )
    assert screen._selected_time_control == "5 min"
    assert screen.selected_time_control == TimeControlPreset("Blitz", 300, 0, "5 min")
    assert screen._time_dropdown_open is False
    assert screen._game_started is False

    blitz_btn_pos = screen._time_buttons["5 min"].base_rect.center

    # 2. Clicking the trigger opens the dropdown; clicking again closes it
    trigger_pos = screen._btn_time_dropdown.base_rect.center
    screen.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=trigger_pos)]
    )
    assert screen._time_dropdown_open is True
    assert screen.captures_escape() is True
    screen.draw()

    screen.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=trigger_pos)]
    )
    assert screen._time_dropdown_open is False
    assert screen.captures_escape() is False

    # 3. Open dropdown and select a time control option ("5 min")
    screen.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=trigger_pos)]
    )
    assert screen._time_dropdown_open is True
    screen.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=blitz_btn_pos)]
    )
    assert screen._selected_time_control == "5 min"
    assert screen.selected_time_control == TimeControlPreset("Blitz", 300, 0, "5 min")
    assert screen._time_dropdown_open is False
    assert screen._time_buttons["5 min"].accent is True
    assert screen._time_buttons["No Timer"].accent is False
    assert screen._game_started is False
    screen.draw()

    # 4. Open dropdown and close via outside click without changing selection or starting match
    screen.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=trigger_pos)]
    )
    assert screen._time_dropdown_open is True
    outside_pos = (50, 50)
    screen.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=outside_pos)]
    )
    assert screen._time_dropdown_open is False
    assert screen._selected_time_control == "5 min"
    assert screen._game_started is False

    # 5. Open dropdown and close via Escape key without changing selection
    screen.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=trigger_pos)]
    )
    assert screen._time_dropdown_open is True
    screen.handle_events([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)])
    assert screen._time_dropdown_open is False
    assert screen._selected_time_control == "5 min"
    screen.close()


def test_time_control_modern_spacing_animation_and_responsiveness():
    """Verify consistent Time Control spacing, equal button geometry, smooth animations, and responsive fit."""
    pygame.init()
    for res in ((1280, 720), (1024, 600), (720, 1280), (480, 800)):
        surf = pygame.display.set_mode(res)
        gs = GameScreen(surf, _OPPONENT)

        # Vertical rhythm & alignment
        assert gs._no_timer_label_y > gs._profile_bottom
        assert gs._time_dropdown_rect.top > gs._no_timer_label_y
        assert gs._time_dropdown_panel_rect.top > gs._time_dropdown_rect.bottom
        assert gs._time_dropdown_rect.left == gs._time_dropdown_panel_rect.left
        assert gs._time_dropdown_rect.width == gs._time_dropdown_panel_rect.width
        assert gs._time_dropdown_panel_rect.right <= res[0]
        assert gs._time_dropdown_panel_rect.bottom <= res[1]

        # All 10 timer buttons have equal height, stay inside panel, and never overlap
        btn_rects = list(gs._time_buttons.values())
        heights = {b.base_rect.height for b in btn_rects}
        assert len(heights) == 1, f"Timer buttons must share equal height at {res}: {heights}"
        for b in btn_rects:
            assert gs._time_dropdown_panel_rect.contains(b.base_rect), f"Button overflow at {res}"
        for i in range(len(btn_rects)):
            for j in range(i + 1, len(btn_rects)):
                assert not btn_rects[i].base_rect.colliderect(btn_rects[j].base_rect), (
                    f"Timer buttons overlap at {res}"
                )

        # Desktop, compact, and 720px portrait must keep 3 columns per category
        if res[0] >= 720:
            blitz_rects = [gs._time_buttons[k].base_rect for k in ("3 min", "3 + 2", "5 min")]
            assert len({r.top for r in blitz_rects}) == 1, f"Expected 3-column Blitz row at {res}"
            gap_01 = blitz_rects[1].left - blitz_rects[0].right
            gap_12 = blitz_rects[2].left - blitz_rects[1].right
            assert gap_01 == gap_12 and gap_01 >= 4

        # Smooth expand/collapse + selection transition + real match clock config propagation
        trigger_pos = gs._btn_time_dropdown.base_rect.center
        gs.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=trigger_pos)])
        assert gs._time_dropdown_open is True
        gs.update(0.05)
        assert 0.0 < gs._time_dropdown_anim < 1.0
        gs.draw()
        for _ in range(15):
            gs.update(1 / 60.0)
        assert gs._time_dropdown_anim == 1.0
        gs.draw()

        # Select 10 + 5 Rapid and verify smooth selection state + collapse + MatchClock
        rapid_pos = gs._time_buttons["10 + 5"].base_rect.center
        gs.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=rapid_pos)])
        assert gs._selected_time_control == "10 + 5"
        assert gs._time_dropdown_open is False
        for _ in range(20):
            gs.update(1 / 60.0)
        assert gs._time_dropdown_anim == 0.0
        assert gs._time_btn_select_t["10 + 5"] > 0.9
        assert gs._time_btn_select_t["5 min"] < 0.1
        gs.draw()

        gs._start_match()
        gs._bot_worker.stop()
        gs._bot_worker = None
        assert gs.selected_time_control == TimeControlPreset("Rapid", 600, 5, "10 + 5")
        assert gs.match_clock.is_timed is True
        assert gs.match_clock.white_seconds == 600.0
        gs.match_clock.apply_increment("white")
        assert gs.match_clock.white_seconds == 605.0
        gs.close()

    # Verify warm charcoal palette consistency (no blue-gray cast) and custom stopwatch icon
    for rgb in (TC_TRIGGER_BG, TC_PANEL_BG, TC_BTN_BG):
        assert rgb[0] >= rgb[2], f"Expected warm charcoal (R >= B), got {rgb}"
    icon = GameScreen._load_tc_stopwatch_icon(30)
    assert icon.get_flags() & pygame.SRCALPHA
    assert 24 <= max(icon.get_size()) <= 34


def test_speech_bubble_entrance_dynamic_text_and_reduced_motion():
    """Verify Chess.com-style speech bubble entrance, dynamic text update, and reduced motion."""
    pygame.init()
    prev_env = os.environ.get("CHESSIQ_REDUCED_MOTION")
    try:
        # 1. Animated mode: bubble emerges first, text delays 250-350ms, then fades in
        os.environ["CHESSIQ_REDUCED_MOTION"] = "0"
        surf = pygame.display.set_mode((1280, 720))
        gs = GameScreen(surf, _OPPONENT)
        assert gs._reduced_motion is False
        assert gs._speech_bubble_progress() == (0.0, 0.0)

        # Advance ~140ms: bubble emerging, text still hidden
        for _ in range(9):
            gs.update(1 / 60.0)
        bt, tt = gs._speech_bubble_progress()
        assert 0.0 < bt < 1.0
        assert tt == 0.0
        gs.draw()

        # Advance past text delay (~380ms total): text fading in
        for _ in range(14):
            gs.update(1 / 60.0)
        bt, tt = gs._speech_bubble_progress()
        assert 0.5 < bt <= 1.0
        assert 0.0 < tt < 1.0
        gs.draw()

        # Finish entrance (~850ms total)
        for _ in range(30):
            gs.update(1 / 60.0)
        assert gs._speech_bubble_progress() == (1.0, 1.0)
        gs.draw()

        # Unrelated UI update (opening Time Control dropdown) must NOT replay bubble entrance
        gs.handle_events(
            [
                pygame.event.Event(
                    pygame.MOUSEBUTTONDOWN,
                    button=1,
                    pos=gs._btn_time_dropdown.base_rect.center,
                )
            ]
        )
        gs.update(1 / 60.0)
        assert gs._speech_bubble_progress() == (1.0, 1.0)

        # Dynamic dialogue text change re-animates ONLY text (bubble stays at 1.0)
        gs._game_started = True
        gs._chat_text = "Check! Watch the king."
        gs.update(1 / 60.0)
        bt_dyn, tt_dyn = gs._speech_bubble_progress()
        assert bt_dyn == 1.0
        assert 0.0 < tt_dyn < 1.0
        gs.draw()
        for _ in range(25):
            gs.update(1 / 60.0)
        assert gs._speech_bubble_progress() == (1.0, 1.0)
        gs.close()

        # 2. Reduced-motion preference: immediately visible without entrance delay
        os.environ["CHESSIQ_REDUCED_MOTION"] = "1"
        gs_rm = GameScreen(surf, _OPPONENT)
        assert gs_rm._reduced_motion is True
        assert gs_rm._speech_bubble_progress() == (1.0, 1.0)
        gs_rm._game_started = True
        gs_rm._chat_text = "King safely tucked away."
        gs_rm.update(1 / 60.0)
        assert gs_rm._speech_bubble_progress() == (1.0, 1.0)
        gs_rm.draw()
        gs_rm.close()
    finally:
        if prev_env is None:
            os.environ.pop("CHESSIQ_REDUCED_MOTION", None)
        else:
            os.environ["CHESSIQ_REDUCED_MOTION"] = prev_env


def test_premove_settings_toggle_and_gameplay():
    """Verify Settings sliding toggle (default ON) and full Premove gameplay lifecycle."""
    pygame.init()
    surf = pygame.display.set_mode((1280, 720))

    # 1. SettingsScreen sliding toggle defaults to ON and notifies callback cleanly
    changes: list[bool] = []
    settings = SettingsScreen(surf, on_premove_changed=changes.append)
    assert settings.premove_enabled is True
    assert settings._premove_knob_t == 1.0
    settings.draw()

    # Click toggle -> OFF
    settings.handle_events(
        [
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN,
                button=1,
                pos=settings._premove_switch_rect.center,
            )
        ]
    )
    assert settings.premove_enabled is False
    assert changes == [False]
    for _ in range(30):
        settings.update(1 / 60.0)
    assert settings._premove_knob_t < 0.05
    settings.draw()

    # Click toggle -> ON again
    settings.handle_events(
        [
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN,
                button=1,
                pos=settings._premove_switch_rect.center,
            )
        ]
    )
    assert settings.premove_enabled is True
    assert changes == [False, True]
    for _ in range(30):
        settings.update(1 / 60.0)
    assert settings._premove_knob_t > 0.95
    settings.draw()

    # 2. Pure premove target rules (pawn diagonals onto empty squares, sliding over blockers)
    start_board = chess.Board()
    e2_targets = set(premove_targets_from(start_board, chess.E2, chess.WHITE))
    assert {chess.E3, chess.E4, chess.D3, chess.F3}.issubset(e2_targets)
    a1_targets = set(premove_targets_from(start_board, chess.A1, chess.WHITE))
    assert chess.A8 in a1_targets and chess.H1 in a1_targets

    # 3. GameScreen premove: queue, cancel (right-click & ESC), auto-execute legal, discard illegal
    screen, _ = _game_screen("White")
    assert screen.premove_enabled is True

    # White plays 1. e4 -> now Black's turn
    screen._apply_player_move(chess.E2, chess.E4, None)
    _finish_animation(screen)
    assert screen._game.turn_color == chess.BLACK

    def click_sq(sq: int, button: int = 1) -> None:
        cx, cy = screen._board._square_center(sq)
        pos = (int(cx) + screen._board_area.left, int(cy) + screen._board_area.top)
        screen.handle_events(
            [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=button, pos=pos)]
        )

    # Queue premove g1 -> f3 during Black's turn
    click_sq(chess.G1)
    assert screen._board.premove_selected == chess.G1
    assert screen.captures_escape() is True
    click_sq(chess.F3)
    assert screen._board.premove == (chess.G1, chess.F3, None)
    assert screen.captures_escape() is True
    screen.draw()

    # Right-click cancels queued premove
    click_sq(chess.D4, button=3)
    assert screen._board.premove is None
    assert screen.captures_escape() is False

    # Queue premove again and cancel with ESC
    click_sq(chess.G1)
    click_sq(chess.F3)
    assert screen._board.premove == (chess.G1, chess.F3, None)
    screen.handle_events([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)])
    assert screen._board.premove is None

    # Queue legal premove Nf3, then bot plays e5 -> Nf3 auto-executes after bot animation!
    click_sq(chess.G1)
    click_sq(chess.F3)
    assert screen._board.premove == (chess.G1, chess.F3, None)
    screen._apply_bot_move(chess.Move.from_uci("e7e5"))
    _finish_animation(screen)
    # One more update executes the queued premove
    screen.update(1 / 60.0)
    _finish_animation(screen)
    assert screen._board.premove is None
    assert screen._game.san_moves == ["e4", "e5", "Nf3"]
    assert screen._game.turn_color == chess.BLACK

    # Queue illegal premove (f3 -> e5 is legal only if e5 stays; test d1 -> h5 then bot plays d5?
    # Better: queue e4 -> e5 while e5 is occupied by Black pawn — illegal after Black plays Nc6!)
    click_sq(chess.E4)
    click_sq(chess.E5)
    assert screen._board.premove == (chess.E4, chess.E5, None)
    screen._apply_bot_move(chess.Move.from_uci("b8c6"))
    _finish_animation(screen)
    screen.update(1 / 60.0)
    assert screen._board.premove is None
    assert screen._game.san_moves == ["e4", "e5", "Nf3", "Nc6"]
    assert screen._game.turn_color == chess.WHITE
    screen.close()

    # 4. Premove queued WHILE bot's reply is still animating + natural bot pacing after premove
    screen2, worker2 = _game_screen("White")
    worker2.last_move_source = "book"
    worker2.last_compute_seconds = 0.002
    screen2._apply_player_move(chess.E2, chess.E4, None)
    screen2.update(1 / 60.0)
    worker2.results.append(chess.Move.from_uci("e7e5"))
    screen2.update(1 / 60.0)
    # Bot wait timer must NOT finish while player's e4 is still sliding
    wait_while_anim = screen2._bot_wait_remaining
    assert screen2._board.is_animating and wait_while_anim >= 0.50
    screen2.update(1 / 60.0)
    assert screen2._bot_wait_remaining == wait_while_anim, "Bot wait must not drain during player slide"
    _advance_bot_pacing(screen2)
    assert screen2._board.is_animating and screen2._game.turn_color == chess.WHITE

    def click2(sq: int, button: int = 1) -> None:
        cx, cy = screen2._board._square_center(sq)
        pos = (int(cx) + screen2._board_area.left, int(cy) + screen2._board_area.top)
        screen2.handle_events(
            [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=button, pos=pos)]
        )
        screen2.handle_events(
            [pygame.event.Event(pygame.MOUSEBUTTONUP, button=button, pos=pos)]
        )

    # Queue Nf3 mid-bot-animation -> fires immediately once bot's e5 lands
    click2(chess.G1)
    click2(chess.F3)
    assert screen2._board.premove == (chess.G1, chess.F3, None)
    _finish_animation(screen2)
    assert screen2._game.san_moves == ["e4", "e5", "Nf3"]

    # 5. Half-finished premove selection promotes cleanly to live selection when bot lands
    click2(chess.F1)
    assert screen2._board.premove_selected == chess.F1
    worker2.results.append(chess.Move.from_uci("b8c6"))
    _advance_bot_pacing(screen2)
    _finish_animation(screen2)
    assert screen2._board.premove_selected is None
    assert screen2._board.selected_square == chess.F1
    click2(chess.C4)
    _finish_animation(screen2)
    assert screen2._game.san_moves == ["e4", "e5", "Nf3", "Nc6", "Bc4"]

    # 6. Drag-and-drop works for both premoves (during opponent's turn) and live moves
    def drag2(from_sq: int, to_sq: int) -> None:
        fx, fy = screen2._board._square_center(from_sq)
        tx, ty = screen2._board._square_center(to_sq)
        p0 = (int(fx) + screen2._board_area.left, int(fy) + screen2._board_area.top)
        p1 = (int(tx) + screen2._board_area.left, int(ty) + screen2._board_area.top)
        screen2.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=p0)])
        screen2.handle_events([pygame.event.Event(pygame.MOUSEMOTION, pos=p1, buttons=(1, 0, 0))])
        screen2.draw()
        screen2.handle_events([pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=p1)])

    # Drag d2 -> d3 during Black's turn queues premove
    assert screen2._game.turn_color == chess.BLACK
    drag2(chess.D2, chess.D3)
    assert screen2._board.premove == (chess.D2, chess.D3, None)
    worker2.results.append(chess.Move.from_uci("g8f6"))
    _advance_bot_pacing(screen2)
    _finish_animation(screen2)
    assert screen2._game.san_moves == ["e4", "e5", "Nf3", "Nc6", "Bc4", "Nf6", "d3"]

    # Bot plays Bc5, then live drag O-O (e1 -> g1) drops cleanly
    worker2.results.append(chess.Move.from_uci("f8c5"))
    _advance_bot_pacing(screen2)
    _finish_animation(screen2)
    drag2(chess.E1, chess.G1)
    assert screen2._game.san_moves[-1] == "O-O"
    assert not screen2._board.is_animating  # dropped directly onto target square
    screen2.close()

    # 7. When premove_enabled=False, clicks during opponent's turn do NOT queue premoves
    disabled_screen = GameScreen(surf, _OPPONENT, premove_enabled=False)
    disabled_screen._selected_side = "White"
    disabled_screen._start_match()
    disabled_screen._bot_worker.stop()
    disabled_screen._bot_worker = None
    assert disabled_screen.premove_enabled is False
    disabled_screen._apply_player_move(chess.E2, chess.E4, None)
    _finish_animation(disabled_screen)
    cx, cy = disabled_screen._board._square_center(chess.G1)
    disabled_screen.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(int(cx), int(cy)))]
    )
    assert disabled_screen._board.premove_selected is None
    assert disabled_screen._board.premove is None
    disabled_screen.close()


def test_hamburger_toggle_does_not_overlap_profile_bubble():
    pygame.init()
    for resolution in ((1280, 720), (1920, 1080), (720, 1280), (480, 800)):
        screen = GameScreen(pygame.display.set_mode(resolution), _OPPONENT)
        assert not screen._menu.toggle_rect.colliderect(screen._tagline_rect)
        assert screen._menu.toggle_rect.bottom <= screen._tagline_rect.top
        screen.close()


def test_hamburger_menu_actions_after_game_over():
    """Hamburger menu hides Resign/Offer Draw/Quit before start and hides Resign/Offer Draw once game ends."""
    pygame.init()
    setup_screen = GameScreen(pygame.display.set_mode((1280, 720)), _OPPONENT)
    # Pre-match setup menu omits Resign, Offer Draw, and Quit
    assert setup_screen._menu.actions == ("resume", "settings", "restart", "dashboard")
    assert "resign" not in setup_screen._menu.actions
    assert "offer_draw" not in setup_screen._menu.actions
    assert "opponent_select" not in setup_screen._menu.actions
    setup_screen.close()

    screen, _ = _game_screen("White")
    # Active match includes Settings, Resign, Offer Draw, and Exit (no duplicate Quit)
    assert screen._menu.actions == ("resume", "settings", "resign", "offer_draw", "restart", "dashboard")
    assert "resign" in screen._menu.actions
    assert "offer_draw" in screen._menu.actions
    assert "opponent_select" not in screen._menu.actions
    assert "dashboard" in screen._menu.actions

    # End game by resignation -> only Resume, Restart, Quit remain
    screen._resign()
    assert screen._game.is_game_over
    assert screen._menu.actions == ("resume", "settings", "restart", "opponent_select")
    assert "resign" not in screen._menu.actions
    assert "offer_draw" not in screen._menu.actions

    # Open menu and draw cleanly
    screen._show_endgame_popup = False
    screen.handle_events(
        [
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, button=1, pos=screen._menu.toggle_rect.center
            )
        ]
    )
    assert screen._menu.is_open is True
    screen.draw()

    # Clicking Restart opens confirmation popover; confirming starts a fresh game and restores active match actions
    restart_btn = dict(screen._menu._items)["restart"]
    screen.handle_events(
        [
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, button=1, pos=restart_btn.base_rect.center
            )
        ]
    )
    assert screen.is_restart_confirm_open is True
    assert screen._game.is_game_over
    screen.handle_events(
        [
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN,
                button=1,
                pos=screen._btn_restart_confirm.base_rect.center,
            )
        ]
    )
    assert screen.is_restart_confirm_open is False
    assert not screen._game.is_game_over
    assert "resign" in screen._menu.actions
    assert "offer_draw" in screen._menu.actions

    # Checkmate also switches menu to Resume / Restart / Quit
    screen._apply_player_move(chess.F2, chess.F3, None)
    _finish_animation(screen)
    screen._apply_bot_move(chess.Move.from_uci("e7e5"))
    _finish_animation(screen)
    screen._apply_player_move(chess.G2, chess.G4, None)
    _finish_animation(screen)
    screen._apply_bot_move(chess.Move.from_uci("d8h4"))
    _finish_animation(screen)
    assert screen._game.is_checkmate
    assert screen._menu.actions == ("resume", "settings", "restart", "opponent_select")

    # Clicking Quit navigates to opponent_select
    screen._show_endgame_popup = False
    screen._menu.toggle()
    quit_btn = dict(screen._menu._items)["opponent_select"]
    screen.handle_events(
        [
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, button=1, pos=quit_btn.base_rect.center
            )
        ]
    )
    assert screen.next_screen == "opponent_select"
    screen.close()


def test_move_review_arrow_keys_click_and_nav_bar():
    """Verify Chess.com/Lichess move review via Left/Right/Home/End keys, move clicks, and nav buttons."""
    screen, _ = _game_screen("White")
    # Play 4 plies: 1. e4 e5 2. Nf3 Nc6
    for idx, san in enumerate(("e4", "e5", "Nf3", "Nc6")):
        mv = screen._game.board.parse_san(san)
        if idx % 2 == 0:
            screen._apply_player_move(mv.from_square, mv.to_square, None)
        else:
            screen._apply_bot_move(mv)
        _finish_animation(screen)

    live_fen = screen._game.fen
    assert screen.is_reviewing is False
    assert screen.viewed_ply == 3

    # 1. Left arrow steps backward through history without mutating live ChessGame
    screen.handle_events([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_LEFT)])
    assert screen.is_reviewing is True
    assert screen.viewed_ply == 2
    assert screen._board.is_reviewing is True
    assert screen._board._review_board.fen() == screen._game.move_history[2].fen_after
    assert screen._game.fen == live_fen
    assert not screen._can_accept_input()
    assert screen.captures_escape() is True
    assert screen._status_text() == ""
    screen.draw()

    # Step all the way back to starting position (-1) and clamp cleanly
    for _ in range(5):
        screen.handle_events([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_LEFT)])
    assert screen.viewed_ply == -1
    assert screen._board._review_board.fen() == screen._game.initial_fen
    assert screen._current_opening == "Starting Position"
    screen.draw()

    # 2. Right arrow steps forward to ply 0 (1. e4), then End returns to live
    screen.handle_events([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT)])
    assert screen.viewed_ply == 0
    assert screen._board._review_board.fen() == screen._game.move_history[0].fen_after
    screen.handle_events([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_END)])
    assert screen.is_reviewing is False
    assert screen.viewed_ply == 3
    assert screen._board.is_reviewing is False

    # 3. Clicking a specific move cell in the move list jumps directly to that ply
    cell_1 = screen._move_cell_rect(1)  # 1... e5
    screen.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=cell_1.center)]
    )
    assert screen.is_reviewing is True
    assert screen.viewed_ply == 1
    assert screen._board._review_board.fen() == screen._game.move_history[1].fen_after
    screen.draw()

    # 4. All 4 on-screen navigation buttons (first, prev, next, last) work identically
    assert tuple(screen._review_buttons.keys()) == ("first", "prev", "next", "last")
    assert "play" not in screen._review_buttons
    # Equal widths and non-overlapping inside sidebar
    nav_rects = [b.base_rect for b in screen._review_buttons.values()]
    assert len({r.width for r in nav_rects}) == 1
    assert len({r.height for r in nav_rects}) == 1
    for i in range(len(nav_rects) - 1):
        assert nav_rects[i].right < nav_rects[i + 1].left

    screen.handle_events(
        [
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN,
                button=1,
                pos=screen._review_buttons["first"].base_rect.center,
            )
        ]
    )
    assert screen.viewed_ply == -1
    screen.handle_events(
        [
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN,
                button=1,
                pos=screen._review_buttons["next"].base_rect.center,
            )
        ]
    )
    assert screen.viewed_ply == 0
    screen.handle_events(
        [
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN,
                button=1,
                pos=screen._review_buttons["prev"].base_rect.center,
            )
        ]
    )
    assert screen.viewed_ply == -1
    screen.handle_events(
        [
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN,
                button=1,
                pos=screen._review_buttons["last"].base_rect.center,
            )
        ]
    )
    assert screen.is_reviewing is False

    # 5. Works after game ends (with popup dismissed)
    screen._resign()
    screen._show_endgame_popup = False
    screen.handle_events([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_LEFT)])
    assert screen.is_reviewing is True
    assert screen.viewed_ply == 2
    assert screen._status_text() == ""
    screen.handle_events([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)])
    assert screen.is_reviewing is False
    assert screen._status_text() != ""
    screen.draw()
    screen.close()


def test_match_clock_countdown_increment_and_flag_fall():
    """Verify pure MatchClock countdown, increment, flag-fall, pause, and GameScreen clock integration."""
    # 1. Pure MatchClock unit checks
    untimed = MatchClock(None)
    assert untimed.is_timed is False
    assert untimed.tick(10.0, "white") is None
    assert untimed.flagged_color is None

    preset_3_2 = PRESET_BY_LABEL["3 + 2"]
    assert preset_3_2 is not None
    clock = MatchClock(preset_3_2)
    assert clock.is_timed is True
    assert clock.white_seconds == 180.0
    assert clock.black_seconds == 180.0
    assert format_clock_seconds(180.0) == "3:00"

    assert clock.tick(5.0, "white") is None
    assert clock.white_seconds == 175.0
    assert clock.black_seconds == 180.0

    # White completes a move -> receives +2s increment, active switches to black
    clock.apply_increment("white")
    assert clock.white_seconds == 177.0
    assert clock.active_color == "black"

    assert clock.tick(10.0) is None
    assert clock.black_seconds == 170.0

    # Pause stops countdown
    clock.pause()
    assert clock.tick(25.0, "black") is None
    assert clock.black_seconds == 170.0
    clock.resume()

    # Flag-fall when clock reaches zero
    flagged = clock.tick(200.0, "black")
    assert flagged == "black"
    assert clock.black_seconds == 0.0
    assert clock.flagged_color == "black"
    assert clock.paused is True
    assert format_clock_seconds(0.0) == "0:00"

    # 2. GameScreen integration with timed preset vs No Timer
    pygame.init()
    surface = pygame.display.set_mode((1280, 720))
    screen = GameScreen(surface, _OPPONENT)
    screen._selected_side = "White"
    screen.select_time_control("1 + 1")
    screen._start_match()
    screen._bot_worker.stop()
    screen._bot_worker = None

    assert screen.match_clock.is_timed is True
    assert screen.match_clock.white_seconds == 60.0
    assert screen.match_clock.black_seconds == 60.0

    # Tick 4 seconds on White's turn, then play 1. e4 (+1s increment)
    screen.update(4.0)
    assert abs(screen.match_clock.white_seconds - 56.0) < 1e-6
    screen._apply_player_move(chess.E2, chess.E4, None)
    _finish_animation(screen)
    assert abs(screen.match_clock.white_seconds - 57.0) < 1e-6

    # Tick 65 seconds on Black's turn -> Black flags on time, White wins
    screen.update(65.0)
    assert screen._game.is_game_over is True
    assert screen._game.outcome.status == "timeout"
    assert screen._game.outcome.winner == "white"
    assert screen._game.outcome.termination == "Time Out"
    assert screen.match_clock.paused is True
    assert screen._show_endgame_popup is True
    screen.draw()
    screen.close()


def test_animation_mathematics():
    """Verify easing bounds/monotonicity, distance scaling, cap, progress bounds, and dt clamping."""
    for mode in ("ease_out_cubic", "ease_in_out_cubic"):
        assert ease_progress(-0.5, mode) == 0.0
        assert ease_progress(0.0, mode) == 0.0
        assert ease_progress(1.0, mode) == 1.0
        assert ease_progress(1.5, mode) == 1.0
        prev = -1.0
        for i in range(101):
            val = ease_progress(i / 100.0, mode)
            assert 0.0 <= val <= 1.0
            assert val >= prev
            prev = val

    d_short = compute_move_duration(chess.E2, chess.E3, "P")
    d_mid = compute_move_duration(chess.D1, chess.D5, "Q")
    d_long = compute_move_duration(chess.A1, chess.H8, "B")
    d_knight = compute_move_duration(chess.G1, chess.F3, "N")
    assert ANIMATION_BASE_DURATION <= d_short < d_mid <= d_long <= ANIMATION_MAX_DURATION
    assert move_distance_in_squares(chess.G1, chess.F3, "N") == ANIMATION_KNIGHT_DISTANCE
    assert d_knight < d_long

    game = ChessGame()
    board = _board(game)
    info = game.make_san("e4")
    board.animate_move(info)
    dur = board._move_anim_duration
    assert dur > MAX_ANIMATION_DT

    board.update(2.0)  # large frame hitch clamped to MAX_ANIMATION_DT
    assert board.is_animating, "Single clamped hitch must not teleport move to completion"
    assert board.animation_progress <= (MAX_ANIMATION_DT / dur) + 1e-6
    assert 0.0 < board.animation_progress < 1.0

    for _ in range(20):
        board.update(2.0)
    assert not board.is_animating
    assert board.animation_progress == 0.0


def test_animation_queue_captures_resize_and_flip():
    """Verify FIFO animation queue, capture fade, castling, en passant, resize, and flip mid-animation."""
    game = ChessGame()
    board = _board(game)
    surf = pygame.Surface((800, 720), pygame.SRCALPHA)

    m1 = game.make_san("e4")
    m2 = game.make_san("d5")
    m3 = game.make_san("exd5")
    board.animate_move(m1)
    board.animate_move(m2)
    board.animate_move(m3)

    assert board._move_anim is m1
    assert board.animation_queue_length == 2
    board.update(0.05)
    board.draw(surf)
    assert board._move_anim is m1

    # Flip and resize mid-animation must preserve progress and never crash
    prog_before = board.animation_progress
    board.set_flipped(True)
    board.resize(960, 760, 1.1)
    assert abs(board.animation_progress - prog_before) < 1e-6
    surf2 = pygame.Surface((960, 760), pygame.SRCALPHA)
    board.draw(surf2)

    seen_moves = [board._move_anim.uci]
    for _ in range(80):
        board.update(1 / 60)
        board.draw(surf2)
        if board._move_anim is not None and board._move_anim.uci != seen_moves[-1]:
            seen_moves.append(board._move_anim.uci)
    assert seen_moves == ["e2e4", "d7d5", "e4d5"]
    assert not board.is_animating

    # Capture fade-out triggers after capture lands and finishes cleanly
    game_cap = ChessGame("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
    board_cap = _board(game_cap)
    cap_info = game_cap.make_san("exd5")
    board_cap.animate_move(cap_info)
    while board_cap.is_animating:
        board_cap.update(1 / 60)
        board_cap.draw(surf)
    assert board_cap._capture_fade is not None
    steps = int(CAPTURE_FADE_DURATION / (1 / 60)) + 4
    for _ in range(steps):
        board_cap.update(1 / 60)
        board_cap.draw(surf)
    assert board_cap._capture_fade is None

    # En passant capture animation renders cleanly
    game_ep = ChessGame("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3")
    board_ep = _board(game_ep)
    ep_info = game_ep.make_san("exd6")
    assert ep_info.is_en_passant and ep_info.captured_square == chess.D5
    board_ep.animate_move(ep_info)
    for _ in range(30):
        board_ep.update(1 / 60)
        board_ep.draw(surf)
    assert not board_ep.is_animating


def test_bot_pacing_waits_for_player_animation_and_respects_engine_time():
    """Verify bot starts thinking in background, waits for player anim, applies pacing, and subtracts engine time."""
    assert get_bot_think_range("sick", True)[0] < get_bot_think_range("condition", True)[0]
    assert get_bot_think_range("focus", True)[1] <= get_bot_think_range("focus", False)[1]

    screen, worker = _game_screen("White")
    worker.last_move_source = "book"
    worker.last_compute_seconds = 0.002

    screen._apply_player_move(chess.E2, chess.E4, None)
    assert screen._board.is_animating

    # Bot search begins in background even while player animation is active
    screen.update(1 / 60)
    assert len(worker.requests) == 1
    assert screen._bot_thinking

    # Bot returns immediately (book move) while player animation still runs
    worker.results.append(chess.Move.from_uci("c7c5"))
    screen.update(1 / 60)
    assert screen._board.is_animating
    assert screen._game.uci_moves == ["e2e4"], "Bot must not start moving while player anim runs"
    assert screen._bot_thinking, "Thinking indicator must stay visible during pause"
    assert screen._bot_wait_remaining > 0.25

    # Advance until player anim finishes AND pacing pause completes -> bot glides via same pipeline
    _advance_bot_pacing(screen)
    assert screen._game.uci_moves == ["e2e4", "c7c5"]
    assert screen._board.is_animating, "Bot move must enter the same animation pipeline"
    _finish_animation(screen)
    assert not screen._board.is_animating
    screen.close()

    # Existing engine thinking time is subtracted (no double wait)
    screen2, worker2 = _game_screen("White")
    worker2.last_move_source = "style-selected"
    worker2.last_compute_seconds = 2.5

    screen2._apply_player_move(chess.E2, chess.E4, None)
    _finish_animation(screen2)
    assert len(worker2.requests) == 1
    worker2.results.append(chess.Move.from_uci("c7c5"))
    screen2.update(1 / 60)
    assert screen2._game.uci_moves == ["e2e4", "c7c5"]
    assert screen2._board.is_animating
    screen2.close()


def test_endgame_popup_waits_for_final_animation():
    """Verify checkmate popup waits until the checkmating piece finishes sliding."""
    screen, _ = _game_screen("White")
    screen._apply_player_move(chess.F2, chess.F3, None)
    _finish_animation(screen)
    screen._apply_bot_move(chess.Move.from_uci("e7e5"))
    _finish_animation(screen)
    screen._apply_player_move(chess.G2, chess.G4, None)
    _finish_animation(screen)

    screen._apply_bot_move(chess.Move.from_uci("d8h4"))
    assert screen._game.is_checkmate
    assert screen._board.is_animating
    assert screen._show_endgame_popup is False

    _finish_animation(screen)
    assert not screen._board.is_animating
    assert screen._show_endgame_popup is True
    screen.close()


def test_perf_overlay_toggle_and_stats():
    """Verify F3 performance overlay starts hidden, toggles cleanly, and computes percentiles."""
    from main import _PerfOverlay

    overlay = _PerfOverlay()
    assert overlay.visible is False
    overlay.toggle()
    assert overlay.visible is True
    for ms in (15.0, 16.0, 16.5, 17.0, 18.0, 22.0):
        overlay.record(ms)
    s = overlay.stats()
    assert s["worst"] == 22.0
    assert s["p95"] >= s["avg"] > 0.0
    assert s["fps"] > 0.0
    surf = pygame.Surface((400, 300))
    overlay.draw(surf)
    overlay.toggle()
    assert overlay.visible is False


def test_game_over_dialog_result_content():
    """Verify player-perspective headlines and subtitles for every supported outcome and fallback."""
    cases = [
        # (GameOutcome, player_color, expected_category, expected_headline, expected_subtitle)
        (GameOutcome(True, "checkmate", "white", "Checkmate", ""), chess.WHITE, "win", "You Won", "You won by checkmate"),
        (GameOutcome(True, "checkmate", "white", "Checkmate", ""), chess.BLACK, "loss", "You Lost", "Sick Ken won by checkmate"),
        (GameOutcome(True, "resignation", "black", "Resignation", ""), chess.WHITE, "loss", "You Lost", "You resigned"),
        (GameOutcome(True, "resignation", "white", "Resignation", ""), chess.WHITE, "win", "You Won", "Sick Ken resigned"),
        (GameOutcome(True, "timeout", "black", "Time Out", ""), chess.WHITE, "loss", "You Lost", "You ran out of time"),
        (GameOutcome(True, "timeout", "white", "Time Out", ""), chess.WHITE, "win", "You Won", "Sick Ken ran out of time"),
        (GameOutcome(True, "stalemate", None, "Stalemate", ""), chess.WHITE, "draw", "Draw", "Draw by stalemate"),
        (GameOutcome(True, "draw_agreed", None, "Agreement", ""), chess.WHITE, "draw", "Draw", "Draw by agreement"),
        (GameOutcome(True, "insufficient_material", None, "Insufficient Material", ""), chess.WHITE, "draw", "Draw", "Draw by insufficient material"),
        (GameOutcome(True, "threefold_repetition", None, "Threefold Repetition", ""), chess.WHITE, "draw", "Draw", "Draw by repetition"),
        (GameOutcome(True, "fivefold_repetition", None, "Fivefold Repetition", ""), chess.WHITE, "draw", "Draw", "Draw by repetition"),
        (GameOutcome(True, "fifty_moves", None, "50-Move Rule", ""), chess.WHITE, "draw", "Draw", "Draw by the 50-move rule"),
        (GameOutcome(True, "seventyfive_moves", None, "75-Move Rule", ""), chess.WHITE, "draw", "Draw", "Draw by the 75-move rule"),
        # Unknown fallbacks must never crash
        (GameOutcome(True, "mystery_reason", None, None, ""), chess.WHITE, "draw", "Draw", "Game ended in a draw"),
        (GameOutcome(True, "mystery_reason", "white", "Forfeit", ""), chess.WHITE, "win", "You Won", "You won by forfeit"),
    ]
    for outcome, p_col, exp_cat, exp_head, exp_sub in cases:
        cat, head, sub = format_endgame_dialog_text(outcome, p_col, "Sick Ken")
        assert (cat, head, sub) == (exp_cat, exp_head, exp_sub), (
            f"Mismatch for {outcome.status}: got {(cat, head, sub)}"
        )


def test_game_over_dialog_responsive_layout_and_interaction():
    """Verify Game Over dialog fits cleanly across narrow (455x414), small, and wide windows."""
    pygame.init()
    for size in ((455, 414), (360, 360), (800, 600), (1280, 720), (1920, 1080)):
        surf = pygame.display.set_mode(size)
        gs = GameScreen(surf, _OPPONENT)
        gs._bot = KenBot("Sick Ken", log_provenance=False)
        gs._bot_worker = FakeWorker()
        gs._selected_side = "White"
        gs._start_match()
        gs._resign()
        for _ in range(25):
            gs.update(1 / 60)
        gs.draw()

        screen_rect = surf.get_rect()
        r = gs._popup_rect
        assert screen_rect.contains(r), f"Card {r} overflows window {size}"

        # Close button hit area >= 40x40 and inside card
        close_r = gs._btn_popup_close.base_rect
        assert close_r.width >= DIALOG_CLOSE_SIZE and close_r.height >= DIALOG_CLOSE_SIZE
        assert r.contains(close_r), f"Close button {close_r} overflows card {r} at {size}"

        # Action buttons inside card and non-overlapping
        rem_r = gs._btn_popup_rematch.base_rect
        bot_r = gs._btn_popup_bots.base_rect
        assert r.contains(rem_r) and r.contains(bot_r), f"Buttons overflow card at {size}"
        assert not rem_r.colliderect(bot_r), f"Buttons overlap at {size}"

        # Avatars inside card, non-overlapping with each other or buttons
        av_r = gs._popup_avatar_size // 2
        pl_av = pygame.Rect(
            gs._popup_player_cx - av_r, gs._popup_avatar_cy - av_r, av_r * 2, av_r * 2
        )
        bot_av = pygame.Rect(
            gs._popup_bot_cx - av_r, gs._popup_avatar_cy - av_r, av_r * 2, av_r * 2
        )
        assert r.contains(pl_av) and r.contains(bot_av), f"Avatars overflow card at {size}"
        assert not pl_av.colliderect(bot_av), f"Avatars overlap at {size}"
        assert not pl_av.colliderect(rem_r) and not bot_av.colliderect(bot_r)
        gs.close()

    # Interaction checks at narrow 455x414: close button works, clicks don't leak, Enter/New Bot work
    surf = pygame.display.set_mode((455, 414))
    gs = GameScreen(surf, _OPPONENT)
    gs._bot = KenBot("Sick Ken", log_provenance=False)
    gs._bot_worker = FakeWorker()
    gs._selected_side = "White"
    gs._start_match()
    gs._resign()
    assert gs._show_endgame_popup is True

    # Click inside dialog body must not leak to board or close dialog
    gs.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=gs._popup_rect.center)]
    )
    assert gs._show_endgame_popup is True
    assert gs._board.selected_square is None

    # Click enlarged close button closes dialog (even at 455x414 where hamburger sits behind it)
    gs.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=gs._btn_popup_close.base_rect.center)]
    )
    assert gs._show_endgame_popup is False
    assert gs._menu.is_open is False

    # Re-open and verify Enter triggers Play Again
    gs._open_endgame_popup()
    gs.handle_events([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN)])
    assert gs._show_endgame_popup is False
    assert not gs._game.is_game_over

    # Resign again and verify New Bot navigates to opponent_select
    gs._resign()
    gs.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=gs._btn_popup_bots.base_rect.center)]
    )
    assert gs.next_screen == "opponent_select"
    gs.close()


def test_game_over_dialog_entrance_animation():
    """Verify dialog entrance starts at 0, clamps large dt, stays in [0, 1], and completes."""
    screen, _ = _game_screen("White")
    screen._resign()
    assert screen._show_endgame_popup is True
    assert screen.popup_entrance_progress == 0.0

    # Large frame hitch (2.0s) must be clamped to MAX_ANIMATION_DT
    screen.update(2.0)
    assert 0.0 < screen.popup_entrance_progress <= (MAX_ANIMATION_DT / DIALOG_ENTRANCE_DURATION) + 1e-6
    assert screen.popup_entrance_progress < 1.0
    screen.draw()

    # Repeated updates complete cleanly and never exceed 1.0
    for _ in range(15):
        screen.update(2.0)
        assert 0.0 <= screen.popup_entrance_progress <= 1.0
        screen.draw()
    assert screen.popup_entrance_progress == 1.0
    screen.close()


def test_opponent_select_screen_redesign():
    """Verify OpponentSelectScreen profiles, navigation, hover animation, and responsive layouts."""
    pygame.init()

    # 1. Preserved opponent identities, ratings, and recommended spotlight
    assert [(b["name"], b["elo"], bool(b["recommended"])) for b in _BOTS] == [
        ("Sick Ken", 1350, False),
        ("Focus Ken", 1800, True),
        ("Condition Ken", 2350, False),
    ]

    # 2. Selecting each bot sets selected_opponent and navigates to game
    for idx, expected_bot in enumerate(_BOTS):
        surf = pygame.display.set_mode((1280, 720))
        scr = OpponentSelectScreen(surf)
        assert len(scr._avatars) == 3
        assert all(av.get_width() == av.get_height() == scr._avatar_size for av in scr._avatars)

        # Hover card smoothly increases _card_hover_t
        scr.handle_events(
            [pygame.event.Event(pygame.MOUSEMOTION, pos=scr._cards[idx].center)]
        )
        for _ in range(15):
            scr.update(1 / 60.0)
        assert scr._card_hover_t[idx] > 0.5
        scr.draw()

        # Click SELECT button (aligned with current hovered card lift)
        btn_center = scr._buttons[idx].base_rect.center
        scr.handle_events(
            [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=btn_center)]
        )
        assert scr.selected_opponent is expected_bot
        assert scr.next_screen == "game"

    # 3. BACK button returns to dashboard
    surf = pygame.display.set_mode((1280, 720))
    scr = OpponentSelectScreen(surf)
    scr.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=scr._btn_back.base_rect.center)]
    )
    assert scr.next_screen == "dashboard"

    # 4. Responsive layouts: desktop, tablet, mobile
    for size, expected_mode in (((1280, 720), "desktop"), ((800, 600), "tablet"), ((455, 720), "mobile")):
        w, h = size
        surf = pygame.display.set_mode(size)
        scr = OpponentSelectScreen(surf)
        assert scr._layout_mode == expected_mode
        assert len(scr._cards) == 3
        for idx, card in enumerate(scr._cards):
            assert 0 <= card.left and card.right <= w, f"Card {idx} horizontal overflow at {size}"
            assert card.contains(scr._buttons[idx].base_rect), f"SELECT overflows card {idx} at {size}"
        # Cards must never overlap each other
        for i in range(3):
            for j in range(i + 1, 3):
                assert not scr._cards[i].colliderect(scr._cards[j]), f"Cards {i}/{j} overlap at {size}"
        if expected_mode in ("desktop", "tablet"):
            assert scr._cards[0].right < scr._cards[1].left
            assert scr._cards[1].right < scr._cards[2].left
            assert scr._btn_back.base_rect.bottom <= h
        else:
            assert scr._cards[0].bottom < scr._cards[1].top
            assert scr._cards[1].bottom < scr._cards[2].top
            assert scr._max_scroll_y > 0
            scr.handle_events([pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=-3)])
            assert scr._scroll_y > 0
        scr.update(1 / 60.0)
        scr.draw()


def test_user_chooses_promotion_piece_live_and_premove():
    """Verify live drag, premove click, and premove drag always open Q/R/B/N picker instead of auto-queening."""
    def _sq_screen_center(screen: GameScreen, sq: int) -> tuple[int, int]:
        px, py = screen._board.square_to_pixel(sq)
        half = screen._board._sq // 2
        return (
            screen._board_area.left + px + half,
            screen._board_area.top + py + half,
        )

    def _promo_screen_center(screen: GameScreen, choice: str) -> tuple[int, int]:
        rect = dict(screen._board.promotion_rects())[choice]
        return (
            screen._board_area.left + rect.centerx,
            screen._board_area.top + rect.centery,
        )

    # 1. Live drag-and-drop promotion opens picker and promotes to chosen Rook (not Queen)
    screen, _worker = _game_screen("White")
    screen._game = ChessGame("8/P6k/8/8/8/8/8/K7 w - - 0 1")
    screen._board.attach_game(screen._game, flipped=False)
    a7 = _sq_screen_center(screen, chess.A7)
    a8 = _sq_screen_center(screen, chess.A8)
    screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=a7)])
    screen.handle_events([pygame.event.Event(pygame.MOUSEMOTION, pos=a8)])
    screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=a8)])
    assert screen._board.promotion_pending is True
    assert screen._game.piece_at(chess.A8) is None  # did NOT auto-promote to queen
    r_pos = _promo_screen_center(screen, "r")
    screen.handle_events([pygame.event.Event(pygame.MOUSEMOTION, pos=r_pos)])
    assert screen._board._promotion_hover == "r"
    screen.draw()
    screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=r_pos)])
    assert screen._board.promotion_pending is False
    assert screen._game.piece_at(chess.A8) == chess.Piece(chess.ROOK, chess.WHITE)
    screen.close()

    # 2. Premove click promotion opens picker during Black's turn and executes chosen Bishop
    screen, worker = _game_screen("White")
    screen._game = ChessGame("8/P6k/8/8/8/8/8/K7 b - - 0 1")
    screen._board.attach_game(screen._game, flipped=False)
    a7 = _sq_screen_center(screen, chess.A7)
    a8 = _sq_screen_center(screen, chess.A8)
    screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=a7)])
    screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=a7)])
    screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=a8)])
    assert screen._board.promotion_pending is True
    assert screen._board.premove is None  # did NOT auto-queue queen premove
    b_pos = _promo_screen_center(screen, "b")
    screen.draw()
    screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=b_pos)])
    assert screen._board.promotion_pending is False
    assert screen._board.premove == (chess.A7, chess.A8, "b")

    # Bot plays Kh8 -> premove fires and promotes to Bishop (NOT Queen)
    worker.results.append(chess.Move.from_uci("h7h8"))
    screen._update_bot(0.016)
    screen._bot_wait_remaining = 0.0
    _advance_bot_pacing(screen)
    _finish_animation(screen)
    assert screen._game.piece_at(chess.A8) == chess.Piece(chess.BISHOP, chess.WHITE)
    screen.close()

    # 3. Premove drag promotion opens picker; if bot replies while picker is open,
    #    picker converts cleanly to live mode and user's Knight choice executes
    screen, worker = _game_screen("White")
    screen._game = ChessGame("8/P6k/8/8/8/8/8/K7 b - - 0 1")
    screen._board.attach_game(screen._game, flipped=False)
    a7 = _sq_screen_center(screen, chess.A7)
    a8 = _sq_screen_center(screen, chess.A8)
    screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=a7)])
    screen.handle_events([pygame.event.Event(pygame.MOUSEMOTION, pos=a8)])
    screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=a8)])
    assert screen._board.promotion_pending is True
    assert screen._board._promotion_is_premove is True

    # Bot plays Kh8 while promotion picker is still open
    worker.results.append(chess.Move.from_uci("h7h8"))
    screen._update_bot(0.016)
    screen._bot_wait_remaining = 0.0
    _advance_bot_pacing(screen)
    _finish_animation(screen)
    assert screen._board.promotion_pending is True
    assert screen._board._promotion_is_premove is False

    n_pos = _promo_screen_center(screen, "n")
    screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=n_pos)])
    assert screen._board.promotion_pending is False
    assert screen._game.piece_at(chess.A8) == chess.Piece(chess.KNIGHT, chess.WHITE)
    screen.close()


def test_move_quality_and_blunder_classification():
    """Verify pure classify_blunder and classify_player_move thresholds without real Stockfish."""
    # 1. Clear blunder (>= 200 cp loss)
    assert classify_blunder(50, -180) is True
    assert classify_player_move(50, -180) == "PLAYER_BLUNDER"

    # 2. Black perspective with white-POV scores
    assert classify_blunder(-40, 200, mover_color=chess.BLACK, scores_from_white=True) is True
    assert classify_blunder(-40, 20, mover_color=chess.BLACK, scores_from_white=True) is False

    # 3. Allowing forced mate that was not there before -> always blunder
    assert classify_blunder(100, -10000, mate_before=None, mate_after=-3) is True
    assert classify_player_move(100, -10000, mate_before=None, mate_after=-3) == "PLAYER_BLUNDER"

    # 4. Already-decided positions (|eval| >= 800 in same direction) are skipped
    assert classify_blunder(1100, 850) is False
    assert classify_player_move(1100, 850) is None
    assert classify_blunder(-900, -1250) is False

    # 5. Mistake (115..199 cp loss), Dubious (55..114 cp loss), Normal (< 55 cp loss)
    assert classify_blunder(40, -100) is False
    assert classify_player_move(40, -100) == "PLAYER_MISTAKE"
    assert classify_player_move(40, -35) == "PLAYER_DUBIOUS"
    assert classify_player_move(40, 10) is None

    # 6. Great move (only winning/saving move beating 2nd-best by >= 160 cp)
    assert (
        classify_player_move(
            220,
            215,
            second_best_cp=20,
            is_sacrifice=False,
            ply=14,
            legal_move_count=12,
        )
        == "PLAYER_GREAT"
    )
    # Forced single legal reply is NOT a Great move
    assert (
        classify_player_move(220, 215, second_best_cp=20, ply=14, legal_move_count=1)
        is None
    )

    # 7. Brilliant move (sacrificial best move with >= 150 cp margin over 2nd-best)
    assert (
        classify_player_move(
            260,
            255,
            second_best_cp=60,
            is_sacrifice=True,
            ply=16,
            legal_move_count=15,
        )
        == "PLAYER_BRILLIANT"
    )


def test_speech_bubble_state_machine_roll_left_audio_sync_and_limits():
    """Verify 5s hold, roll-left dismissal, audio-wait sync, priority, cooldowns, and custom lines."""
    # Verify all user-requested speech lines are present in data/speech_lines.json
    lines = load_speech_lines(force_reload=True)
    by_event = {
        ev: {ln.text for ln in get_lines_for_event(ev, "focus_ken", lines=lines)}
        for ev in (
            "PLAYER_BLUNDER",
            "PLAYER_MISTAKE",
            "PLAYER_DUBIOUS",
            "PLAYER_GREAT",
            "PLAYER_BRILLIANT",
        )
    }
    assert by_event["PLAYER_MISTAKE"] == {
        "Sayop man ka buseng!",
        "Nag pataka raman kag tira oy",
        "Bushet manang tiraha oy",
    }
    assert by_event["PLAYER_DUBIOUS"] == {
        "Ha? sure ka ana",
        "Wa ka ma bo...",
        "Ahhh mura mag sakto",
    }
    assert by_event["PLAYER_BLUNDER"] == {
        "Walang kanin Buseng!",
        "Oyy bossing kamusta kabuhay buhay",
        "Nahhh ma esmeringhoy na imong position ron",
    }
    assert by_event["PLAYER_GREAT"] == {
        "Woww pa kiss ko bi",
        "Grabe sirr ayaw ana sir",
    }
    assert by_event["PLAYER_BRILLIANT"] == {
        "OMG! unsa mana tiraha oy",
        "Briliianttttt",
        "Ahh shet shet nakita ako",
    }

    # Verify reading-time fallback calculation bounds
    assert compute_visible_duration("Hi", fixed_duration=None) == 1.8
    assert compute_visible_duration("x" * 200, fixed_duration=None) == 6.0
    assert compute_visible_duration("Any text") == BUBBLE_VISIBLE_DURATION == 5.0

    # 1. Audio sync + 5s visible hold + roll-left dismissal + clamped dt
    audio_state = {"playing": True, "stopped": 0}
    ctrl = SpeechBubbleController(
        "focus_ken",
        lines=lines,
        reduced_motion=False,
        is_audio_playing=lambda: audio_state["playing"],
        play_audio=lambda _line, _bot: True,
        stop_audio=lambda: audio_state.__setitem__("stopped", audio_state["stopped"] + 1),
    )
    fired = ctrl.trigger_event("PLAYER_BLUNDER", move_ply=5, player_move_number=3)
    assert fired is not None
    assert ctrl.phase == BubblePhase.APPEARING

    # Large frame hitch (dt = 2.0) is clamped and must NOT teleport past APPEARING
    ctrl.update(2.0)
    assert ctrl.phase == BubblePhase.APPEARING

    # Finish appearing (~0.25s)
    for _ in range(10):
        ctrl.update(1 / 30.0)
    assert ctrl.phase == BubblePhase.VISIBLE

    # Advance 5.5s while audio is STILL playing -> bubble MUST NOT slide away yet
    for _ in range(165):
        ctrl.update(1 / 30.0)
    assert ctrl.phase == BubblePhase.VISIBLE

    # Audio ends -> stays for BUBBLE_AUDIO_TAIL_DELAY (0.35s), then enters roll-left DISMISSING
    audio_state["playing"] = False
    for _ in range(8):
        ctrl.update(1 / 30.0)
    assert ctrl.phase == BubblePhase.VISIBLE
    for _ in range(6):
        ctrl.update(1 / 30.0)
    assert ctrl.phase == BubblePhase.DISMISSING
    _ap, _tx, dismiss_t = ctrl.animation_values()
    assert 0.0 <= dismiss_t < 1.0

    # Complete roll-left dismissal (~0.30s) -> HIDDEN
    for _ in range(15):
        ctrl.update(1 / 30.0)
    assert ctrl.phase == BubblePhase.HIDDEN
    assert ctrl.is_visible is False

    # 2. Same move ply cannot trigger twice; blunder 6-move spacing & 3-per-game cap enforced
    assert ctrl.trigger_event("PLAYER_BLUNDER", move_ply=5, player_move_number=3) is None
    assert ctrl.trigger_event("PLAYER_BLUNDER", move_ply=9, player_move_number=5) is None  # < 6 moves later
    assert ctrl.trigger_event("PLAYER_BLUNDER", move_ply=17, player_move_number=9) is not None  # #2
    ctrl.dismiss_immediately()
    assert ctrl.trigger_event("PLAYER_BLUNDER", move_ply=29, player_move_number=15) is not None  # #3
    ctrl.dismiss_immediately()
    assert ctrl.blunder_count == BLUNDER_MAX_PER_GAME == 3
    assert ctrl.trigger_event("PLAYER_BLUNDER", move_ply=45, player_move_number=23) is None  # capped at 3

    # 3. Priority replacement: higher priority preempts active lower priority & stops its audio
    ctrl.reset_for_match()
    audio_state["playing"] = False
    assert ctrl.trigger_event("PLAYER_DUBIOUS", move_ply=3, player_move_number=2) is not None
    for _ in range(10):
        ctrl.update(1 / 30.0)
    assert ctrl.phase == BubblePhase.VISIBLE
    # Lower priority while busy is dropped
    assert ctrl.trigger_event("CASTLE", move_ply=4, player_move_number=2) is None
    # Higher priority (PLAYER_BLUNDER) preempts quickly and stops audio
    prev_stops = audio_state["stopped"]
    preempted = ctrl.trigger_event("PLAYER_BLUNDER", move_ply=7, player_move_number=4)
    assert preempted is not None
    assert audio_state["stopped"] > prev_stops
    assert ctrl.phase == BubblePhase.DISMISSING
    for _ in range(10):
        ctrl.update(1 / 30.0)
    assert ctrl.current_line is not None and ctrl.current_line.event == "PLAYER_BLUNDER"


def test_game_screen_blunder_reaction_roll_dismiss_and_cleanup():
    """Verify GameScreen triggers blunder reaction after slide, rolls left after 5s, and cleans up."""
    screen, worker = _game_screen("White")
    eval_queue: list[PlayerMoveEvaluation] = []
    worker.poll_player_eval = lambda: eval_queue.pop(0) if eval_queue else None

    # Play a human move, then inject mocked blunder evaluation from background worker
    screen._apply_player_move(chess.E2, chess.E4, None)
    eval_queue.append(
        PlayerMoveEvaluation(
            generation=screen._match_generation,
            move_ply=1,
            player_move_number=1,
            event="PLAYER_BLUNDER",
            cp_loss=320,
        )
    )
    # While player's piece is still sliding, reaction waits
    assert screen._board.is_animating is True
    screen._poll_player_eval_results()
    assert screen._speech.is_visible is False

    # Once animation finishes, blunder reaction fires with one of the 3 authentic blunder lines
    _finish_animation(screen)
    assert screen._speech.is_visible is True
    assert screen._speech.text in {
        "Walang kanin Buseng!",
        "Oyy bossing kamusta kabuhay buhay",
        "Nahhh ma esmeringhoy na imong position ron",
    }
    # Stop real mixer voice playback so simulated 60 FPS frames don't wait for wall-clock audio
    screen._sound_manager.stop_voice()
    screen.draw()

    # After 5+ seconds of frames, bubble rolls left (DISMISSING) and disappears (HIDDEN)
    saw_dismissing = False
    for _ in range(360):
        screen.update(1 / 60.0)
        if screen._speech.phase == BubblePhase.DISMISSING:
            saw_dismissing = True
            screen.draw()
        if screen._speech.phase == BubblePhase.HIDDEN:
            break
    assert saw_dismissing is True
    assert screen._speech.phase == BubblePhase.HIDDEN
    screen.draw()

    # Stale eval arriving AFTER bot already replied is ignored cleanly
    screen._apply_bot_move(chess.Move.from_uci("e7e5"))
    _finish_animation(screen)
    eval_queue.append(
        PlayerMoveEvaluation(
            generation=screen._match_generation,
            move_ply=1,  # stale: game is now at ply 2
            player_move_number=1,
            event="PLAYER_MISTAKE",
            cp_loss=150,
        )
    )
    screen._poll_player_eval_results()
    assert screen._speech.is_visible is False

    # Cleanup: resign, restart, and close dismiss any active bubble immediately
    screen._speech.trigger_event("PLAYER_GREAT", move_ply=99, bypass_cooldown=True)
    assert screen._speech.is_visible is True
    screen._resign()
    assert screen._speech.is_visible is False

    screen._begin_new_game()
    screen._speech.trigger_event("PLAYER_BRILLIANT", move_ply=101, bypass_cooldown=True)
    assert screen._speech.is_visible is True
    screen._begin_new_game()
    assert screen._speech.is_visible is False

    screen._speech.trigger_event("PLAYER_MISTAKE", move_ply=102, bypass_cooldown=True)
    assert screen._speech.is_visible is True
    screen.close()
    assert screen._speech.is_visible is False


def test_board_annotations_arrows_squares_colors_and_toggling() -> None:
    """Verify right-click square highlights, arrows, colors, toggling, flipping, and resizing."""
    from ui.animated_board import (
        ANNOTATION_COLORS,
        resolve_annotation_color,
    )

    # Modifier-to-color mapping
    assert resolve_annotation_color(0) == "red"
    assert resolve_annotation_color(pygame.KMOD_SHIFT) == "green"
    assert resolve_annotation_color(pygame.KMOD_CTRL) == "blue"
    assert resolve_annotation_color(pygame.KMOD_ALT) == "yellow"
    assert set(ANNOTATION_COLORS.keys()) == {"green", "red", "blue", "yellow"}

    game = ChessGame()
    board = AnimatedBoard(800, 720, 1.0)
    board.attach_game(game, flipped=False)
    surf = pygame.Surface((800, 720))

    def sq_center(sq: int) -> tuple[int, int]:
        cx, cy = board._square_center(sq)
        return int(round(cx)), int(round(cy))

    # 1. Right-click single square highlights it; multiple squares coexist
    ex, ey = sq_center(chess.E4)
    assert board.begin_annotation_drag(ex, ey, color="green") is True
    assert board.is_annotating is True
    assert board.annotation_preview is None  # same square = no arrow preview
    assert board.end_annotation_drag(ex, ey) == "square"
    assert board.square_annotations == {chess.E4: "green"}
    assert board.has_annotations is True

    dx, dy = sq_center(chess.D5)
    assert board.begin_annotation_drag(dx, dy, color="red") is True
    assert board.end_annotation_drag(dx, dy) == "square"
    assert board.square_annotations == {chess.E4: "green", chess.D5: "red"}

    # Repeating with a different color updates color; same color toggles off
    assert board.begin_annotation_drag(ex, ey, color="blue") is True
    assert board.end_annotation_drag(ex, ey) == "square"
    assert board.square_annotations[chess.E4] == "blue"
    assert board.begin_annotation_drag(ex, ey, color="blue") is True
    assert board.end_annotation_drag(ex, ey) == "square"
    assert chess.E4 not in board.square_annotations
    assert board.square_annotations == {chess.D5: "red"}

    # 2. Right-click drag creates preview arrow and commits arrow on release
    e2x, e2y = sq_center(chess.E2)
    e4x, e4y = sq_center(chess.E4)
    assert board.begin_annotation_drag(e2x, e2y, color="green") is True
    board.update_annotation_drag(e4x, e4y)
    assert board.annotation_preview == (chess.E2, chess.E4, "green")
    board.draw(surf)  # preview renders cleanly
    assert board.end_annotation_drag(e4x, e4y) == "arrow"
    assert board.arrow_annotations == {(chess.E2, chess.E4): "green"}
    assert board.annotation_preview is None

    # Multiple simultaneous arrows (knight jump + corner-to-corner + edge adjacent)
    for src_sq, dst_sq, col in (
        (chess.G1, chess.F3, "red"),
        (chess.A1, chess.H8, "blue"),
        (chess.H8, chess.G8, "yellow"),
    ):
        sx, sy = sq_center(src_sq)
        tx, ty = sq_center(dst_sq)
        assert board.begin_annotation_drag(sx, sy, color=col) is True
        board.update_annotation_drag(tx, ty)
        assert board.end_annotation_drag(tx, ty) == "arrow"
    assert len(board.arrow_annotations) == 4
    assert board.square_annotations == {chess.D5: "red"}  # existing annotations preserved

    # Different color updates existing arrow; same color toggles it off
    assert board.toggle_arrow_annotation(chess.E2, chess.E4, "yellow") is True
    assert board.arrow_annotations[(chess.E2, chess.E4)] == "yellow"
    assert board.toggle_arrow_annotation(chess.E2, chess.E4, "yellow") is False
    assert (chess.E2, chess.E4) not in board.arrow_annotations
    assert len(board.arrow_annotations) == 3

    # Release outside board cancels cleanly without creating any annotation
    assert board.begin_annotation_drag(e2x, e2y, color="green") is True
    board.update_annotation_drag(-10, -10)
    assert board.annotation_preview is None
    assert board.end_annotation_drag(-10, -10) == "cancelled"
    assert len(board.arrow_annotations) == 3
    assert chess.E2 not in board.square_annotations

    # Click outside grid returns False and does not start drag
    assert board.begin_annotation_drag(0, 0, color="green") is False
    assert board.is_annotating is False

    # 3. Flipped orientation & window resizes preserve logical squares and render cleanly
    board.draw(surf)
    board.set_flipped(True)
    assert board._annot_arrows_dirty is True
    # Drawing e2 -> e4 when flipped still resolves to logical (E2, E4)
    fe2x, fe2y = sq_center(chess.E2)
    fe4x, fe4y = sq_center(chess.E4)
    assert (fe2x, fe2y) != (e2x, e2y)  # screen coordinates truly flipped
    assert board.begin_annotation_drag(fe2x, fe2y, color="green") is True
    board.update_annotation_drag(fe4x, fe4y)
    assert board.end_annotation_drag(fe4x, fe4y) == "arrow"
    assert board.arrow_annotations[(chess.E2, chess.E4)] == "green"
    board.draw(surf)

    for w, h, sc in ((640, 480, 0.7), (1024, 768, 1.0), (1440, 900, 1.25)):
        board.resize(w, h, sc)
        s_tmp = pygame.Surface((w, h))
        board.draw(s_tmp)
        assert board._annot_arrows_dirty is False

    # Game position was never altered by any annotation
    assert game.board.fen() == chess.STARTING_FEN

    # Clear all annotations
    assert board.clear_annotations() is True
    assert board.has_annotations is False
    assert board.square_annotations == {}
    assert board.arrow_annotations == {}


def test_board_annotations_input_safety_esc_review_and_lifecycle() -> None:
    """Verify full GameScreen right-click input safety, modifiers, ESC, review, and lifecycle."""
    from unittest.mock import patch

    screen, _ = _game_screen("White")

    def sq_pos(sq: int) -> tuple[int, int]:
        cx, cy = screen._board._square_center(sq)
        return int(round(cx)) + screen._board_area.left, int(round(cy)) + screen._board_area.top

    def rmb_click(sq: int, mods: int = 0) -> None:
        pos = sq_pos(sq)
        with patch("pygame.key.get_mods", return_value=mods):
            screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=pos)])
            screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONUP, button=3, pos=pos)])

    def rmb_drag(src_sq: int, dst_sq: int, mods: int = 0) -> None:
        p1 = sq_pos(src_sq)
        p2 = sq_pos(dst_sq)
        with patch("pygame.key.get_mods", return_value=mods):
            screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=p1)])
            screen.handle_events([pygame.event.Event(pygame.MOUSEMOTION, pos=p2, rel=(0, 0), buttons=(0, 0, 1))])
            screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONUP, button=3, pos=p2)])

    start_fen = screen._game.board.fen()

    # Right-click arrow & square highlight with modifiers (green, red, blue, yellow)
    rmb_drag(chess.E2, chess.E4, mods=0)
    rmb_click(chess.F7, mods=pygame.KMOD_SHIFT)
    rmb_drag(chess.G1, chess.F3, mods=pygame.KMOD_CTRL)
    rmb_click(chess.D4, mods=pygame.KMOD_ALT)

    assert screen._board.arrow_annotations == {
        (chess.E2, chess.E4): "red",
        (chess.G1, chess.F3): "blue",
    }
    assert screen._board.square_annotations == {
        chess.F7: "green",
        chess.D4: "yellow",
    }
    # Right-click never moves or selects pieces
    assert screen._game.board.fen() == start_fen
    assert screen._board.selected_square is None

    # Right-clicking sidebar (clocks/buttons/panel) creates NO annotations
    sidebar_pt = (screen._sidebar_rect.centerx, screen._sidebar_rect.centery)
    screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=sidebar_pt)])
    screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONUP, button=3, pos=sidebar_pt)])
    assert len(screen._board.square_annotations) == 2
    assert len(screen._board.arrow_annotations) == 2

    # Accidental left-click during active right-click drag does NOT select or move a piece
    e2_pos = sq_pos(chess.E2)
    e4_pos = sq_pos(chess.E4)
    screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=e2_pos)])
    assert screen._board.is_annotating is True
    screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=e2_pos)])
    assert screen._board.selected_square is None
    assert screen._board.is_annotating is False
    assert screen._game.board.fen() == start_fen

    # A left-click on the board selects pieces AND clears annotations (Chess.com style)
    screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=e2_pos)])
    screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=e2_pos)])
    assert screen._board.selected_square == chess.E2
    assert screen._board.has_annotations is False
    # Re-annotate, then a played move clears them as well
    rmb_click(chess.F7, mods=pygame.KMOD_SHIFT)
    assert screen._board.has_annotations is True
    screen._board.clear_selection()
    screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=e2_pos)])
    screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=e2_pos)])
    screen._board.toggle_arrow_annotation(chess.G1, chess.F3, "blue")
    screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=e4_pos)])
    screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=e4_pos)])
    _finish_animation(screen)
    assert screen._game.san_moves == ["e4"]
    assert screen._board.has_annotations is False
    # Annotations drawn while waiting are wiped when a move lands (e.g. bot reply)
    rmb_click(chess.C5, mods=0)
    assert screen._board.has_annotations is True
    screen._sync_move_state(auto_scroll=True)
    assert screen._board.has_annotations is False

    # Annotations work and draw cleanly during move review mode
    screen.set_review_ply(-1, play_sound=False)
    assert screen.is_reviewing is True
    rmb_click(chess.C5, mods=0)
    assert screen._board.square_annotations[chess.C5] == "red"
    screen.draw()

    # ESC priority: first exits review, next clears annotations, then stops capturing ESC
    assert screen.captures_escape() is True
    screen.handle_events([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)])
    assert screen.is_reviewing is False
    assert screen._board.has_annotations is True
    assert screen.captures_escape() is True

    screen.handle_events([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)])
    assert screen._board.has_annotations is False
    assert screen.captures_escape() is False

    # Promotion safety: right-click while promotion overlay is open cancels promotion cleanly
    screen._invalidate_pending_search()
    promo_game = ChessGame(fen="4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    screen._game = promo_game
    screen._board.attach_game(promo_game, flipped=False)
    a7_pos = sq_pos(chess.A7)
    a8_pos = sq_pos(chess.A8)
    screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=a7_pos)])
    screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=a7_pos)])
    screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=a8_pos)])
    screen.handle_events([pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=a8_pos)])
    assert screen._board.promotion_pending is True
    rmb_click(chess.D4)
    assert screen._board.promotion_pending is False
    assert screen._board.has_annotations is False

    # Game-over safety: popup blocks right-click; closing popup allows post-game annotations
    screen._resign()
    assert screen._show_endgame_popup is True
    rmb_click(chess.E4)
    assert screen._board.has_annotations is False
    screen.handle_events([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)])
    assert screen._show_endgame_popup is False
    rmb_drag(chess.A7, chess.A8)
    assert screen._board.arrow_annotations == {(chess.A7, chess.A8): "red"}

    # Starting a new game clears annotations
    screen._begin_new_game()
    assert screen._board.has_annotations is False

    # Exiting game screen clears annotations
    rmb_click(chess.E4)
    assert screen._board.has_annotations is True
    screen.close()
    assert screen._board.has_annotations is False


def test_board_annotations_render_performance_and_visual_sanity() -> None:
    """Verify annotations visibly render inside the board, stay clipped, and run well under 60 FPS budget."""
    import time

    game = ChessGame()
    board = AnimatedBoard(850, 720, 1.0)
    board.attach_game(game, flipped=False)

    base_surf = pygame.Surface((850, 720))
    base_surf.fill((38, 36, 33))
    board.draw(base_surf)

    # Add 4 square highlights + 6 varied arrows + active preview arrow
    board.toggle_square_annotation(chess.E4, "green")
    board.toggle_square_annotation(chess.D5, "red")
    board.toggle_square_annotation(chess.C3, "blue")
    board.toggle_square_annotation(chess.F6, "yellow")
    for src, dst, col in (
        (chess.E2, chess.E4, "green"),
        (chess.G1, chess.F3, "red"),
        (chess.F1, chess.C4, "blue"),
        (chess.A1, chess.H8, "yellow"),
        (chess.A1, chess.A2, "green"),
        (chess.H8, chess.G8, "red"),
    ):
        board.toggle_arrow_annotation(src, dst, col)

    cx1, cy1 = board._square_center(chess.D2)
    cx2, cy2 = board._square_center(chess.D4)
    board.begin_annotation_drag(int(cx1), int(cy1), color="blue")
    board.update_annotation_drag(int(cx2), int(cy2))

    annot_surf = pygame.Surface((850, 720))
    annot_surf.fill((38, 36, 33))
    board.draw(annot_surf)

    # Pixels on highlighted square e4 and arrow path visibly differ from unannotated board
    e4_px = board._square_center(chess.E4)
    assert annot_surf.get_at((int(e4_px[0]), int(e4_px[1]))) != base_surf.get_at(
        (int(e4_px[0]), int(e4_px[1]))
    )
    # Pixels strictly outside board_rect must remain untouched (no arrow bleed outside board)
    outer_rect = board.board_rect
    assert annot_surf.get_at((max(0, outer_rect.left - 4), outer_rect.centery)) == (38, 36, 33, 255)
    assert annot_surf.get_at((min(849, outer_rect.right + 4), outer_rect.centery)) == (38, 36, 33, 255)

    # Measure 120 steady-state frames (cached surfaces should avoid per-frame arrow rebuilds)
    t0 = time.perf_counter()
    for _ in range(120):
        board.draw(annot_surf)
        assert board._annot_arrows_dirty is False
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 120.0
    assert avg_ms < 8.0, f"Board draw with annotations too slow: {avg_ms:.2f} ms/frame"


def test_multiple_premoves_multi_piece_single_piece_and_illegal_clear():
    """Verify multi-premove chains (multiple pieces & single-piece chains), cap, illegal clear, specials, and eval tagging."""
    pygame.init()

    def _drag_sq(scr: GameScreen, from_sq: int, to_sq: int) -> None:
        fx, fy = scr._board._square_center(from_sq)
        tx, ty = scr._board._square_center(to_sq)
        start = (int(fx) + scr._board_area.left, int(fy) + scr._board_area.top)
        mid = ((start[0] + int(tx) + scr._board_area.left) // 2, (start[1] + int(ty) + scr._board_area.top) // 2)
        end = (int(tx) + scr._board_area.left, int(ty) + scr._board_area.top)
        scr.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=start)])
        scr.handle_events([pygame.event.Event(pygame.MOUSEMOTION, pos=mid, rel=(10, 0), buttons=(1, 0, 0))])
        scr.handle_events([pygame.event.Event(pygame.MOUSEMOTION, pos=end, rel=(10, 0), buttons=(1, 0, 0))])
        scr.handle_events([pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=end)])

    def _click_sq(scr: GameScreen, sq: int, button: int = 1) -> None:
        cx, cy = scr._board._square_center(sq)
        pos = (int(cx) + scr._board_area.left, int(cy) + scr._board_area.top)
        scr.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=button, pos=pos)])
        scr.handle_events([pygame.event.Event(pygame.MOUSEBUTTONUP, button=button, pos=pos)])

    # 1. Bullet multi-piece drag sequence: e4 live, then queue Nf3 -> c3 -> g3 -> Bg2 (4 premoves)
    screen, worker = _game_screen("White")
    screen._selected_time_control = "1 min"
    screen._begin_new_game()
    assert screen._clock.is_timed

    _drag_sq(screen, chess.E2, chess.E4)
    assert screen._game.san_moves == ["e4"]
    assert screen._game.turn_color == chess.BLACK

    _drag_sq(screen, chess.G1, chess.F3)
    _drag_sq(screen, chess.C2, chess.C3)
    _drag_sq(screen, chess.G2, chess.G3)
    _drag_sq(screen, chess.F1, chess.G2)
    assert screen._board.premove_queue == (
        (chess.G1, chess.F3, None),
        (chess.C2, chess.C3, None),
        (chess.G2, chess.G3, None),
        (chess.F1, chess.G2, None),
    )
    assert screen._board.premove_count == 4
    screen.draw()  # renders clean coral-red square highlights (no arrows/numbers)

    # Execute all 4 premoves automatically as Black plays 4 benign replies
    for bot_uci in ("e7e6", "d7d6", "b8c6", "g8f6"):
        screen._apply_bot_move(chess.Move.from_uci(bot_uci))
        _finish_animation(screen)
        screen.update(1 / 60.0)
        _finish_animation(screen)
    assert screen._board.premove_count == 0
    assert screen._game.san_moves == ["e4", "e6", "Nf3", "d6", "c3", "Nc6", "g3", "Nf6", "Bg2"]
    # Verify last premoved move generated properly tagged eval context (move_uci + board_before_fen)
    assert screen._pending_player_eval_ctx is None or screen._pending_player_eval_ctx.get("move_uci") == "f1g2"
    screen.close()

    # 2. Single-piece multi-step drag chain (g1->f3, f3->e5, e5->d7) + MAX_PREMOVE_QUEUE cap (5)
    screen2, _ = _game_screen("White")
    screen2._apply_player_move(chess.E2, chess.E4, None)
    _finish_animation(screen2)

    _drag_sq(screen2, chess.G1, chess.F3)  # #1: Knight g1->f3
    # Cannot move g1 again because virtual board moved Knight off g1!
    _click_sq(screen2, chess.G1)
    assert screen2._board.premove_selected is None
    assert screen2._board.premove_count == 0  # clicking empty virtual square clears queue

    # Re-queue 5 moves (including chaining the same Knight g1->f3->e5->d7)
    _drag_sq(screen2, chess.G1, chess.F3)  # #1
    _drag_sq(screen2, chess.F3, chess.E5)  # #2 (same knight from virtual square f3!)
    _drag_sq(screen2, chess.E5, chess.C6)  # #3 (same knight from virtual square e5!)
    _drag_sq(screen2, chess.D2, chess.D4)  # #4
    _drag_sq(screen2, chess.C1, chess.F4)  # #5
    assert screen2._board.premove_count == MAX_PREMOVE_QUEUE

    # Attempting to add a 6th premove must NOT exceed MAX_PREMOVE_QUEUE or wipe existing 5
    _drag_sq(screen2, chess.A2, chess.A3)
    assert screen2._board.premove_count == MAX_PREMOVE_QUEUE
    screen2.draw()

    # Execute first two knight hops (Nf3, Ne5) after Black plays a6, b6
    screen2._apply_bot_move(chess.Move.from_uci("a7a6"))
    _finish_animation(screen2)
    screen2.update(1 / 60.0)
    _finish_animation(screen2)
    assert screen2._game.san_moves[-1] == "Nf3"
    assert screen2._board.premove_count == 4

    screen2._apply_bot_move(chess.Move.from_uci("b7b6"))
    _finish_animation(screen2)
    screen2.update(1 / 60.0)
    _finish_animation(screen2)
    assert screen2._game.san_moves[-1] == "Ne5"
    assert screen2._board.premove_count == 3

    # Now Black plays d6 and captures/attacks — let Black play f6? Better: Black checks or blocks!
    # Queue test for ILLEGAL move clearing the ENTIRE remaining queue + cancel flash:
    # Here premove #3 is e5->c6; Black plays d7d6 (legal for Ne5->c6), wait let Black play Bb7?
    # To make e5->c6 ILLEGAL, have Black give check or capture e5! Actually Black has pawn on f7:
    # Black plays d7d6 (not blocking c6). Let's force check or capture via a fresh board below.
    screen2.close()

    # 3. Illegal sequence clears ENTIRE queue & triggers cancel flash (king in check / blocked own pawn)
    screen3, _ = _game_screen("White")
    screen3._apply_player_move(chess.F2, chess.F3, None)
    _finish_animation(screen3)
    # Queue 3 premoves: a2->a3, b2->b3, c2->c3
    _drag_sq(screen3, chess.A2, chess.A3)
    _drag_sq(screen3, chess.B2, chess.B3)
    _drag_sq(screen3, chess.C2, chess.C3)
    assert screen3._board.premove_count == 3

    # Black plays e6 -> a3 executes legally, 2 remain
    screen3._apply_bot_move(chess.Move.from_uci("e7e6"))
    _finish_animation(screen3)
    screen3.update(1 / 60.0)
    _finish_animation(screen3)
    assert screen3._game.san_moves == ["f3", "e6", "a3"]
    assert screen3._board.premove_count == 2

    # Black plays Qh4+ (CHECK!) -> b3 is ILLEGAL -> ENTIRE remaining queue (b3 AND c3) must clear!
    screen3._apply_bot_move(chess.Move.from_uci("d8h4"))
    for _ in range(40):
        if not screen3._board.is_animating:
            break
        screen3.update(1 / 60.0)
    assert screen3._board.premove_count == 0
    assert screen3._game.san_moves == ["f3", "e6", "a3", "Qh4+"]
    assert screen3._game.turn_color == chess.WHITE
    assert len(screen3._board._premove_cancel_squares) >= 2  # visual cancel cue active
    screen3.draw()
    # Advance cancel flash duration -> clears cleanly
    for _ in range(25):
        screen3._board.update(1 / 60.0)
    assert screen3._board._premove_cancel_squares == []
    screen3.close()

    # 4. Special moves: Castling + Castled-Rook chain, Chained Promotion picker, En Passant
    # 4a. Castling O-O then Re1 on virtual board
    castle_game = ChessGame("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1")
    vboard = build_virtual_premove_board(
        castle_game.board,
        [(chess.E1, chess.G1, None)],
        chess.WHITE,
    )
    assert vboard.piece_at(chess.G1) == chess.Piece(chess.KING, chess.WHITE)
    assert vboard.piece_at(chess.F1) == chess.Piece(chess.ROOK, chess.WHITE)
    assert chess.E1 in premove_targets_from(vboard, chess.F1, chess.WHITE)
    assert not vboard.has_castling_rights(chess.WHITE)

    # 4b. Chained pawn promotion: e6->e7 (#1), then e7->e8 opens picker -> pick Knight ('n')
    screen4, _ = _game_screen("White")
    screen4._game = ChessGame("7k/8/4P3/8/8/8/8/4K3 b - - 0 1")
    screen4._board.attach_game(screen4._game, flipped=False)
    _drag_sq(screen4, chess.E6, chess.E7)
    assert screen4._board.premove_queue == ((chess.E6, chess.E7, None),)
    _drag_sq(screen4, chess.E7, chess.E8)
    assert screen4._board.promotion_pending is True
    assert screen4._board._promotion_is_premove is True
    # Click Knight tile on promotion overlay
    knight_rect = dict(screen4._board.promotion_rects())["n"]
    kpos = (knight_rect.centerx + screen4._board_area.left, knight_rect.centery + screen4._board_area.top)
    screen4.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=kpos)])
    screen4.handle_events([pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=kpos)])
    assert screen4._board.promotion_pending is False
    assert screen4._board.premove_queue == (
        (chess.E6, chess.E7, None),
        (chess.E7, chess.E8, "n"),
    )
    screen4._apply_bot_move(chess.Move.from_uci("h8g8"))
    _finish_animation(screen4)
    screen4.update(1 / 60.0)
    _finish_animation(screen4)
    screen4._apply_bot_move(chess.Move.from_uci("g8f8"))
    _finish_animation(screen4)
    screen4.update(1 / 60.0)
    _finish_animation(screen4)
    assert screen4._game.board.piece_at(chess.E8) == chess.Piece(chess.KNIGHT, chess.WHITE)
    screen4.close()

    # 4c. En passant premove execution
    screen5, _ = _game_screen("White")
    screen5._game = ChessGame("4k3/3p4/8/4P3/8/8/8/4K3 b - - 0 1")
    screen5._board.attach_game(screen5._game, flipped=False)
    _drag_sq(screen5, chess.E5, chess.D6)
    assert screen5._board.premove_queue == ((chess.E5, chess.D6, None),)
    screen5._apply_bot_move(chess.Move.from_uci("d7d5"))
    _finish_animation(screen5)
    screen5.update(1 / 60.0)
    _finish_animation(screen5)
    assert screen5._game.board.piece_at(chess.D6) == chess.Piece(chess.PAWN, chess.WHITE)
    assert screen5._game.board.piece_at(chess.D5) is None
    screen5.close()

    # 5. All cancel triggers: right-click (first clears queue, second annotates), Esc, flip, disable toggle, resign
    screen6, _ = _game_screen("White")
    screen6._apply_player_move(chess.E2, chess.E4, None)
    _finish_animation(screen6)
    _drag_sq(screen6, chess.G1, chess.F3)
    _drag_sq(screen6, chess.F1, chess.C4)
    assert screen6._board.premove_count == 2

    # First right-click clears entire queue WITHOUT adding a square annotation
    _click_sq(screen6, chess.D4, button=3)
    assert screen6._board.premove_count == 0
    assert not screen6._board.has_annotations

    # Second right-click (queue now empty) adds square annotation normally
    _click_sq(screen6, chess.D4, button=3)
    assert chess.D4 in screen6._board.square_annotations

    # Board flip clears queue
    _drag_sq(screen6, chess.G1, chess.F3)
    _drag_sq(screen6, chess.C2, chess.C3)
    assert screen6._board.premove_count == 2
    screen6._board.set_flipped(True)
    assert screen6._board.premove_count == 0
    screen6._board.set_flipped(False)

    # Turning premove setting OFF clears queue
    _drag_sq(screen6, chess.G1, chess.F3)
    _drag_sq(screen6, chess.C2, chess.C3)
    assert screen6._board.premove_count == 2
    screen6.set_premove_enabled(False)
    assert screen6._board.premove_count == 0
    screen6.set_premove_enabled(True)

    # Eval matching rejects mismatched move_uci / board_before_fen
    bad_eval = PlayerMoveEvaluation(
        generation=screen6._match_generation,
        move_ply=len(screen6._game.move_history),
        player_move_number=screen6._player_move_count,
        event="PLAYER_BLUNDER",
        cp_loss=300,
        move_uci="d2d4",  # actual move was e2e4!
        board_before_fen=chess.STARTING_FEN,
    )
    assert screen6._eval_matches_current_move(bad_eval) is False
    good_eval = PlayerMoveEvaluation(
        generation=screen6._match_generation,
        move_ply=len(screen6._game.move_history),
        player_move_number=screen6._player_move_count,
        event="PLAYER_BLUNDER",
        cp_loss=300,
        move_uci="e2e4",
        board_before_fen=chess.STARTING_FEN,
    )
    assert screen6._eval_matches_current_move(good_eval) is True

    # Resign clears queue
    _drag_sq(screen6, chess.G1, chess.F3)
    assert screen6._board.premove_count == 1
    screen6._resign()
    assert screen6._board.premove_count == 0
    screen6.close()


def test_chess_game_cached_status_stays_accurate():
    """Verify fingerprint-cached is_game_over / outcome stays exact across all mutations."""
    g = ChessGame()
    assert g.is_game_over is False
    assert g.outcome.status == "ongoing"
    # Fool's mate
    for uci in ("f2f3", "e7e5", "g2g4", "d8h4"):
        assert g.make_uci(uci) is not None
    assert g.is_game_over is True
    assert g.outcome.status == "checkmate"
    # Undo restores ongoing
    g.undo_move()
    assert g.is_game_over is False
    assert g.outcome.status == "ongoing"
    # Direct underlying board push invalidates fingerprint too
    g.board.push(chess.Move.from_uci("d8h4"))
    assert g.is_game_over is True
    g.board.pop()
    assert g.is_game_over is False
    # Resign / reset
    g.resign("white")
    assert g.is_game_over is True
    g.reset()
    assert g.is_game_over is False


def test_deferred_setup_greeting_and_smooth_transitions():
    """Verify deferred setup greeting waits until transition completes (never plays during init)."""
    pygame.init()
    surf = pygame.display.set_mode((1280, 720))

    played_voices: list[tuple[str, str]] = []

    class RecordingSound(SoundManager):
        def __init__(self) -> None:
            super().__init__(volume=0.0)

        def play_voice(self, bot_id: str, line_id: str, explicit_audio: str | None = None) -> bool:
            played_voices.append((bot_id, line_id))
            return True

    sm = RecordingSound()
    gs = GameScreen(surf, _OPPONENT, sound_manager=sm, defer_greeting=True)
    # Must NOT have fired greeting voice or bubble during __init__
    assert played_voices == []
    assert gs._speech.is_visible is False
    # Board, time control, and color buttons are ready & rendered BEFORE voice plays
    gs.update(1 / 60.0)
    gs.draw()
    assert played_voices == []
    assert gs._speech.is_visible is False

    # Once transition finishes, greeting bubble & voice start together in sync
    gs.on_transition_complete()
    assert played_voices == [("sick_ken", "greeting")]
    assert gs._speech.is_visible is True
    # Calling on_transition_complete again is a safe no-op (never replays)
    gs.on_transition_complete()
    assert len(played_voices) == 1

    # Hamburger menu animates smoothly open & closed
    gs._menu.toggle()
    assert gs._menu.is_open is True
    gs._menu.update(0.05)
    assert 0.0 < gs._menu._open_anim < 1.0
    gs.draw()
    for _ in range(15):
        gs._menu.update(1 / 60.0)
    assert gs._menu._open_anim == 1.0
    gs._menu.toggle()
    gs._menu.update(0.05)
    assert 0.0 < gs._menu._open_anim < 1.0
    gs.draw()
    gs.close()

    # If close() happens before transition finishes, late on_transition_complete does NOT leak voice
    played_voices.clear()
    gs2 = GameScreen(surf, _OPPONENT, sound_manager=sm, defer_greeting=True)
    gs2.close()
    gs2.on_transition_complete()
    assert played_voices == []


def test_voice_over_trigger_accuracy_and_endgame_lines():
    """Verify board-event speaker rules, Queen-only promo, post-slide timing,
    per-line voice_enabled, mid-sentence cutoff protection, DISMISSING race fix,
    and endgame WIN/LOSS/DRAW lines (including the 3 new player-win lines)."""
    lines = load_speech_lines(force_reload=True)

    # 1. All 3 new player-win lines (+ existing bot_loss) and all 3 new user-loss lines (+ bot_win)
    expected_loss_texts = {
        "Nice game! You got me that time.",
        "Grabe maayoha bossing oy",
        "Daog ka boss",
        "Nice game boss",
    }
    expected_win_texts = {
        "GG! Want a rematch?",
        "Nice game boss",
        "HAHAHA na pildi",
        "Nice try boss",
    }
    for bot_id in ("sick_ken", "focus_ken", "condition_ken"):
        loss_lines = get_lines_for_event("LOSS", bot_id, lines=lines)
        assert {ln.text for ln in loss_lines} == expected_loss_texts
        assert all(ln.voice_enabled is True for ln in loss_lines)
        win_lines = get_lines_for_event("WIN", bot_id, lines=lines)
        assert {ln.text for ln in win_lines} == expected_win_texts
        assert all(ln.voice_enabled is True for ln in win_lines)

    # 2. Per-line voice_enabled=False shows bubble silently without invoking play_audio
    audio_calls: list[str] = []
    silent_line = SpeechLine(
        id="silent_check",
        bots=("focus_ken",),
        event="CHECK",
        text="Silent check",
        priority=60,
        voice_enabled=False,
    )
    ctrl_silent = SpeechBubbleController(
        "focus_ken",
        lines=(silent_line,),
        play_audio=lambda ln, _bid: audio_calls.append(ln.id) or True,
    )
    assert ctrl_silent.trigger_event("CHECK", move_ply=2) is not None
    assert ctrl_silent.is_visible is True
    assert ctrl_silent.text == "Silent check"
    assert audio_calls == []

    # 3. Mid-sentence cutoff protection & DISMISSING preemption race fix
    audio_state = {"playing": True, "stopped": 0}
    ctrl = SpeechBubbleController(
        "focus_ken",
        lines=lines,
        reduced_motion=False,
        is_audio_playing=lambda: audio_state["playing"],
        play_audio=lambda _ln, _bid: True,
        stop_audio=lambda: audio_state.__setitem__("stopped", audio_state["stopped"] + 1),
    )
    assert VOICE_INTERRUPT_MIN_PRIORITY == 90
    assert ctrl.trigger_event("PLAYER_DUBIOUS", move_ply=3, player_move_number=2) is not None
    for _ in range(10):
        ctrl.update(1 / 30.0)
    assert ctrl.phase == BubblePhase.VISIBLE

    # While PLAYER_DUBIOUS (pri 55) is actively speaking, CHECK (pri 60) must NOT cut it off
    assert ctrl.trigger_event("CHECK", move_ply=4) is None
    assert ctrl.current_line is not None and ctrl.current_line.event == "PLAYER_DUBIOUS"

    # High-priority PLAYER_BLUNDER (pri 100 >= 90) CAN preempt and enters fast DISMISSING
    assert ctrl.trigger_event("PLAYER_BLUNDER", move_ply=5, player_move_number=3) is not None
    assert ctrl.phase == BubblePhase.DISMISSING

    # Lower-priority CHECK/CASTLE arriving during DISMISSING must NOT overwrite pending PLAYER_BLUNDER
    assert ctrl.trigger_event("CHECK", move_ply=6) is None
    assert ctrl.trigger_event("CASTLE", move_ply=7) is None
    for _ in range(10):
        ctrl.update(1 / 30.0)
    assert ctrl.current_line is not None and ctrl.current_line.event == "PLAYER_BLUNDER"

    # 4. Human castling / check / heavy capture / promotion must NOT trigger bot board lines
    #    and must NOT block human move-quality evaluation on the same ply
    screen, worker = _game_screen("White")
    eval_queue: list[PlayerMoveEvaluation] = []
    worker.poll_player_eval = lambda: eval_queue.pop(0) if eval_queue else None

    # Position where White (human) can castle kingside AND Black (bot) can castle kingside
    castle_game = ChessGame("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1")
    screen._game = castle_game
    screen._board.attach_game(castle_game, flipped=False)
    screen._speech.reset_for_match()

    # Human castles e1g1 -> must NOT fire bot's "King safely tucked away."
    assert screen._apply_player_move(chess.E1, chess.G1, None) is True
    _finish_animation(screen)
    assert screen._speech.is_visible is False

    # Position where human gives check AND blunders on ply 1 -> CHECK must not block PLAYER_BLUNDER
    chk_game = ChessGame("4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1")
    screen._game = chk_game
    screen._board.attach_game(chk_game, flipped=False)
    screen._speech.reset_for_match()
    assert screen._apply_player_move(chess.E2, chess.E7, None) is True
    assert screen._game.last_move is not None and screen._game.last_move.is_check
    eval_queue.append(
        PlayerMoveEvaluation(
            generation=screen._match_generation,
            move_ply=1,
            player_move_number=screen._player_move_count,
            event="PLAYER_BLUNDER",
            cp_loss=500,
            move_uci="e2e7",
            board_before_fen="4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1",
        )
    )
    _finish_animation(screen)
    assert screen._speech.is_visible is True
    assert screen._speech.current_line is not None
    assert screen._speech.current_line.event == "PLAYER_BLUNDER"
    screen._sound_manager.stop_voice()

    # 5. Bot castling DOES fire CASTLE after slide; bot underpromotion (Knight) must NOT say
    #    "Fresh queen on the board!", while bot Queen promotion DOES fire — ONLY AFTER landing
    bot_castle_game = ChessGame("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1")
    screen._game = bot_castle_game
    screen._board.attach_game(bot_castle_game, flipped=False)
    screen._speech.reset_for_match()
    screen._apply_bot_move(chess.Move.from_uci("e8g8"))
    assert screen._board.is_animating is True
    assert screen._speech.is_visible is False
    _finish_animation(screen)
    assert screen._speech.is_visible is True
    assert screen._speech.current_line is not None
    assert screen._speech.current_line.event == "CASTLE"
    screen._sound_manager.stop_voice()

    promo_game = ChessGame("4k3/8/8/8/8/8/p3K2P/8 b - - 0 1")
    screen._game = promo_game
    screen._board.attach_game(promo_game, flipped=False)
    screen._speech.reset_for_match()
    screen._apply_bot_move(chess.Move.from_uci("a2a1n"))
    _finish_animation(screen)
    assert screen._speech.is_visible is False

    promo_q_game = ChessGame("4k3/8/8/8/8/8/p3K2P/8 b - - 0 1")
    screen._game = promo_q_game
    screen._board.attach_game(promo_q_game, flipped=False)
    screen._speech.reset_for_match()
    screen._apply_bot_move(chess.Move.from_uci("a2a1q"))
    # Must NOT fire mid-slide!
    assert screen._board.is_animating is True
    assert screen._speech.is_visible is False
    _finish_animation(screen)
    assert screen._speech.is_visible is True
    assert screen._speech.current_line is not None
    assert screen._speech.current_line.event == "PROMOTION"
    screen._sound_manager.stop_voice()

    # 6. Game-ending heavy capture (stalemate) must NOT fire HEAVY_CAPTURE blip;
    #    instead fires DRAW once the final piece lands
    stale_game = ChessGame("7k/5K2/6r1/8/8/8/8/6Q1 w - - 0 1")
    screen._game = stale_game
    screen._board.attach_game(stale_game, flipped=False)
    screen._speech.reset_for_match()
    screen._endgame_speech_fired = False
    screen._pending_endgame_speech_event = None
    assert screen._apply_player_move(chess.G1, chess.G6, None) is True
    assert screen._game.is_stalemate is True
    assert screen._board.is_animating is True
    assert screen._speech.is_visible is False
    _finish_animation(screen)
    assert screen._show_endgame_popup is True
    assert screen._speech.is_visible is True
    assert screen._speech.current_line is not None
    assert screen._speech.current_line.event == "DRAW"
    screen._sound_manager.stop_voice()

    # 7. Player checkmates bot -> waits for animation -> fires LOSS (one of the 4 player-win lines)
    #    and starting a new game immediately clears it (never leaks)
    mate_game = ChessGame("6k1/5ppp/8/8/8/8/8/3Q2K1 w - - 0 1")
    screen._game = mate_game
    screen._board.attach_game(mate_game, flipped=False)
    screen._speech.reset_for_match()
    screen._endgame_speech_fired = False
    screen._pending_endgame_speech_event = None
    screen._show_endgame_popup = False
    assert screen._apply_player_move(chess.D1, chess.D8, None) is True
    assert screen._game.is_checkmate is True
    assert screen._board.is_animating is True
    assert screen._speech.is_visible is False
    _finish_animation(screen)
    assert screen._speech.is_visible is True
    assert screen._speech.current_line is not None
    assert screen._speech.current_line.event == "LOSS"
    assert screen._speech.text in expected_loss_texts
    # Endgame win bubble stays visible on the Game Over screen until rematch/exit
    screen._sound_manager.stop_voice()
    for _ in range(360):
        screen.update(1 / 60.0)
    assert screen._speech.is_visible is True
    assert screen._speech.phase == BubblePhase.VISIBLE
    screen.draw()
    screen._begin_new_game()
    assert screen._speech.is_visible is False

    # 8. Bot checkmates player (Fool's Mate) -> fires WIN bubble + voice after final piece lands
    screen._apply_player_move(chess.F2, chess.F3, None)
    _finish_animation(screen)
    screen._apply_bot_move(chess.Move.from_uci("e7e5"))
    _finish_animation(screen)
    screen._apply_player_move(chess.G2, chess.G4, None)
    _finish_animation(screen)
    screen._apply_bot_move(chess.Move.from_uci("d8h4"))
    assert screen._board.is_animating is True
    assert screen._speech.is_visible is False
    _finish_animation(screen)
    assert screen._speech.is_visible is True
    assert screen._speech.current_line is not None
    assert screen._speech.current_line.event == "WIN"
    assert screen._speech.text in expected_win_texts
    screen._sound_manager.stop_voice()
    for _ in range(360):
        screen.update(1 / 60.0)
    assert screen._speech.is_visible is True
    assert screen._speech.phase == BubblePhase.VISIBLE
    screen.draw()

    # 9. Bot timeout (user wins) -> LOSS; user timeout (user loses) -> WIN; resign stays silent
    screen._begin_new_game()
    screen._game.timeout("black")
    screen._refresh_result()
    assert screen._speech.is_visible is True
    assert screen._speech.current_line is not None
    assert screen._speech.current_line.event == "LOSS"
    assert screen._speech.text in expected_loss_texts

    screen._begin_new_game()
    screen._game.timeout("white")
    screen._refresh_result()
    assert screen._speech.is_visible is True
    assert screen._speech.current_line is not None
    assert screen._speech.current_line.event == "WIN"
    assert screen._speech.text in expected_win_texts

    screen._begin_new_game()
    screen._resign()
    assert screen._speech.is_visible is False
    screen.close()


def test_judge_ignores_forced_recaptures_and_confirms_borderline_verdicts():
    """Great/Brilliant never praise forced replies; borderline verdicts get a longer re-check."""
    from unittest.mock import MagicMock

    from bots.ken_bot import (
        JUDGE_BORDERLINE_MARGIN_CP,
        PLAYER_EVAL_CONFIRM_DEPTH,
        PLAYER_EVAL_CONFIRM_TIME_LIMIT,
        BotWorker,
        PositionEval,
        is_borderline_judgment,
        is_obvious_free_capture,
    )

    # 1. Only-move find is Great, but forced replies, free captures, non-best, or crushing +650 are not
    base = dict(second_best_cp=-300, ply=10, legal_move_count=20)
    assert classify_player_move(0, 0, **base) == "PLAYER_GREAT"
    assert classify_player_move(0, 0, is_recapture=True, **base) is None
    assert classify_player_move(0, 0, in_check=True, **base) is None
    assert classify_player_move(0, 0, is_free_capture=True, **base) is None
    assert classify_player_move(0, 0, is_best_move=False, **base) is None
    assert classify_player_move(650, 650, second_best_cp=300, ply=14, legal_move_count=20) is None
    assert classify_player_move(
        650, 650, second_best_cp=300, ply=14, legal_move_count=20, is_sacrifice=True
    ) is None
    # Real mistakes are still judged even on a recapture
    assert classify_player_move(0, -150, is_recapture=True, **base) == "PLAYER_MISTAKE"

    # 1b. Win-probability gating: consolidating a won game (+4.5->+2.5) or drifting while lost (-5.5->-7.8)
    # is NOT a blunder; tiny 55cp drift in equality is NOT dubious
    assert classify_blunder(450, 250) is False
    assert classify_blunder(-550, -780) is False
    assert classify_player_move(0, -55) is None
    # Free undefended queen capture helper
    free_q_board = chess.Board("4k3/8/8/3q4/8/8/8/3QK3 w - - 0 1")
    assert is_obvious_free_capture(free_q_board, chess.Move.from_uci("d1d5")) is True
    defended_q_board = chess.Board("3rk3/8/8/3q4/8/8/8/3QK3 w - - 0 1")
    assert is_obvious_free_capture(defended_q_board, chess.Move.from_uci("d1d5")) is False

    # 2. Borderline detection around the 65 / 115 / 200 cp tiers
    assert is_borderline_judgment("PLAYER_DUBIOUS", 70) is True
    assert is_borderline_judgment(None, 50) is True
    assert is_borderline_judgment("PLAYER_BLUNDER", 215) is True
    assert is_borderline_judgment("PLAYER_MISTAKE", 190, wp_drop=0.25) is True
    assert is_borderline_judgment(None, 200, wp_drop=0.04) is False
    assert is_borderline_judgment(None, 5) is False
    assert is_borderline_judgment("PLAYER_BLUNDER", 900) is False
    assert is_borderline_judgment("PLAYER_GREAT", 0) is False
    assert JUDGE_BORDERLINE_MARGIN_CP > 0

    # 3. Worker re-checks a borderline verdict with a bounded deeper uncached search
    worker = BotWorker(MagicMock())
    try:
        board_before = chess.Board()
        board_after = board_before.copy()
        board_after.push_uci("g1f3")
        ctx = {
            "generation": 0,
            "move_ply": 1,
            "player_move_number": 1,
            "board_before_fen": board_before.fen(),
            "move_uci": "g1f3",
        }
        calls: list[tuple[bool, float | None, int, int | None]] = []

        def scripted(board, *, multipv=2, use_cache=True, time_limit=None, depth=None):
            calls.append((use_cache, time_limit, multipv, depth))
            confirming = not use_cache
            if board.fen() == board_before.fen():
                return PositionEval(50, -100, None, "e2e4")
            # Fast search says after_mover_cp=-25 (75cp loss, 6.9% dW -> borderline Dubious);
            # confirmation says after_mover_cp=+20 (30cp loss -> None)
            return PositionEval(25 if not confirming else -20, None, None, None)

        worker._evaluate_full_strength = scripted  # type: ignore[method-assign]
        worker._evaluate_player_move_context(board_after, ctx)
        res = worker.poll_player_eval()
        assert res is not None and res.event is None
        assert res.cp_loss == 50 - 20 and res.move_uci == "g1f3"
        confirms = [c for c in calls if c[0] is False]
        assert len(confirms) == 2
        assert all(c[1] == PLAYER_EVAL_CONFIRM_TIME_LIMIT and c[3] == PLAYER_EVAL_CONFIRM_DEPTH for c in confirms)

        # A clear blunder needs no re-check
        calls.clear()

        def clear_blunder(board, *, multipv=2, use_cache=True, time_limit=None, depth=None):
            calls.append((use_cache, time_limit, multipv, depth))
            if board.fen() == board_before.fen():
                return PositionEval(50, -100, None, "e2e4")
            return PositionEval(900, None, None, None)

        worker._evaluate_full_strength = clear_blunder  # type: ignore[method-assign]
        worker._evaluate_player_move_context(board_after, ctx)
        res2 = worker.poll_player_eval()
        assert res2 is not None and res2.event == "PLAYER_BLUNDER"
        assert all(c[0] is True for c in calls)
    finally:
        worker.stop(wait=True)

    # 4. GameScreen tags a human recapture so it is never praised as Great
    screen, _worker = _game_screen("White")
    game = ChessGame("4k3/8/8/3q4/8/3P4/8/3RK3 b - - 0 1")
    screen._game = game
    screen._board.attach_game(game, flipped=False)
    assert game.make_uci("d5d3") is not None  # opponent captures on d3
    assert screen._apply_player_move(chess.D1, chess.D3, None) is True  # human recaptures
    assert screen._pending_player_eval_ctx is not None
    assert screen._pending_player_eval_ctx["is_recapture"] is True

    game2 = ChessGame("4k3/8/8/3q4/8/8/8/3QK3 w - - 0 1")
    screen._game = game2
    screen._board.attach_game(game2, flipped=False)
    assert screen._apply_player_move(chess.D1, chess.D5, None) is True  # fresh capture
    assert screen._pending_player_eval_ctx["is_recapture"] is False
    screen.close()


def test_restart_confirmation_popover():
    """Restart menu action opens 'Are you sure you want to restart?' before resetting."""
    # 1. Active match flow: Cancel / Esc / outside click / Enter keep game alive; Restart confirms
    screen, _ = _game_screen("White")
    assert screen._apply_player_move(chess.E2, chess.E4, None) is True
    _finish_animation(screen)
    gen_before = screen._match_generation
    assert len(screen._game.move_history) == 1

    screen.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=screen._menu.toggle_rect.center)]
    )
    assert screen._menu.is_open is True
    restart_btn = dict(screen._menu._items)["restart"]
    screen.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=restart_btn.base_rect.center)]
    )
    assert screen.is_restart_confirm_open is True
    assert screen.captures_escape() is True
    assert screen._match_generation == gen_before
    assert len(screen._game.move_history) == 1
    for _ in range(15):
        screen.update(1 / 60.0)
    screen.draw()

    card = screen._restart_confirm_rect
    assert card.contains(screen._btn_restart_cancel.base_rect)
    assert card.contains(screen._btn_restart_confirm.base_rect)
    assert screen._btn_restart_cancel.base_rect.right < screen._btn_restart_confirm.base_rect.left

    # Pressing Enter must NOT confirm a destructive restart
    screen.handle_events([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN)])
    assert screen.is_restart_confirm_open is True
    assert len(screen._game.move_history) == 1

    # Clicking Cancel dismisses without restarting
    screen.handle_events(
        [
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, button=1, pos=screen._btn_restart_cancel.base_rect.center
            )
        ]
    )
    assert screen.is_restart_confirm_open is False
    assert screen._match_generation == gen_before
    assert len(screen._game.move_history) == 1

    # Pressing Esc dismisses without restarting
    screen._open_restart_confirm()
    assert screen.is_restart_confirm_open is True
    screen.handle_events([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)])
    assert screen.is_restart_confirm_open is False
    assert len(screen._game.move_history) == 1

    # Clicking outside dismisses without restarting
    screen._open_restart_confirm()
    assert screen.is_restart_confirm_open is True
    screen.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(20, 20))]
    )
    assert screen.is_restart_confirm_open is False
    assert len(screen._game.move_history) == 1

    # Confirming Restart resets the match cleanly
    screen._open_restart_confirm()
    assert screen.is_restart_confirm_open is True
    screen.handle_events(
        [
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, button=1, pos=screen._btn_restart_confirm.base_rect.center
            )
        ]
    )
    assert screen.is_restart_confirm_open is False
    assert screen._match_generation > gen_before
    assert screen._game.san_moves == []

    # 2. Works even when Game Over popup is open (Cancel preserves endgame state/modal)
    screen._resign()
    assert screen._game.is_game_over
    assert screen._show_endgame_popup is True
    screen._menu.toggle()
    restart_btn2 = dict(screen._menu._items)["restart"]
    screen.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=restart_btn2.base_rect.center)]
    )
    assert screen.is_restart_confirm_open is True
    screen.draw()
    screen.handle_events(
        [
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, button=1, pos=screen._btn_restart_cancel.base_rect.center
            )
        ]
    )
    assert screen.is_restart_confirm_open is False
    assert screen._game.is_game_over
    assert screen._show_endgame_popup is True

    screen._open_restart_confirm()
    screen.handle_events(
        [
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, button=1, pos=screen._btn_restart_confirm.base_rect.center
            )
        ]
    )
    assert screen.is_restart_confirm_open is False
    assert not screen._game.is_game_over
    screen.close()

    # 3. Pre-match setup screen + viewport bounds across mobile, laptop, desktop
    for res in ((480, 800), (1280, 720), (1920, 1080)):
        surf = pygame.display.set_mode(res)
        gs = GameScreen(surf, _OPPONENT)
        assert gs._game_started is False
        gs.handle_events(
            [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=gs._menu.toggle_rect.center)]
        )
        rbtn = dict(gs._menu._items)["restart"]
        gs.handle_events(
            [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=rbtn.base_rect.center)]
        )
        assert gs.is_restart_confirm_open is True
        assert gs.captures_escape() is True
        gs.update(0.25)
        r = gs._restart_confirm_rect
        assert 0 <= r.left and r.right <= res[0], f"Horizontal overflow at {res}: {r}"
        assert 0 <= r.top and r.bottom <= res[1], f"Vertical overflow at {res}: {r}"
        assert r.contains(gs._btn_restart_cancel.base_rect)
        assert r.contains(gs._btn_restart_confirm.base_rect)
        assert gs._btn_restart_cancel.base_rect.right < gs._btn_restart_confirm.base_rect.left
        gs.draw()
        # Confirming in setup mode stays in setup mode cleanly
        gs.handle_events(
            [
                pygame.event.Event(
                    pygame.MOUSEBUTTONDOWN, button=1, pos=gs._btn_restart_confirm.base_rect.center
                )
            ]
        )
        assert gs.is_restart_confirm_open is False
        assert gs._game_started is False
        gs.close()


def test_user_settings_and_bot_stats_persistence():
    """Settings round-trip atomically, clamp ranges, and survive corruption."""
    import tempfile
    from pathlib import Path
    from others.config import (
        DEFAULT_USER_SETTINGS,
        load_user_settings,
        sanitize_player_name,
        save_user_settings,
    )

    with tempfile.TemporaryDirectory() as tmp:
        cfg = Path(tmp) / "settings.json"
        assert load_user_settings(cfg) == DEFAULT_USER_SETTINGS

        # Invalid & out-of-range inputs are safely normalized
        assert save_user_settings(
            {
                "music_volume": 180,
                "sfx_volume": -10,
                "voice_volume": True,
                "voice_mode": "text_only",
                "board_theme": "wood",
                "auto_queen": True,
                "show_legal_moves": False,
                "show_coordinates": False,
                "confirm_actions": False,
                "low_time_warning": False,
                "fullscreen": False,
                "player_name": "  Ken\x00   Harvey Mangubat Extra  ",
                "last_time_control": "3 + 2",
            },
            cfg,
        )
        loaded = load_user_settings(cfg)
        assert loaded["music_volume"] == 100
        assert loaded["sfx_volume"] == 0
        assert loaded["voice_volume"] == DEFAULT_USER_SETTINGS["voice_volume"]
        assert loaded["voice_mode"] == "text_only"
        assert loaded["board_theme"] == "wood"
        assert loaded["auto_queen"] is True
        assert loaded["show_legal_moves"] is False
        assert loaded["show_coordinates"] is False
        assert loaded["confirm_actions"] is False
        assert loaded["low_time_warning"] is False
        assert loaded["fullscreen"] is False
        assert loaded["player_name"] == "Ken Harvey Manguba"
        assert loaded["last_time_control"] == "3 + 2"
        assert sanitize_player_name("   \t\n  ") == "Player"

        # Corrupt JSON recovers cleanly to defaults
        cfg.write_text("{not valid json", encoding="utf-8")
        assert load_user_settings(cfg) == DEFAULT_USER_SETTINGS


def test_settings_screen_controls_name_input_reset_and_escape():
    """Redesigned warm SettingsScreen handles sliders, voice mode, theme swatches, name edit, reset, and Esc."""
    pygame.init()
    surf = pygame.display.set_mode((1280, 720))
    snapshots: list[dict[str, object]] = []
    scr = SettingsScreen(
        surf,
        return_screen="game",
        on_settings_changed=snapshots.append,
    )
    assert scr.captures_escape() is True
    scr.draw()

    # Board theme swatch -> Walnut ("wood")
    scr.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=scr._theme_rects["wood"].center)]
    )
    assert scr.settings["board_theme"] == "wood"

    # Voice commentary segmented control -> text_only
    scr.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=scr._voice_segs[1].center)]
    )
    assert scr.settings["voice_mode"] == "text_only"

    # Music slider drag to far left -> 0%
    m_track = scr._slider_tracks["music_volume"]
    scr.handle_events(
        [
            pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(m_track.left, m_track.centery)),
            pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(m_track.left, m_track.centery)),
        ]
    )
    assert scr.settings["music_volume"] == 0

    # Auto-queen toggle ON
    aq_rect = scr._toggle_switches["auto_queen"]
    scr.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=aq_rect.center)])
    assert scr.settings["auto_queen"] is True

    # Inline player name focus, clear, type, Enter to commit
    scr.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=scr._name_input_rect.center)]
    )
    events = [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_BACKSPACE, unicode="") for _ in range(10)]
    for ch in "Harvey":
        events.append(pygame.event.Event(pygame.KEYDOWN, key=ord(ch.lower()), unicode=ch))
    events.append(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, unicode="\r"))
    scr.handle_events(events)
    assert scr.settings["player_name"] == "Harvey"

    # Reset defaults restores cleanly
    scr.handle_events(
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=scr._btn_reset.base_rect.center)]
    )
    assert scr.settings["board_theme"] == "lichess_green"
    assert scr.settings["voice_mode"] == "voice_and_text"
    assert scr.settings["auto_queen"] is False
    assert scr.settings["player_name"] == "Player"
    assert len(snapshots) >= 5

    # Esc returns directly to caller screen ("game"), never hardcoding dashboard
    scr.handle_events([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, unicode="")])
    assert scr.next_screen == "game"

    # Narrow mobile viewport scrolls cleanly without crashing
    narrow = SettingsScreen(pygame.display.set_mode((480, 800)))
    assert narrow._max_scroll_y > 0
    narrow.handle_events([pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=-2)])
    assert narrow._scroll_y > 0
    narrow.update(1 / 60.0)
    narrow.draw()


def test_major_update_game_qol_features():
    """Verify board toggles, auto-queen (+ Alt), confirm_actions, voice_mode, captured, PGN/FEN, eval dedup, stats, F1."""
    import tempfile
    from pathlib import Path
    from unittest.mock import patch
    from bots.ken_bot import PlayerMoveEvaluation
    from others.config import DEFAULT_USER_SETTINGS
    from screens.game import compute_captured_pieces

    pygame.init()
    surf = pygame.display.set_mode((1280, 720))
    tc_changes: list[str] = []
    custom_settings = dict(DEFAULT_USER_SETTINGS)
    custom_settings.update(
        {
            "player_name": "Ken",
            "board_theme": "wood",
            "show_legal_moves": False,
            "show_coordinates": False,
            "auto_queen": True,
            "confirm_actions": False,
            "voice_mode": "text_only",
            "last_time_control": "3 + 2",
        }
    )
    gs = GameScreen(
        surf,
        _OPPONENT,
        settings=custom_settings,
        on_time_control_changed=tc_changes.append,
    )
    gs._bot = KenBot("Sick Ken", log_provenance=False)
    gs._bot_worker = FakeWorker()
    assert gs._selected_time_control == "3 + 2"
    assert gs._board.theme == "wood"
    assert gs._board.show_legal_moves is False
    assert gs._board.show_coordinates is False
    assert gs._board.auto_queen is True

    gs.select_time_control("10 min")
    assert tc_changes == ["10 min"]

    # Board coordinate cache updates when toggled ON
    raw_no_coord = pygame.image.tobytes(gs._board._board_surf, "RGB")
    gs.apply_settings({**custom_settings, "show_coordinates": True, "show_legal_moves": True})
    raw_with_coord = pygame.image.tobytes(gs._board._board_surf, "RGB")
    assert raw_no_coord != raw_with_coord

    # Auto-queen skips picker on click promotion unless Alt is held
    gs._selected_side = "White"
    gs._start_match()
    gs._game = ChessGame("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    gs._board.attach_game(gs._game, flipped=False)
    a7 = gs._board.square_to_pixel(chess.A7)
    a8 = gs._board.square_to_pixel(chess.A8)
    half = gs._board._sq // 2
    with patch("pygame.key.get_mods", return_value=0):
        gs._board.handle_click(a7[0] + half, a7[1] + half, chess.WHITE)
        promo_move = gs._board.handle_click(a8[0] + half, a8[1] + half, chess.WHITE)
        assert promo_move == (chess.A7, chess.A8, "q")
        assert gs._board.promotion_pending is False
    with patch("pygame.key.get_mods", return_value=pygame.KMOD_ALT):
        gs._board.handle_click(a7[0] + half, a7[1] + half, chess.WHITE)
        promo_move_alt = gs._board.handle_click(a8[0] + half, a8[1] + half, chess.WHITE)
        assert promo_move_alt is None
        assert gs._board.promotion_pending is True
        gs._board.cancel_promotion()

    # Captured pieces helper sorts Q R B N P and clamps extra promoted pieces at 0
    promo_board = chess.Board("4k3/8/8/8/8/8/8/QQQ1K3 w - - 0 1")
    by_w, by_b = compute_captured_pieces(promo_board)
    assert by_w == ("Q", "R", "R", "B", "B", "N", "N", "P", "P", "P", "P", "P", "P", "P", "P")
    assert "Q" not in by_b

    # Start clean game for PGN/FEN export, quality tally dedup, F1 modal, and instant resign
    gs._begin_new_game()
    gs._apply_player_move(chess.E2, chess.E4, None, animate=False)
    ev = PlayerMoveEvaluation(
        generation=gs._match_generation,
        move_ply=1,
        player_move_number=1,
        event="PLAYER_GREAT",
        cp_loss=0,
        move_uci="e2e4",
    )
    gs._record_player_move_eval(ev)
    gs._record_player_move_eval(ev)  # duplicate ply ignored
    assert gs.move_quality_counts["PLAYER_GREAT"] == 1
    assert len(gs._evaluated_plies) == 1

    # Ctrl+C copies currently viewed FEN
    copied_vals: list[str] = []
    with patch("screens.game.copy_text_to_clipboard", side_effect=lambda t: copied_vals.append(t) or True):
        gs.handle_events([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_c, mod=pygame.KMOD_CTRL)])
    assert copied_vals == [gs.current_viewed_fen()]

    # F1 toggles keyboard shortcuts modal; Esc closes it cleanly
    assert gs.is_shortcuts_modal_open is False
    gs.handle_events([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_F1, mod=0)])
    assert gs.is_shortcuts_modal_open is True
    assert gs.captures_escape() is True
    gs.draw()
    gs.handle_events([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, mod=0)])
    assert gs.is_shortcuts_modal_open is False

    # Hamburger "settings" action requests transition to settings screen
    gs._handle_menu_action("settings")
    assert gs.next_screen == "settings"
    gs.next_screen = None

    # confirm_actions=False resigns immediately
    gs._handle_menu_action("resign")
    assert gs._game.is_game_over is True

    # PGN export lives below the notation board (not inside the Game Over popup),
    # and the move-review breakdown is docked inside the notation board.
    from screens.game import classify_summary_move

    assert classify_summary_move(None, 0) == "PLAYER_BEST"
    assert classify_summary_move(None, 15) == "PLAYER_BEST"
    assert classify_summary_move(None, 32) == "PLAYER_GOOD"
    assert classify_summary_move("PLAYER_GREAT", 0) == "PLAYER_GREAT"
    assert classify_summary_move("PLAYER_DUBIOUS", 80) == "PLAYER_DUBIOUS"
    assert classify_summary_move("PLAYER_MISTAKE", 130) == "PLAYER_MISTAKE"
    assert classify_summary_move("PLAYER_BLUNDER", 260) == "PLAYER_BLUNDER"

    assert not hasattr(gs, "_btn_popup_copy_pgn")
    assert not hasattr(gs, "_btn_popup_save_pgn")
    # Move review starts hidden until the player clicks Analyze
    assert gs.analysis_state == "idle"
    assert gs._can_show_analysis is True
    assert gs._sidebar_show_summary is False
    assert gs._analyze_bar_rect.height > 20
    assert gs._sidebar_show_pgn is True
    assert gs._pgn_bar_rect.top >= gs._analyze_bar_rect.bottom
    assert gs._analyze_bar_rect.top >= gs._review_bar_rect.bottom
    assert gs._review_bar_rect.top >= gs._moves_rect.bottom

    # Clicking Analyze dismisses the popup and plays expand -> scan -> reveal animations
    gs._reduced_motion = False
    gs.handle_events(
        [
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN,
                button=1,
                pos=gs._btn_analyze.base_rect.center,
            )
        ]
    )
    assert gs._show_endgame_popup is False
    assert gs.analysis_state == "analyzing"
    for _ in range(15):
        gs.update(1 / 60.0)
    assert 0.0 < gs._analysis_scan_t < 1.0
    gs.draw()
    for _ in range(75):
        gs.update(1 / 60.0)
    assert gs.analysis_state == "revealed"
    assert gs._analysis_expand_t == 1.0
    assert gs._analysis_reveal_t == 1.0
    assert gs._sidebar_show_summary is True
    assert gs._moves_rect.contains(gs._summary_rect)
    gs.draw()

    # Clicking Hide smoothly collapses back to idle Analyze trigger
    gs.handle_events(
        [
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN,
                button=1,
                pos=gs._summary_hide_rect.center,
            )
        ]
    )
    assert gs.analysis_state == "idle"
    for _ in range(30):
        gs.update(1 / 60.0)
    assert gs._analysis_expand_t == 0.0
    assert gs._sidebar_show_summary is False

    # Every Chess.com-style classification badge renders to exact requested size
    for b_key in (
        "PLAYER_BRILLIANT",
        "PLAYER_GREAT",
        "PLAYER_BEST",
        "PLAYER_GOOD",
        "PLAYER_DUBIOUS",
        "PLAYER_MISTAKE",
        "PLAYER_BLUNDER",
    ):
        badge = gs._get_quality_badge_icon(b_key, 18)
        assert badge.get_size() == (18, 18)

    # Clicking sidebar Copy PGN button copies PGN text cleanly
    pgn_copied: list[str] = []
    with patch("screens.game.copy_text_to_clipboard", side_effect=lambda t: pgn_copied.append(t) or True):
        gs.handle_events(
            [
                pygame.event.Event(
                    pygame.MOUSEBUTTONDOWN,
                    button=1,
                    pos=gs._btn_sidebar_copy_pgn.base_rect.center,
                )
            ]
        )
    pgn_text = gs.export_pgn()
    assert pgn_copied == [pgn_text]
    assert gs._sidebar_copy_timer > 0.0
    assert '[White "Ken"]' in pgn_text
    assert '[Black "Sick Ken"]' in pgn_text
    assert '[Result "0-1"]' in pgn_text
    assert "1. e4" in pgn_text
    with tempfile.TemporaryDirectory() as tmp:
        saved_path = gs.save_pgn_to_disk(Path(tmp))
        assert saved_path.is_file()
        assert saved_path.read_text(encoding="utf-8") == pgn_text

    # Restarting hides post-game sidebar summary and PGN export bar cleanly
    gs._begin_new_game()
    assert gs._sidebar_show_summary is False
    assert gs._sidebar_show_pgn is False
    assert gs._moves_list_h == gs._moves_rect.height

    # voice_mode="off" dismisses active bubble immediately
    gs.apply_settings({**custom_settings, "voice_mode": "off"})
    assert gs._speech.is_visible is False
    gs.close()


def test_app_preserves_paused_game_across_settings():
    """Navigating game -> settings -> game reuses the live GameScreen instead of resetting it."""
    from unittest.mock import MagicMock
    from main import App
    from others.config import DEFAULT_USER_SETTINGS
    from screens.dashboard import DashboardScreen

    pygame.init()
    surf = pygame.display.set_mode((1280, 720))
    gs = GameScreen(surf, _OPPONENT)
    gs._bot = KenBot("Sick Ken", log_provenance=False)
    gs._bot_worker = FakeWorker()
    gs._selected_side = "White"
    gs._start_match()
    gs._apply_player_move(chess.E2, chess.E4, None, animate=False)

    app = App.__new__(App)
    app.screen = surf
    app.clock = pygame.time.Clock()
    app.running = True
    app._settings = dict(DEFAULT_USER_SETTINGS)
    app._settings_return_screen = "dashboard"
    app._selected_opponent = _OPPONENT
    app._paused_game_screen = None
    app._has_drawn_frame = False
    app._transition_surf = None
    app._transition_elapsed = 0.0
    app._transition_active = False
    app._sound_manager = MagicMock()
    app._current_screen = gs
    app._screen_factories = {
        "dashboard": lambda: DashboardScreen(surf),
        "settings": lambda: SettingsScreen(
            surf,
            return_screen=app._settings_return_screen,
            settings=app._settings,
        ),
        "game": lambda: GameScreen(surf, _OPPONENT),
    }

    app._navigate("settings")
    assert isinstance(app._current_screen, SettingsScreen)
    assert app._paused_game_screen is gs
    assert app._settings_return_screen == "game"

    app._settings["board_theme"] = "wood"
    app._navigate("game")
    assert app._current_screen is gs
    assert app._paused_game_screen is None
    assert gs._board.theme == "wood"
    assert gs._game.san_moves == ["e4"]

    # Simulated display resize transfers moves and live bot worker cleanly
    new_surf = pygame.display.set_mode((1366, 768))
    worker_ref = gs._bot_worker
    app.screen = new_surf
    app._build_game_screen = lambda defer_greeting=True: GameScreen(
        app.screen, _OPPONENT, settings=app._settings, defer_greeting=defer_greeting
    )
    app._rebuild_current_screen_for_display()
    assert isinstance(app._current_screen, GameScreen)
    assert app._current_screen is not gs
    assert app._current_screen._bot_worker is worker_ref
    assert app._current_screen._game.san_moves == ["e4"]
    assert gs._bot_worker is None
    gs = app._current_screen

    # Navigating away to dashboard after pausing closes the stashed match cleanly
    app._navigate("settings")
    assert app._paused_game_screen is gs
    app._navigate("dashboard")
    assert app._paused_game_screen is None
    app._current_screen.close()


if __name__ == "__main__":
    test_orientation_round_trip()
    test_orientation_corners_and_off_board()
    test_selection_flow()
    test_capture_markers()
    test_promotion_flow_white_and_flipped_black()
    test_user_chooses_promotion_piece_live_and_premove()
    test_move_quality_and_blunder_classification()
    test_speech_bubble_state_machine_roll_left_audio_sync_and_limits()
    test_game_screen_blunder_reaction_roll_dismiss_and_cleanup()
    test_board_annotations_arrows_squares_colors_and_toggling()
    test_board_annotations_input_safety_esc_review_and_lifecycle()
    test_board_annotations_render_performance_and_visual_sanity()
    test_animation_hides_destination_until_landed()
    test_animation_mathematics()
    test_animation_queue_captures_resize_and_flip()
    test_player_black_bot_moves_first_and_board_flipped()
    test_stale_bot_result_discarded_after_restart()
    test_illegal_bot_move_falls_back()
    test_bot_pacing_waits_for_player_animation_and_respects_engine_time()
    test_endgame_popup_waits_for_final_animation()
    test_game_over_dialog_result_content()
    test_game_over_dialog_responsive_layout_and_interaction()
    test_game_over_dialog_entrance_animation()
    test_opponent_select_screen_redesign()
    test_perf_overlay_toggle_and_stats()
    test_resign_draw_offer_and_close()
    test_escape_captured_only_during_promotion()
    test_board_backed_by_chess_game_and_bars_layout()
    test_opening_banner_and_figurine_formatting()
    test_move_list_scroll_and_clamping()
    test_sidebar_resign_becomes_new_game_when_over()
    test_endgame_popup_and_rematch_flow()
    test_time_control_presets_and_exclusions()
    test_time_control_dropdown()
    test_time_control_modern_spacing_animation_and_responsiveness()
    test_speech_bubble_entrance_dynamic_text_and_reduced_motion()
    test_premove_settings_toggle_and_gameplay()
    test_multiple_premoves_multi_piece_single_piece_and_illegal_clear()
    test_chess_game_cached_status_stays_accurate()
    test_deferred_setup_greeting_and_smooth_transitions()
    test_voice_over_trigger_accuracy_and_endgame_lines()
    test_judge_ignores_forced_recaptures_and_confirms_borderline_verdicts()
    test_hamburger_toggle_does_not_overlap_profile_bubble()
    test_hamburger_menu_actions_after_game_over()
    test_restart_confirmation_popover()
    test_move_review_arrow_keys_click_and_nav_bar()
    test_match_clock_countdown_increment_and_flag_fall()
    print("ALL INTERACTIVE GAME TESTS PASSED!")

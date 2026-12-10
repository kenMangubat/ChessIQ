"""Warm, low-glare Settings screen for Chess Ken."""

from __future__ import annotations

from collections.abc import Callable
import math
from pathlib import Path

import pygame

from others.config import (
    DEFAULT_PLAYER_NAME,
    DEFAULT_USER_SETTINGS,
    MAX_PLAYER_NAME_LENGTH,
    UI_FONT_FAMILY,
    normalize_user_settings,
    sanitize_player_name,
)
from screens.base_screen import BaseScreen
from ui.animated_board import BOARD_THEMES
from ui.button import Button


# ── Warm matte charcoal & muted olive-sage palette (matches match sidebar) ─
_BG_TOP = (36, 34, 31)            # #24221F
_BG_BOT = (29, 27, 25)            # #1D1B19
_CARD_BG = (47, 45, 41)           # #2F2D29
_CARD_BORDER = (67, 63, 58)       # #433F3A
_WELL_BG = (35, 33, 30)           # #23211E recessed control well
_WELL_BORDER = (61, 58, 53)       # #3D3A35
_SEG_HOVER = (56, 53, 48)         # #383530
_DIVIDER = (58, 55, 50)           # #3A3732
_TRACK_OFF = (64, 60, 55)         # #403C37
_TRACK_BORDER_OFF = (82, 77, 71)  # #524D47
_SAGE_FILL = (60, 74, 51)         # #3C4A33 active pill fill
_SAGE_ACCENT = (128, 164, 98)     # #80A462 muted olive-sage
_SAGE_HOVER = (142, 179, 111)     # #8EB36F
_SAGE_DARK = (98, 130, 74)        # #62824A
_SAGE_BRIGHT = (168, 200, 138)    # #A8C88A percentage / focus readout
_KNOB_COLOR = (241, 238, 232)     # #F1EEE8 soft warm ivory
_TEXT = (232, 227, 219)           # #E8E3DB warm parchment
_TEXT_BRIGHT = (245, 246, 241)    # #F5F6F1 selected control text
_MUTED = (154, 148, 139)          # #9A948B warm stone hints
_EYEBROW = (166, 188, 147)        # #A6BC93 quiet section label
_BTN_SEC_BG = (52, 49, 45)        # #34312D reset button base
_BTN_SEC_HOVER = (66, 62, 57)     # #423E39 reset button hover
_SHADOW = (18, 17, 15)

_SLIDER_SPECS: tuple[tuple[str, str], ...] = (
    ("music_volume", "Music"),
    ("sfx_volume", "Sound effects"),
    ("voice_volume", "Bot voice"),
)

_VOICE_MODE_OPTIONS: tuple[tuple[str, str], ...] = (
    ("voice_and_text", "Voice + Text"),
    ("text_only", "Text only"),
    ("off", "Off"),
)

_GAMEPLAY_TOGGLES: tuple[tuple[str, str, str], ...] = (
    ("premove_enabled", "Premove", "Queue moves on the opponent's turn"),
    ("auto_queen", "Auto-queen", "Promote directly to queen (hold Alt to pick)"),
    ("show_legal_moves", "Legal move hints", "Show target dots and capture rings"),
    ("show_coordinates", "Board coordinates", "Show file letters and rank numbers"),
    ("confirm_actions", "Confirm resign / restart", "Ask before ending or resetting a match"),
)

_THEME_OPTIONS: tuple[tuple[str, str], ...] = (
    ("lichess_green", "Classic"),
    ("green", "Tournament"),
    ("wood", "Walnut"),
)

_DISPLAY_OPTIONS: tuple[tuple[bool, str], ...] = (
    (False, "Windowed"),
    (True, "Fullscreen"),
)

_FONT_PATH_CACHE: dict[str, str | None] = {}


def _lerp_rgb(
    a: tuple[int, int, int], b: tuple[int, int, int], t: float
) -> tuple[int, int, int]:
    tc = max(0.0, min(1.0, t))
    return (
        round(a[0] + (b[0] - a[0]) * tc),
        round(a[1] + (b[1] - a[1]) * tc),
        round(a[2] + (b[2] - a[2]) * tc),
    )


def _load_ui_font(size: int, weight: str = "regular") -> pygame.font.Font:
    """Load clean UI typography using real weight files when installed."""
    px = max(10, int(size))
    if weight not in _FONT_PATH_CACHE:
        resolved: str | None = None
        if weight == "bold":
            families = ("Plus Jakarta Sans", "Manrope", "Segoe UI")
            for fam in families:
                path = pygame.font.match_font(fam, bold=True)
                if path:
                    resolved = path
                    break
        elif weight == "semibold":
            families = (
                "Plus Jakarta Sans SemiBold",
                "Manrope SemiBold",
                "Segoe UI Semibold",
                "Segoe UI",
            )
            for fam in families:
                path = pygame.font.match_font(fam)
                if path:
                    resolved = path
                    break
        else:
            families = ("Plus Jakarta Sans", "Manrope", "Segoe UI")
            for fam in families:
                path = pygame.font.match_font(fam)
                if path:
                    if path.lower().endswith("segoeuil.ttf"):
                        alt = Path(path).with_name("segoeui.ttf")
                        if alt.is_file():
                            path = str(alt)
                    resolved = path
                    break
        _FONT_PATH_CACHE[weight] = resolved
    font_path = _FONT_PATH_CACHE[weight]
    if font_path:
        return pygame.font.Font(font_path, px)
    return pygame.font.SysFont(UI_FONT_FAMILY, px, bold=(weight != "regular"))


class SettingsScreen(BaseScreen):
    """Unified, warm low-glare preferences screen for audio, gameplay, and display."""

    _bg_cache: dict[tuple[int, int], pygame.Surface] = {}
    _shape_cache: dict[tuple, pygame.Surface] = {}

    def __init__(
        self,
        screen: pygame.Surface,
        volume: int = 70,
        on_volume_changed: Callable[[int], None] | None = None,
        return_screen: str = "dashboard",
        premove_enabled: bool = True,
        on_premove_changed: Callable[[bool], None] | None = None,
        *,
        settings: dict[str, object] | None = None,
        on_settings_changed: Callable[[dict[str, object]], None] | None = None,
        on_reset_defaults: Callable[[], dict[str, object]] | None = None,
    ) -> None:
        super().__init__(screen)
        base = normalize_user_settings(settings if settings is not None else DEFAULT_USER_SETTINGS)
        if settings is None:
            clamped_vol = max(0, min(100, int(volume)))
            base["sfx_volume"] = clamped_vol
            base["voice_volume"] = clamped_vol
            base["premove_enabled"] = bool(premove_enabled)

        self._settings: dict[str, object] = base
        self._volume: int = int(self._settings["sfx_volume"])
        self._premove_enabled: bool = bool(self._settings["premove_enabled"])
        self._on_volume_changed = on_volume_changed
        self._on_premove_changed = on_premove_changed
        self._on_settings_changed = on_settings_changed
        self._on_reset_defaults = on_reset_defaults
        self._return_screen = return_screen

        self._scale = min(self.width / 1280.0, self.height / 720.0)
        self._wide = self.width >= 760
        if self._wide:
            self._ui_s = max(0.74, min(1.22, self._scale))
        else:
            self._ui_s = max(0.80, min(1.02, self.width / 460.0))

        self._toggle_keys: tuple[str, ...] = ("low_time_warning",) + tuple(
            k for k, _, _ in _GAMEPLAY_TOGGLES
        )
        self._toggle_knob_t: dict[str, float] = {
            key: (1.0 if bool(self._settings[key]) else 0.0)
            for key in self._toggle_keys
        }

        self._dragging_slider: str | None = None
        self._dragging_toggle: str | None = None
        self._name_focused: bool = False
        self._name_draft: str = str(self._settings["player_name"])
        self._caret_timer: float = 0.0
        self._hover_pos: tuple[int, int] = (-1, -1)
        self._status_text: str = ""
        self._status_timer: float = 0.0
        self._scroll_y: int = 0
        self._max_scroll_y: int = 0

        s = self._ui_s
        self._font_title = _load_ui_font(round(28 * s) if self._wide else round(24 * s), "bold")
        self._font_subtitle = _load_ui_font(round(13.5 * s), "regular")
        self._font_eyebrow = _load_ui_font(round(11.5 * s), "bold")
        self._font_label = _load_ui_font(round(14.5 * s), "semibold")
        self._font_hint = _load_ui_font(round(12 * s), "regular")
        self._font_value = _load_ui_font(round(13.5 * s), "bold")
        self._font_seg = _load_ui_font(round(12.5 * s), "semibold")
        self._font_input = _load_ui_font(round(15 * s), "semibold")
        self._font_button = _load_ui_font(round(14.5 * s), "bold")
        self._font_badge = _load_ui_font(round(11.5 * s), "semibold")

        self._bg_surface = self._get_background(self.width, self.height)
        self._build_layout()

    # ------------------------------------------------------------------
    # Properties & public API (backward-compatible with legacy callers)
    # ------------------------------------------------------------------

    @property
    def volume(self) -> int:
        """Current SFX / master volume percentage in [0, 100]."""
        return self._volume

    @property
    def premove_enabled(self) -> bool:
        """Whether premove is currently enabled."""
        return self._premove_enabled

    @property
    def settings(self) -> dict[str, object]:
        """Return a shallow copy of the active normalized settings dictionary."""
        return dict(self._settings)

    @property
    def _premove_knob_t(self) -> float:
        """Normalized knob position [0.0, 1.0] for the premove switch animation."""
        return self._toggle_knob_t["premove_enabled"]

    @_premove_knob_t.setter
    def _premove_knob_t(self, value: float) -> None:
        self._toggle_knob_t["premove_enabled"] = max(0.0, min(1.0, float(value)))

    def captures_escape(self) -> bool:
        """Handle Escape locally (blur text field first, else return to caller screen)."""
        return True

    def close(self) -> None:
        """Commit any pending player name edit before leaving the screen."""
        if self._name_focused:
            self._commit_player_name()

    def set_premove_enabled(self, enabled: bool) -> None:
        """Update the premove toggle state and notify listeners if changed."""
        self._set_bool_setting("premove_enabled", enabled)

    # ------------------------------------------------------------------
    # Internal state mutation
    # ------------------------------------------------------------------

    def _emit_settings_changed(self) -> None:
        if self._on_settings_changed is not None:
            self._on_settings_changed(dict(self._settings))

    def _set_slider_value(self, key: str, value: int) -> None:
        clamped = max(0, min(100, int(value)))
        if int(self._settings[key]) == clamped:
            return
        self._settings[key] = clamped
        if key == "sfx_volume":
            self._volume = clamped
            if self._on_volume_changed is not None:
                self._on_volume_changed(clamped)
        self._emit_settings_changed()

    def _set_bool_setting(self, key: str, enabled: bool) -> None:
        flag = bool(enabled)
        if bool(self._settings[key]) == flag:
            return
        self._settings[key] = flag
        if key == "premove_enabled":
            self._premove_enabled = flag
            if self._on_premove_changed is not None:
                self._on_premove_changed(flag)
        self._emit_settings_changed()

    def _set_choice_setting(self, key: str, value: object) -> None:
        if self._settings[key] == value:
            return
        self._settings[key] = value
        self._emit_settings_changed()

    def _commit_player_name(self) -> None:
        cleaned = sanitize_player_name(self._name_draft)
        self._name_draft = cleaned
        self._name_focused = False
        if self._settings["player_name"] != cleaned:
            self._settings["player_name"] = cleaned
            self._emit_settings_changed()

    def _handle_reset_defaults(self) -> None:
        prev_sfx = self._volume
        prev_premove = self._premove_enabled
        if self._on_reset_defaults is not None:
            restored = normalize_user_settings(self._on_reset_defaults())
        else:
            restored = dict(DEFAULT_USER_SETTINGS)
        self._settings = restored
        self._volume = int(restored["sfx_volume"])
        self._premove_enabled = bool(restored["premove_enabled"])
        self._name_draft = str(restored["player_name"])
        self._name_focused = False
        if self._volume != prev_sfx and self._on_volume_changed is not None:
            self._on_volume_changed(self._volume)
        if self._premove_enabled != prev_premove and self._on_premove_changed is not None:
            self._on_premove_changed(self._premove_enabled)
        if self._on_reset_defaults is None:
            self._emit_settings_changed()
        self._status_text = "Defaults restored"
        self._status_timer = 2.2

    def _set_slider_from_x(self, key: str, x: int) -> None:
        rect = self._slider_tracks[key]
        if rect.width <= 0:
            return
        ratio = (x - rect.left) / rect.width
        self._set_slider_value(key, round(max(0.0, min(1.0, ratio)) * 100))

    # ------------------------------------------------------------------
    # Cached 2x-AA surface helpers (fringe-free transparent premult)
    # ------------------------------------------------------------------

    @classmethod
    def _get_background(cls, width: int, height: int) -> pygame.Surface:
        key = (width, height)
        cached = cls._bg_cache.get(key)
        if cached is not None:
            return cached
        surf = pygame.Surface((width, height))
        strip = pygame.Surface((1, max(1, height)))
        for y in range(max(1, height)):
            col = _lerp_rgb(_BG_TOP, _BG_BOT, y / max(1, height - 1))
            strip.set_at((0, y), col)
        surf.blit(pygame.transform.scale(strip, (width, height)), (0, 0))
        if pygame.display.get_surface() is not None:
            try:
                surf = surf.convert()
            except pygame.error:
                pass
        if len(cls._bg_cache) >= 8:
            cls._bg_cache.clear()
        cls._bg_cache[key] = surf
        return surf

    @classmethod
    def _aa_round_rect(
        cls,
        size: tuple[int, int],
        fill: tuple[int, int, int],
        radius: int,
        border: tuple[int, int, int] | None = None,
        border_width: int = 1,
    ) -> pygame.Surface:
        w, h = max(1, size[0]), max(1, size[1])
        rad = max(0, min(radius, w // 2, h // 2))
        key = ("rr", w, h, fill, rad, border, border_width if border else 0)
        cached = cls._shape_cache.get(key)
        if cached is not None:
            return cached
        hi = pygame.Surface((w * 2, h * 2), pygame.SRCALPHA)
        base_rgb = border if border is not None else fill
        hi.fill((*base_rgb, 0))
        pygame.draw.rect(hi, (*fill, 255), (0, 0, w * 2, h * 2), border_radius=rad * 2)
        if border is not None and border_width > 0:
            pygame.draw.rect(
                hi,
                (*border, 255),
                (0, 0, w * 2, h * 2),
                width=border_width * 2,
                border_radius=rad * 2,
            )
        out = pygame.transform.smoothscale(hi, (w, h))
        if pygame.display.get_surface() is not None:
            try:
                out = out.convert_alpha()
            except pygame.error:
                pass
        if len(cls._shape_cache) >= 160:
            cls._shape_cache.clear()
        cls._shape_cache[key] = out
        return out

    @classmethod
    def _aa_circle(
        cls,
        diameter: int,
        fill: tuple[int, int, int],
        ring: tuple[int, int, int] | None = None,
        ring_width: int = 0,
    ) -> pygame.Surface:
        d = max(4, int(diameter))
        key = ("circ", d, fill, ring, ring_width if ring else 0)
        cached = cls._shape_cache.get(key)
        if cached is not None:
            return cached
        hi = pygame.Surface((d * 2, d * 2), pygame.SRCALPHA)
        hi.fill((*(ring if ring is not None else fill), 0))
        pygame.draw.circle(hi, (*fill, 255), (d, d), d - 1)
        if ring is not None and ring_width > 0:
            pygame.draw.circle(hi, (*ring, 255), (d, d), d - 1, width=ring_width * 2)
        out = pygame.transform.smoothscale(hi, (d, d))
        if pygame.display.get_surface() is not None:
            try:
                out = out.convert_alpha()
            except pygame.error:
                pass
        if len(cls._shape_cache) >= 160:
            cls._shape_cache.clear()
        cls._shape_cache[key] = out
        return out

    # ------------------------------------------------------------------
    # Responsive geometry (content-space coordinates -> scrolled screen rects)
    # ------------------------------------------------------------------

    def _build_layout(self) -> None:
        s = self._ui_s
        margin_x = max(18, round(40 * s)) if self._wide else max(16, round(18 * s))
        container_w = min(round(980 * s), self.width - margin_x * 2)
        container_left = (self.width - container_w) // 2
        self._container_left = container_left
        self._container_w = container_w

        header_top = max(14, round(19 * s))
        title_h = self._font_title.get_linesize()
        sub_h = self._font_subtitle.get_linesize()
        self._title_pos = (container_left, header_top)
        self._sub_pos = (container_left, header_top + title_h + max(1, round(2 * s)))
        header_bottom = self._sub_pos[1] + sub_h + max(10, round(13 * s))

        footer_h = max(38, round(40 * s))
        footer_pad_y = max(12, round(15 * s))
        footer_top = self.height - footer_pad_y - footer_h
        viewport_bottom_gap = max(10, round(12 * s))
        self._viewport = pygame.Rect(
            0,
            header_bottom,
            self.width,
            max(120, footer_top - viewport_bottom_gap - header_bottom),
        )
        self._header_line_y = header_bottom - 1
        self._footer_line_y = footer_top - max(8, round(10 * s))

        col_gap = max(14, round(18 * s))
        card_gap = max(10, round(12 * s))
        self._card_pad_x = max(16, round(20 * s))
        self._card_pad_y = max(12, round(14 * s))
        self._card_radius = max(11, round(13 * s))
        self._eyebrow_gap = max(7, round(9 * s))
        eyebrow_h = self._font_eyebrow.get_linesize()
        header_block = self._card_pad_y + eyebrow_h + self._eyebrow_gap

        sw_w = max(42, round(46 * s))
        sw_h = max(23, round(25 * s))
        track_h = max(6, round(6 * s))
        slider_row_h = max(44, round(48 * s))
        seg_h = max(31, round(33 * s))
        seg_label_gap = max(6, round(7 * s))
        seg_block_h = self._font_label.get_linesize() + seg_label_gap + seg_h
        toggle_row_h = max(42, round(46 * s))
        input_h = max(35, round(37 * s))
        swatch_tile_h = max(58, round(62 * s))
        self._seg_label_gap = seg_label_gap

        audio_h = (
            header_block
            + len(_SLIDER_SPECS) * slider_row_h
            + max(4, round(6 * s))
            + seg_block_h
            + max(10, round(12 * s))
            + toggle_row_h
            + self._card_pad_y
        )
        profile_h = (
            header_block
            + self._font_label.get_linesize()
            + max(6, round(7 * s))
            + input_h
            + max(4, round(5 * s))
            + self._font_hint.get_linesize()
            + self._card_pad_y
        )
        gameplay_h = header_block + len(_GAMEPLAY_TOGGLES) * toggle_row_h + self._card_pad_y
        appearance_h = (
            header_block
            + self._font_label.get_linesize()
            + max(6, round(7 * s))
            + swatch_tile_h
            + max(10, round(11 * s))
            + seg_block_h
            + self._card_pad_y
        )

        content_top = self._viewport.top + max(4, round(6 * s))
        if self._wide:
            col_w = (container_w - col_gap) // 2
            left_x = container_left
            right_x = container_left + col_w + col_gap
            right_w = container_w - col_w - col_gap

            left_total = audio_h + card_gap + profile_h
            right_total = gameplay_h + card_gap + appearance_h
            total_h = max(left_total, right_total)
            if total_h < self._viewport.height - round(16 * s):
                content_top = self._viewport.top + (self._viewport.height - total_h) // 2

            # Distribute extra column height smoothly into card padding (bottom edges stay flush)
            extra_left = max(0, right_total - left_total)
            extra_right = max(0, left_total - right_total)
            audio_rect = pygame.Rect(left_x, content_top, col_w, audio_h + (extra_left * 2) // 3)
            profile_rect = pygame.Rect(
                left_x,
                audio_rect.bottom + card_gap,
                col_w,
                profile_h + extra_left - (extra_left * 2) // 3,
            )
            gameplay_rect = pygame.Rect(right_x, content_top, right_w, gameplay_h + extra_right)
            appearance_rect = pygame.Rect(
                right_x, gameplay_rect.bottom + card_gap, right_w, appearance_h
            )
            content_bottom = max(profile_rect.bottom, appearance_rect.bottom) + 4
        else:
            audio_rect = pygame.Rect(container_left, content_top, container_w, audio_h)
            gameplay_rect = pygame.Rect(
                container_left, audio_rect.bottom + card_gap, container_w, gameplay_h
            )
            profile_rect = pygame.Rect(
                container_left, gameplay_rect.bottom + card_gap, container_w, profile_h
            )
            appearance_rect = pygame.Rect(
                container_left, profile_rect.bottom + card_gap, container_w, appearance_h
            )
            content_bottom = appearance_rect.bottom + max(12, round(14 * s))

        self._base_cards: dict[str, pygame.Rect] = {
            "audio": audio_rect,
            "profile": profile_rect,
            "gameplay": gameplay_rect,
            "appearance": appearance_rect,
        }
        self._base_eyebrow_pos: dict[str, tuple[int, int]] = {
            name: (rect.left + self._card_pad_x, rect.top + self._card_pad_y)
            for name, rect in self._base_cards.items()
        }

        px = self._card_pad_x
        self._base_slider_labels: dict[str, tuple[int, int]] = {}
        self._base_slider_values: dict[str, tuple[int, int]] = {}
        self._base_slider_tracks: dict[str, pygame.Rect] = {}
        ay = audio_rect.top + header_block
        inner_a = audio_rect.width - px * 2
        audio_extra_slider = max(0, (audio_rect.height - audio_h)) / (len(_SLIDER_SPECS) + 1)
        for key, _ in _SLIDER_SPECS:
            ry = round(ay)
            self._base_slider_labels[key] = (audio_rect.left + px, ry)
            self._base_slider_values[key] = (audio_rect.right - px, ry)
            track_y = ry + self._font_label.get_linesize() + max(8, round(10 * s))
            self._base_slider_tracks[key] = pygame.Rect(audio_rect.left + px, track_y, inner_a, track_h)
            ay += slider_row_h + audio_extra_slider

        ay = round(ay) + max(4, round(6 * s))
        self._base_voice_lbl_pos = (audio_rect.left + px, ay)
        well_y = ay + self._font_label.get_linesize() + self._seg_label_gap
        self._base_voice_well = pygame.Rect(audio_rect.left + px, well_y, inner_a, seg_h)
        self._base_voice_segs = self._split_segmented_rects(
            self._base_voice_well, len(_VOICE_MODE_OPTIONS), pad=3
        )

        self._base_toggle_rows: dict[str, pygame.Rect] = {}
        self._base_toggle_switches: dict[str, pygame.Rect] = {}
        self._base_toggle_dividers: list[tuple[tuple[int, int], tuple[int, int]]] = []

        lt_top = audio_rect.bottom - self._card_pad_y - toggle_row_h
        self._base_toggle_dividers.append(
            ((audio_rect.left + px, lt_top - 1), (audio_rect.right - px, lt_top - 1))
        )
        lt_row = pygame.Rect(audio_rect.left + px, lt_top, inner_a, toggle_row_h)
        self._base_toggle_rows["low_time_warning"] = lt_row
        lt_sw = pygame.Rect(0, 0, sw_w, sw_h)
        lt_sw.midright = (lt_row.right, lt_row.centery)
        self._base_toggle_switches["low_time_warning"] = lt_sw

        # Profile card (vertically comfortable inside card)
        profile_extra = max(0, profile_rect.height - profile_h) // 2
        py_pos = profile_rect.top + header_block + profile_extra
        inner_p = profile_rect.width - px * 2
        self._base_name_lbl_pos = (profile_rect.left + px, py_pos)
        self._base_name_count_pos = (profile_rect.right - px, py_pos)
        inp_y = py_pos + self._font_label.get_linesize() + max(6, round(7 * s))
        self._base_name_input = pygame.Rect(profile_rect.left + px, inp_y, inner_p, input_h)
        self._base_name_hint_pos = (
            profile_rect.left + px,
            inp_y + input_h + max(4, round(5 * s)),
        )

        # Gameplay card
        gy = gameplay_rect.top + header_block
        inner_g = gameplay_rect.width - px * 2
        avail_g_rows = gameplay_rect.height - header_block - self._card_pad_y
        actual_toggle_h = avail_g_rows / max(1, len(_GAMEPLAY_TOGGLES))
        for idx, (key, _, _) in enumerate(_GAMEPLAY_TOGGLES):
            row_top = round(gy + idx * actual_toggle_h)
            row_h = round(actual_toggle_h)
            if idx > 0:
                self._base_toggle_dividers.append(
                    ((gameplay_rect.left + px, row_top), (gameplay_rect.right - px, row_top))
                )
            row = pygame.Rect(gameplay_rect.left + px, row_top, inner_g, row_h)
            self._base_toggle_rows[key] = row
            sw = pygame.Rect(0, 0, sw_w, sw_h)
            sw.midright = (row.right, row.centery)
            self._base_toggle_switches[key] = sw

        # Appearance card
        apy = appearance_rect.top + header_block
        inner_ap = appearance_rect.width - px * 2
        self._base_theme_lbl_pos = (appearance_rect.left + px, apy)
        tile_y = apy + self._font_label.get_linesize() + max(6, round(7 * s))
        tile_gap = max(8, round(10 * s))
        tile_w = (inner_ap - tile_gap * (len(_THEME_OPTIONS) - 1)) // len(_THEME_OPTIONS)
        self._base_theme_rects: dict[str, pygame.Rect] = {}
        for idx, (theme_key, _) in enumerate(_THEME_OPTIONS):
            tx = appearance_rect.left + px + idx * (tile_w + tile_gap)
            tw = (
                appearance_rect.right - px - tx
                if idx == len(_THEME_OPTIONS) - 1
                else tile_w
            )
            self._base_theme_rects[theme_key] = pygame.Rect(tx, tile_y, tw, swatch_tile_h)

        dy = tile_y + swatch_tile_h + max(10, round(11 * s))
        self._base_display_lbl_pos = (appearance_rect.left + px, dy)
        dwell_y = dy + self._font_label.get_linesize() + self._seg_label_gap
        self._base_display_well = pygame.Rect(appearance_rect.left + px, dwell_y, inner_ap, seg_h)
        self._base_display_segs = self._split_segmented_rects(
            self._base_display_well, len(_DISPLAY_OPTIONS), pad=3
        )

        self._max_scroll_y = max(0, content_bottom - self._viewport.bottom)
        self._scroll_y = max(0, min(self._scroll_y, self._max_scroll_y))
        self._sync_screen_rects()

        # Fixed footer buttons
        btn_rad = max(8, round(10 * s))
        reset_w = min(max(138, round(168 * s)), (container_w - 12) // 2)
        done_w = min(max(128, round(164 * s)), (container_w - 12) // 2)
        reset_rect = pygame.Rect(container_left, footer_top, reset_w, footer_h)
        done_rect = pygame.Rect(container_left + container_w - done_w, footer_top, done_w, footer_h)
        self._btn_reset = Button(
            reset_rect,
            "Reset defaults",
            self._font_button,
            color=_BTN_SEC_BG,
            hover_color=_BTN_SEC_HOVER,
            text_color=_TEXT,
            border_radius=btn_rad,
            border_color=_CARD_BORDER,
            border_width=1,
            shadow_color=_SHADOW,
            press_feedback=True,
        )
        done_label = "Done" if self._return_screen == "game" else "Back"
        self._btn_back = Button(
            done_rect,
            done_label,
            self._font_button,
            color=_SAGE_ACCENT,
            hover_color=_SAGE_HOVER,
            text_color=(252, 253, 249),
            border_radius=btn_rad,
            gradient_colors=(_SAGE_ACCENT, _SAGE_DARK),
            hover_gradient_colors=(_SAGE_HOVER, _SAGE_ACCENT),
            border_color=_SAGE_BRIGHT,
            border_width=1,
            shadow_color=_SHADOW,
            press_feedback=True,
        )

    @staticmethod
    def _split_segmented_rects(
        well: pygame.Rect, count: int, pad: int = 3
    ) -> list[pygame.Rect]:
        inner_x = well.left + pad
        inner_y = well.top + pad
        inner_w = max(1, well.width - pad * 2)
        inner_h = max(1, well.height - pad * 2)
        seg_w = inner_w / max(1, count)
        rects: list[pygame.Rect] = []
        for idx in range(count):
            x0 = round(inner_x + idx * seg_w)
            x1 = round(inner_x + (idx + 1) * seg_w) if idx < count - 1 else (inner_x + inner_w)
            rects.append(pygame.Rect(x0, inner_y, max(1, x1 - x0), inner_h))
        return rects

    def _sync_screen_rects(self) -> None:
        sy = self._scroll_y
        self._slider_tracks: dict[str, pygame.Rect] = {
            k: r.move(0, -sy) for k, r in self._base_slider_tracks.items()
        }
        self._track: pygame.Rect = self._slider_tracks["sfx_volume"]
        self._toggle_switches: dict[str, pygame.Rect] = {
            k: r.move(0, -sy) for k, r in self._base_toggle_switches.items()
        }
        self._toggle_rows: dict[str, pygame.Rect] = {
            k: r.move(0, -sy) for k, r in self._base_toggle_rows.items()
        }
        self._premove_switch_rect: pygame.Rect = self._toggle_switches["premove_enabled"]
        self._voice_segs: list[pygame.Rect] = [r.move(0, -sy) for r in self._base_voice_segs]
        self._display_segs: list[pygame.Rect] = [r.move(0, -sy) for r in self._base_display_segs]
        self._theme_rects: dict[str, pygame.Rect] = {
            k: r.move(0, -sy) for k, r in self._base_theme_rects.items()
        }
        self._name_input_rect: pygame.Rect = self._base_name_input.move(0, -sy)

    # ------------------------------------------------------------------
    # BaseScreen interface
    # ------------------------------------------------------------------

    def handle_events(self, events: list[pygame.event.Event]) -> None:
        for event in events:
            if event.type == pygame.MOUSEMOTION:
                self._hover_pos = event.pos

            if event.type == pygame.KEYDOWN:
                if self._name_focused:
                    if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        self._commit_player_name()
                    elif event.key == pygame.K_ESCAPE:
                        self._name_draft = str(self._settings["player_name"])
                        self._name_focused = False
                    elif event.key == pygame.K_BACKSPACE:
                        self._name_draft = self._name_draft[:-1]
                        self._caret_timer = 0.0
                    else:
                        ch = getattr(event, "unicode", "")
                        if ch and ch.isprintable() and ch not in ("\r", "\n", "\t"):
                            remaining = MAX_PLAYER_NAME_LENGTH - len(self._name_draft)
                            if remaining > 0:
                                self._name_draft += ch[:remaining]
                                self._caret_timer = 0.0
                    continue
                if event.key == pygame.K_ESCAPE:
                    self.next_screen = self._return_screen
                    continue

            if self._max_scroll_y > 0:
                if event.type == pygame.MOUSEWHEEL:
                    self._scroll_y = max(
                        0, min(self._max_scroll_y, self._scroll_y - event.y * 36)
                    )
                    self._sync_screen_rects()
                    continue
                if event.type == pygame.MOUSEBUTTONDOWN and event.button in (4, 5):
                    delta = -36 if event.button == 4 else 36
                    self._scroll_y = max(
                        0, min(self._max_scroll_y, self._scroll_y + delta)
                    )
                    self._sync_screen_rects()
                    continue

            if self._btn_back.handle_event(event):
                if self._name_focused:
                    self._commit_player_name()
                self.next_screen = self._return_screen
                continue

            if self._btn_reset.handle_event(event):
                self._handle_reset_defaults()
                continue

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                pos = event.pos
                in_viewport = self._viewport.collidepoint(pos)
                if in_viewport and self._name_input_rect.collidepoint(pos):
                    self._name_focused = True
                    self._name_draft = str(self._settings["player_name"])
                    self._caret_timer = 0.0
                    continue
                if self._name_focused:
                    self._commit_player_name()
                if not in_viewport:
                    continue

                hit_slider = False
                hit_pad_y = max(14, round(18 * self._ui_s))
                for key, rect in self._slider_tracks.items():
                    if rect.inflate(16, hit_pad_y * 2).collidepoint(pos):
                        self._dragging_slider = key
                        self._set_slider_from_x(key, pos[0])
                        hit_slider = True
                        break
                if hit_slider:
                    continue

                hit_seg = False
                for (mode_val, _), rect in zip(_VOICE_MODE_OPTIONS, self._voice_segs):
                    if rect.collidepoint(pos):
                        self._set_choice_setting("voice_mode", mode_val)
                        hit_seg = True
                        break
                if hit_seg:
                    continue

                for (fs_val, _), rect in zip(_DISPLAY_OPTIONS, self._display_segs):
                    if rect.collidepoint(pos):
                        self._set_bool_setting("fullscreen", fs_val)
                        hit_seg = True
                        break
                if hit_seg:
                    continue

                hit_theme = False
                for theme_key, rect in self._theme_rects.items():
                    if rect.collidepoint(pos):
                        self._set_choice_setting("board_theme", theme_key)
                        hit_theme = True
                        break
                if hit_theme:
                    continue

                for key, sw_rect in self._toggle_switches.items():
                    row_rect = self._toggle_rows[key]
                    if sw_rect.inflate(16, 12).collidepoint(pos) or row_rect.collidepoint(pos):
                        self._dragging_toggle = key
                        self._set_bool_setting(key, not bool(self._settings[key]))
                        break

            elif event.type == pygame.MOUSEMOTION:
                if self._dragging_slider is not None:
                    self._set_slider_from_x(self._dragging_slider, event.pos[0])
                elif self._dragging_toggle is not None:
                    sw = self._toggle_switches[self._dragging_toggle]
                    if event.pos[0] < sw.left - 4:
                        self._set_bool_setting(self._dragging_toggle, False)
                    elif event.pos[0] > sw.right + 4:
                        self._set_bool_setting(self._dragging_toggle, True)

            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                self._dragging_slider = None
                self._dragging_toggle = None

    def update(self, dt: float) -> None:
        clamped_dt = min(max(0.0, float(dt)), 0.05)
        self._btn_back.update(clamped_dt)
        self._btn_reset.update(clamped_dt)
        step = 1.0 - math.exp(-16.0 * clamped_dt)
        for key in self._toggle_keys:
            target = 1.0 if bool(self._settings[key]) else 0.0
            cur = self._toggle_knob_t[key]
            cur += (target - cur) * step
            if abs(target - cur) < 1e-4:
                cur = target
            self._toggle_knob_t[key] = cur
        if self._name_focused:
            self._caret_timer = (self._caret_timer + clamped_dt) % 1.0
        if self._status_timer > 0.0:
            self._status_timer = max(0.0, self._status_timer - clamped_dt)
            if self._status_timer == 0.0:
                self._status_text = ""

    def draw(self) -> None:
        s = self._ui_s
        sy = self._scroll_y
        self.screen.blit(self._bg_surface, (0, 0))

        # Header
        title_surf = self._font_title.render("Settings", True, _TEXT_BRIGHT)
        self.screen.blit(title_surf, self._title_pos)
        sub_msg = (
            "Match paused — changes apply when you return"
            if self._return_screen == "game"
            else "Preferences save automatically"
        )
        sub_surf = self._font_subtitle.render(sub_msg, True, _MUTED)
        self.screen.blit(sub_surf, self._sub_pos)

        if self._wide:
            esc_surf = self._font_badge.render("Esc to return", True, _MUTED)
            pill_w = esc_surf.get_width() + round(20 * s)
            pill_h = esc_surf.get_height() + round(10 * s)
            pill_rect = pygame.Rect(
                self._container_left + self._container_w - pill_w,
                self._title_pos[1] + max(0, (title_surf.get_height() - pill_h) // 2 + 2),
                pill_w,
                pill_h,
            )
            self.screen.blit(
                self._aa_round_rect(pill_rect.size, _WELL_BG, pill_h // 2, _WELL_BORDER, 1),
                pill_rect.topleft,
            )
            self.screen.blit(esc_surf, esc_surf.get_rect(center=pill_rect.center))

        if self._max_scroll_y > 0:
            pygame.draw.line(
                self.screen,
                _DIVIDER,
                (self._container_left, self._header_line_y),
                (self._container_left + self._container_w, self._header_line_y),
                1,
            )

        # Scrollable card region
        prev_clip = self.screen.get_clip()
        self.screen.set_clip(self._viewport)

        eyebrows = {
            "audio": "AUDIO",
            "profile": "PROFILE",
            "gameplay": "GAMEPLAY",
            "appearance": "APPEARANCE",
        }
        for name, base_rect in self._base_cards.items():
            rect = base_rect.move(0, -sy)
            if not rect.colliderect(self._viewport):
                continue
            card_surf = self._aa_round_rect(
                rect.size, _CARD_BG, self._card_radius, _CARD_BORDER, 1
            )
            self.screen.blit(card_surf, rect.topleft)
            ex, ey = self._base_eyebrow_pos[name]
            eb_surf = self._font_eyebrow.render(eyebrows[name], True, _EYEBROW)
            self.screen.blit(eb_surf, (ex, ey - sy))

        # Subtle dividers inside cards
        for p0, p1 in self._base_toggle_dividers:
            pygame.draw.line(self.screen, _DIVIDER, (p0[0], p0[1] - sy), (p1[0], p1[1] - sy), 1)

        # Audio sliders
        knob_d = max(16, round(18 * s))
        for key, label in _SLIDER_SPECS:
            val = int(self._settings[key])
            lx, ly = self._base_slider_labels[key]
            vx, vy = self._base_slider_values[key]
            self.screen.blit(self._font_label.render(label, True, _TEXT), (lx, ly - sy))
            val_col = _SAGE_BRIGHT if val > 0 else _MUTED
            val_surf = self._font_value.render(f"{val}%", True, val_col)
            self.screen.blit(val_surf, val_surf.get_rect(topright=(vx, vy - sy)))

            tr = self._slider_tracks[key]
            rad = max(2, tr.height // 2)
            self.screen.blit(self._aa_round_rect(tr.size, _WELL_BG, rad, _WELL_BORDER, 1), tr.topleft)
            fill_w = round(tr.width * val / 100.0)
            if fill_w >= 4:
                self.screen.blit(self._aa_round_rect((fill_w, tr.height), _SAGE_ACCENT, rad), tr.topleft)
            knob_x = tr.left + fill_w
            is_active = self._dragging_slider == key or tr.inflate(14, 24).collidepoint(self._hover_pos)
            ring_col = _SAGE_BRIGHT if is_active else _SAGE_DARK
            knob_surf = self._aa_circle(knob_d, _KNOB_COLOR, ring_col, 2)
            self.screen.blit(knob_surf, knob_surf.get_rect(center=(knob_x, tr.centery)))

        # Bot commentary segmented control
        vlx, vly = self._base_voice_lbl_pos
        self.screen.blit(self._font_label.render("Bot commentary", True, _TEXT), (vlx, vly - sy))
        self._draw_segmented_bar(
            self._base_voice_well.move(0, -sy),
            self._voice_segs,
            _VOICE_MODE_OPTIONS,
            self._settings["voice_mode"],
        )

        # Low-time warning toggle + gameplay toggles
        self._draw_toggle_row(
            "low_time_warning",
            "Low-time warning",
            "Soft tick under 15 seconds",
        )
        for key, label, hint in _GAMEPLAY_TOGGLES:
            self._draw_toggle_row(key, label, hint)

        # Player name input
        nlx, nly = self._base_name_lbl_pos
        ncx, ncy = self._base_name_count_pos
        self.screen.blit(self._font_label.render("Player name", True, _TEXT), (nlx, nly - sy))
        shown_text = self._name_draft if self._name_focused else str(self._settings["player_name"])
        if self._name_focused:
            cnt_surf = self._font_hint.render(
                f"{len(self._name_draft)}/{MAX_PLAYER_NAME_LENGTH}", True, _SAGE_BRIGHT
            )
            self.screen.blit(cnt_surf, cnt_surf.get_rect(topright=(ncx, ncy - sy + 2)))
        inp = self._name_input_rect
        inp_border = _SAGE_ACCENT if self._name_focused else (
            _TRACK_BORDER_OFF if inp.collidepoint(self._hover_pos) else _WELL_BORDER
        )
        inp_bw = 2 if self._name_focused else 1
        self.screen.blit(
            self._aa_round_rect(inp.size, _WELL_BG, max(7, round(9 * s)), inp_border, inp_bw),
            inp.topleft,
        )
        txt_pad_x = max(12, round(13 * s))
        display_str = shown_text if shown_text else DEFAULT_PLAYER_NAME
        display_col = _TEXT_BRIGHT if shown_text else _MUTED
        txt_surf = self._font_input.render(display_str, True, display_col)
        inner_clip = inp.inflate(-txt_pad_x * 2, -4)
        self.screen.set_clip(inner_clip.clip(self._viewport))
        txt_rect = txt_surf.get_rect(midleft=(inner_clip.left, inp.centery))
        if self._name_focused and txt_surf.get_width() > inner_clip.width - 4:
            txt_rect.right = inner_clip.right - 4
        self.screen.blit(txt_surf, txt_rect)
        if self._name_focused and self._caret_timer < 0.55:
            caret_x = inner_clip.left if not shown_text else txt_rect.right + 1
            caret_h = max(14, round(self._font_input.get_height() * 0.85))
            pygame.draw.line(
                self.screen,
                _SAGE_BRIGHT,
                (caret_x, inp.centery - caret_h // 2),
                (caret_x, inp.centery + caret_h // 2),
                2,
            )
        self.screen.set_clip(self._viewport)
        hx, hy = self._base_name_hint_pos
        hint_msg = (
            "Press Enter to save or Esc to cancel"
            if self._name_focused
            else "Shown beside your board clock and inside exported PGNs"
        )
        self.screen.blit(self._font_hint.render(hint_msg, True, _MUTED), (hx, hy - sy))

        # Board theme mini-checkerboard picker
        tlx, tly = self._base_theme_lbl_pos
        self.screen.blit(self._font_label.render("Board theme", True, _TEXT), (tlx, tly - sy))
        active_theme = str(self._settings["board_theme"])
        for theme_key, label in _THEME_OPTIONS:
            tile = self._theme_rects[theme_key]
            selected = theme_key == active_theme
            hovered = tile.collidepoint(self._hover_pos)
            fill = _SAGE_FILL if selected else (_SEG_HOVER if hovered else _WELL_BG)
            border = _SAGE_ACCENT if selected else (_TRACK_BORDER_OFF if hovered else _WELL_BORDER)
            bw = 2 if selected else 1
            self.screen.blit(
                self._aa_round_rect(tile.size, fill, max(8, round(10 * s)), border, bw),
                tile.topleft,
            )
            sw_sz = max(24, min(round(28 * s), tile.height - self._font_seg.get_linesize() - 14))
            half = sw_sz // 2
            sw_sz = half * 2
            sx = tile.centerx - half
            sy_box = tile.top + max(6, round(7 * s))
            theme_def = BOARD_THEMES[theme_key]
            light_sq = theme_def["light_sq"][:3]
            dark_sq = theme_def["dark_sq"][:3]
            pygame.draw.rect(self.screen, light_sq, (sx, sy_box, half, half))
            pygame.draw.rect(self.screen, dark_sq, (sx + half, sy_box, half, half))
            pygame.draw.rect(self.screen, dark_sq, (sx, sy_box + half, half, half))
            pygame.draw.rect(self.screen, light_sq, (sx + half, sy_box + half, half, half))
            pygame.draw.rect(
                self.screen,
                _SAGE_BRIGHT if selected else (28, 26, 23),
                (sx - 1, sy_box - 1, sw_sz + 2, sw_sz + 2),
                width=1,
                border_radius=2,
            )
            lbl_surf = self._font_seg.render(label, True, _TEXT_BRIGHT if selected else _MUTED)
            self.screen.blit(
                lbl_surf,
                lbl_surf.get_rect(midbottom=(tile.centerx, tile.bottom - max(6, round(7 * s)))),
            )

        # Display mode segmented control
        dlx, dly = self._base_display_lbl_pos
        self.screen.blit(
            self._font_label.render("Display mode  (F11)", True, _TEXT), (dlx, dly - sy)
        )
        self._draw_segmented_bar(
            self._base_display_well.move(0, -sy),
            self._display_segs,
            _DISPLAY_OPTIONS,
            bool(self._settings["fullscreen"]),
        )

        # Slim scroll indicator when scrollable
        if self._max_scroll_y > 0:
            sb_w = 5
            sb_x = self._container_left + self._container_w + 6
            if sb_x + sb_w < self.width - 2:
                track_h = self._viewport.height - 12
                total_h = self._viewport.height + self._max_scroll_y
                thumb_h = max(28, round(track_h * (self._viewport.height / max(1, total_h))))
                frac = self._scroll_y / max(1, self._max_scroll_y)
                thumb_y = self._viewport.top + 6 + round((track_h - thumb_h) * frac)
                pygame.draw.rect(
                    self.screen,
                    _TRACK_OFF,
                    (sb_x, thumb_y, sb_w, thumb_h),
                    border_radius=sb_w // 2,
                )

        self.screen.set_clip(prev_clip)

        if self._max_scroll_y > 0:
            pygame.draw.line(
                self.screen,
                _DIVIDER,
                (self._container_left, self._footer_line_y),
                (self._container_left + self._container_w, self._footer_line_y),
                1,
            )

        self._btn_reset.draw(self.screen)
        self._btn_back.draw(self.screen)
        if self._status_text:
            st_surf = self._font_subtitle.render(self._status_text, True, _SAGE_BRIGHT)
            self.screen.blit(
                st_surf,
                st_surf.get_rect(center=(self.width // 2, self._btn_back.base_rect.centery)),
            )

    def _draw_segmented_bar(
        self,
        well: pygame.Rect,
        seg_rects: list[pygame.Rect],
        options: tuple[tuple[object, str], ...],
        active_value: object,
    ) -> None:
        rad = max(7, round(9 * self._ui_s))
        self.screen.blit(
            self._aa_round_rect(well.size, _WELL_BG, rad, _WELL_BORDER, 1),
            well.topleft,
        )
        for (value, label), rect in zip(options, seg_rects):
            selected = value == active_value
            hovered = rect.collidepoint(self._hover_pos)
            if selected:
                self.screen.blit(
                    self._aa_round_rect(rect.size, _SAGE_FILL, max(5, rad - 2), _SAGE_ACCENT, 1),
                    rect.topleft,
                )
            elif hovered:
                self.screen.blit(
                    self._aa_round_rect(rect.size, _SEG_HOVER, max(5, rad - 2)),
                    rect.topleft,
                )
            txt = self._font_seg.render(label, True, _TEXT_BRIGHT if selected else _MUTED)
            self.screen.blit(txt, txt.get_rect(center=rect.center))

    def _draw_toggle_row(self, key: str, label: str, hint: str) -> None:
        row = self._toggle_rows[key]
        sw = self._toggle_switches[key]
        max_txt_w = max(80, sw.left - row.left - max(10, round(12 * self._ui_s)))

        lbl_surf = self._font_label.render(label, True, _TEXT)
        hint_surf = self._render_ellipsized(hint, self._font_hint, _MUTED, max_txt_w)
        gap = max(1, round(2 * self._ui_s))
        total_h = lbl_surf.get_height() + gap + hint_surf.get_height()
        top_y = row.centery - total_h // 2
        self.screen.blit(lbl_surf, (row.left, top_y))
        self.screen.blit(hint_surf, (row.left, top_y + lbl_surf.get_height() + gap))

        t = self._toggle_knob_t[key]
        track_col = _lerp_rgb(_TRACK_OFF, _SAGE_ACCENT, t)
        border_col = _lerp_rgb(_TRACK_BORDER_OFF, _SAGE_BRIGHT, t)
        self.screen.blit(
            self._aa_round_rect(sw.size, track_col, sw.height // 2, border_col, 1),
            sw.topleft,
        )
        pad = 3
        knob_d = max(14, sw.height - pad * 2)
        min_x = sw.left + pad + knob_d / 2.0
        max_x = sw.right - pad - knob_d / 2.0
        knob_x = round(min_x + (max_x - min_x) * t)
        knob_surf = self._aa_circle(knob_d, _KNOB_COLOR)
        self.screen.blit(knob_surf, knob_surf.get_rect(center=(knob_x, sw.centery)))

    @staticmethod
    def _render_ellipsized(
        text: str,
        font: pygame.font.Font,
        color: tuple[int, int, int],
        max_width: int,
    ) -> pygame.Surface:
        if font.size(text)[0] <= max_width:
            return font.render(text, True, color)
        clipped = text
        while len(clipped) > 1 and font.size(clipped + "...")[0] > max_width:
            clipped = clipped[:-1]
        return font.render(clipped.rstrip() + "...", True, color)

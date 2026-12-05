"""Unit tests for others.setup_stockfish and missing-Stockfish startup warning."""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import patch
import urllib.error
import zipfile

import main
from others import setup_stockfish


def test_verify_sha256_accepts_match_and_deletes_mismatch(tmp_path: Path) -> None:
    good = tmp_path / "good.bin"
    good.write_bytes(b"stockfish-test-bytes")
    expected = hashlib.sha256(b"stockfish-test-bytes").hexdigest()

    ok, actual = setup_stockfish.verify_sha256(good, expected)
    assert ok is True
    assert actual == expected
    assert good.is_file()

    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"corrupted-bytes")
    ok_bad, actual_bad = setup_stockfish.verify_sha256(bad, expected)
    assert ok_bad is False
    assert actual_bad != expected
    assert not bad.exists(), "Corrupted file must be deleted on hash mismatch"


def test_ensure_stockfish_noop_when_already_present(tmp_path: Path) -> None:
    target = tmp_path / "stockfish.exe"
    target.write_bytes(b"existing-binary")
    with patch.object(setup_stockfish, "_download_with_progress") as dl:
        assert setup_stockfish.ensure_stockfish(target) is True
        dl.assert_not_called()


def test_ensure_stockfish_handles_network_failure_with_manual_usb_hint(
    tmp_path: Path, capsys
) -> None:
    target = tmp_path / "engine" / "stockfish.exe"
    with patch.object(
        setup_stockfish,
        "_download_with_progress",
        side_effect=urllib.error.URLError("School firewall blocked host"),
    ):
        assert setup_stockfish.ensure_stockfish(target) is False
    assert not target.exists()
    out = capsys.readouterr().out
    assert "USB" in out
    assert setup_stockfish.STOCKFISH_RELEASE_URL in out


def test_ensure_stockfish_extracts_and_verifies_both_hashes(tmp_path: Path) -> None:
    target = tmp_path / "engine" / "stockfish.exe"
    fake_exe_bytes = b"MZ-fake-stockfish-19-binary"
    fake_exe_hash = hashlib.sha256(fake_exe_bytes).hexdigest()

    archive_src = tmp_path / "source.zip"
    with zipfile.ZipFile(archive_src, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("stockfish/stockfish-windows-x86-64-universal.exe", fake_exe_bytes)
    archive_bytes = archive_src.read_bytes()
    archive_hash = hashlib.sha256(archive_bytes).hexdigest()

    def _fake_download(_url: str, dest: Path, timeout: int = 30) -> None:
        dest.write_bytes(archive_bytes)

    with patch.object(setup_stockfish, "_download_with_progress", side_effect=_fake_download), patch.object(
        setup_stockfish, "STOCKFISH_ARCHIVE_SHA256", archive_hash
    ), patch.object(setup_stockfish, "STOCKFISH_BINARY_SHA256", fake_exe_hash):
        assert setup_stockfish.ensure_stockfish(target) is True

    assert target.is_file()
    assert target.read_bytes() == fake_exe_bytes


def test_ensure_stockfish_aborts_and_deletes_on_archive_hash_mismatch(tmp_path: Path) -> None:
    target = tmp_path / "engine" / "stockfish.exe"

    def _fake_download(_url: str, dest: Path, timeout: int = 30) -> None:
        dest.write_bytes(b"tampered-zip-payload")

    with patch.object(setup_stockfish, "_download_with_progress", side_effect=_fake_download):
        assert setup_stockfish.ensure_stockfish(target) is False
    assert not target.exists()


def test_startup_self_check_warns_when_stockfish_missing() -> None:
    with patch.object(main, "get_stockfish_path", return_value=None):
        warnings = main._run_startup_self_check()
    assert any("Stockfish" in w for w in warnings)


def test_config_frozen_paths_and_user_data_dir(tmp_path: Path, monkeypatch) -> None:
    from others import config

    bundle = tmp_path / "meipass_bundle"
    bundle.mkdir()
    monkeypatch.setattr(main.sys, "frozen", True, raising=False)
    monkeypatch.setattr(main.sys, "_MEIPASS", str(bundle), raising=False)
    assert config.resolve_base_dir() == bundle.resolve()

    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))
    monkeypatch.setattr(config.sys, "platform", "win32")
    assert config.get_user_data_dir() == tmp_path / "roaming" / "ChessKen"
    assert config.get_writable_data_dir() == tmp_path / "roaming" / "ChessKen"

    monkeypatch.setattr(config.sys, "platform", "darwin")
    assert config.get_user_data_dir().parts[-3:] == ("Library", "Application Support", "ChessKen")

    monkeypatch.setattr(config.sys, "platform", "linux")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    assert config.get_user_data_dir() == tmp_path / "xdg" / "ChessKen"


def test_book_db_read_only_uri_query(tmp_path: Path) -> None:
    import os
    import shutil
    import stat

    from calibration.build_book import query_book_moves
    from others.config import BOOK_DB_PATH

    ro_dir = tmp_path / "chess café #1"
    ro_dir.mkdir()
    db_copy = ro_dir / "ken_book.db"
    shutil.copy2(BOOK_DB_PATH, db_copy)
    os.chmod(db_copy, stat.S_IREAD)
    try:
        moves = query_book_moves(
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -",
            side="white",
            tier="focus",
            db_path=db_copy,
        )
        assert len(moves) > 0
    finally:
        os.chmod(db_copy, stat.S_IWRITE)


def test_selfcheck_pass_and_missing_stockfish(tmp_path: Path, capsys) -> None:
    rc_ok = main.run_selfcheck(write_log=True, log_dir=tmp_path)
    out_ok = capsys.readouterr().out
    assert rc_ok == 0
    assert "Overall:      PASS" in out_ok
    log_file = tmp_path / "selfcheck.log"
    assert log_file.is_file()
    assert "Stockfish:    [OK]" in log_file.read_text(encoding="utf-8")

    with patch.object(main, "get_stockfish_path", return_value=None):
        rc_fail = main.run_selfcheck(write_log=False)
    out_fail = capsys.readouterr().out
    assert rc_fail == 1
    assert "Stockfish:    [MISSING]" in out_fail


def test_setup_stockfish_platform_asset_mapping_and_targz(tmp_path: Path) -> None:
    import io
    import tarfile

    win_a = setup_stockfish.resolve_platform_asset("win32", "AMD64")
    lin_a = setup_stockfish.resolve_platform_asset("linux", "x86_64")
    mac_a = setup_stockfish.resolve_platform_asset("darwin", "arm64")
    assert win_a is not None and win_a["archive"] == "stockfish-windows-x86-64-universal.zip"
    assert lin_a is not None and lin_a["archive"] == "stockfish-linux-x86-64-universal.tar.gz"
    assert mac_a is not None and mac_a["archive"] == "stockfish-macos-universal.tar.gz"

    fake_bin = b"\x7fELF-fake-stockfish-linux"
    tar_src = tmp_path / "sf.tar.gz"
    with tarfile.open(tar_src, "w:gz") as tf:
        info = tarfile.TarInfo("stockfish/stockfish-linux-x86-64-universal")
        info.size = len(fake_bin)
        tf.addfile(info, io.BytesIO(fake_bin))
    tar_bytes = tar_src.read_bytes()
    tar_hash = hashlib.sha256(tar_bytes).hexdigest()

    dest = tmp_path / "engine" / "stockfish"
    patched_assets = dict(setup_stockfish.STOCKFISH_PLATFORM_ASSETS)
    patched_assets[("linux", "x86_64")] = {
        "archive": "stockfish-linux-x86-64-universal.tar.gz",
        "archive_sha256": tar_hash,
        "binary_sha256": None,
        "target_name": "stockfish",
    }

    def _fake_dl(_url: str, d: Path, timeout: int = 30) -> None:
        d.write_bytes(tar_bytes)

    with patch.object(setup_stockfish, "STOCKFISH_PLATFORM_ASSETS", patched_assets), patch.object(
        setup_stockfish, "_download_with_progress", side_effect=_fake_dl
    ):
        assert setup_stockfish.ensure_stockfish(dest, plat="linux", machine="x86_64") is True
    assert dest.read_bytes() == fake_bin


def test_game_screen_shows_notice_on_fallback_move() -> None:
    import os
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    import chess
    import pygame
    from bots.ken_bot import KenBot
    from screens.game import GameScreen
    from screens.opponent_select import _BOTS

    class _FallbackWorker:
        def __init__(self) -> None:
            self.last_move_source = "fallback"
            self.last_compute_seconds = 0.01
            self._moves = [chess.Move.from_uci("e7e5")]

        def request_move(self, board, delay_seconds=0.0, player_move_context=None) -> None:
            pass

        def request_position_eval(self, board) -> None:
            pass

        def poll_move(self):
            return self._moves.pop(0) if self._moves else None

        def poll_player_eval(self):
            return None

        def stop(self) -> None:
            pass

    pygame.init()
    surf = pygame.display.set_mode((1280, 720))
    gs = GameScreen(surf, dict(_BOTS[0]))
    gs._bot = KenBot("Sick Ken", log_provenance=False)
    gs._bot_worker = _FallbackWorker()
    gs._selected_side = "White"
    gs._start_match()
    gs._apply_player_move(chess.E2, chess.E4, None, animate=False)
    for _ in range(5):
        gs.update(1 / 60.0)
    assert gs._fallback_notified is True
    assert gs._notice_text is not None and "fallback" in gs._notice_text.lower()
    gs.close()


def test_stockfish_engine_lock_and_atexit_tracking() -> None:
    from engine.stockfish_engine import StockfishEngine, _ACTIVE_ENGINES

    eng = StockfishEngine(threads=1, hash_mb=32)
    eng.start()
    try:
        assert eng in _ACTIVE_ENGINES
        assert hasattr(eng, "_lock")
    finally:
        eng.stop()
    assert eng not in _ACTIVE_ENGINES

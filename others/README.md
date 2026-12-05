# ChessIQ

Personalized AI chess platform in Python & Pygame-CE with style-calibrated bots trained on real over-the-board and online games.

## Running on Windows (Primary)

1. **Install Python:** Install Python 3.10+ from https://www.python.org/downloads/ (check **"Add Python to PATH"** during installation; no admin rights needed if installed for the current user).
2. **Launch the game:** Double-click `others\run_game.bat` (or run `.\others\run_game.bat` in PowerShell / Command Prompt).
3. **What happens on first run:**
   - Verifies Python 3.10+ and creates a local `.venv` in the project folder (no admin rights required).
   - Installs dependencies from `others/requirements.txt` (`pygame-ce`, `python-chess`, `numpy`). Subsequent launches skip `pip install` when already installed, so the game launches offline. Pass `--update` to force a reinstall.
   - Checks for `engine/stockfish.exe`. If missing, automatically downloads the pinned official **Stockfish 19** Windows x86-64 universal build (`sf_19`) from GitHub Releases, verifies its SHA-256 hash, and extracts `engine/stockfish.exe`.
   - Launches `main.py` with Windows DPI awareness enabled so the board renders crisply at 100%, 125%, and 150% display scaling.
4. **USB / Offline fallback (if a school network blocks downloads):**
   - Copy `engine\stockfish.exe` from another PC onto a USB drive and paste it into `engine\stockfish.exe`.
   - Alternatively, manually download `stockfish-windows-x86-64-universal.zip` from https://github.com/official-stockfish/Stockfish/releases/tag/sf_19, extract the `.exe`, and save it as `engine\stockfish.exe`.
   - If Stockfish is missing or fails to run, ChessIQ displays a clear warning banner / in-game notice instead of silently falling back to the basic heuristic bot.

## Running on Linux / macOS (Source, Best Effort)

1. **Prerequisites:** Python 3.10+ (`python3` and `python3-venv`). On minimal Linux desktops, ensure SDL2 system libraries (`libsdl2-2.0-0`, `libsdl2-image-2.0-0`, `libsdl2-mixer-2.0-0`) are installed if needed.
2. **Launch:**
   ```bash
   chmod +x others/run_game.sh
   ./others/run_game.sh
   ```
   The script creates `.venv`, installs `others/requirements.txt` only when missing (offline-safe afterward), downloads and SHA-256 verifies the official Stockfish 19 archive for Linux x64 or macOS Universal (`engine/stockfish`, marked executable), and starts `main.py`.
3. **macOS Gatekeeper note:** If macOS blocks the downloaded Stockfish binary, allow it or run:
   ```bash
   xattr -d com.apple.quarantine engine/stockfish
   ```

## Diagnostics (`--selfcheck`)

Run a quick non-interactive check on any computer (writes `selfcheck.log` to your per-user ChessKen folder and exits without opening the game):

- **Windows:** `.\others\run_game.bat --selfcheck` (or `.\.venv\Scripts\python.exe main.py --selfcheck`)
- **Linux / macOS:** `./others/run_game.sh --selfcheck` (or `.venv/bin/python main.py --selfcheck`)

Send the printed output or `selfcheck.log` when reporting issues on another PC.

## Stockfish 19 Compatibility, Antivirus & License

- ChessIQ uses the official **Stockfish 19 (`sf_19`)** universal binary, which auto-selects the fastest supported CPU instruction set down to `SSE4.1 + POPCNT` (very old pre-2009 CPUs without SSE4.1/POPCNT are not supported and will be flagged by `--selfcheck`).
- Because the official Windows universal Stockfish executable is UPX-packed and unsigned (as is an unsigned Windows `.exe` distribution), Windows SmartScreen or strict school antivirus software may prompt or quarantine it on first launch. Verify its SHA-256 hash with `others/setup_stockfish.py` and allowlist `engine/stockfish.exe` if needed.
- **License:** Stockfish is free software licensed under the **GNU General Public License v3.0 (GPL-3.0)**. Stockfish is downloaded directly from its official release and is not committed to this repository.
  - Official Stockfish source code & license: https://github.com/official-stockfish/Stockfish
  - Official Stockfish 19 release: https://github.com/official-stockfish/Stockfish/releases/tag/sf_19

Chess Ken — How to Run & Play (Windows Portable Edition)
========================================================

1. HOW TO RUN THE GAME
----------------------
1. Extract the ENTIRE ZIP file first:
   - Right-click the ZIP file -> click "Extract All..." -> click "Extract".
   - Do NOT double-click ChessKen.exe directly from inside the ZIP window.
   - Do NOT move ChessKen.exe out by itself — keep it next to the "_internal"
     folder inside the extracted "ChessKen" folder.
2. Open the extracted "ChessKen" folder and double-click:
     ChessKen.exe
   (It is the ONLY .exe file in the folder.)

WINDOWS SMARTSCREEN WARNING
---------------------------
Because this build is not code-signed yet, Windows may show a blue screen
saying "Windows protected your PC". To open the game:
  1. Click "More info"
  2. Click "Run anyway"


2. STARTING A MATCH
-------------------
- From the Dashboard:
    * Click PLAY to choose a bot opponent.
    * Click SETTINGS to adjust Music / Audio Volume or toggle Premove on/off.
    * Click EXIT to close the game.
- Choose your Bot Opponent:
    * Sick Ken      (ELO 1350) — Lighter play with occasional tactical errors.
    * Focus Ken     (ELO 1800) — Balanced, sharp club-level play.
    * Condition Ken (ELO 2350) — Peak form and strongest tactical play.
- Match Setup:
    * Choose a Time Control (No Timer, Bullet, Blitz, or Rapid).
    * Choose your side: White, Random, or Black.
    * Click PLAY to start the match!


3. HOW TO PLAY & CONTROLS
-------------------------
Moving Pieces (Mouse):
  - Click-to-Move : Left-click your piece, then left-click a highlighted square.
  - Drag-and-Drop : Left-click and drag your piece onto a legal square.
  - Promotion     : When your pawn reaches the last rank, click Queen, Rook,
                    Bishop, or Knight in the popup (press Esc to cancel).

Premoves (Queue Moves While Bot Thinks):
  - While it is the bot's turn, you can queue one or more next moves ahead
    (enabled by default; toggle in Dashboard -> Settings -> Premove).
  - Press Esc or right-click to cancel queued premoves.

Board Annotations (Arrows & Square Highlights):
  - Right-click a square to highlight it; right-click and drag to draw an arrow.
  - Hold Shift (green), Ctrl (blue), or Alt (yellow) for alternate colors.
  - Left-click anywhere on the board to clear your arrows/highlights.

Reviewing Moves & Match Options:
  - Click any move in the right-hand move list, or use the < / > buttons below
    the move list to step backward and forward through the game.
  - Click the top-right menu button (≡) for Resume, Resign, Offer Draw,
    Restart, or Exit back to the Dashboard.
  - When a game ends, click Rematch (or press Enter), Change Bot, or close
    the popup (X / Esc) to inspect the final board.

Keyboard Shortcuts:
  - M                : Mute / Unmute sound during a match
  - Left / Right     : Step backward / forward in move review
  - Home / Up        : Jump to the start of the game
  - End / Down       : Jump back to the live board position
  - Esc              : Cancel drag / promotion / premoves, exit review, or
                       close open menus/dialogs
  - Enter            : Start a Rematch when the Game Over popup is open
  - F3               : Toggle FPS / performance overlay


4. NOTE ON BOT PERFORMANCE
--------------------------
Bot strength can vary slightly on slower or busy PCs because Stockfish uses
short time budgets. If Stockfish cannot start on your CPU, the game shows a
notice banner and switches to a built-in fallback bot.


5. WHERE FILES ARE SAVED & HOW TO UNINSTALL
-------------------------------------------
Chess Ken never writes inside the game folder. Logs and diagnostics are saved
under:
  %APPDATA%\ChessKen
  (Usually: C:\Users\<YourName>\AppData\Roaming\ChessKen)

To uninstall:
  1. Delete the extracted "ChessKen" folder.
  2. Delete "%APPDATA%\ChessKen" (optional, removes saved logs).


6. IF SOMETHING GOES WRONG (WHAT TO SEND)
-----------------------------------------
1. Open Command Prompt inside the extracted "ChessKen" folder and run:
     ChessKen.exe --selfcheck
   This writes a diagnostic report to:
     %APPDATA%\ChessKen\selfcheck.log
2. Send:
   - %APPDATA%\ChessKen\selfcheck.log (and chessken.log if present)
   - Your Windows version (e.g. Windows 10/11 64-bit)
   - Your CPU model
   - Your screen resolution and Windows scaling (e.g. 1920x1080 @ 125%)
   - A short description of what happened (and a screenshot if visual)

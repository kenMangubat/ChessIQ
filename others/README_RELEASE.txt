Chess Ken — Windows Portable Build
==================================

HOW TO RUN
----------
1. Extract the ENTIRE zip file first (right-click the zip -> Extract All...).
   - Do NOT double-click ChessKen.exe directly from inside the zip file.
   - Do NOT copy only ChessKen.exe out by itself — it needs the "_internal"
     folder next to it to run.
2. Open the extracted "ChessKen" folder and double-click "ChessKen.exe".

WINDOWS SMARTSCREEN WARNING
---------------------------
Windows may show "Windows protected your PC" because this test build is not
code-signed yet. To run it:
  1. Click "More info"
  2. Click "Run anyway"

NOTE ON BOT PERFORMANCE
-----------------------
Bot strength can vary slightly on slower or busy PCs because Stockfish search
uses short time budgets. If Stockfish cannot start on your CPU, the game will
show a notice banner and fall back to a lightweight built-in bot.

WHERE FILES ARE SAVED
---------------------
Chess Ken never writes inside the game folder. Your logs and diagnostic files
are saved under:
  %APPDATA%\ChessKen
  (For example: C:\Users\<YourName>\AppData\Roaming\ChessKen)

HOW TO UNINSTALL
----------------
1. Delete the extracted "ChessKen" folder.
2. Delete "%APPDATA%\ChessKen" (optional, removes saved logs).

IF SOMETHING GOES WRONG (WHAT TO SEND)
--------------------------------------
1. Run the built-in self-check:
   - Option A (with console output): open Command Prompt in the ChessKen folder
     and run:
       ChessKen-diag.exe --selfcheck
   - Option B (silent): run:
       ChessKen.exe --selfcheck
   Both write a diagnostic report to:
     %APPDATA%\ChessKen\selfcheck.log
2. Send me:
   - %APPDATA%\ChessKen\selfcheck.log (and chessken.log if present)
   - Your Windows version (e.g. Windows 10/11 64-bit)
   - Your CPU model
   - Your screen resolution and Windows display scaling (e.g. 1920x1080 @ 125%)
   - A short description of what happened (and a screenshot if visual)

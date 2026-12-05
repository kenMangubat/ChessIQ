"""Download and SHA-256 verify the official Stockfish binary for the current platform.

Invoked automatically by ``others/run_game.bat`` (Windows) and ``others/run_game.sh``
(Linux/macOS) when the local Stockfish binary is missing. Uses only the Python
standard library (no admin rights needed) and downloads exclusively from the
official Stockfish GitHub Releases page.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import platform
import shutil
import stat
import sys
import tarfile
import tempfile
from typing import Any
import urllib.error
import urllib.request
import zipfile

from others.config import ENGINE_DIR

# ── Pinned official Stockfish release constants ───────────────────────
STOCKFISH_VERSION = "19"
STOCKFISH_RELEASE_TAG = "sf_19"
STOCKFISH_SOURCE_URL = "https://github.com/official-stockfish/Stockfish"
STOCKFISH_RELEASE_URL = (
    f"{STOCKFISH_SOURCE_URL}/releases/tag/{STOCKFISH_RELEASE_TAG}"
)

# Default Windows x86-64 constants preserved for backwards compatibility
STOCKFISH_ARCHIVE_NAME = "stockfish-windows-x86-64-universal.zip"
STOCKFISH_DOWNLOAD_URL = (
    f"{STOCKFISH_SOURCE_URL}/releases/download/"
    f"{STOCKFISH_RELEASE_TAG}/{STOCKFISH_ARCHIVE_NAME}"
)
# Official SHA-256 digest from GitHub Releases for sf_19 Windows x86-64 universal ZIP
STOCKFISH_ARCHIVE_SHA256 = (
    "3c8bf1f9ea66a09350a40df4f632288285ac206d99f33ab5842c408fc30b48a7"
)
# Expected SHA-256 digest of the extracted Windows x86-64 executable inside the ZIP
STOCKFISH_BINARY_SHA256: str | None = (
    "45bc8e4969147db9c2eb533810637994619bff0eacc81ccfd9854394901bcbd0"
)

# Official sf_19 GitHub Release assets & SHA-256 digests per (platform, arch)
STOCKFISH_PLATFORM_ASSETS: dict[tuple[str, str], dict[str, Any]] = {
    ("win32", "x86_64"): {
        "archive": STOCKFISH_ARCHIVE_NAME,
        "archive_sha256": STOCKFISH_ARCHIVE_SHA256,
        "binary_sha256": STOCKFISH_BINARY_SHA256,
        "target_name": "stockfish.exe",
    },
    ("win32", "arm64"): {
        "archive": "stockfish-windows-arm64-universal.zip",
        "archive_sha256": "8372ad3f0d7276deb2c70f801f541ec7db463219fc6d9c7592864e542aa4f401",
        "binary_sha256": None,
        "target_name": "stockfish.exe",
    },
    ("linux", "x86_64"): {
        "archive": "stockfish-linux-x86-64-universal.tar.gz",
        "archive_sha256": "9defc0d4e55d49c65a6d042f3e571a39fcea499ade6dbe741b53b8c65e03611f",
        "binary_sha256": None,
        "target_name": "stockfish",
    },
    ("linux", "arm64"): {
        "archive": "stockfish-linux-arm64-universal.tar.gz",
        "archive_sha256": "fe26cfd1d9db4c8af3d21e24d9ff34cacb31c1f940085a7583da11796f2bac01",
        "binary_sha256": None,
        "target_name": "stockfish",
    },
    ("darwin", "universal"): {
        "archive": "stockfish-macos-universal.tar.gz",
        "archive_sha256": "a1f0e3bcc5a6927a11fe6fc8e54a779754645f3c2bae2cf13420fd1957adaa77",
        "binary_sha256": None,
        "target_name": "stockfish",
    },
}

_CHUNK_SIZE = 256 * 1024  # 256 KB
_USER_AGENT = "ChessIQ-Stockfish-Setup/1.0"


def _normalize_arch(machine: str | None = None) -> str:
    raw = (machine if machine is not None else platform.machine()).strip().lower()
    if raw in ("amd64", "x86_64", "x64"):
        return "x86_64"
    if raw in ("arm64", "aarch64"):
        return "arm64"
    return raw


def resolve_platform_asset(
    plat: str | None = None, machine: str | None = None
) -> dict[str, Any] | None:
    """Resolve the official Stockfish sf_19 asset metadata for *(plat, machine)*."""
    p = (plat if plat is not None else sys.platform).strip().lower()
    if p.startswith("linux"):
        p = "linux"
    arch = "universal" if p == "darwin" else _normalize_arch(machine)
    entry = STOCKFISH_PLATFORM_ASSETS.get((p, arch))
    if entry is None:
        return None
    result = dict(entry)
    # Respect module-level Windows x86_64 constants if overridden (e.g. in tests)
    if (p, arch) == ("win32", "x86_64"):
        result["archive"] = STOCKFISH_ARCHIVE_NAME
        result["archive_sha256"] = STOCKFISH_ARCHIVE_SHA256
        result["binary_sha256"] = STOCKFISH_BINARY_SHA256
        result["url"] = STOCKFISH_DOWNLOAD_URL
    else:
        result["url"] = (
            f"{STOCKFISH_SOURCE_URL}/releases/download/"
            f"{STOCKFISH_RELEASE_TAG}/{result['archive']}"
        )
    return result


def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of *path*."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest().lower()


def verify_sha256(path: Path, expected_sha256: str) -> tuple[bool, str]:
    """Verify *path* matches *expected_sha256*. Deletes *path* on mismatch."""
    actual = sha256_file(path)
    expected = expected_sha256.strip().lower()
    if actual != expected:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return False, actual
    return True, actual


def print_manual_instructions(
    target_path: Path, archive_name: str = STOCKFISH_ARCHIVE_NAME
) -> None:
    """Print clear manual download and USB fallback instructions."""
    is_win = sys.platform == "win32"
    print()
    print("=" * 68)
    print("Manual Stockfish Setup (if automatic download is blocked):")
    print("=" * 68)
    print("Option 1 — Download manually from the official Stockfish page:")
    print(f"  1. Visit: {STOCKFISH_RELEASE_URL}")
    print(f"  2. Download: {archive_name}")
    print("  3. Extract the Stockfish binary from the archive and save it as:")
    print(f"     {target_path}")
    if not is_win:
        print(f"  4. Make it executable: chmod +x \"{target_path}\"")
        if sys.platform == "darwin":
            print(f"     (macOS Gatekeeper if blocked): xattr -d com.apple.quarantine \"{target_path}\"")
    print()
    print("Option 2 — Copy by USB from another machine (works offline):")
    bin_label = "engine\\stockfish.exe" if is_win else "engine/stockfish"
    print(f"  1. Copy '{bin_label}' onto a USB drive.")
    print(f"  2. Paste it into this computer's folder: {target_path.parent}")
    print(f"     so the file path is: {target_path}")
    print("=" * 68)
    print()


def _download_with_progress(url: str, dest: Path, timeout: int = 30) -> None:
    """Stream *url* to *dest* with inline progress output."""
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        total_header = resp.headers.get("Content-Length")
        total_bytes = int(total_header) if total_header and total_header.isdigit() else 0
        downloaded = 0
        last_pct = -1
        with dest.open("wb") as out:
            while chunk := resp.read(_CHUNK_SIZE):
                out.write(chunk)
                downloaded += len(chunk)
                if total_bytes > 0:
                    pct = int(downloaded * 100 / total_bytes)
                    if pct >= last_pct + 5 or downloaded >= total_bytes:
                        last_pct = pct
                        mb_done = downloaded / (1024 * 1024)
                        mb_tot = total_bytes / (1024 * 1024)
                        print(
                            f"\rDownloading Stockfish {STOCKFISH_VERSION}: "
                            f"{mb_done:5.1f} / {mb_tot:5.1f} MB ({pct:3d}%)",
                            end="",
                            flush=True,
                        )
                else:
                    mb_done = downloaded / (1024 * 1024)
                    print(
                        f"\rDownloading Stockfish {STOCKFISH_VERSION}: {mb_done:5.1f} MB",
                        end="",
                        flush=True,
                    )
    print()


def _extract_exe_from_zip(zip_path: Path, out_exe: Path) -> str:
    """Safely extract the Stockfish .exe member from *zip_path* into *out_exe*."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        exe_members = [
            info
            for info in zf.infolist()
            if not info.is_dir() and info.filename.lower().endswith(".exe")
        ]
        if not exe_members:
            raise RuntimeError(
                f"No .exe executable found inside archive {zip_path.name}."
            )
        chosen = max(exe_members, key=lambda info: info.file_size)
        with zf.open(chosen, "r") as src, out_exe.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=_CHUNK_SIZE)
        return chosen.filename


def _extract_binary_from_targz(tar_path: Path, out_bin: Path) -> str:
    """Safely extract the Stockfish executable from a .tar.gz archive into *out_bin*."""
    ignored_exts = (".txt", ".md", ".pdf", ".json", ".c", ".cpp", ".h", ".hpp", ".py", ".sh", ".bat")
    with tarfile.open(tar_path, "r:gz") as tf:
        candidates = []
        for member in tf.getmembers():
            if not member.isfile() or member.size <= 0:
                continue
            name_lower = Path(member.name).name.lower()
            if any(name_lower.endswith(ext) for ext in ignored_exts):
                continue
            if "stockfish" in name_lower:
                candidates.append(member)
        if not candidates:
            raise RuntimeError(
                f"No Stockfish binary found inside archive {tar_path.name}."
            )
        chosen = max(candidates, key=lambda m: m.size)
        extracted = tf.extractfile(chosen)
        if extracted is None:
            raise RuntimeError(f"Could not read member {chosen.name} from {tar_path.name}.")
        with extracted as src, out_bin.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=_CHUNK_SIZE)
        return chosen.name


def _extract_binary_from_archive(archive_path: Path, out_bin: Path) -> str:
    """Dispatch archive extraction by extension (.zip or .tar.gz)."""
    lower = archive_path.name.lower()
    if lower.endswith(".zip"):
        return _extract_exe_from_zip(archive_path, out_bin)
    if lower.endswith(".tar.gz") or lower.endswith(".tgz"):
        return _extract_binary_from_targz(archive_path, out_bin)
    raise RuntimeError(f"Unsupported Stockfish archive format: {archive_path.name}")


def ensure_stockfish(
    target_path: Path | None = None,
    *,
    plat: str | None = None,
    machine: str | None = None,
) -> bool:
    """Ensure the platform Stockfish binary exists, downloading and verifying if missing.

    Returns True if Stockfish is ready on disk, False on download/verification failure.
    """
    asset = resolve_platform_asset(plat=plat, machine=machine)
    if asset is None:
        p = plat or sys.platform
        m = machine or platform.machine()
        dest = target_path if target_path is not None else (ENGINE_DIR / "stockfish")
        print(f"[ERROR] No pinned Stockfish {STOCKFISH_VERSION} archive for {p}/{m}.")
        print_manual_instructions(dest, archive_name=f"stockfish-{p}-{m}")
        return False

    archive_name: str = asset["archive"]
    download_url: str = asset["url"]
    archive_sha256: str = asset["archive_sha256"]
    binary_sha256: str | None = asset["binary_sha256"]
    target_name: str = asset["target_name"]
    dest = target_path if target_path is not None else (ENGINE_DIR / target_name)

    if dest.is_file() and dest.stat().st_size > 0:
        if sys.platform != "win32" and not os.access(dest, os.X_OK):
            try:
                dest.chmod(dest.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            except OSError:
                pass
        print(f"Stockfish binary already present: {dest}")
        return True

    print(f"Stockfish not found at {dest}.")
    print(f"Fetching official Stockfish {STOCKFISH_VERSION} ({archive_name})...")
    print(f"Source: {download_url}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="chessiq_sf_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        archive_path = tmp_path / archive_name
        extracted_bin = tmp_path / target_name

        try:
            _download_with_progress(download_url, archive_path)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            archive_path.unlink(missing_ok=True)
            print(f"\n[ERROR] Failed to download Stockfish: {exc}")
            print_manual_instructions(dest, archive_name=archive_name)
            return False

        print("Verifying archive SHA-256 hash...")
        ok, actual_zip_hash = verify_sha256(archive_path, archive_sha256)
        if not ok:
            print("[ERROR] Archive SHA-256 mismatch! Deleted downloaded file.")
            print(f"  Expected: {archive_sha256}")
            print(f"  Actual:   {actual_zip_hash}")
            print_manual_instructions(dest, archive_name=archive_name)
            return False
        print(f"Archive SHA-256 verified: {actual_zip_hash}")

        try:
            member_name = _extract_binary_from_archive(archive_path, extracted_bin)
            print(f"Extracted {member_name}")
        except (zipfile.BadZipFile, tarfile.TarError, RuntimeError, OSError) as exc:
            extracted_bin.unlink(missing_ok=True)
            print(f"[ERROR] Failed to extract Stockfish binary: {exc}")
            print_manual_instructions(dest, archive_name=archive_name)
            return False

        if binary_sha256:
            print("Verifying extracted binary SHA-256 hash...")
            bin_ok, actual_bin_hash = verify_sha256(extracted_bin, binary_sha256)
            if not bin_ok:
                print("[ERROR] Extracted binary SHA-256 mismatch! Deleted file.")
                print(f"  Expected: {binary_sha256}")
                print(f"  Actual:   {actual_bin_hash}")
                print_manual_instructions(dest, archive_name=archive_name)
                return False
            print(f"Binary SHA-256 verified: {actual_bin_hash}")

        if (plat or sys.platform) != "win32":
            try:
                extracted_bin.chmod(0o755)
            except OSError:
                pass

        shutil.move(str(extracted_bin), str(dest))

    print(f"Stockfish {STOCKFISH_VERSION} installed to {dest}")
    return True


def main() -> int:
    return 0 if ensure_stockfish() else 1


if __name__ == "__main__":
    raise SystemExit(main())

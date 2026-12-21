"""Terminal inline image protocols (Kitty, iTerm2/Warp) and ASCII/poster fallback."""

from __future__ import annotations

import base64
from collections.abc import Mapping
from importlib import resources
import os
import shutil
import sys
from typing import TextIO

BADGE_COLS = 26
BADGE_ROWS = 13
POSTER_ANSI_MIN_COLUMNS = 160
ANSI_MIN_COLUMNS = POSTER_ANSI_MIN_COLUMNS
KITTY_SIDE_BY_SIDE_MIN_COLUMNS = 86


def load_badge_png() -> bytes:
    return resources.files("eurokitty").joinpath("assets", "eurokitty-badge.png").read_bytes()


def load_ascii_banner() -> str:
    return resources.files("eurokitty").joinpath("assets", "eurokitty.txt").read_text(encoding="utf-8")


def load_ansi_banner() -> str:
    return resources.files("eurokitty").joinpath("assets", "eurokitty.ans").read_text(encoding="utf-8")


def detect_image_protocol(
    env: Mapping[str, str] | None = None,
    *,
    is_tty: bool | None = None,
) -> str | None:
    """Return 'kitty', 'iterm2', or None based on terminal capabilities."""
    tty = sys.stdout.isatty() if is_tty is None else is_tty
    if not tty:
        return None
    environ = os.environ if env is None else env
    if environ.get("NO_COLOR"):
        return None
    if environ.get("TMUX") or environ.get("STY"):
        return None

    term_prog = environ.get("TERM_PROGRAM", "").strip().lower()
    term = environ.get("TERM", "").strip().lower()
    lc_term = environ.get("LC_TERMINAL", "").strip().lower()

    if (
        term_prog in {"ghostty", "wezterm"}
        or bool(environ.get("GHOSTTY_RESOURCES_DIR"))
        or bool(environ.get("KITTY_WINDOW_ID"))
        or "ghostty" in term
        or "kitty" in term
    ):
        return "kitty"

    if term_prog in {"iterm.app", "warpterminal"} or lc_term == "iterm2":
        return "iterm2"

    return None


def encode_kitty_png(
    png_bytes: bytes,
    *,
    cols: int = BADGE_COLS,
    rows: int = BADGE_ROWS,
    cursor_stay: bool = False,
) -> str:
    """Encode PNG bytes as a chunked Kitty graphics APC escape sequence (`q=2`)."""
    encoded = base64.b64encode(png_bytes).decode("ascii")
    chunk_size = 4096
    chunks = [encoded[i : i + chunk_size] for i in range(0, len(encoded), chunk_size)] or [""]
    parts: list[str] = []
    for idx, chunk in enumerate(chunks):
        more = 0 if idx == len(chunks) - 1 else 1
        if idx == 0:
            stay = ",C=1" if cursor_stay else ""
            header = f"f=100,a=T,q=2,c={cols},r={rows}{stay},m={more}"
        else:
            header = f"m={more}"
        parts.append(f"\x1b_G{header};{chunk}\x1b\\")
    return "".join(parts)


def encode_iterm2_png(
    png_bytes: bytes,
    *,
    cols: int = BADGE_COLS,
    rows: int = BADGE_ROWS,
) -> str:
    """Encode PNG bytes using iTerm2/Warp OSC 1337 inline image protocol."""
    encoded = base64.b64encode(png_bytes).decode("ascii")
    return (
        f"\x1b]1337;File=inline=1;size={len(png_bytes)};"
        f"width={cols};height={rows};preserveAspectRatio=1:{encoded}\x07"
    )


def select_banner(
    *,
    style: str = "auto",
    columns: int | None = None,
    is_tty: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    del columns  # Inline PNG protocols scale dynamically via cell cols/rows.
    if style == "ascii":
        return load_ascii_banner()
    if style == "poster":
        return load_ansi_banner()
    if style in ("image", "kitty"):
        return encode_kitty_png(load_badge_png()) + "\n"
    if style == "iterm2":
        return encode_iterm2_png(load_badge_png()) + "\n"
    if style != "auto":
        raise ValueError(
            f"Unsupported banner style {style!r}; expected 'auto', 'image', 'iterm2', 'ascii', or 'poster'."
        )

    proto = detect_image_protocol(env, is_tty=is_tty)
    if proto == "kitty":
        return encode_kitty_png(load_badge_png()) + "\n"
    if proto == "iterm2":
        return encode_iterm2_png(load_badge_png()) + "\n"
    return load_ascii_banner()


def render_hero_with_badge(
    card_lines: list[str],
    *,
    stream: TextIO | None = None,
    env: Mapping[str, str] | None = None,
    columns: int | None = None,
    cols: int = BADGE_COLS,
    rows: int = BADGE_ROWS,
) -> bool:
    """Display Retina PNG badge alongside spec card on Kitty/Ghostty, or above on iTerm2/Warp."""
    target = sys.stdout if stream is None else stream
    proto = detect_image_protocol(env, is_tty=target.isatty())
    if proto is None:
        return False

    png = load_badge_png()
    term_cols = shutil.get_terminal_size((100, 30)).columns if columns is None else columns

    if proto == "kitty" and term_cols >= KITTY_SIDE_BY_SIDE_MIN_COLUMNS:
        total_rows = max(rows, len(card_lines))
        pad_top = max(0, (total_rows - len(card_lines)) // 2)
        target.write("\n" * total_rows)
        target.write(f"\x1b[{total_rows}A\r")
        target.write(encode_kitty_png(png, cols=cols, rows=rows, cursor_stay=True))
        for i in range(total_rows):
            card_idx = i - pad_top
            if 0 <= card_idx < len(card_lines):
                target.write(f"\x1b[{cols + 4}G{card_lines[card_idx]}")
            target.write("\n")
        target.flush()
        return True

    if proto == "kitty":
        target.write(encode_kitty_png(png, cols=cols, rows=rows, cursor_stay=False) + "\n\n")
    else:
        target.write(encode_iterm2_png(png, cols=cols, rows=rows) + "\n\n")
    for line in card_lines:
        target.write(line + "\n")
    target.flush()
    return True

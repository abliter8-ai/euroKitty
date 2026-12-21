"""Terminal-aware ASCII and 24-bit ANSI banner selection and display."""

from __future__ import annotations

from collections.abc import Mapping
from importlib import resources
import os
import shutil
import sys
from typing import TextIO

COMPACT_ANSI_MIN_COLUMNS = 60
POSTER_ANSI_MIN_COLUMNS = 160
ANSI_MIN_COLUMNS = POSTER_ANSI_MIN_COLUMNS

_TRUECOLOR_TERMS = ("truecolor", "24bit", "kitty", "wezterm", "ghostty")
_TRUECOLOR_PROGRAMS = ("warpterminal", "iterm.app", "wezterm", "ghostty", "vscode")


def load_ascii_banner() -> str:
    return resources.files("eurokitty").joinpath("assets", "eurokitty.txt").read_text(encoding="utf-8")


def load_compact_ansi_banner() -> str:
    return resources.files("eurokitty").joinpath("assets", "eurokitty-compact.ans").read_text(encoding="utf-8")


def load_ansi_banner() -> str:
    return resources.files("eurokitty").joinpath("assets", "eurokitty.ans").read_text(encoding="utf-8")


def supports_truecolor(env: Mapping[str, str] | None = None) -> bool:
    environ = os.environ if env is None else env
    if environ.get("NO_COLOR"):
        return False
    colorterm = environ.get("COLORTERM", "").strip().lower()
    if colorterm in {"truecolor", "24bit"}:
        return True
    term_prog = environ.get("TERM_PROGRAM", "").strip().lower()
    if term_prog in _TRUECOLOR_PROGRAMS:
        return True
    term = environ.get("TERM", "").strip().lower()
    return any(tok in term for tok in _TRUECOLOR_TERMS)


def select_banner(
    *,
    style: str = "auto",
    columns: int | None = None,
    is_tty: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    if style == "ascii":
        return load_ascii_banner()
    if style in ("ansi", "compact"):
        return load_compact_ansi_banner()
    if style == "poster":
        return load_ansi_banner()
    if style != "auto":
        raise ValueError(f"Unsupported banner style {style!r}; expected 'auto', 'ansi', 'ascii', or 'poster'.")

    tty = sys.stdout.isatty() if is_tty is None else is_tty
    cols = shutil.get_terminal_size((80, 24)).columns if columns is None else columns
    if tty and cols >= COMPACT_ANSI_MIN_COLUMNS and supports_truecolor(env):
        return load_compact_ansi_banner()
    return load_ascii_banner()


def maybe_print_banner(
    *,
    enabled: bool = True,
    style: str = "auto",
    stream: TextIO | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    target = sys.stdout if stream is None else stream
    if not enabled or not target.isatty():
        return False
    banner = select_banner(style=style, is_tty=True, env=env)
    target.write(banner)
    if not banner.endswith("\n"):
        target.write("\n")
    target.flush()
    return True

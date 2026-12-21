"""Unit and CLI tests for euroKitty ASCII, compact ANSI, and poster ANSI banners."""

import io
import json
import re

import pytest

from eurokitty.banner import (
    COMPACT_ANSI_MIN_COLUMNS,
    load_ansi_banner,
    load_ascii_banner,
    load_compact_ansi_banner,
    maybe_print_banner,
    select_banner,
    supports_truecolor,
)
from eurokitty.cli import main as cli_main


def test_load_ascii_banner_shape_and_content() -> None:
    ascii_art = load_ascii_banner()
    lines = ascii_art.splitlines()
    assert len(lines) == 44
    assert max(len(line) for line in lines) <= 79
    assert "##      ##  ########" in ascii_art
    assert r"\#####/" in ascii_art
    assert "+-----------------------------------------------------------------------------+" in ascii_art


def test_load_compact_and_poster_ansi_banners() -> None:
    compact = load_compact_ansi_banner()
    c_lines = compact.splitlines()
    ansi_re = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
    assert len(c_lines) == 30
    assert "\x1b[38;2;" in compact
    assert all(len(ansi_re.sub("", ln)) == 60 for ln in c_lines)
    assert all(ln.endswith("\x1b[0m") for ln in c_lines)

    poster = load_ansi_banner()
    p_lines = poster.splitlines()
    assert len(p_lines) == 80
    assert "\x1b[38;2;" in poster
    assert poster.rstrip().endswith("\x1b[0m")


def test_select_banner_auto_and_explicit_styles() -> None:
    compact = load_compact_ansi_banner()
    poster = load_ansi_banner()
    ascii_art = load_ascii_banner()

    # Standard 80-col truecolor TTY picks the compact 60x30 badge (never the huge 160x80 poster)
    assert select_banner(style="auto", is_tty=True, columns=80, env={"COLORTERM": "truecolor"}) == compact
    assert select_banner(style="auto", is_tty=True, columns=180, env={"COLORTERM": "truecolor"}) == compact
    # Narrow terminal (<60 cols) falls back to ASCII
    assert select_banner(style="auto", is_tty=True, columns=50, env={"COLORTERM": "truecolor"}) == ascii_art
    assert (
        select_banner(
            style="auto",
            is_tty=True,
            columns=COMPACT_ANSI_MIN_COLUMNS,
            env={"NO_COLOR": "1", "COLORTERM": "truecolor"},
        )
        == ascii_art
    )
    assert select_banner(style="auto", is_tty=False, columns=180, env={"COLORTERM": "truecolor"}) == ascii_art
    assert select_banner(style="ansi", is_tty=False, columns=80, env={}) == compact
    assert select_banner(style="poster", is_tty=False, columns=80, env={}) == poster
    assert select_banner(style="ascii", is_tty=True, columns=180, env={"COLORTERM": "truecolor"}) == ascii_art


def test_supports_truecolor_and_maybe_print_banner() -> None:
    assert supports_truecolor({"TERM": "xterm-ghostty"}) is True
    assert supports_truecolor({"TERM_PROGRAM": "WarpTerminal"}) is True
    assert supports_truecolor({"TERM_PROGRAM": "ghostty"}) is True
    assert supports_truecolor({"TERM_PROGRAM": "WarpTerminal", "NO_COLOR": "1"}) is False
    assert supports_truecolor({"COLORTERM": "24bit", "NO_COLOR": "1"}) is False

    class FakeTty(io.StringIO):
        def isatty(self) -> bool:
            return True

    tty = FakeTty()
    assert maybe_print_banner(enabled=True, style="ascii", stream=tty) is True
    assert tty.getvalue() == load_ascii_banner()

    non_tty = io.StringIO()
    assert maybe_print_banner(enabled=True, style="ascii", stream=non_tty) is False
    assert non_tty.getvalue() == ""


def test_cli_banner_and_clean_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["banner", "--style", "ascii"]) == 0
    assert capsys.readouterr().out == load_ascii_banner()

    assert cli_main(["banner", "--style", "ansi"]) == 0
    assert capsys.readouterr().out == load_compact_ansi_banner()

    assert cli_main(["banner", "--style", "poster"]) == 0
    assert capsys.readouterr().out == load_ansi_banner()

    assert cli_main(["detect", "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert "hardware" in parsed and "recommendations" in parsed

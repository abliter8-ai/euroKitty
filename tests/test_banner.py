"""Unit and CLI tests for euroKitty ASCII and truecolor ANSI banners."""

import io
import json
import pytest

from eurokitty.banner import (
    ANSI_MIN_COLUMNS,
    load_ansi_banner,
    load_ascii_banner,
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
    assert "+---" in ascii_art or "+-----------------------------------------------------------------------------+" in ascii_art


def test_load_ansi_banner_truecolor_codes() -> None:
    ansi_art = load_ansi_banner()
    lines = ansi_art.splitlines()
    assert len(lines) == 80
    assert "\x1b[38;2;" in ansi_art
    assert ansi_art.rstrip().endswith("\x1b[0m")


def test_select_banner_auto_rules() -> None:
    ansi_art = load_ansi_banner()
    ascii_art = load_ascii_banner()

    assert select_banner(style="auto", is_tty=True, columns=180, env={"COLORTERM": "truecolor"}) == ansi_art
    assert select_banner(style="auto", is_tty=True, columns=100, env={"COLORTERM": "truecolor"}) == ascii_art
    assert (
        select_banner(
            style="auto",
            is_tty=True,
            columns=ANSI_MIN_COLUMNS,
            env={"NO_COLOR": "1", "COLORTERM": "truecolor"},
        )
        == ascii_art
    )
    assert select_banner(style="auto", is_tty=False, columns=180, env={"COLORTERM": "truecolor"}) == ascii_art
    assert select_banner(style="ansi", is_tty=False, columns=80, env={}) == ansi_art
    assert select_banner(style="ascii", is_tty=True, columns=180, env={"COLORTERM": "truecolor"}) == ascii_art


def test_supports_truecolor_and_maybe_print_banner() -> None:
    assert supports_truecolor({"TERM": "xterm-ghostty"}) is True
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
    assert "\x1b[38;2;" in capsys.readouterr().out

    assert cli_main(["detect", "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert "hardware" in parsed and "recommendations" in parsed

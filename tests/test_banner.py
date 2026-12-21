"""Unit and CLI tests for Kitty/iTerm2 inline PNG banners, ASCII/poster fallbacks, and JSON purity."""

import json
import re

import pytest

from eurokitty.banner import (
    detect_image_protocol,
    encode_iterm2_png,
    encode_kitty_png,
    load_ansi_banner,
    load_ascii_banner,
    load_badge_png,
    select_banner,
)
from eurokitty.cli import main as cli_main


def test_badge_png_and_text_assets() -> None:
    png = load_badge_png()
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png) > 10_000

    ascii_art = load_ascii_banner()
    lines = ascii_art.splitlines()
    assert len(lines) == 44
    assert max(len(line) for line in lines) <= 79
    assert "##      ##  ########" in ascii_art
    assert r"\#####/" in ascii_art

    poster = load_ansi_banner()
    assert len(poster.splitlines()) == 80
    assert "\x1b[38;2;" in poster


def test_detect_image_protocol_and_encoders() -> None:
    assert detect_image_protocol({"TERM_PROGRAM": "ghostty"}, is_tty=True) == "kitty"
    assert detect_image_protocol({"GHOSTTY_RESOURCES_DIR": "/tmp"}, is_tty=True) == "kitty"
    assert detect_image_protocol({"KITTY_WINDOW_ID": "1"}, is_tty=True) == "kitty"
    assert detect_image_protocol({"TERM_PROGRAM": "WezTerm"}, is_tty=True) == "kitty"

    assert detect_image_protocol({"TERM_PROGRAM": "WarpTerminal"}, is_tty=True) == "iterm2"
    assert detect_image_protocol({"TERM_PROGRAM": "iTerm.app"}, is_tty=True) == "iterm2"

    assert detect_image_protocol({"TERM_PROGRAM": "ghostty", "TMUX": "/tmp/tmux"}, is_tty=True) is None
    assert detect_image_protocol({"TERM_PROGRAM": "ghostty", "NO_COLOR": "1"}, is_tty=True) is None
    assert detect_image_protocol({"TERM_PROGRAM": "ghostty"}, is_tty=False) is None

    png = load_badge_png()
    kitty_seq = encode_kitty_png(png, cols=26, rows=13, cursor_stay=True)
    assert kitty_seq.startswith("\x1b_Gf=100,a=T,q=2,c=26,r=13,C=1,m=")
    assert ";m=0;" not in kitty_seq
    chunks = re.findall(r"\x1b_G[^;]*;[^\x1b]*\x1b\\", kitty_seq)
    assert len(chunks) > 1
    assert "m=0;" in chunks[-1]

    iterm_seq = encode_iterm2_png(png, cols=26, rows=13)
    assert iterm_seq.startswith("\x1b]1337;File=inline=1;")
    assert iterm_seq.endswith("\x07")


def test_select_banner_and_cli_styles(capsys: pytest.CaptureFixture[str]) -> None:
    assert select_banner(style="auto", is_tty=True, env={"TERM_PROGRAM": "ghostty"}).startswith("\x1b_Gf=100")
    assert select_banner(style="auto", is_tty=True, env={"TERM_PROGRAM": "WarpTerminal"}).startswith("\x1b]1337;File=")
    assert select_banner(style="auto", is_tty=False, env={"TERM_PROGRAM": "ghostty"}) == load_ascii_banner()

    assert cli_main(["banner", "--style", "ascii"]) == 0
    assert capsys.readouterr().out == load_ascii_banner()

    assert cli_main(["banner", "--style", "image"]) == 0
    assert capsys.readouterr().out.startswith("\x1b_Gf=100,a=T,q=2")

    assert cli_main(["banner", "--style", "iterm2"]) == 0
    assert capsys.readouterr().out.startswith("\x1b]1337;File=inline=1;")

    assert cli_main(["banner", "--style", "poster"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 80

    assert cli_main(["detect", "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert "hardware" in parsed and "recommendations" in parsed

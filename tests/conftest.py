"""Pytest fixtures for euroKitty unit tests."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _default_pinned_releases_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep unit tests deterministic and offline unless a test explicitly exercises live/mocked latest resolution."""
    monkeypatch.setenv("EUROKITTY_PINNED_RELEASES", "1")

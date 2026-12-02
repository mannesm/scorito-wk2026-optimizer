"""Shared test fixtures + a hard socket guard (offline-only test suite)."""

from __future__ import annotations

import socket
from collections.abc import Iterator
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Force NETWORK_DISABLED for every test and block real socket connections.

    This makes the whole WP1 unit suite deterministic + offline (acceptance criterion #1):
    a real network attempt raises instead of silently hitting the wire.
    """
    monkeypatch.setenv("NETWORK_DISABLED", "1")

    real_connect = socket.socket.connect

    def _blocked_connect(self, address):  # type: ignore[no-untyped-def]
        raise RuntimeError(f"Network access blocked in tests (tried to connect to {address!r}).")

    monkeypatch.setattr(socket.socket, "connect", _blocked_connect)
    yield
    monkeypatch.setattr(socket.socket, "connect", real_connect)


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture
def cache(tmp_path: Path):
    from scorito_data.cache import ParquetCache

    return ParquetCache(root=tmp_path / "cache")

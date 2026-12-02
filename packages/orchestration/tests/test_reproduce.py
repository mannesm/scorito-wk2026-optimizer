"""Reproducibility: entry_hash is content-only (deterministic across runs) + verify round-trips."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from scorito_contracts import Entry, Phase
from scorito_orchestration.reproduce import verify_entry
from scorito_strategy import compute_entry_hash


def _entry(created: datetime, *, total: float = 100.0) -> Entry:
    return Entry(
        created_utc=created,
        phase=Phase.R32,
        scorelines=(),
        topscorers=(),
        champion=None,
        objective="ev_points",
        expected_total_points=total,
    )


def test_hash_is_independent_of_created_utc() -> None:
    t1 = datetime(2026, 6, 9, 12, 0, tzinfo=UTC)
    t2 = t1 + timedelta(hours=5)
    assert compute_entry_hash(_entry(t1)) == compute_entry_hash(_entry(t2))


def test_hash_changes_when_content_changes() -> None:
    t = datetime(2026, 6, 9, 12, 0, tzinfo=UTC)
    assert compute_entry_hash(_entry(t, total=100.0)) != compute_entry_hash(_entry(t, total=101.0))


def test_verify_entry_roundtrip() -> None:
    e = _entry(datetime.now(UTC))
    stamped = e.model_copy(update={"entry_hash": compute_entry_hash(e)})
    assert verify_entry(stamped)
    tampered = stamped.model_copy(update={"expected_total_points": 999.0})
    assert not verify_entry(tampered)

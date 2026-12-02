"""ParquetCache: miss->put->hit, idempotency, write-once odds protection, freshness."""

from __future__ import annotations

import json
from datetime import date

import pandas as pd
from scorito_data.cache import ParquetCache, cache_key


def test_cache_key_stable_and_param_order_invariant() -> None:
    k1 = cache_key("odds_fifa", {"markets": ["h2h", "totals"], "regions": ["eu"]}, date(2026, 6, 9))
    k2 = cache_key("odds_fifa", {"regions": ["eu"], "markets": ["h2h", "totals"]}, date(2026, 6, 9))
    assert k1 == k2  # key sorts params
    assert k1.startswith("odds_fifa__")
    k3 = cache_key("odds_fifa", {"markets": ["h2h"], "regions": ["eu"]}, date(2026, 6, 9))
    assert k1 != k3


def test_miss_then_put_then_hit(cache: ParquetCache) -> None:
    key = cache_key("martj42_results", {"file": "results.csv"}, date(2026, 6, 9))
    assert cache.get(key) is None  # miss
    cache.put_raw(key, b"a,b\n1,2\n", {"url": "x"}, ext="csv")
    entry = cache.get(key)
    assert entry is not None
    assert entry.raw_bytes() == b"a,b\n1,2\n"


def test_put_frame_roundtrip(cache: ParquetCache) -> None:
    key = cache_key("martj42_results", {"file": "results.csv"}, date(2026, 6, 9))
    cache.put_raw(key, b"raw", {"url": "x"}, ext="csv")
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    cache.put_frame(key, df)
    entry = cache.get(key)
    assert entry is not None
    pd.testing.assert_frame_equal(df, entry.frame())


def test_idempotent_identical_bytes(cache: ParquetCache) -> None:
    key = cache_key("martj42_results", {"file": "results.csv"}, date(2026, 6, 9))
    first = cache.put_raw(key, b"hello", {"url": "x"}, ext="csv").raw_bytes()
    # overwrite-allowed for non-odds
    second = cache.put_raw(key, b"hello", {"url": "x"}, ext="csv").raw_bytes()
    assert first == second == b"hello"


def test_write_once_protects_odds_snapshot(cache: ParquetCache) -> None:
    key = cache_key("odds_fifa", {"markets": ["h2h"], "regions": ["eu"]}, date(2026, 6, 9))
    cache.put_raw(key, b'[{"id":"e1"}]', {"credits_spent": 2}, ext="json", write_once=True)
    # second write with different bytes must NOT overwrite (credit protection)
    entry = cache.put_raw(key, b'[{"id":"DIFFERENT"}]', {"credits_spent": 2}, ext="json", write_once=True)
    assert entry.raw_bytes() == b'[{"id":"e1"}]'
    assert cache.credits_spent(key) == 2


def test_is_fresh(cache: ParquetCache) -> None:
    key = cache_key("martj42_results", {"file": "results.csv"}, date(2026, 6, 9))
    assert cache.is_fresh(key, ttl_hours=24) is False  # miss => not fresh
    cache.put_raw(key, b"x", {"url": "y"}, ext="csv")
    assert cache.is_fresh(key, ttl_hours=24) is True
    assert cache.is_fresh(key, ttl_hours=None) is True  # None => never expires


def test_stale_when_ttl_exceeded(cache: ParquetCache) -> None:
    key = cache_key("martj42_results", {"file": "results.csv"}, date(2026, 6, 9))
    cache.put_raw(key, b"x", {"url": "y", "fetched_at": "2000-01-01T00:00:00+00:00"}, ext="csv")
    # overwrite meta with an old fetched_at
    meta_path = cache._meta_path("martj42_results", key)
    meta = json.loads(meta_path.read_text())
    meta["fetched_at"] = "2000-01-01T00:00:00+00:00"
    meta_path.write_text(json.dumps(meta))
    assert cache.is_fresh(key, ttl_hours=24) is False

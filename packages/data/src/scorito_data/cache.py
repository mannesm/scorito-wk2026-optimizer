"""Idempotent on-disk cache (ADR-0006).

Layout (under settings.cache_dir / <source> / <key>.*):
  <key>.raw.<ext>   verbatim upstream bytes (csv / json / html)
  <key>.meta.json   sidecar: {source, params, as_of, fetched_at, credits_spent, ext, ...}
  <key>.parquet     the normalized frame (optional view; written by put_frame)

Key = sha256 of the canonical (source, sorted(params), as_of) — stable across runs/processes.

Rules:
  - A cache hit short-circuits all network IO (the whole point — keeps downstream deterministic
    offline and never re-burns Odds API credits).
  - The ODDS CACHE IS WRITE-ONCE: put_raw(..., write_once=True) refuses to overwrite an existing
    raw payload, so a recorded odds snapshot is never silently clobbered (credit protection).
  - is_fresh() compares the sidecar fetched_at against a per-source TTL; odds pass ttl_hours=None
    => "fresh forever once written" (never auto-refetch).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from .dependencies import get_logger, settings

log = get_logger(__name__)

_EXT_BY_SOURCE_HINT = {
    "json": "json",
    "csv": "csv",
    "html": "html",
}


def _canonical_params(params: Mapping[str, Any]) -> str:
    """Deterministic JSON of params with sorted keys (lists kept ordered, dicts sorted)."""
    return json.dumps(params, sort_keys=True, separators=(",", ":"), default=str)


def cache_key(source: str, params: Mapping[str, Any], as_of: date) -> str:
    """Stable content hash for (source, params, as_of)."""
    payload = f"{source}|{_canonical_params(params)}|{as_of.isoformat()}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    return f"{source}__{digest}"


class CacheEntry:
    """A hit: gives access to the raw bytes, the sidecar meta, and (lazily) the parquet frame."""

    def __init__(self, key: str, base: Path, meta: dict[str, Any]) -> None:
        self.key = key
        self._base = base
        self.meta = meta

    @property
    def ext(self) -> str:
        return self.meta.get("ext", "json")

    @property
    def raw_path(self) -> Path:
        return self._base.with_name(f"{self.key}.raw.{self.ext}")

    @property
    def parquet_path(self) -> Path:
        return self._base.with_name(f"{self.key}.parquet")

    def raw_bytes(self) -> bytes:
        return self.raw_path.read_bytes()

    def frame(self) -> pd.DataFrame:
        if not self.parquet_path.exists():
            raise FileNotFoundError(f"No parquet view cached for {self.key}")
        return pd.read_parquet(self.parquet_path)


class ParquetCache:
    """File-backed idempotent cache. One subdir per source; raw + meta + parquet per key."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else settings().cache_dir

    def _dir(self, source: str) -> Path:
        d = self.root / source
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _base(self, source: str, key: str) -> Path:
        # a placeholder path whose name carries the key; siblings hold the real files
        return self._dir(source) / key

    def _meta_path(self, source: str, key: str) -> Path:
        return self._dir(source) / f"{key}.meta.json"

    def get(self, key: str) -> CacheEntry | None:
        source = key.split("__", 1)[0]
        meta_path = self._meta_path(source, key)
        if not meta_path.exists():
            return None
        meta = json.loads(meta_path.read_text())
        entry = CacheEntry(key, self._base(source, key), meta)
        if not entry.raw_path.exists():
            # meta without raw => treat as a miss (corrupt / partial write)
            return None
        return entry

    def has_raw(self, key: str) -> bool:
        return self.get(key) is not None

    def put_raw(
        self,
        key: str,
        raw_bytes: bytes,
        meta: dict[str, Any],
        *,
        ext: str = "json",
        write_once: bool = False,
    ) -> CacheEntry:
        source = key.split("__", 1)[0]
        existing = self.get(key)
        if existing is not None and write_once:
            log.info("cache.write_once.skip", key=key, source=source)
            return existing
        full_meta = dict(meta)
        full_meta.setdefault("source", source)
        full_meta["ext"] = ext
        full_meta.setdefault("fetched_at", datetime.now(UTC).isoformat())
        base = self._base(source, key)
        raw_path = base.with_name(f"{key}.raw.{ext}")
        raw_path.write_bytes(raw_bytes)
        self._meta_path(source, key).write_text(json.dumps(full_meta, sort_keys=True, indent=2))
        log.info("cache.put_raw", key=key, source=source, bytes=len(raw_bytes), write_once=write_once)
        return CacheEntry(key, base, full_meta)

    def put_frame(self, key: str, frame: pd.DataFrame, meta: dict[str, Any] | None = None) -> None:
        source = key.split("__", 1)[0]
        base = self._base(source, key)
        frame.to_parquet(base.with_name(f"{key}.parquet"), index=False)
        if meta:
            existing = {}
            mp = self._meta_path(source, key)
            if mp.exists():
                existing = json.loads(mp.read_text())
            existing.update(meta)
            mp.write_text(json.dumps(existing, sort_keys=True, indent=2))
        log.info("cache.put_frame", key=key, source=source, rows=len(frame))

    def is_fresh(self, key: str, ttl_hours: float | None) -> bool:
        """Fresh if a raw payload exists and (ttl_hours is None OR within ttl since fetched_at).

        ttl_hours=None => 'never expires' (used for the write-once odds cache).
        """
        entry = self.get(key)
        if entry is None:
            return False
        if ttl_hours is None:
            return True
        fetched_at = entry.meta.get("fetched_at")
        if not fetched_at:
            return False
        ts = datetime.fromisoformat(fetched_at)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        age_h = (datetime.now(UTC) - ts).total_seconds() / 3600.0
        return age_h <= ttl_hours

    def credits_spent(self, key: str) -> int:
        entry = self.get(key)
        if entry is None:
            return 0
        return int(entry.meta.get("credits_spent", 0))

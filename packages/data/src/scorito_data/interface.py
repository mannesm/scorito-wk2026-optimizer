"""Loader protocol + shared raw-payload type.

Every network loader caches a RawPayload (verbatim bytes + sidecar meta) before normalizing it
into contract objects. Loaders never return raw frames across the package boundary (service.py
hands out FixtureDraw / OddsSnapshot / Player only).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class RawPayload:
    """The verbatim bytes of an upstream fetch plus the metadata needed to audit/replay it."""

    source: str
    content: bytes
    meta: Mapping[str, Any] = field(default_factory=dict)

    def text(self, encoding: str = "utf-8") -> str:
        return self.content.decode(encoding)


@runtime_checkable
class DataSource(Protocol):
    """Contract every loader satisfies: fetch (IO) then normalize (pure)."""

    name: str  # cache namespace, e.g. "martj42_results"

    async def fetch(self, *, params: Mapping[str, Any], as_of: date) -> RawPayload: ...

    def normalize(self, raw: RawPayload) -> Any: ...

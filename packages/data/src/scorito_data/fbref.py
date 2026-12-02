"""FBref (sports-reference) reader — currently NON-FUNCTIONAL from this environment.

Feasibility verdict (recorded so we don't re-discover it): FBref returns **403 Forbidden** to server
traffic (direct ``requests``/``httpx`` with a real browser User-Agent AND via ``soccerdata.FBref``).
sports-reference aggressively blocks non-residential / datacenter IPs and bots. We therefore do NOT
ship a working FBref ingest; the measured penalty / set-piece / free-kick GOAL signals come from
Understat (see ``understat.py``), which exposes a JSON API and is not IP-blocked here.

What we LOSE by not having FBref (gaps to revisit if a residential proxy / browser session is added):
  * PK / PKatt straight from FBref 'standard' (Understat gives penalty GOALS via goals-npg, and
    penalty ATTEMPTS via the Penalty.shots situation count — close enough for the threat model).
  * CK / FK *taking* counts from FBref 'passing_types' — i.e. WHO TAKES corners / free-kicks (a
    secondary, assist-side signal). Understat has no taker counts, only who SCORES from set-pieces.
    Set-piece TAKING is therefore NOT captured in this phase; flagged as a known gap.

``probe_fbref`` is kept as a thin live check so a future run can re-test whether FBref has become
reachable, without re-deriving the whole pipeline. It raises FBrefError on the expected 403.
"""

from __future__ import annotations

from .dependencies import get_logger, network_disabled
from .errors import FBrefError, NetworkDisabledError

log = get_logger(__name__)

FBREF_BASE = "https://fbref.com"
# Big-5 only via soccerdata's default config; this is the EPL stats landing page used to probe access.
_PROBE_URL = f"{FBREF_BASE}/en/comps/9/stats/Premier-League-Stats"


def probe_fbref() -> bool:
    """Live check: is FBref reachable (200) from here? Raises FBrefError on the expected 403/block.

    Returns True only if a real 200 comes back (then a future ingest could be built). This is NOT used
    by the pipeline — it exists so a later environment with residential egress can confirm access.
    """
    if network_disabled():
        raise NetworkDisabledError("probe_fbref called with NETWORK_DISABLED set.")
    import httpx

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
        )
    }
    log.info("fbref.probe", url=_PROBE_URL)
    with httpx.Client(timeout=30.0, headers=headers) as client:
        resp = client.get(_PROBE_URL)
    if resp.status_code == 200:
        log.info("fbref.probe.ok", status=200, bytes=len(resp.content))
        return True
    raise FBrefError(
        f"FBref probe returned {resp.status_code} (expected 200). FBref blocks server IPs; "
        "use Understat instead."
    )


__all__ = ["probe_fbref", "FBREF_BASE", "FBrefError"]

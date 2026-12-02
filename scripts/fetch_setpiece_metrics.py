"""Rebuild data/static/player_setpiece_metrics.csv from Understat (bring your own data; respect their terms).

Then reruns scripts/regen_national_takers.py, which rewrites data/static/penalty_takers.csv (measured
conversions), data/static/players.csv (flags; backup players.csv.bak2) and
docs/runs/national_takers_review.md.
Pass --no-regen to write only the metrics file.

Usage:
    uv run python scripts/fetch_setpiece_metrics.py [--out PATH] [--as-of YYYY-MM-DD]
        [--no-situations] [--no-regen]
"""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import date
from pathlib import Path

from regen_national_takers import main as regen_main
from scorito_data.dependencies import settings
from scorito_data.setpiece_metrics import build_crosswalk


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=settings().static_dir / "player_setpiece_metrics.csv")
    parser.add_argument("--as-of", type=date.fromisoformat, default=None, help="cache date key")
    parser.add_argument("--no-situations", action="store_true", help="skip per-player situation fetches")
    parser.add_argument("--no-regen", action="store_true", help="skip regenerating penalty_takers.csv")
    args = parser.parse_args(argv)

    default_out = settings().static_dir / "player_setpiece_metrics.csv"
    _, report = build_crosswalk(as_of=args.as_of, fetch_situations=not args.no_situations)
    if args.out != default_out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(default_out, args.out)
    print(f"wrote {args.out}: matched {report['matched']}/{report['total_players']}")
    return 0 if args.no_regen else regen_main([])


if __name__ == "__main__":
    sys.exit(main())

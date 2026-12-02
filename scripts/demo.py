"""Offline demo on a synthetic group: odds -> de-vig -> lambda/mu -> grid -> EV picks -> table -> scorers."""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("NETWORK_DISABLED", "1")

import structlog  # noqa: E402
from scorito_contracts import (  # noqa: E402
    FixtureDraw,
    GroupStandingProbs,
    Match,
    OddsQuote,
    OddsSnapshot,
    Phase,
    Player,
    Position,
    ScoreGrid,
    ScorelinePick,
    ScoringRules,
    TeamRef,
    TopscorerPick,
    get_settings,
)
from scorito_match_model import MatchModelService, devig, grid_from_devig  # noqa: E402
from scorito_scorelines import ScorelineService, predicted_table, standings_ev  # noqa: E402
from scorito_topscorers import MarketEGoalsProvider, TopscorerService  # noqa: E402

FIXTURE = Path(__file__).resolve().parent.parent / "examples" / "demo" / "fixture.json"
PULLED_AT = datetime(2026, 6, 1, tzinfo=UTC)
SCORER_MARKET = "player_goal_scorer_anytime"


@dataclass(frozen=True)
class DemoResult:
    draw: FixtureDraw
    grids: dict[str, ScoreGrid]
    de_vigged: dict[str, tuple[float, float, float]]
    standings: GroupStandingProbs
    picks: list[ScorelinePick]
    table: list[str]
    standings_points: float
    topscorers: list[TopscorerPick]

    @property
    def total_expected_points(self) -> float:
        match_ev = sum(p.expected_points for p in self.picks)
        return match_ev + self.standings_points + sum(t.expected_points for t in self.topscorers)


def _load(path: Path) -> tuple[dict, FixtureDraw, dict[str, OddsSnapshot], list[Player]]:
    raw = json.loads(path.read_text())
    teams = {
        t["iso3"]: TeamRef(iso3=t["iso3"], display=t["name"], martj42_name=t["name"])
        for t in raw["teams"]
    }
    matches, odds = [], {}
    for m in raw["matches"]:
        home, away = teams[m["home"]], teams[m["away"]]
        matches.append(
            Match(
                match_id=m["id"], phase=Phase.GROUP, group=raw["group"], home=home, away=away,
                kickoff_utc=datetime.fromisoformat(m["kickoff"]), neutral=True,
            )
        )
        h, d, a = m["h2h"]
        over, under = m["over_under_2_5"]
        odds[m["id"]] = OddsSnapshot(
            match_id=m["id"], pulled_at_utc=PULLED_AT, region="eu",
            quotes=(
                OddsQuote(market="h2h", bookmaker="demo-book",
                          outcomes={home.display: h, "Draw": d, away.display: a}),
                OddsQuote(market="totals", bookmaker="demo-book",
                          outcomes={"Over": over, "Under": under}, point=2.5),
            ),
        )
    draw = FixtureDraw(matches=tuple(matches), groups={raw["group"]: tuple(teams.values())})
    players = [
        Player(player_id=p["id"], display=p["name"], team=teams[p["team"]],
               position=Position(p["position"]), position_source="verified")
        for p in raw["players"]
    ]
    return raw, draw, odds, players


def _scorer_snapshots(raw: dict, draw: FixtureDraw) -> dict[str, list[OddsSnapshot]]:
    """One anytime-scorer book per booked match, filed under both teams (as live ingest does)."""
    by_match = {m.match_id: m for m in draw.matches}
    snaps: dict[str, list[OddsSnapshot]] = {}
    for mid in raw["scorer_odds_matches"]:
        match = by_match[mid]
        teams = {match.home.iso3, match.away.iso3}
        outcomes = {p["name"]: p["anytime"] for p in raw["players"] if p["team"] in teams and p["anytime"]}
        quote = OddsQuote(market=SCORER_MARKET, bookmaker="demo-book", outcomes=outcomes)
        snap = OddsSnapshot(match_id=mid, pulled_at_utc=PULLED_AT, region="eu", quotes=(quote,))
        for iso3 in teams:
            snaps.setdefault(iso3, []).append(snap)
    return snaps


def run_demo(fixture: Path = FIXTURE) -> DemoResult:
    raw, draw, odds, players = _load(fixture)
    rules = ScoringRules.from_yaml(get_settings().scoring_rules_path)
    group = raw["group"]

    de_vigged: dict[str, tuple[float, float, float]] = {}
    grids: dict[str, ScoreGrid] = {}
    for m in draw.matches:
        dv = devig(odds[m.match_id], home_team=m.home.display, away_team=m.away.display)
        de_vigged[m.match_id] = (dv.p_home, dv.p_draw, dv.p_away)
        grids[m.match_id] = grid_from_devig(m.match_id, dv)

    standings = MatchModelService().standings(group, draw, grids)
    picks = ScorelineService().pick_group_stage(
        list(grids.values()), draw, rules, standings={group: standings}
    )

    pick_by_id = {p.match_id: p for p in picks}
    outcome = {
        (m.home.iso3, m.away.iso3): (pick_by_id[m.match_id].home_goals, pick_by_id[m.match_id].away_goals)
        for m in draw.matches
    }
    teams = [t.iso3 for t in draw.groups[group]]
    table = predicted_table(teams, outcome, rules.standings_tiebreakers)

    provider = MarketEGoalsProvider(snapshots_by_team=_scorer_snapshots(raw, draw), group_match_count=3)
    topscorers = TopscorerService().pick_topscorers(Phase.GROUP, players, rules, e_goals_provider=provider)

    return DemoResult(
        draw=draw, grids=grids, de_vigged=de_vigged, standings=standings, picks=picks, table=table,
        standings_points=standings_ev(table, standings, rules), topscorers=topscorers,
    )


def render(result: DemoResult) -> str:
    names = {t.iso3: t.display for ts in result.draw.groups.values() for t in ts}
    pick_by_id = {p.match_id: p for p in result.picks}
    lines = [
        "SYNTHETIC DEMO: fictional teams, invented odds, no network, no API keys",
        "",
        "Group A scoreline picks (expected-points optimal, coupled to the implied table)",
        f"{'Match':<20}{'P(1/X/2) de-vigged':<22}{'lambda/mu':<13}{'Pick':<7}{'EP':>6}  Next best",
    ]
    for m in result.draw.matches:
        p = pick_by_id[m.match_id]
        grid = result.grids[m.match_id]
        ph, pd, pa = result.de_vigged[m.match_id]
        alts = ", ".join(f"{h}-{a} ({ev:.1f})" for h, a, ev in p.top_alternatives[:2])
        lines.append(
            f"{m.home.display + ' v ' + m.away.display:<20}"
            f"{f'{ph:.2f}/{pd:.2f}/{pa:.2f}':<22}"
            f"{f'{grid.lambda_home:.2f}/{grid.lambda_away:.2f}':<13}"
            f"{f'{p.home_goals}-{p.away_goals}':<7}{p.expected_points:>6.1f}  {alts}"
        )
    lines += ["", "Implied group table (probability each team finishes where the picks put it)"]
    for pos, iso3 in enumerate(result.table):
        lines.append(f"  {pos + 1}. {names[iso3]:<8}{result.standings.probs[iso3][pos]:>6.1%}")
    lines.append(f"  expected standings points: {result.standings_points:.1f}")
    lines += ["", "Topscorer picks (position multiplier is in the points per goal)"]
    lines.append(f"{'Player':<20}{'Pos':<5}{'E[goals]':>9}{'EP':>8}")
    for t in result.topscorers:
        lines.append(
            f"{t.player.display:<20}{t.player.position.value:<5}{t.expected_goals:>9.2f}{t.expected_points:>8.1f}"
        )
    match_ev = sum(p.expected_points for p in result.picks)
    scorer_ev = sum(t.expected_points for t in result.topscorers)
    lines += [
        "",
        f"Expected points: matches {match_ev:.1f} + standings {result.standings_points:.1f}"
        f" + topscorers {scorer_ev:.1f} = {result.total_expected_points:.1f}",
    ]
    return "\n".join(lines)


def main() -> int:
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))
    print(render(run_demo()))
    return 0


if __name__ == "__main__":
    sys.exit(main())

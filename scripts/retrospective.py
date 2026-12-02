# ruff: noqa: E501
"""Expected vs actual points for saved Scorito runs; use --cache or --martj42-dir (CSVs from https://github.com/martj42/international_results, CC0)."""

from __future__ import annotations

import argparse
import json
import logging
import re
import statistics as st
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import pandas as pd
import structlog
import yaml
from scorito_backtest.rule_scoring import RealizedResults, score_entry
from scorito_contracts import Entry, Phase, ScoringRules
from scorito_data.martj42 import _group_lookup, build_fixture_draw, resolve_team

structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))
ROOT = Path(__file__).resolve().parents[1]
GROUP_START, GROUP_END = "2026-06-11", "2026-06-27"
MAIN_RUN = "20260609T155029Z"
KO_RUNS = {
    "R16": ["20260704T092821Z"],
    "QF": ["20260709T091853Z", "20260709T093620Z"],
    "SF": ["20260714T150339Z"],
}


def fold(s: str) -> str:
    """Lower-case, accent-free form of a name."""
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower().strip()


def load_cache(cache: Path, source: str) -> list[pd.DataFrame]:
    """All cached parquet frames for one martj42 source, or a clear error."""
    files = sorted((cache / source).glob("*.parquet")) if (cache / source).is_dir() else []
    if not files:
        sys.exit(f"ERROR: no cached {source} parquet under {cache}/{source} (read-only cache missing).")
    return [pd.read_parquet(f) for f in files]


def load_cache_source(cache: Path):
    """(fixture-draw frame, latest results, goalscorers, shootouts=None) from the local parquet cache."""
    results = load_cache(cache, "martj42_results")
    wc = lambda d: d[d.tournament == "FIFA World Cup"]  # noqa: E731
    draw_df = next((d for d in results if len(wc(d)[wc(d).home_score == "NA"]) == 72), None)
    if draw_df is None:
        sys.exit("ERROR: no cached results snapshot with the 72 unplayed WC2026 fixtures.")
    latest = max(results, key=lambda d: d.date.max())
    return draw_df, latest, max(load_cache(cache, "martj42_goalscorers"), key=lambda d: d.date.max()), None


def load_dir_source(d: Path):
    """(fixture-draw frame, results, goalscorers, shootouts) from martj42 results/goalscorers/shootouts CSVs."""
    frames = {}
    for name in ("results", "goalscorers", "shootouts"):
        f = d / f"{name}.csv"
        if not f.is_file():
            sys.exit(
                f"ERROR: {f} not found (need results.csv, goalscorers.csv, shootouts.csv from martj42/international_results)."
            )
        frames[name] = pd.read_csv(f, dtype=str, keep_default_na=False)
    latest = frames["results"]
    in_group = (
        (latest.tournament == "FIFA World Cup") & (latest.date >= GROUP_START) & (latest.date <= GROUP_END)
    )
    draw_df = (
        latest.copy()
    )  # the draw builder reads unplayed (NA-score) fixtures: blank the group-stage scores
    draw_df.loc[in_group, ["home_score", "away_score"]] = "NA"
    return draw_df, latest, frames["goalscorers"], frames["shootouts"]


def build_inputs(draw_df: pd.DataFrame, latest: pd.DataFrame, gs: pd.DataFrame):
    """Fixture draw (match ids), realized group results and goalscorers; asserts all 72 matched."""
    wc = lambda d: d[d.tournament == "FIFA World Cup"]  # noqa: E731
    cfg = yaml.safe_load((ROOT / "config/tournament_2026.yaml").read_text())
    draw = build_fixture_draw(draw_df, cfg)
    played = wc(latest)
    played = played[(played.date >= GROUP_START) & (played.date <= GROUP_END)]
    played = played[played.home_score != "NA"]
    score = {
        (r.date, r.home_team.strip(), r.away_team.strip()): (int(r.home_score), int(r.away_score))
        for r in played.itertuples()
    }
    scorelines, orient, group_matches = {}, defaultdict(dict), defaultdict(dict)
    for m in draw.matches:
        key = (m.kickoff_utc.date().isoformat(), m.home.martj42_name, m.away.martj42_name)
        if key not in score:
            sys.exit(f"ERROR: no actual result for {m.match_id} {key}")
        scorelines[m.match_id] = score[key]
        orient[m.group][m.match_id] = (m.home.iso3, m.away.iso3)
        group_matches[m.group][(m.home.iso3, m.away.iso3)] = score[key]
    assert len(scorelines) == 72 == len(played), (len(scorelines), len(played))
    groups = {g: [t.iso3 for t in ts] for g, ts in draw.groups.items()}
    gs = gs[(gs.date >= GROUP_START) & (gs.date <= GROUP_END)]
    return draw, scorelines, orient, groups, group_matches, gs


def goal_tally(gs: pd.DataFrame, draw, scorelines) -> tuple[dict[tuple[str, str], int], dict]:
    """Goals per (team martj42 name, folded scorer); own goals excluded; plus a coverage check."""
    ok = gs[gs.own_goal.str.upper() != "TRUE"]
    tally: dict[tuple[str, str], int] = defaultdict(int)
    for r in ok.itertuples():
        tally[(r.team, fold(r.scorer))] += 1
    totals = defaultdict(int)
    for r in gs.itertuples():
        totals[(r.date, r.home_team, r.away_team)] += 1
    full = sum(
        1
        for m in draw.matches
        if totals[(m.kickoff_utc.date().isoformat(), m.home.martj42_name, m.away.martj42_name)]
        == sum(scorelines[m.match_id])
    )
    return tally, {
        "matches_goal_rows_equal_score": full,
        "own_goals": int((gs.own_goal.str.upper() == "TRUE").sum()),
        "penalty_goals": int((gs.penalty.str.upper() == "TRUE").sum()),
    }


def points(entry: Entry, rules: ScoringRules, scorelines) -> dict[str, int]:
    """Exact / toto-only / miss counts for the scoreline picks."""
    sign = lambda x: (x > 0) - (x < 0)  # noqa: E731
    c = {"exact": 0, "toto_only": 0, "miss": 0}
    for p in entry.scorelines:
        ah, aa = scorelines[p.match_id]
        if (p.home_goals, p.away_goals) == (ah, aa):
            c["exact"] += 1
        elif sign(p.home_goals - p.away_goals) == sign(ah - aa):
            c["toto_only"] += 1
        else:
            c["miss"] += 1
    return c


def standings_ev(run: Path, entry: Entry) -> float:
    """Standings EV = entry total minus scorelines, topscorers, champion; checked vs sanity_panel.txt."""
    resid = (
        entry.expected_total_points
        - sum(p.expected_points for p in entry.scorelines)
        - sum(t.expected_points for t in entry.topscorers)
        - (entry.champion.expected_points if entry.champion else 0.0)
    )
    panel = (run / "sanity_panel.txt").read_text() if (run / "sanity_panel.txt").exists() else ""
    m = re.search(r"^\s*standings\s+([\d.]+)", panel, re.M)
    if m and abs(float(m.group(1)) - resid) > 0.01:
        sys.exit(f"ERROR: standings EV mismatch in {run.name}: residual {resid:.2f} vs panel {m.group(1)}")
    return resid


FILL_RE = re.compile(r"^\s*.+? \((\w{3})\)\s+(\d+) - (\d+)\s+.+? \((\w{3})\)\s+\[#(\w+)\]\s*$")


def ko_played(latest: pd.DataFrame) -> pd.DataFrame:
    """Played World Cup rows after the group stage (120-minute scores, shootouts excluded)."""
    wc = latest[
        (latest.tournament == "FIFA World Cup") & (latest.date > GROUP_END) & (latest.home_score != "NA")
    ]
    return wc.assign(home_team=wc.home_team.str.strip(), away_team=wc.away_team.str.strip())


def final_winner(ko: pd.DataFrame, shootouts: pd.DataFrame) -> tuple[str, str]:
    """(description, winner iso3) of the last-dated match; decided by score, else by shootouts.csv."""
    last = ko[ko.date == ko.date.max()]
    assert len(last) == 1, f"expected one match on the final date, got {len(last)}"
    r = last.iloc[0]
    hg, ag = int(r.home_score), int(r.away_score)
    if hg != ag:
        winner, how = (r.home_team if hg > ag else r.away_team), "score"
    else:
        so = shootouts[
            (shootouts.date == r.date)
            & (shootouts.home_team == r.home_team)
            & (shootouts.away_team == r.away_team)
        ]
        assert len(so) == 1, "level final without exactly one shootouts.csv row"
        winner, how = so.iloc[0].winner, "shootout"
    return f"{r.home_team} {hg}-{ag} {r.away_team} on {r.date}, winner {winner} (by {how})", resolve_team(
        winner
    ).iso3


def score_ko_run(
    run: Path, e: Entry, rules: ScoringRules, names: dict[str, str], ko: pd.DataFrame, gs: pd.DataFrame
):
    """Match every pick to its actual match by team pair (orientation-safe) and score it with rule_scoring."""
    picks = {}
    for line in (run / "fill_sheet.txt").read_text().splitlines():
        m = FILL_RE.match(line)
        if m:
            picks[m.group(5)] = (m.group(1), m.group(4), int(m.group(2)), int(m.group(3)))
    by_id = {p.match_id: p for p in e.scorelines}
    assert picks.keys() == by_id.keys(), f"{run.name}: fill sheet and entry.json disagree on match ids"
    realized, keys, rows, goals = {}, set(), [], {}
    for mid, (hi, ai, hg, ag) in picks.items():
        assert (hg, ag) == (by_id[mid].home_goals, by_id[mid].away_goals), (
            f"{run.name}: {mid} fill sheet != entry"
        )
        hit = ko[
            ((ko.home_team == names[hi]) & (ko.away_team == names[ai]))
            | ((ko.home_team == names[ai]) & (ko.away_team == names[hi]))
        ]
        assert len(hit) == 1, f"{run.name}: {hi}-{ai} matched {len(hit)} knockout matches"
        r = hit.iloc[0]
        h, a = int(r.home_score), int(r.away_score)
        realized[mid] = (h, a) if r.home_team == names[hi] else (a, h)
        keys.add((r.date, r.home_team, r.away_team))
        goals[(r.date, r.home_team, r.away_team)] = h + a
        rows.append((mid, hi, ai, r.date))
    assert len(realized) == len(e.scorelines) == len(rows)
    sub = gs[[k in keys for k in zip(gs.date, gs.home_team, gs.away_team, strict=True)]]
    tally: dict[tuple[str, str], int] = defaultdict(int)
    for g in sub[sub.own_goal.str.upper() != "TRUE"].itertuples():
        tally[(g.team, fold(g.scorer))] += 1
    rows_per = sub.groupby(["date", "home_team", "away_team"]).size()
    cov = {
        "matches": len(keys),
        "rows_equal_score": sum(1 for k, g in goals.items() if rows_per.get(k, 0) == g),
        "own_goals": int((sub.own_goal.str.upper() == "TRUE").sum()),
        "penalty_goals": int((sub.penalty.str.upper() == "TRUE").sum()),
    }
    pg = {
        t.player.player_id: tally.get((t.player.team.martj42_name, fold(t.player.display)), 0)
        for t in e.topscorers
    }
    res = score_entry(
        e, RealizedResults(dataset=f"WC2026_{e.phase.value}", scorelines=realized, player_goals=pg), rules
    )
    return (
        res.per_component,
        realized,
        tally,
        cov,
        sorted(r[3] for r in rows),
        {mid: (hi, ai) for mid, (hi, ai, _, _) in picks.items()},
    )


def main() -> None:
    """Print the retrospective tables."""
    ap = argparse.ArgumentParser(
        usage="%(prog)s (--cache DIR | --martj42-dir DIR) [--runs DIR]",
        description="Exactly one source is required. --martj42-dir reads results.csv, goalscorers.csv and shootouts.csv "
        "from https://github.com/martj42/international_results (CC0) and scores group, knockout and champion; "
        "--cache reads the local parquet cache (group stage only).",
    )
    ap.add_argument("--cache", type=Path, help="local data/cache directory (group stage only)")
    ap.add_argument(
        "--martj42-dir", type=Path, help="directory with martj42 results.csv, goalscorers.csv, shootouts.csv"
    )
    ap.add_argument("--runs", type=Path, default=ROOT / "docs/runs")
    a = ap.parse_args()
    if (a.cache is None) == (a.martj42_dir is None):
        ap.error("give exactly one of --cache or --martj42-dir")
    if a.cache is not None and not a.cache.is_dir():
        sys.exit(f"ERROR: cache dir {a.cache} not found (pass --cache <main checkout>/data/cache).")
    if a.martj42_dir is not None and not a.martj42_dir.is_dir():
        sys.exit(f"ERROR: directory {a.martj42_dir} not found.")
    rules = ScoringRules.from_yaml(ROOT / "config/scoring_rules.yaml")
    draw_df, latest, gs_all, shootouts = (
        load_dir_source(a.martj42_dir) if a.martj42_dir else load_cache_source(a.cache)
    )
    draw, scorelines, orient, groups, gmatches, gs = build_inputs(draw_df, latest, gs_all)
    ko = ko_played(latest)
    champ_note, champ_iso = final_winner(ko, shootouts) if shootouts is not None and len(ko) else (None, None)
    tally, cov = goal_tally(gs, draw, scorelines)

    def realized_for(e: Entry) -> RealizedResults:
        pg = {
            t.player.player_id: tally.get((t.player.team.martj42_name, fold(t.player.display)), 0)
            for t in e.topscorers
        }
        return RealizedResults(
            dataset="WC2026_GROUP",
            scorelines=scorelines,
            groups=groups,
            group_matches=gmatches,
            player_goals=pg,
            champion_iso3=champ_iso,
        )

    print("## Inputs\n")
    print(f"- Group matches matched to actual results: {len(scorelines)}/72")
    print(
        f"- Goal rows reconcile with final score in {cov['matches_goal_rows_equal_score']}/72 matches; "
        f"own goals in data: {cov['own_goals']} (scored 0); penalty goals: {cov['penalty_goals']} (scored)"
    )
    print(f"- Actual goals/match: {sum(sum(v) for v in scorelines.values()) / 72:.2f}\n")

    group_runs = sorted(p for p in a.runs.glob("20260609T*") if (p / "entry.json").exists())
    sigs = defaultdict(list)
    rows = []
    for run in group_runs:
        e = Entry.model_validate_json((run / "entry.json").read_text())
        res = score_entry(e, realized_for(e), rules, group_orientation=orient)
        sc = res.per_component
        tops = {t.player.display for t in e.topscorers}
        picks = tuple((p.match_id, p.home_goals, p.away_goals) for p in e.scorelines)
        sigs[(picks, tuple(sorted(tops)))].append(run.name)
        s_ev, st_ev = sum(p.expected_points for p in e.scorelines), standings_ev(run, e)
        t_ev = sum(t.expected_points for t in e.topscorers)
        rows.append((run.name, e, sc, s_ev, st_ev, t_ev))

    print("## Group-stage runs (actual vs expected, champion excluded)\n")
    print(
        "| run | objective | scorelines act/exp | standings act/exp | topscorers act/exp | total act | total exp |"
    )
    print("|---|---|---|---|---|---|---|")
    for name, e, sc, s_ev, st_ev, t_ev in rows:
        act = sc["scorelines"] + sc["standings"] + sc["topscorers"]
        if st_ev < 1:
            print(
                f"| {name} | {e.objective} | {sc['scorelines']:.0f} / {s_ev:.1f} | {sc['standings']:.0f} / n/a | "
                f"{sc['topscorers']:.0f} / {t_ev:.1f} | {act:.0f} | n/a (no standings EV saved) |"
            )
            continue
        print(
            f"| {name} | {e.objective} | {sc['scorelines']:.0f} / {s_ev:.1f} | {sc['standings']:.0f} / {st_ev:.1f} | "
            f"{sc['topscorers']:.0f} / {t_ev:.1f} | {act:.0f} | {s_ev + st_ev + t_ev:.1f} |"
        )
    print("\nRuns with identical scoreline AND topscorer picks:")
    for v in sigs.values():
        print(f"- {', '.join(v)}")

    main_row = next(r for r in rows if r[0] == MAIN_RUN)
    _, e, sc, s_ev, st_ev, t_ev = main_row
    print(f"\n## Detail: {MAIN_RUN} (submitted group-stage entry)\n")
    cnt = points(e, rules, scorelines)
    pts = [
        rules.points_for_match(e.phase, p.home_goals, p.away_goals, *scorelines[p.match_id])
        for p in e.scorelines
    ]
    evs = [p.expected_points for p in e.scorelines]
    print(f"- Scoreline hits: exact {cnt['exact']}, toto-only {cnt['toto_only']}, miss {cnt['miss']} (of 72)")
    print(
        f"- Actual per-match mean {st.mean(pts):.2f} (SD {st.stdev(pts):.2f}, SE {st.stdev(pts) / 72**0.5:.2f}) "
        f"vs expected per-match mean {st.mean(evs):.2f}"
    )
    print(
        f"- Scorelines: actual {sc['scorelines']:.0f} vs expected {s_ev:.1f} "
        f"({sc['scorelines'] - s_ev:+.1f}; {(sc['scorelines'] - s_ev) / (72 * st.stdev(pts) / 72**0.5):+.2f} empirical SE)"
    )
    print(
        f"- Standings: actual {sc['standings']:.0f} vs expected {st_ev:.1f}; "
        f"positions correct {sc['standings'] / 25:.0f}/48 vs expected {st_ev / 25:.1f}/48"
    )
    print()

    order = sorted(range(72), key=lambda i: evs[i])
    print("Binned by predicted match EV (quartiles of 18 matches):\n")
    print("| bin | mean predicted EV | mean actual pts | exact | toto-only | miss |")
    print("|---|---|---|---|---|---|")
    for b in range(4):
        idx = order[b * 18 : (b + 1) * 18]
        ex = sum(
            1
            for i in idx
            if (e.scorelines[i].home_goals, e.scorelines[i].away_goals)
            == scorelines[e.scorelines[i].match_id]
        )
        tt = sum(1 for i in idx if pts[i] > 0) - ex
        print(
            f"| Q{b + 1} | {st.mean(evs[i] for i in idx):.2f} | {st.mean(pts[i] for i in idx):.2f} | {ex} | {tt} | {18 - ex - tt} |"
        )

    print("\nTopscorer picks (actual goals vs expected goals, GROUP phase):\n")
    print("| player | pos | team | exp goals | act goals | exp pts | act pts |")
    print("|---|---|---|---|---|---|---|")
    for t in e.topscorers:
        g = tally.get((t.player.team.martj42_name, fold(t.player.display)), 0)
        pg = rules.per_goal_points(t.phase, t.player.position)
        print(
            f"| {t.player.display} | {t.player.position.value} | {t.player.team.iso3} | {t.expected_goals:.2f} | {g} | "
            f"{t.expected_points:.1f} | {g * pg:.0f} |"
        )
        if g == 0:
            last = fold(t.player.display).split()[-1]
            near = [n for (tm, n) in tally if tm == t.player.team.martj42_name and last in n]
            if near:
                print(f"| WARNING name check | | | | | {t.player.display} ~ {near} | |")
    ge = sum(t.expected_goals for t in e.topscorers)
    ga = sum(tally.get((t.player.team.martj42_name, fold(t.player.display)), 0) for t in e.topscorers)
    print(f"\nTopscorer goals: actual {ga} vs expected {ge:.2f}\n")

    print("Standings by group (positions correct of 4):\n")
    print("| group | correct |")
    print("|---|---|")
    from scorito_backtest.rule_scoring import _predicted_outcome_from_picks, rank_group  # noqa: PLC0415

    per_pos = rules.standings_per_position.value
    for g in sorted(groups):
        pred = _predicted_outcome_from_picks(e, g, list(orient[g]), orient[g])
        r_ord = rank_group(groups[g], gmatches[g], rules.standings_tiebreakers)
        p_ord = rank_group(groups[g], pred, rules.standings_tiebreakers)
        n = sum(1 for x, y in zip(r_ord, p_ord, strict=True) if x == y)
        print(f"| {g} | {n} ({' '.join(p_ord)} pred vs {' '.join(r_ord)} actual) |")
    del per_pos

    names = {t.iso3: t.martj42_name for ts in draw.groups.values() for t in ts}
    if shootouts is None or not len(ko):
        print("\n## Knockout runs (expected points only; actual: not available in this source)\n")
        print("| round | run | objective | scorelines EV | topscorers EV | total EV | actual |")
        print("|---|---|---|---|---|---|---|")
        for rnd, runs in KO_RUNS.items():
            for r in runs:
                d = json.loads((a.runs / r / "entry.json").read_text())
                print(
                    f"| {rnd} | {r} | {d['objective']} | {sum(x['expected_points'] for x in d['scorelines']):.1f} "
                    f"({len(d['scorelines'])} matches) | {sum(x['expected_points'] for x in d['topscorers']):.1f} "
                    f"| {d['expected_total_points']:.1f} | not available in this source |"
                )
        print("\n## Champion\n\n- Final result not available in this source (use --martj42-dir).")
        return
    print("\n## Knockout runs (actual vs expected)\n")
    summary, per_match, per_pick, inputs = [], [], [], []
    for rnd, runs in KO_RUNS.items():
        for r in runs:
            e = Entry.model_validate_json((a.runs / r / "entry.json").read_text())
            assert e.phase.value == rnd, (r, e.phase)
            sc, realized, tally, cov, dates, picks_iso = score_ko_run(a.runs / r, e, rules, names, ko, gs_all)
            cnt = points(e, rules, realized)
            s_ev, t_ev = (
                sum(p.expected_points for p in e.scorelines),
                sum(t.expected_points for t in e.topscorers),
            )
            inputs.append(
                f"- {rnd} {r}: {len(realized)}/{len(e.scorelines)} picks matched to actual matches ({dates[0]} to {dates[-1]}); "
                f"goal rows equal final score in {cov['rows_equal_score']}/{cov['matches']} matches; "
                f"own goals {cov['own_goals']} (scored 0), penalty goals {cov['penalty_goals']} (scored)"
            )
            summary.append(
                f"| {rnd} | {r} | {e.objective} | {cnt['exact']} / {cnt['toto_only']} / {cnt['miss']} | "
                f"{sc['scorelines']:.0f} / {s_ev:.1f} | {sc['topscorers']:.0f} / {t_ev:.1f} | "
                f"{sc['scorelines'] + sc['topscorers']:.0f} | {e.expected_total_points:.1f} |"
            )
            for p in e.scorelines:
                ah, aa = realized[p.match_id]
                pts = rules.points_for_match(e.phase, p.home_goals, p.away_goals, ah, aa)
                per_match.append(
                    f"| {rnd} | {r} | {'-'.join(picks_iso[p.match_id])} | {p.home_goals}-{p.away_goals} | {ah}-{aa} | {pts:.0f} | {p.expected_points:.1f} |"
                )
            for t in e.topscorers:
                g = tally.get((t.player.team.martj42_name, fold(t.player.display)), 0)
                per_pick.append(
                    f"| {rnd} | {r} | {t.player.display} | {t.player.position.value} | {t.player.team.iso3} | "
                    f"{t.expected_goals:.2f} | {g} | {t.expected_points:.1f} | {g * rules.per_goal_points(t.phase, t.player.position):.0f} |"
                )
    print("Inputs:\n")
    print("\n".join(inputs))
    print(
        "\n| round | run | objective | exact / toto-only / miss | scorelines act/exp | topscorers act/exp | total act | total exp |"
    )
    print("|---|---|---|---|---|---|---|---|")
    print("\n".join(summary))
    print("\nScorelines by match (pick vs actual 120-minute score; points per the round's table):\n")
    print("| round | run | match | pick | actual | pts | exp pts |")
    print("|---|---|---|---|---|---|---|")
    print("\n".join(per_match))
    print("\nTopscorer picks (goals in that round only):\n")
    print("| round | run | player | pos | team | exp goals | act goals | exp pts | act pts |")
    print("|---|---|---|---|---|---|---|---|---|")
    print("\n".join(per_pick))

    print("\n## Champion\n")
    print(f"- Final: {champ_note}")
    print(f"- Bonus for a correct pick: {rules.champion_bonus.value:.0f}\n")
    print("| run | champion pick | expected pts | actual pts |")
    print("|---|---|---|---|")
    for name, e, sc, *_ in rows:
        if e.champion is None:
            print(f"| {name} | none | n/a | n/a |")
        else:
            print(
                f"| {name} | {e.champion.team.iso3} | {e.champion.expected_points:.1f} | {sc['champion']:.0f} |"
            )
    _ = (Phase, resolve_team, _group_lookup)


if __name__ == "__main__":
    main()

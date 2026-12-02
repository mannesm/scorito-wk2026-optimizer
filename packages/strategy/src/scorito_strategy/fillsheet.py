"""fillsheet.py — the human-readable deliverable (D1 / ADR-0002: manual entry only).

Scorito is web/app only: no CSV/bulk import, no public API. The fill-sheet is the real deliverable.
It is rendered as DETERMINISTIC text, ordered for fast, error-free manual entry into the Scorito UI:

  1. the 72 group scorelines, grouped by group A -> L, in fixture (kickoff) order within each group,
     rendered ``HOME (ISO3)  h - a  AWAY (ISO3)`` to avoid ambiguity,
  2. the N topscorers (count from ``rules``), and
  3. the champion.

A READBACK CHECKSUM (number of scorelines + total predicted goals) lets the human verify nothing was
mis-typed. :func:`parse_fill_sheet` parses the text back to ``(match_id, home_goals, away_goals)``
tuples + topscorers + champion so a test can assert zero drift (WP6 AC3, the headline gate).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from scorito_contracts import Entry, FixtureDraw, Match

from .errors import FillSheetError

# Field markers used by both the renderer and the parser (stable contract between them).
_HEADER = "SCORITO WK 2026 — FILL SHEET (manual entry)"
_SCORELINE_PREFIX = "  "  # indent for scoreline lines
_MATCH_TAG = "#"  # match_id is appended as "  [#<id>]" for unambiguous parse-back
_CHECKSUM_LABEL = "READBACK CHECKSUM:"
_TOPSCORERS_SECTION = "TOPSCORERS"
_CHAMPION_SECTION = "CHAMPION (locked at the group deadline)"


@dataclass(frozen=True)
class ParsedFillSheet:
    """The structured read-back of a rendered fill-sheet."""

    scorelines: tuple[tuple[str, int, int], ...]  # (match_id, home_goals, away_goals)
    topscorers: tuple[str, ...]  # player_id strings
    champion: str | None  # champion team iso3
    n_scorelines: int = 0
    total_goals: int = 0
    extras: dict[str, str] = field(default_factory=dict)


def _checksum(n_scorelines: int, total_goals: int) -> str:
    return f"{_CHECKSUM_LABEL} {n_scorelines} scorelines, {total_goals} total goals"


def _matches_by_id(draw: FixtureDraw) -> dict[str, Match]:
    return {m.match_id: m for m in draw.matches}


def render_fill_sheet(entry: Entry, draw: FixtureDraw) -> str:
    """Render the ordered, parse-back-exact fill-sheet for ``entry`` (deterministic text)."""
    matches = _matches_by_id(draw)
    picks_by_id = {s.match_id: s for s in entry.scorelines}

    # Order: by group (A..L), then by kickoff within group, then match_id (stable tiebreak).
    def sort_key(m: Match) -> tuple[str, str, str]:
        return (m.group or "~", m.kickoff_utc.isoformat(), m.match_id)

    ordered_matches = sorted(
        (matches[s.match_id] for s in entry.scorelines if s.match_id in matches),
        key=sort_key,
    )
    # Any pick whose match is absent from the draw still must appear (no silent drop).
    missing = [s for s in entry.scorelines if s.match_id not in matches]

    lines: list[str] = [_HEADER, "=" * len(_HEADER), ""]
    # Phase-aware header: "GROUP SCORELINES (72)" (unchanged) / "R32 SCORELINES (16)" / ... .
    section_title = f"{entry.phase.value} SCORELINES ({len(entry.scorelines)})"
    lines.append(section_title)
    lines.append("-" * len(section_title))

    total_goals = 0
    n = 0
    current_group: str | None = "__init__"
    for m in ordered_matches:
        s = picks_by_id[m.match_id]
        if m.group is not None and m.group != current_group:  # knockout matches have no group header
            current_group = m.group
            lines.append("")
            lines.append(f"Group {m.group}")
        home = f"{m.home.display} ({m.home.iso3})"
        away = f"{m.away.display} ({m.away.iso3})"
        lines.append(
            f"{_SCORELINE_PREFIX}{home:>28}  {s.home_goals} - {s.away_goals}  {away:<28}"
            f"  [{_MATCH_TAG}{m.match_id}]"
        )
        total_goals += s.home_goals + s.away_goals
        n += 1
    for s in missing:  # render orphan picks without group/team display, still parseable
        lines.append(
            f"{_SCORELINE_PREFIX}{'(match not in draw)':>28}  {s.home_goals} - {s.away_goals}  "
            f"{'?':<28}  [{_MATCH_TAG}{s.match_id}]"
        )
        total_goals += s.home_goals + s.away_goals
        n += 1

    lines.append("")
    ts_header = f"{_TOPSCORERS_SECTION} ({len(entry.topscorers)})"
    lines.append(ts_header)
    lines.append("-" * len(ts_header))
    for i, t in enumerate(entry.topscorers, start=1):
        lines.append(
            f"  {i:>2}. {t.player.display} ({t.player.team.iso3}, {t.player.position.value})"
            f"  [{_MATCH_TAG}{t.player.player_id}]"
        )

    lines.append("")
    lines.append(_CHAMPION_SECTION)
    lines.append("-" * len(_CHAMPION_SECTION))
    if entry.champion is not None:
        c = entry.champion
        lines.append(f"  {c.team.display} ({c.team.iso3})  [{_MATCH_TAG}{c.team.iso3}]")
    else:  # pragma: no cover - assemble_entry forbids a None champion, defensive only
        lines.append("  (no champion)")

    lines.append("")
    lines.append(_checksum(n, total_goals))
    lines.append("")
    return "\n".join(lines)


def _extract_tag(line: str) -> str | None:
    """Pull the trailing ``[#<id>]`` tag from a line, if present."""
    start = line.rfind(f"[{_MATCH_TAG}")
    if start == -1:
        return None
    end = line.find("]", start)
    if end == -1:
        return None
    return line[start + 1 + len(_MATCH_TAG) : end]


def parse_fill_sheet(text: str) -> ParsedFillSheet:
    """Parse a rendered fill-sheet back to structured picks (the round-trip inverse of render).

    Robust to the human-readable decoration: it keys off the section headers and the ``[#id]`` tags.
    Raises ``FillSheetError`` if the readback checksum does not match what was parsed.
    """
    section: str | None = None
    scorelines: list[tuple[str, int, int]] = []
    topscorers: list[str] = []
    champion: str | None = None
    declared: tuple[int, int] | None = None

    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped:
            continue
        if "SCORELINES (" in stripped:  # matches "GROUP SCORELINES (72)" and "R32 SCORELINES (16)"
            section = "scorelines"
            continue
        if stripped.startswith(_TOPSCORERS_SECTION):
            section = "topscorers"
            continue
        if stripped.startswith(_CHAMPION_SECTION):
            section = "champion"
            continue
        if stripped.startswith(_CHECKSUM_LABEL):
            declared = _parse_checksum(stripped)
            continue
        if stripped.startswith("Group ") or set(stripped) <= {"-", "="} or stripped == _HEADER:
            continue

        tag = _extract_tag(line)
        if tag is None:
            continue
        if section == "scorelines":
            scorelines.append(_parse_scoreline(line, tag))
        elif section == "topscorers":
            topscorers.append(tag)
        elif section == "champion":
            champion = tag

    n = len(scorelines)
    total = sum(h + a for (_, h, a) in scorelines)
    if declared is not None and declared != (n, total):
        raise FillSheetError(
            f"Fill-sheet checksum mismatch: header says {declared}, parsed "
            f"({n} scorelines, {total} total goals)."
        )
    return ParsedFillSheet(
        scorelines=tuple(scorelines),
        topscorers=tuple(topscorers),
        champion=champion,
        n_scorelines=n,
        total_goals=total,
    )


def _parse_checksum(stripped: str) -> tuple[int, int]:
    body = stripped[len(_CHECKSUM_LABEL) :].strip()
    # "<n> scorelines, <total> total goals"
    try:
        left, right = body.split(",", 1)
        n = int(left.strip().split()[0])
        total = int(right.strip().split()[0])
    except (ValueError, IndexError) as e:  # pragma: no cover - defensive
        raise FillSheetError(f"Could not parse checksum line: {stripped!r}") from e
    return (n, total)


def _parse_scoreline(line: str, match_id: str) -> tuple[str, int, int]:
    """Extract (match_id, home_goals, away_goals) from a scoreline line.

    The score is the unique ``<int> - <int>`` token between the team names and the tag.
    """
    # Strip the trailing tag so the " - " score search can't trip on the id.
    tag_start = line.rfind(f"[{_MATCH_TAG}")
    body = line[:tag_start] if tag_start != -1 else line
    if " - " not in body:
        raise FillSheetError(f"No score found in scoreline {match_id!r}: {line!r}")
    # Take the LAST " - " occurrence so team names containing a hyphen don't break it.
    pre, post = body.rsplit(" - ", 1)
    try:
        home_goals = int(pre.split()[-1])
        away_goals = int(post.split()[0])
    except (ValueError, IndexError) as e:
        raise FillSheetError(f"Malformed score in scoreline {match_id!r}: {line!r}") from e
    return (match_id, home_goals, away_goals)

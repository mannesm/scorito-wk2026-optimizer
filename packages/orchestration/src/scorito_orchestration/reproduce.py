"""Reproducibility: snapshot the entry + predicted probabilities, and re-verify the hash."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import structlog
from scorito_contracts import Entry, get_settings
from scorito_strategy import compute_entry_hash

from .contrarian import ContrarianResult
from .errors import ReproduceError
from .pipeline import PipelineResult

log = structlog.get_logger(__name__)


def snapshot(result: PipelineResult, *, run_dir: Path | None = None) -> Path:
    """Write a dated, auditable snapshot of the entry + grids + outputs. Returns the directory."""
    entry = result.entry
    # verify the hash is reproducible from the canonical entry (R-REPRO)
    recomputed = compute_entry_hash(entry)
    if entry.entry_hash and recomputed != entry.entry_hash:
        raise ReproduceError(
            f"entry_hash mismatch: stored {entry.entry_hash[:12]} != recomputed {recomputed[:12]}"
        )

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = run_dir or (get_settings().runs_dir / ts)
    out.mkdir(parents=True, exist_ok=True)

    (out / "entry.json").write_text(entry.model_dump_json(indent=2))
    (out / "fill_sheet.txt").write_text(result.outputs.fill_sheet)
    (out / "sanity_panel.txt").write_text(result.outputs.sanity_panel)
    (out / "grids.json").write_text(
        json.dumps([g.model_dump(mode="json") for g in result.grids], indent=2)
    )
    meta = {
        "entry_hash": entry.entry_hash,
        "scoring_rules_digest": entry.scoring_rules_digest,
        "objective": entry.objective,
        "expected_total_points": entry.expected_total_points,
        "p_win_estimate": entry.p_win_estimate,
        "odds_coverage_market_grids": result.odds_coverage,
        "champion": (entry.champion.team.iso3 if entry.champion else None),
        "notes": result.notes,
        "created_utc": entry.created_utc.isoformat(),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    log.info("snapshot", dir=str(out), entry_hash=entry.entry_hash[:12])
    return out


def snapshot_contrarian(result: ContrarianResult, *, run_dir: Path | None = None) -> Path:
    """Snapshot the additional CONTRARIAN entry + its FieldSimReport, tagged by objective.

    Mirrors :func:`snapshot` (entry.json / fill_sheet.txt / sanity_panel.txt / meta.json) and adds
    ``field_sim.json`` (p_win / expected_rank / expected_prize + their Monte-Carlo SE + the R6
    disclaimer). The run dir is suffixed with the objective so contrarian artifacts are distinguishable
    from the main EV snapshot (``...-contrarian-<objective>``).
    """
    entry = result.entry
    recomputed = compute_entry_hash(entry)
    if entry.entry_hash and recomputed != entry.entry_hash:
        raise ReproduceError(
            f"entry_hash mismatch: stored {entry.entry_hash[:12]} != recomputed {recomputed[:12]}"
        )

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    tag = f"{ts}-contrarian-{result.objective}"
    out = run_dir or (get_settings().runs_dir / tag)
    out.mkdir(parents=True, exist_ok=True)

    (out / "entry.json").write_text(entry.model_dump_json(indent=2))
    (out / "fill_sheet.txt").write_text(result.outputs.fill_sheet)
    (out / "sanity_panel.txt").write_text(result.outputs.sanity_panel)
    (out / "field_sim.json").write_text(result.field_sim.model_dump_json(indent=2))
    (out / "grids.json").write_text(
        json.dumps([g.model_dump(mode="json") for g in result.grids], indent=2)
    )
    fs = result.field_sim
    meta = {
        "entry": "contrarian",
        "entry_hash": entry.entry_hash,
        "scoring_rules_digest": entry.scoring_rules_digest,
        "objective": entry.objective,
        "functional": result.functional,
        "expected_total_points": entry.expected_total_points,
        "p_win_estimate": entry.p_win_estimate,
        "p_win": fs.p_win,
        "expected_rank": fs.expected_rank,
        "expected_prize": fs.expected_prize,
        "mc_se": fs.mc_se,
        "n_universes": fs.n_universes,
        "n_opponents": fs.n_opponents,
        "disclaimer": fs.disclaimer,
        "odds_coverage_market_grids": result.odds_coverage,
        "champion": (entry.champion.team.iso3 if entry.champion else None),
        "champion_ownership_estimate": (
            entry.champion.ownership_estimate if entry.champion else None
        ),
        "notes": result.notes,
        "created_utc": entry.created_utc.isoformat(),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    log.info(
        "snapshot_contrarian",
        dir=str(out),
        entry_hash=entry.entry_hash[:12],
        objective=result.objective,
        p_win=round(fs.p_win, 6),
    )
    return out


def verify_entry(entry: Entry) -> bool:
    """True if the entry's stored hash matches a fresh recompute (deterministic reproducibility)."""
    return compute_entry_hash(entry) == entry.entry_hash


def load_entry(path: str | Path) -> Entry:
    p = Path(path)
    if p.is_dir():
        p = p / "entry.json"
    if not p.exists():
        raise ReproduceError(f"No entry.json at {p}")
    return Entry.model_validate_json(p.read_text())

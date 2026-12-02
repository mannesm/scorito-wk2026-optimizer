"""Render a reliability/calibration diagram to a self-contained SVG (no matplotlib dependency).

WP7 acceptance #2 requires a rendered diagram artifact AND populated ``reliability_bins``. We emit a
deterministic SVG (predicted prob on x, observed frequency on y, the 45° perfect-calibration line, and
bin points sized by n) so the gate has no heavy plotting dep and the file is byte-stable for a given
input. Returns the written path.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

_W = 420
_H = 420
_PAD = 40


def _pt(v: float, *, axis: str) -> float:
    """Map a [0,1] value to SVG pixel coords (y is flipped)."""
    span = _W - 2 * _PAD
    if axis == "x":
        return _PAD + v * span
    return _H - _PAD - v * (_H - 2 * _PAD)


def render_reliability_svg(
    bins: Sequence[tuple[float, float, int]],
    path: str | Path,
    *,
    title: str = "Reliability diagram",
) -> str:
    """Write a calibration SVG from ``(predicted, observed, n)`` bins. Returns the path string."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_W}" height="{_H}" '
        f'viewBox="0 0 {_W} {_H}">',
        f'<rect width="{_W}" height="{_H}" fill="white"/>',
        # axes
        f'<line x1="{_PAD}" y1="{_H - _PAD}" x2="{_W - _PAD}" y2="{_H - _PAD}" '
        f'stroke="black" stroke-width="1"/>',
        f'<line x1="{_PAD}" y1="{_PAD}" x2="{_PAD}" y2="{_H - _PAD}" '
        f'stroke="black" stroke-width="1"/>',
        # perfect-calibration diagonal
        f'<line x1="{_pt(0.0, axis="x"):.1f}" y1="{_pt(0.0, axis="y"):.1f}" '
        f'x2="{_pt(1.0, axis="x"):.1f}" y2="{_pt(1.0, axis="y"):.1f}" '
        f'stroke="gray" stroke-dasharray="4 3" stroke-width="1"/>',
        f'<text x="{_W / 2:.0f}" y="20" text-anchor="middle" font-size="13" '
        f'font-family="sans-serif">{_escape(title)}</text>',
        f'<text x="{_W / 2:.0f}" y="{_H - 8}" text-anchor="middle" font-size="11" '
        f'font-family="sans-serif">predicted probability</text>',
    ]

    max_n = max((n for (_p, _o, n) in bins), default=1)
    for predicted, observed, n in bins:
        cx = _pt(min(max(predicted, 0.0), 1.0), axis="x")
        cy = _pt(min(max(observed, 0.0), 1.0), axis="y")
        r = 2.5 + 5.0 * (n / max_n) ** 0.5
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="#1f77b4" '
            f'fill-opacity="0.6" stroke="#1f77b4"/>'
        )
    parts.append("</svg>")
    out.write_text("\n".join(parts))
    return str(out)


def _escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

#!/usr/bin/env bash
# Self-verifying quality gate for wc-scorito-ai.
# Bootstrap-safe: exits 0 (pass) when there is nothing built yet, so it never deadlocks the loop.
# Exits 2 (Claude Code "block" convention) only when a REAL check fails.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 0

fail=0
have_pkgs=0
for d in packages/*/src; do [ -d "$d" ] && have_pkgs=1; done

if [ "$have_pkgs" = "1" ] && command -v uv >/dev/null 2>&1; then
  uv run ruff check . >/dev/null 2>&1 || fail=1
  uv run pytest -q   >/dev/null 2>&1 || fail=1
  # backtest gate only once the CLI actually exists (don't fail before WP7/WP8 land)
  if uv run scorito --help >/dev/null 2>&1; then
    uv run scorito backtest --gate >/dev/null 2>&1 || fail=1
  fi
fi

if [ "$fail" = "0" ]; then
  echo "[gate] pass"
  exit 0
else
  echo "[gate] FAIL — ruff/pytest/backtest not green; keep iterating." >&2
  exit 2
fi

#!/usr/bin/env bash
# Unattended overnight build loop for wc-scorito-ai. RUN INSIDE THE DEVCONTAINER ONLY.
# Each iteration asks Claude Code to advance the build by ONE work package (per the plan +
# the ship-entry skill), with full logging, a retry-with-backoff on transient API errors,
# and the gate enforcing quality.
#
# AUTH: runs on your Claude Code SUBSCRIPTION login (Max), model Opus by default — same as
# interactive mode. No API key needed. Transient API errors are retried with backoff.
# (If you ever DO set ANTHROPIC_API_KEY, the per-iteration --max-budget-usd cap is added too.)
set -uo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-opus}"                       # build agents run on Opus (subscription capacity is fine)
MAX_TURNS="${MAX_TURNS:-150}"               # per-iteration agentic turn cap
MAX_ITERS="${MAX_ITERS:-14}"                # safety bound on iterations
RETRIES="${RETRIES:-4}"                     # retry attempts per iteration on transient/API errors
ITER_BUDGET_USD="${ITER_BUDGET_USD:-12}"    # only used if ANTHROPIC_API_KEY is set (else ignored)
LOG_DIR="docs/runs/loop"
mkdir -p "$LOG_DIR"

# Safety: never run bypassPermissions on the host. Require a container.
if [ ! -f /.dockerenv ] && [ -z "${REMOTE_CONTAINERS:-}" ] && [ -z "${CODESPACES:-}" ]; then
  echo "[overnight] Not in a container — refusing to run --dangerously-skip-permissions on the host." >&2
  echo "[overnight] VS Code: 'Dev Containers: Reopen in Container', then run me again." >&2
  exit 1
fi

budget_args=()
[ -n "${ANTHROPIC_API_KEY:-}" ] && budget_args=(--max-budget-usd "$ITER_BUDGET_USD")

PROMPT='Read CLAUDE.md and docs/planning/. Using the ship-entry skill, advance the build by exactly ONE work package: pick the next unbuilt package per docs/planning/04-dependency-graph.md (WP0 first; respect depends_on), implement it to its WP-spec acceptance criteria, make pytest + ruff + pyright pass, dispatch the quant-reviewer agent over the diff and fix real gaps, then commit. If every package is built, run `uv run scorito build-entry --phase GROUP --strict-rules`, write the snapshot to docs/runs/, and print the single word DONE.'

# Run one iteration with retry+backoff on transient/API errors. pipefail makes the
# pipeline reflect claude's exit code (tee otherwise masks it).
run_iter () {
  local log="$1" attempt=1 delay=15
  while :; do
    if claude -p "$PROMPT" \
        --permission-mode bypassPermissions \
        --model "$MODEL" \
        --max-turns "$MAX_TURNS" \
        "${budget_args[@]}" \
        --output-format stream-json --verbose 2>&1 | tee -a "$log"; then
      return 0
    fi
    if [ "$attempt" -ge "$RETRIES" ]; then
      echo "[overnight] iteration still failing after $RETRIES attempts — moving on." | tee -a "$log"
      return 1
    fi
    echo "[overnight] transient/API error; retry $attempt/$RETRIES in ${delay}s..." | tee -a "$log"
    sleep "$delay"; attempt=$((attempt + 1)); delay=$((delay * 2))
  done
}

for i in $(seq 1 "$MAX_ITERS"); do
  log="$LOG_DIR/iter-$(printf '%02d' "$i").log"
  echo "[overnight] iteration $i/$MAX_ITERS  model=$MODEL  max-turns=$MAX_TURNS  -> $log"
  run_iter "$log" || true

  if bash scripts/gate.sh; then echo "[overnight] gate: pass"; else echo "[overnight] gate: fail (will retry next iter)"; fi

  if grep -qiE '(^|")DONE("|$)|build-entry.*(ok|written)|all packages.*(built|done)' "$log" 2>/dev/null; then
    echo "[overnight] DONE signalled at iteration $i."; break
  fi
done

echo "[overnight] loop finished. Review docs/runs/, the per-iter logs, and 'git log'."

#!/bin/bash
# Default-deny egress firewall for the wc-scorito-ai overnight sandbox.
# Adapted from the Anthropic claude-code reference, WIDENED with the data domains this
# project needs. Run as root via: sudo /usr/local/bin/init-firewall.sh
# Re-run if a CDN-backed host starts failing mid-session (IPs rotate; we resolve at startup).
set -euo pipefail
IFS=$'\n\t'

echo "[firewall] resetting rules..."
iptables -F; iptables -X || true
iptables -t nat -F; iptables -t nat -X || true
iptables -t mangle -F; iptables -t mangle -X || true
ipset destroy allowed-domains 2>/dev/null || true

# Allow DNS + loopback + SSH + established BEFORE locking down, so resolution works.
iptables -A OUTPUT -p udp --dport 53 -j ACCEPT
iptables -A OUTPUT -p tcp --dport 53 -j ACCEPT
iptables -A INPUT  -p udp --sport 53 -j ACCEPT
iptables -A OUTPUT -o lo -j ACCEPT
iptables -A INPUT  -i lo -j ACCEPT
iptables -A OUTPUT -p tcp --dport 22 -j ACCEPT
iptables -A INPUT  -p tcp --sport 22 -m state --state ESTABLISHED -j ACCEPT
iptables -A INPUT  -m state --state ESTABLISHED,RELATED -j ACCEPT
iptables -A OUTPUT -m state --state ESTABLISHED,RELATED -j ACCEPT

ipset create allowed-domains hash:net

# --- GitHub published IP ranges (web + api + git) ---
echo "[firewall] adding GitHub ranges..."
gh_ranges=$(curl -fsSL https://api.github.com/meta || true)
if [ -n "${gh_ranges}" ]; then
  echo "${gh_ranges}" | jq -r '(.web + .api + .git)[]?' 2>/dev/null | while read -r cidr; do
    [ -n "${cidr}" ] && ipset add allowed-domains "${cidr}" 2>/dev/null || true
  done
fi

# --- Allowlisted domains (Anthropic defaults + this project's data sources) ---
ALLOWED_DOMAINS=(
  # Claude Code / telemetry / package registries
  api.anthropic.com
  sentry.io
  statsig.anthropic.com
  statsig.com
  registry.npmjs.org
  marketplace.visualstudio.com
  vscode.blob.core.windows.net
  update.code.visualstudio.com
  # Python packaging
  pypi.org
  files.pythonhosted.org
  # PROJECT DATA SOURCES
  api.the-odds-api.com
  the-odds-api.com
  raw.githubusercontent.com
  github.com
  objects.githubusercontent.com
  codeload.github.com
  en.wikipedia.org
  upload.wikimedia.org
  openrouter.ai
  v3.football.api-sports.io   # API-Football (knockouts only)
  fbref.com
  www.kaggle.com              # only if pulling the Elo dataset via Kaggle
)

echo "[firewall] resolving + adding allowlisted domains..."
for domain in "${ALLOWED_DOMAINS[@]}"; do
  ips=$(dig +short A "${domain}" 2>/dev/null || true)
  if [ -z "${ips}" ]; then
    echo "[firewall]   WARN: could not resolve ${domain} (skipping)"
    continue
  fi
  echo "${ips}" | while read -r ip; do
    [[ "${ip}" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] && ipset add allowed-domains "${ip}" 2>/dev/null || true
  done
done

# --- Allow the host/docker network (so VS Code <-> container works) ---
HOST_NET=$(ip route | awk '/default/ {print $3}' | head -n1)
if [ -n "${HOST_NET}" ]; then
  host_cidr=$(ip route | awk -v gw="${HOST_NET}" '$0 ~ gw {next} /\// {print $1; exit}')
  [ -n "${host_cidr}" ] && iptables -A OUTPUT -d "${host_cidr}" -j ACCEPT || true
  iptables -A OUTPUT -d "${HOST_NET}" -j ACCEPT || true
fi

# --- Egress: allow only the allowlist, drop the rest ---
iptables -A OUTPUT -m set --match-set allowed-domains dst -j ACCEPT
iptables -P INPUT DROP
iptables -P FORWARD DROP
iptables -P OUTPUT DROP

# --- Self-test: a non-allowlisted host must FAIL; an allowlisted one must SUCCEED ---
echo "[firewall] verifying..."
if curl -fsS --max-time 5 https://example.com >/dev/null 2>&1; then
  echo "[firewall] ERROR: example.com reachable but should be blocked" >&2; exit 1
fi
if ! curl -fsS --max-time 5 https://api.github.com/zen >/dev/null 2>&1; then
  echo "[firewall] ERROR: api.github.com unreachable but should be allowed" >&2; exit 1
fi
echo "[firewall] OK — default-deny egress active with data-domain allowlist."

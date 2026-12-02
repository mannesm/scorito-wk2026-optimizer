# wc-scorito-ai overnight sandbox.
# Base image's non-root user is `vscode` (uid 1000, passwordless sudo) — running as a non-root
# user is what makes --dangerously-skip-permissions usable inside the container.
# Claude Code + Node runtime are installed by the devcontainer features (see devcontainer.json).
FROM mcr.microsoft.com/devcontainers/base:ubuntu

ARG TZ=Europe/Amsterdam
ENV TZ="${TZ}"
ENV DEBIAN_FRONTEND=noninteractive

# System tools + (optional) firewall deps (iptables/ipset/dnsutils) + build basics.
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl git gnupg jq less \
      iptables ipset dnsutils iproute2 \
      build-essential \
    && rm -rf /var/lib/apt/lists/*

# uv + a SHARED CPython 3.13 (penaltyblog wheel range 3.10-3.14), world-readable so the
# non-root `vscode` user reuses it instead of re-downloading.
ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh \
    && mv /root/.local/bin/uv /usr/local/bin/uv \
    && mv /root/.local/bin/uvx /usr/local/bin/uvx \
    && mkdir -p /opt/uv/python && chmod -R 0777 /opt/uv \
    && uv python install 3.13

# Persisted shell-history dir owned by the non-root user.
RUN mkdir -p /commandhistory && chown -R vscode:vscode /commandhistory

# (Optional firewall, OFF by default) allow `vscode` to run ONLY the firewall script via sudo.
COPY init-firewall.sh /usr/local/bin/init-firewall.sh
RUN chmod 755 /usr/local/bin/init-firewall.sh \
    && echo "vscode ALL=(root) NOPASSWD: /usr/local/bin/init-firewall.sh" > /etc/sudoers.d/init-firewall \
    && chmod 0440 /etc/sudoers.d/init-firewall

USER vscode
ENV PATH="/home/vscode/.local/bin:${PATH}"
WORKDIR /workspaces/wc-scorito-ai

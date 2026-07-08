#!/bin/sh
set -e
# Re-sync when /app is bind-mounted (dev) and .venv volume is empty or stale
if [ ! -x ".venv/bin/python" ]; then
  uv sync --frozen --no-dev
fi
exec "$@"

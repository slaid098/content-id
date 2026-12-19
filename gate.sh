#!/usr/bin/env bash
# One command = the same gate locally and in CI.
set -euo pipefail
cd "$(dirname "$0")"

uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest

engine="${AUDIT_ENGINE:-git+https://git.slaid098.dev/slaid098/agent-skills@v0.6.0}"
uvx --python 3.12 --from "$engine" audit-gate \
  --repo . \
  --baseline audit-baseline.json \
  --base "${AUDIT_BASE:-origin/main}"

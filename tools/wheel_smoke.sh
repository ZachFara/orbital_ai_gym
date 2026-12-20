#!/usr/bin/env bash
# Build both wheels; install only the orbital-gym one in a clean venv and smoke it.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp" "$root"/packages/*/build' EXIT
uv build --wheel --out-dir "$tmp/dist" "$root/packages/orbital-gym"
uv build --wheel --out-dir "$tmp/dist" "$root/packages/orbital-gym-baselines"
uv venv --python 3.12 "$tmp/venv" -q
uv pip install --python "$tmp/venv/bin/python" -q "$tmp"/dist/orbital_gym-*.whl
# run from an empty directory with -I so the repository is not on sys.path
cd "$tmp" && "$tmp/venv/bin/python" -I "$root/tools/wheel_smoke_ids.py"

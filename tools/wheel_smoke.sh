#!/usr/bin/env bash
# Build both wheels and sdists. Install only the orbital-gym wheel in a clean venv and smoke every
# id; then add the baselines wheel and import it. `make wheels`, CI and the release workflow run this.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp" "$root"/packages/*/build' EXIT
out="${DIST_DIR:-$tmp/dist}"
for pkg in orbital-gym orbital-gym-baselines; do
  uv build --out-dir "$out" "$root/packages/$pkg"
done
uv venv --python 3.12 "$tmp/venv" -q
uv pip install --python "$tmp/venv/bin/python" -q "$out"/orbital_gym-*.whl
# run from an empty directory with -I so the repository is not on sys.path
cd "$tmp" && "$tmp/venv/bin/python" -I "$root/tools/wheel_smoke_ids.py"
uv pip install --python "$tmp/venv/bin/python" -q --find-links "$out" "$out"/orbital_gym_baselines-*.whl
"$tmp/venv/bin/python" -I -c "import orbital_gym_baselines.benchmark"

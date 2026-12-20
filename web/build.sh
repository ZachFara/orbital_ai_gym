#!/bin/sh
# Stage web/spike + orbital_gym + pure-Python deps in web/.stage/spike, then build/serve with pygbag.
set -e
cd "$(dirname "$0")/.."
S=web/.stage/spike
rm -rf "$S" && mkdir -p "$S"
cp web/spike/main.py "$S/"
# pygbag's runtime scans every .py for imports and tries to pip-install them (and stalls
# on gymnasium's optional ones), so the pure-Python deps ship inside zips it does not scan.
T=web/.stage/tmp && rm -rf "$T" && mkdir -p "$T"
cp -R orbital_gym "$T/orbital_gym"
uv pip install --python .venv-web/bin/python --no-deps --target "$T" gymnasium cloudpickle farama-notifications typing-extensions -q
find "$T" -name __pycache__ -prune -exec rm -rf {} + ; rm -rf "$T"/*.dist-info
(cd "$T" && zip -qr "../spike/libs.zip" .)
exec .venv-web/bin/python -m pygbag "${@:-$S}"

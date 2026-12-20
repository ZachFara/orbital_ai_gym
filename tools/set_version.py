"""Set the version of both packages from the one source of truth, `VERSION`.

    python tools/set_version.py 1.0.0     # writes VERSION, both pyprojects and the baselines' pin
    python tools/set_version.py           # re-sync from VERSION

`make check` (tests/test_packaging.py) fails when anything drifts from VERSION.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYPROJECTS = [
    ROOT / f"packages/{p}/pyproject.toml" for p in ("orbital-gym", "orbital-gym-baselines")
]


def main() -> int:
    if len(sys.argv) > 1:
        (ROOT / "VERSION").write_text(sys.argv[1] + "\n")
    version = (ROOT / "VERSION").read_text().strip()
    major = int(version.split(".")[0])
    for path in PYPROJECTS:
        text = path.read_text()
        text = re.sub(r'(?m)^version = ".*"$', f'version = "{version}"', text, count=1)
        text = re.sub(
            r'"orbital-gym>=[^"]*"', f'"orbital-gym>={version},<{major + 1}"', text, count=1
        )
        path.write_text(text)
    print(f"version {version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

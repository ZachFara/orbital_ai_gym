"""Regenerate tests/golden/replays/*.json.gz: the pilots' full flights (MIT-979).

python tools/update_replays.py [orbital_gym/ToMoon-v1 ...]
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests import replays


def main() -> int:
    for env_id in sys.argv[1:] or replays.IDS:
        run = replays.fly(env_id)
        replays.dump(env_id, run)
        print(
            f"{env_id}: {run['termination']} success={run['success']} steps={run['steps']} return={run['return']:.3f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

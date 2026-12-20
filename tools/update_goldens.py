"""Regenerate tests/golden/*.json on purpose and print what moved.

    python tools/update_goldens.py                  # every env (+ PPO if the checkpoint exists)
    python tools/update_goldens.py orbital_gym/ToMoon-v1 ...    # only these ids
    python tools/update_goldens.py --check          # print the diff, write nothing

An intentional physics/reward/termination change runs this in the same PR;
the diff it prints (and the JSON diff) is what the reviewer reads.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orbital_gym_baselines.benchmark import ENV_IDS

from tests import parity


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("envs", nargs="*", choices=list(ENV_IDS))
    ap.add_argument("--check", action="store_true", help="print the diff, write nothing")
    args = ap.parse_args()
    ids = args.envs or list(ENV_IDS)
    new = {i: parity.env_golden(i) for i in ids}
    if not args.envs and (parity.models_dir() / parity.PPO_MODEL).exists():
        new["ppo_reference"] = parity.ppo_reference()
    moved = 0
    for name, data in new.items():
        try:
            lines = parity.diff(parity.load(name), data)
        except FileNotFoundError:
            lines = ["new golden file"]
        moved += bool(lines)
        print(f"{name}: " + ("unchanged" if not lines else f"{len(lines)} differences"))
        if lines:
            print(parity.report(lines, 40))
        if not args.check:
            parity.dump(name, data)
    print(f"{moved} of {len(new)} goldens changed" + (" (not written)" if args.check else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())

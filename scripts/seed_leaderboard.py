"""Write the pre-seeded leaderboard results (random, autopilot, the reference PPO landers).

    nice -n 10 python scripts/seed_leaderboard.py --out space/seed
    python scripts/seed_leaderboard.py --out /tmp/x --envs orbital_gym/ToMoon-v0 --episodes 1

The PPO entries are declarative submissions under space/seed/submissions/ (made once
with `python -m orbital_gym_baselines.leaderboard`) and fly through the same
validate-and-evaluate path as any submission.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import orbital_gym  # noqa: F401  (registers the ids)
from orbital_gym_baselines.benchmark import ENV_IDS
from orbital_gym_baselines.leaderboard import (
    evaluate_baseline,
    evaluate_submission,
    result_record,
    validate_submission,
    write_record,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="space/seed")
    ap.add_argument("--envs", nargs="+", default=list(ENV_IDS), choices=list(ENV_IDS))
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--only", nargs="+", default=None, help="entry ids to (re)run")
    a = ap.parse_args()
    results = os.path.join(a.out, "results")
    for name in ("random", "autopilot"):
        if a.only and name not in a.only:
            continue
        res = [evaluate_baseline(name, e, a.episodes) for e in a.envs]
        rec = result_record(f"baseline-{name}", "baseline", name, "orbital-gym", "mit", res)
        print(write_record(results, rec), flush=True)
    subs = os.path.join(a.out, "submissions")
    for d in sorted(os.listdir(subs)) if os.path.isdir(subs) else []:
        if a.only and d not in a.only:
            continue
        sub = validate_submission(os.path.join(subs, d))
        m = sub.manifest
        res = evaluate_submission(sub, a.episodes)
        rec = result_record(f"baseline-{d}", "baseline", m.name, m.author, m.licence, res, d, m)
        print(write_record(results, rec), flush=True)


if __name__ == "__main__":
    main()

"""Reproduce the benchmark table: every registered env under the random
policy, the scripted autopilot and (where a model is given) a trained PPO, SAC or TD3.

    python scripts/benchmark.py                                   # random + autopilot, all envs
    python scripts/benchmark.py --ppo orbital_gym/MoonLandingFromOrbit-v0=models/ppo-zem-v15-polish/best_100pct.zip
    python scripts/benchmark.py --envs orbital_gym/ToMoon-v0 orbital_gym/ToMars-v0 --episodes 4
    python scripts/benchmark.py --record docs/media                # a GIF per (env, baseline)
    python scripts/benchmark.py --update README.md docs/benchmark.md   # refresh the tables in place

The protocol (fixed sites and seeds per env) is `orbital_gym_baselines.benchmark`.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import orbital_gym  # noqa: F401  (registers the ids)
from orbital_gym_baselines.benchmark import ENV_IDS, POLICIES, Row, replace_table, run, table


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--envs", nargs="+", default=list(ENV_IDS), choices=list(ENV_IDS))
    ap.add_argument("--policies", nargs="+", default=list(POLICIES), choices=list(POLICIES))
    ap.add_argument(
        "--ppo", action="append", default=[], metavar="ENV_ID=PATH", help="a model per env"
    )
    for algo in ("sac", "td3"):
        ap.add_argument(
            f"--{algo}", action="append", default=[], metavar="ENV_ID=PATH", help="a model per env"
        )
    ap.add_argument(
        "--phase-obs", action="store_true", help="trained policies read the deorbit-phase channels"
    )
    ap.add_argument("--episodes", type=int, default=None, help="override the protocol's count")
    ap.add_argument(
        "--record", default=None, help="directory for a GIF of the first episode of each row"
    )
    ap.add_argument("--out", default=None, help="also write the table to this file")
    ap.add_argument(
        "--update",
        nargs="+",
        default=[],
        metavar="FILE",
        help="replace the block between the benchmark markers in these Markdown files",
    )
    args = ap.parse_args()
    models = dict(item.split("=", 1) for item in args.ppo)
    for algo in ("sac", "td3"):
        for item in getattr(args, algo):
            env_id, path = item.split("=", 1)
            models[f"{algo}:{env_id}"] = path
    rows: list[Row] = []
    for env_id in args.envs:
        for policy in args.policies:
            record = None
            if args.record and policy != "random":
                os.makedirs(args.record, exist_ok=True)
                record = os.path.join(
                    args.record, f"{env_id.split('/')[-1].replace('-v0', '')}_{policy}.gif"
                )
            row = run(env_id, policy, models, args.episodes, record, args.phase_obs)
            if row is None:
                continue
            rows.append(row)
            print(
                f"{env_id:<26} {policy:<9} {row.episodes:3d} ep  success {row.success:4.0%}  "
                f"return {row.ret:8.1f}  dv {row.dv_used:5.0f}  steps {row.steps:6.0f}  ({row.seconds:.0f} s)",
                flush=True,
            )
    md = table(rows)
    print()
    print(md)
    if args.out:
        with open(args.out, "w") as f:
            f.write(md + "\n")
    for path in args.update:
        with open(path) as f:
            text = f.read()
        with open(path, "w") as f:
            f.write(replace_table(text, md))


if __name__ == "__main__":
    main()

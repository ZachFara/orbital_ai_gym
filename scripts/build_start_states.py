"""Fly the scripted orbit-first pilots and write the practice envs' start
states to packages/orbital-gym/src/orbital_gym/data/*.npz (the files the envs ship and load).

    .venv/bin/python scripts/build_start_states.py [moon|moon-v1|mars ...]

Re-run only when a pilot, a mission or the schema changes, and review the
parity diff: the files are the practice ids' initial distribution."""

from __future__ import annotations

import math
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from orbital_gym.kinematics import wrap_pi as _wrap_pi
from orbital_gym.registry import to_mars, to_moon
from orbital_gym.starts import SCHEMA_VERSION, StartEntry, StartStates
from orbital_gym.touchdown import TouchdownRules
from orbital_gym_baselines.benchmark import PILOTS
from orbital_gym_baselines.starts import POST_CAPTURE, save_bank, snapshot

DATA = Path(__file__).resolve().parent.parent / "packages/orbital-gym/src/orbital_gym/data"
# task -> (the mission env factory, the horizon of the expert flights, the mission id whose
# pilot flies it, the practice id it feeds, the file it writes)
TASKS: dict[str, tuple[Callable[..., Any], int, str, str, str]] = {
    "moon": (to_moon, 12_000, "ToMoon-v0", "MoonLandingFromOrbit-v0", "moon_v0"),
    "moon-v1": (
        lambda **kw: to_moon(touchdown=TouchdownRules(), **kw),
        12_000,
        "ToMoon-v1",
        "MoonLandingFromOrbit-v1",
        "moon_v1",
    ),
    "mars": (to_mars, 20_000, "ToMars-v0", "MarsLandingFromOrbit-v0", "mars_v0"),
}


def build_bank(
    make_env: Callable[..., Any],
    max_steps: int,
    mission_id: str,
    n_sites: int = 24,
    coast_stride: int = 3,
) -> StartStates:
    """Fly the task's orbit-first expert to n_sites sites; keep every
    from-orbit state."""
    bank = StartStates()
    sites = np.linspace(-math.pi, math.pi, n_sites, endpoint=False)
    for k, site in enumerate(sites):
        env = make_env(max_episode_steps=max_steps, hover_control=True)
        body = env.mission.target_body
        _, info = env.reset(options={"site_angle": float(site)})
        pilot = PILOTS[mission_id](env)
        snaps: list[Any] = []
        actions: list[Any] = []
        handoff = None
        while True:
            s = snapshot(env)
            a = np.asarray(pilot(info), dtype=np.float32)
            if pilot.mode in POST_CAPTURE:
                if handoff is None:
                    handoff = env.state.step
                    if bank.orbit_entry is None:
                        bank.orbit_entry = s
                        bank.handoff = handoff
                        bank.prefix_actions = list(actions)
                        bank.prefix_return = float(info["episode_return"])
                snaps.append((s, pilot.mode, a))
            actions.append(a)
            _, _, term, trunc, info = env.step(a)
            if term or trunc:
                break
        # the expert is soft for every site but misses a few by more than the
        # 8 km site radius; those flights still supply reachable states
        mname = env.mission.name
        assert info["termination"] in (f"landed_{mname}", f"landed_{mname}_site"), (
            site,
            info["termination"],
        )
        assert handoff == bank.handoff, "orbit entry must be site-independent"
        n = len(snaps)
        # where this flight really came down (body frame): the expert lands
        # 6-8 km from the commanded site, which is the whole site radius, so
        # low-level starts aim at the touchdown itself and the site noise
        # grows with the level
        fs = env.state
        mx, my = body.position(fs.time)
        touch = _wrap_pi(math.atan2(fs.y - my, fs.x - mx) - body.angle(fs.time))
        first_deorbit = next(i for i, (_, m, _) in enumerate(snaps) if m != "moon_orbit")
        bank.descent_len = max(bank.descent_len, n - first_deorbit)
        for i, (s, mode, a) in enumerate(snaps):
            ttl = n - i
            if mode == "moon_orbit" and (i % coast_stride) and i != 0:
                continue  # coasting states are near-duplicates; thin them
            bank.entries.append(StartEntry(s, ttl, float(site), mode, touch, a))
            bank.max_ttl = max(bank.max_ttl, ttl)
        print(
            f"  {mission_id} site {k + 1}/{n_sites}: {n} from-orbit steps, descent {n - first_deorbit}"
        )
        env.close()
    return bank


def main(names: list[str]) -> None:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "packages"], capture_output=True, text=True
    ).stdout
    for name in names or list(TASKS):
        make_env, max_steps, mission_id, env_id, starts_name = TASKS[name]
        meta = {
            "schema_version": SCHEMA_VERSION,
            "env_id": env_id,
            "generator_commit": commit + ("+dirty" if dirty else ""),
        }
        out = DATA / f"{starts_name}_starts.npz"
        save_bank(build_bank(make_env, max_steps, mission_id), str(out), meta)
        print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main(sys.argv[1:])

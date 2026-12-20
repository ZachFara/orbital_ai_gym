"""Golden outcomes: what every registered env does today (MIT-893).

Shared by `tests/test_parity.py` (compares) and `tools/update_goldens.py`
(regenerates on purpose). One JSON file per env in `tests/golden/`, plus
`ppo_reference.json` for the trained landing policy.
"""

from __future__ import annotations

import json
import math
import os
import platform
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

import orbital_gym  # noqa: F401  (registers the ids)
from orbital_gym.benchmark import PRACTICE_IDS, make_env, protocol, run_episode
from orbital_gym.benchmark import autopilot_policy as _autopilot_policy

GOLDEN = Path(__file__).parent / "golden"
STEPS = 500
# the reference recipe's checkpoint, relative to the models directory
PPO_MODEL = "ppo-zem-v15-polish/best_100pct.zip"
PPO_SITES = 8
OBS_TOL = {"rtol": 1e-9, "atol": 1e-12}
# shortcut: practice banks are rebuilt per machine, so cross-platform comparison is loose; strict everywhere once MIT-898 ships the bank as data
LOOSE_TOL = {"rtol": 1e-5, "atol": 1e-6}
RETURN_TOL = {"rtol": 1e-6, "atol": 1e-9}


PLATFORM = f"{platform.system()}-{platform.machine()}-numpy{np.__version__}"


def obs_tol(env_id: str, golden: dict[str, Any]) -> dict[str, float]:
    """Strict, unless a practice id's golden came from another platform."""
    other = golden.get("platform", "").split("-numpy")[0] != PLATFORM.split("-numpy")[0]
    return LOOSE_TOL if env_id in PRACTICE_IDS and other else OBS_TOL


def models_dir() -> Path:
    return Path(os.environ.get("ORBITAL_MODELS_DIR", Path(__file__).parent.parent / "models"))


def trajectory(env_id: str, kind: str) -> dict[str, Any]:
    """The first STEPS steps (or until the episode ends) under a fixed seeded
    action sequence. `uniform`: every action component uniform in the space
    (crashes within ~20 steps on most envs). `climb`: the same with the first
    component (throttle) held at 1, so the flight goes on for hundreds of steps."""
    env = gym.make(env_id)
    obs, _ = env.reset(seed=0)
    rng = np.random.default_rng(0)
    space: Any = env.action_space
    out: dict[str, Any] = {
        "obs0": obs.tolist(),
        "obs": [],
        "reward": [],
        "terminated": [],
        "truncated": [],
    }
    for _ in range(STEPS):
        a = rng.uniform(space.low, space.high).astype(space.dtype)
        if kind == "climb":
            a[0] = 1.0
        obs, reward, terminated, truncated, _ = env.step(a)
        out["obs"].append(obs.tolist())
        out["reward"].append(float(reward))
        out["terminated"].append(bool(terminated))
        out["truncated"].append(bool(truncated))
        if terminated or truncated:
            break
    env.close()
    return out


def autopilot_rows(env_id: str) -> list[dict[str, Any]]:
    """The benchmark protocol's autopilot episodes (decision 0009)."""
    rows = []
    for ep in protocol(env_id):
        env = make_env(env_id)
        o = run_episode(env, _autopilot_policy(env, env_id), ep)
        env.close()
        rows.append(
            {
                "seed": ep.seed,
                "site": ep.site,
                "termination": o.termination,
                "return": o.ret,
                "steps": o.steps,
                "dv_spent": o.dv_used,
            }
        )
    return rows


def ppo_reference() -> dict[str, Any]:
    """Returns of the reference PPO over `PPO_SITES` sites, flown like
    `scripts/fly_moon_policy.py <model> --sites 8`. Needs the checkpoint."""
    from stable_baselines3 import PPO

    from scripts.fly_moon_policy import fly

    model = PPO.load(str(models_dir() / PPO_MODEL), device="cpu")
    sites = np.degrees(np.linspace(-math.pi, math.pi, PPO_SITES, endpoint=False))
    flights = []
    for s in sites:
        r = fly(model, float(s), True, "exp")
        flights.append(
            {
                "site_deg": float(s),
                "termination": str(r["termination"]),
                "return": float(r["native_total"]),
                "policy_steps": int(r["policy_steps"]),
            }
        )
    return {"model": PPO_MODEL, "sites": PPO_SITES, "flights": flights}


def load(name: str) -> Any:
    return json.loads((GOLDEN / f"{name}.json").read_text())


def dump(name: str, data: Any) -> None:
    GOLDEN.mkdir(exist_ok=True)
    (GOLDEN / f"{name}.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")


def env_golden(env_id: str) -> dict[str, Any]:
    return {
        "platform": PLATFORM,
        "trajectory_uniform": trajectory(env_id, "uniform"),
        "trajectory_climb": trajectory(env_id, "climb"),
        "autopilot": autopilot_rows(env_id),
    }


def diff(old: Any, new: Any, path: str = "", tol: dict[str, float] | None = None) -> list[str]:
    """Human-readable differences between two golden structures, floats
    compared with the tolerance of their section (trajectories: OBS_TOL;
    autopilot rows and PPO flights: RETURN_TOL)."""
    tol = tol or OBS_TOL
    if isinstance(old, dict) and isinstance(new, dict):
        out = [
            f"{path}/{k}: key only in {'golden' if k in old else 'new'}"
            for k in old.keys() ^ new.keys()
        ]
        for k in old.keys() & new.keys():
            t = RETURN_TOL if k in ("autopilot", "flights") else tol
            out += diff(old[k], new[k], f"{path}/{k}", t)
        return out
    if isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            return [f"{path}: length {len(old)} -> {len(new)}"]
        return [
            d
            for i, (a, b) in enumerate(zip(old, new, strict=True))
            for d in diff(a, b, f"{path}[{i}]", tol)
        ]
    if isinstance(old, float) and isinstance(new, float):
        return (
            []
            if math.isclose(old, new, rel_tol=tol["rtol"], abs_tol=tol["atol"])
            else [f"{path}: {old!r} -> {new!r}"]
        )
    return [] if old == new else [f"{path}: {old!r} -> {new!r}"]


def report(lines: list[str], limit: int = 12) -> str:
    more = f"\n... and {len(lines) - limit} more" if len(lines) > limit else ""
    return "\n".join(lines[:limit]) + more

"""Full-mission replays (MIT-979): the scripted pilot's whole flight, stored as actions plus a sparse trace.

`tests/golden/<id>.json` only covers 500 steps from reset under random or full-throttle actions, which never
leaves the ascent on the long missions. A replay stores every action of the pilot's flight (float32, base64)
and, every `EVERY` steps, the obs, the cumulative reward and the key flight fields, plus the outcome. The
Python test replays the actions and must reproduce the trace; the TypeScript port replays the same file.
"""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
from orbital_gym_baselines.benchmark import autopilot_policy, make_env

from tests.parity import OBS_TOL, PLATFORM, stem

REPLAYS = Path(__file__).parent / "golden" / "replays"
IDS = (
    "orbital_gym/TwoStageToOrbit-v0",
    "orbital_gym/OrbitAndReturn-v0",
    "orbital_gym/ToMoon-v0",
    "orbital_gym/ToMoon-v1",
    "orbital_gym/ToMars-v0",
)
SITE = 0.0  # rad; the preset landing site, for the missions that have one
SEED = 0
EVERY = 50
FIELDS = ("time", "altitude", "speed", "mass", "fuel", "stage", "dv_used", "periapsis", "apoapsis")


def _point(step: int, obs: np.ndarray, ret: float, info: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": step,
        "obs": obs.tolist(),
        "ret": ret,
        "state": {
            k: float(info[k]) for k in FIELDS if info.get(k) is not None and np.isfinite(info[k])
        },
    }


def fly(env_id: str, actions: np.ndarray | None = None) -> dict[str, Any]:
    """Fly the pilot (actions=None) or replay `actions`; return the trace and outcome."""
    env = make_env(env_id)
    options = (
        {"site_angle": SITE}
        if env_id in ("orbital_gym/ToMoon-v0", "orbital_gym/ToMoon-v1", "orbital_gym/ToMars-v0")
        else None
    )
    obs, info = env.reset(seed=SEED, options=options)
    policy = autopilot_policy(env, env_id) if actions is None else None
    out: list[np.ndarray] = []
    trace = [_point(0, obs, 0.0, info)]
    ret, step, done = 0.0, 0, False
    while not done:
        if policy is not None:
            a = np.asarray(policy(obs, info), dtype=np.float32)
        else:
            assert actions is not None
            a = actions[step]
        out.append(a)
        obs, reward, terminated, truncated, info = env.step(a)
        ret += float(reward)
        step += 1
        done = terminated or truncated
        if step % EVERY == 0 or done:
            trace.append(_point(step, obs, ret, info))
    env.close()
    return {
        "id": stem(env_id),
        "site": SITE,
        "seed": SEED,
        "termination": str(info["termination"]),
        "success": bool(info["success"]),
        "return": ret,
        "steps": step,
        "trace": trace,
        "actions": np.asarray(out, dtype="<f4"),
    }


def dump(env_id: str, run: dict[str, Any]) -> None:
    data = dict(run)
    acts = data.pop("actions")
    data["n_actions"], data["action_dim"] = acts.shape
    data["actions_f32_b64"] = base64.b64encode(acts.tobytes()).decode()
    REPLAYS.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(data, separators=(",", ":")).encode()
    (REPLAYS / f"{stem(env_id)}.json.gz").write_bytes(gzip.compress(blob, 9, mtime=0))
    # the platform lives beside the files, so regenerating values is the only thing that touches them
    sidecar = REPLAYS / "platform.json"
    known = json.loads(sidecar.read_text()) if sidecar.exists() else {}
    sidecar.write_text(
        json.dumps({**known, stem(env_id): PLATFORM}, indent=1, sort_keys=True) + "\n"
    )


def load(env_id: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        gzip.decompress((REPLAYS / f"{stem(env_id)}.json.gz").read_bytes())
    )
    acts = np.frombuffer(base64.b64decode(data.pop("actions_f32_b64")), dtype="<f4")
    data["actions"] = acts.reshape(data["n_actions"], data["action_dim"])
    return data


# Across platforms libm differs in the last bits and a 6000-step flight amplifies it (the TS bounds, web/README.md)
LOOSE_TOL = {"rtol": 1e-5, "atol": 1e-4}


def tolerance(env_id: str) -> dict[str, float]:
    """Bit-exact-ish on the platform that made the replay, loose elsewhere."""
    made_on = json.loads((REPLAYS / "platform.json").read_text()).get(stem(env_id), "")
    same = made_on.split("-numpy")[0] == PLATFORM.split("-numpy")[0]
    return OBS_TOL if same else LOOSE_TOL

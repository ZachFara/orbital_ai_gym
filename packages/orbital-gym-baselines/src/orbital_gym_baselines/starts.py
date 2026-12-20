"""The practice ids' start-state generator: fly the scripted orbit-first pilots
and write the banks that `orbital_gym` ships (`orbital_gym/data/*.npz`). The
env package only loads them (`orbital_gym.starts.StartStates.load`); flying the
pilots lives here, on the baselines side (decision 0011)."""

from __future__ import annotations

import copy
import json
from typing import Any

import numpy as np
from orbital_gym.starts import StartStates, state_fields

POST_CAPTURE = ("moon_orbit", "deorbit", "pdescend")


def snapshot(env: Any) -> dict[str, Any]:
    d = {k: copy.deepcopy(getattr(o, a)) for k, (o, a) in state_fields(env).items()}
    d["_debris"] = None
    d["_target_theta"] = env.sim.vehicle.theta
    d["_substeps"] = env.sim.substeps
    d["_required_angle"] = env.mission.hold.required
    return d


def save_bank(bank: StartStates, path: str, meta: dict[str, str]) -> None:
    """Write `bank` as one npz (no pickle): a column per state field, plus the
    entries' metadata, the prefix and `meta` (schema_version, env_id,
    generator_commit, ...)."""
    snaps = [e.snap for e in bank.entries]
    keys = [k for k in snaps[0] if k != "_trail"]  # the trail restarts at the vehicle
    cols: dict[str, np.ndarray] = {}
    none_keys = []
    for k in keys:
        vals = [s[k] for s in snaps]
        if all(v is None for v in vals):
            none_keys.append(k)
            continue
        kind = {bool: np.bool_, int: np.int64, float: np.float64}[type(vals[0])]
        cols["s" + k] = np.array(vals, dtype=kind)
    entry_row = next(i for i, s in enumerate(snaps) if s == bank.orbit_entry)
    arrays: dict[str, Any] = dict(
        snap_keys=np.array([k for k in keys if k not in none_keys]),
        none_keys=np.array(none_keys, dtype=str),
        orbit_entry=entry_row,
        ttl=np.array([e.ttl for e in bank.entries], dtype=np.int64),
        site=np.array([e.site for e in bank.entries]),
        mode=np.array([e.mode for e in bank.entries]),
        touch=np.array([e.touch for e in bank.entries]),
        act=np.array([e.act for e in bank.entries], dtype=np.float32),
        prefix_actions=np.array(bank.prefix_actions, dtype=np.float32),
        prefix_return=bank.prefix_return,
        handoff=bank.handoff,
        descent_len=bank.descent_len,
        max_ttl=bank.max_ttl,
        meta=np.array(json.dumps(meta)),
        **cols,
    )
    np.savez_compressed(path, **arrays)

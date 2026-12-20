"""Start strategies: where an episode begins (decision 0011 section 5.5).

`StartStates` is one shipped file of expert states (`orbital_gym/data`, written
by `orbital_gym_baselines.starts`). `LandingFromOrbit` is the start strategy of
the practice ids: a powered landing as an RL task, from a low parking orbit
around a body on rails to a soft touchdown on a randomly placed site.

Why this slice. The scripted orbit-first pilots fly launch, orbit, the
transfer and the capture into a parking orbit deterministically, and the
dynamics never depend on where the site is. Everything before parking-orbit
entry is therefore a fixed, site-independent prefix; everything after it --
choosing WHEN to deorbit and HOW to fly the powered descent so the touchdown
is soft and on the site -- is the part a policy has to learn.

What a start changes relative to the raw mission env (none of it touches the
physics; observation, action and reward stay the mission's own, decision 0012;
the training aids are wrappers in `orbital_gym_baselines.rl.wrappers`):

  * Start states come from the bank of expert states (every step of the
    pilot's from-orbit segment, for many sites). A curriculum level in
    [0, 1] caps how far before touchdown an episode may begin, so training
    starts with "you are 50 m up, hovering over the site" and ends with
    "you are in orbit, the site is wherever". Expert states are reachable
    by construction; small state noise and site re-randomisation keep the
    policy from memorising the expert's exact tube.
  * The episode has a window (steps from the start state); the observation
    adds the fraction of it left, and running out ends it as "window_limit".

`OrbitalEnv(sim, mission, start=LandingFromOrbit(...))` is a practice id; the
factories are in `orbital_gym.registry`.
"""

from __future__ import annotations

import copy
import json
import math
import os
from dataclasses import dataclass, field
from importlib import resources
from typing import TYPE_CHECKING, Any

import numpy as np

from .kinematics import wrap_pi as _wrap_pi

if TYPE_CHECKING:
    from .env import OrbitalEnv
    from .missions.base import SiteMission

# the shipped start-state files (orbital_gym/data), written by orbital_gym_baselines.starts
SCHEMA_VERSION = "1"


def state_fields(env: Any) -> dict[str, tuple[Any, str]]:
    """The start-state file's key names (the old private env fields) -> where
    each lives now: (object, attribute)."""
    sim, v, m = env.sim, env.sim.vehicle, env.mission
    f: dict[str, tuple[Any, str]] = {
        "_rx": (v, "x"),
        "_ry": (v, "y"),
        "_vx": (v, "vx"),
        "_vy": (v, "vy"),
        "_theta": (v, "theta"),
        "_stage": (v, "stage"),
        "_fuel": (v, "fuel"),
        "_mass": (v, "mass"),
        "_dv_used": (v, "dv_used"),
        "_throttle_actual": (v, "throttle"),
        "_airborne": (v, "airborne"),
        "_contact": (v, "contact"),
        "_hold": (v, "hold"),
        "_contact_phi": (v, "contact_phi"),
        "_steps": (sim, "steps"),
        "_time": (sim, "time"),
        "_touchdown_limit": (sim, "touchdown_limit"),
        "_episode_return": (env, "episode_return"),
        "_terminal": (env, "termination"),
        "_site_angle": (m, "site_angle"),
        "_orbit_angle": (m.hold, "swept"),
        "_transfer": (m.hold, "done"),
        "_last_ang": (m.hold, "last_angle"),
        "_last_site_d": (m, "last_site_d"),
    }
    return f


def restore(env: Any, snap: dict[str, Any]) -> None:
    env.sim.event = None  # a start state is mid-flight: nothing has ended it
    for k, (o, a) in state_fields(env).items():
        if k in snap:
            setattr(o, a, copy.deepcopy(snap[k]))


@dataclass
class StartEntry:
    snap: dict[str, Any]
    ttl: int  # expert steps from this state to touchdown
    site: float  # site the expert was flying to
    mode: str  # expert mode at this state
    touch: float = 0.0  # body-frame bearing where that flight actually touched down
    act: object = None  # the expert's env-frame action at this state


@dataclass
class StartStates:
    entries: list[StartEntry] = field(default_factory=list)
    prefix_actions: list[Any] = field(default_factory=list)  # launch -> orbit entry
    prefix_return: float = 0.0  # native return of the prefix
    handoff: int = 0  # step index of orbit entry
    orbit_entry: dict[str, Any] | None = None  # snapshot at the handoff
    descent_len: int = 0  # longest deorbit->touchdown
    max_ttl: int = 0

    @classmethod
    def load(cls, name: str) -> StartStates:
        """The shipped start states `name` ("moon_v0", "moon_v1", "mars_v0": a file
        in orbital_gym/data), or the npz at that path. Read without pickle."""
        return _load(name)

    def by_ttl(self) -> tuple[dict[int, list[StartEntry]], np.ndarray[Any, Any]]:
        if not hasattr(self, "_by_ttl"):
            d: dict[int, list[StartEntry]] = {}
            for e in self.entries:
                d.setdefault(e.ttl, []).append(e)
            self._by_ttl = d
            self._ttls = np.array(sorted(d))
        return self._by_ttl, self._ttls


def _load(name: str) -> StartStates:
    path = (
        name
        if os.path.exists(name)
        else str(resources.files("orbital_gym") / "data" / f"{name}_starts.npz")
    )
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        assert meta["schema_version"] == SCHEMA_VERSION, meta
        keys = [str(k) for k in z["snap_keys"]]
        cols = {k: z["s" + k].tolist() for k in keys}  # python floats/ints/bools
        none_keys = [str(k) for k in z["none_keys"]]
        ttl, site, mode, touch, act = (
            z[k].tolist() for k in ("ttl", "site", "mode", "touch", "act")
        )
        entries = []
        for i in range(len(ttl)):
            snap = {k: cols[k][i] for k in keys}
            snap.update(dict.fromkeys(none_keys))
            snap["_trail"] = [(snap["_rx"], snap["_ry"])]
            entries.append(
                StartEntry(snap, ttl[i], site[i], mode[i], touch[i], np.array(act[i], np.float32))
            )
        return StartStates(
            entries=entries,
            prefix_actions=list(z["prefix_actions"]),
            prefix_return=float(z["prefix_return"]),
            handoff=int(z["handoff"]),
            orbit_entry=entries[int(z["orbit_entry"])].snap,
            descent_len=int(z["descent_len"]),
            max_ttl=int(z["max_ttl"]),
        )


def rel_speed(env: OrbitalEnv[SiteMission]) -> float:
    """Speed relative to the target body's surface frame (m/s)."""
    v, body = env.sim.vehicle, env.mission.target_body
    return body.relative_speed(v.x, v.y, v.vx, v.vy, env.sim.time)


class LandingFromOrbit:
    """The practice start: a bank state at a curriculum-capped time to
    touchdown (plus noise) and a site. `place` draws from one RNG in a fixed
    order (which bank entry, site, state noise); the goldens, the reference
    PPO rows and the TS port (web/src/practice.ts) depend on it.

    Knobs: `level` (0 = the last metres before touchdown, 1 = anywhere from
    parking-orbit entry), `site_noise` (how far the site is re-randomised from
    the expert's), `state_noise`, `nominal` (every episode starts at
    parking-orbit entry, no noise: the evaluation distribution), `window`
    (steps an episode may take from parking-orbit entry), `site_sigma_max`
    (rad, cap on the descent-start site offset), `coast_random_from` /
    `coast_random_ramp` (below level `from` a coast-phase start keeps the
    expert's own site, so the deorbit burn is a known number of steps away; the
    share with a uniformly re-randomised site, which must wait for its own burn
    window, ramps from 0 at `from` to 1 at `from + ramp`; the default 0 = always
    re-randomised, the original behaviour and RNG stream)."""

    def __init__(
        self,
        starts: StartStates,
        *,
        level: float = 1.0,
        site_noise: float = 1.0,
        state_noise: float = 1.0,
        nominal: bool = False,
        window: int,
        window_slack: int = 400,
        cap_mult: float = 1.0,
        site_sigma_max: float,
        coast_random_from: float = 0.0,
        coast_random_ramp: float = 0.0,
        seed: int | None = None,
    ) -> None:
        self.starts = starts
        self.level = float(level)
        self.window = window
        self.window_slack = window_slack
        self.cap_mult = cap_mult
        self.state_noise = state_noise
        self.site_noise = site_noise
        self.site_sigma_max = site_sigma_max
        self.nominal = nominal
        self.coast_random_from = coast_random_from
        self.coast_random_ramp = coast_random_ramp
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.cap = window  # this episode's window
        self.dv0 = 0.0
        self.start_ttl = 0
        self.start_in_orbit = False

    # -- curriculum ----------------------------------------------------------

    def set_level(self, level: float) -> None:
        self.level = float(min(1.0, max(0.0, level)))

    def _ttl_cap(self) -> int:
        """How far before touchdown an episode may start, at this level.
        0 -> 15 steps (final metres); 0.5 -> the powered descent up to the
        end of the retro burn; 0.5-0.65 -> the retro burn itself and the
        last ~40 s of coast before it (the commit decision, spread over
        three levels instead of one); 1 -> anywhere in the parking orbit."""
        lam = self.level
        d, T = self.starts.descent_len, self.starts.max_ttl
        d0, d1 = d - 30, d + 40
        if lam <= 0.5:
            ramp: float = (lam / 0.5) ** 1.5
            return round(15 + (d0 - 15) * ramp)
        if lam <= 0.65:
            return round(d0 + (d1 - d0) * (lam - 0.5) / 0.15)
        return round(d1 + (T - d1) * (lam - 0.65) / 0.35)

    def _sample_entry(self) -> StartEntry:
        by_ttl, ttls = self.starts.by_ttl()
        cap = self._ttl_cap()
        # half the episodes start in the newest 15% of the allowed range
        # (the states the level just opened; at 0.55 that is the retro-burn
        # commit, which a 40% band diluted to ~7% of episodes), the rest
        # anywhere below it (keeps the earlier skills rehearsed)
        if self.rng.random() < 0.5:
            t = self.rng.uniform(0.85 * cap, cap)
        else:
            t = self.rng.uniform(1, cap)
        idx = int(np.searchsorted(ttls, t))
        idx = min(max(idx, 0), len(ttls) - 1)
        cands = by_ttl[int(ttls[idx])]
        return cands[self.rng.integers(len(cands))]

    def _random_coast_site(self) -> bool:
        """Whether this coast-phase start gets a re-randomised site (see the class doc)."""
        if self.coast_random_from <= 0.0:
            return True  # no draw: the original RNG stream
        frac = (self.level - self.coast_random_from) / max(self.coast_random_ramp, 1e-9)
        return frac >= 1.0 or (frac > 0.0 and self.rng.random() < frac)

    def _place(self, u: OrbitalEnv[SiteMission]) -> None:
        """Restore a start state (plus noise) and choose the site."""
        if self.nominal:
            assert self.starts.orbit_entry is not None
            restore(u, self.starts.orbit_entry)
            site = self.rng.uniform(-math.pi, math.pi)
            self.start_ttl = self.starts.max_ttl
        else:
            e = self._sample_entry()
            restore(u, e.snap)
            self.start_ttl = e.ttl
            self.start_in_orbit = e.mode == "moon_orbit" and self._random_coast_site()
            lam = self.level
            if self.start_in_orbit:
                site = self.rng.uniform(-math.pi, math.pi)
            else:
                # off-nominal site: a diversion whose size grows with level
                sig = self.site_noise * min(self.site_sigma_max, 0.002 + 0.12 * lam)
                site = e.touch + self.rng.normal(0.0, sig)
            if self.state_noise > 0.0:
                self._perturb(u, lam)
        u.mission.site_angle = _wrap_pi(site)
        u.mission.last_site_d = u.mission.site_distance(u.sim)
        u.mission.hold.last_angle = math.atan2(u.sim.vehicle.y, u.sim.vehicle.x)
        u.episode_return = 0.0
        u.termination = None
        u.sim.debris = None
        u.trail = [(u.sim.vehicle.x, u.sim.vehicle.y)]
        u.refresh_state()

    def _perturb(self, u: OrbitalEnv[SiteMission], lam: float) -> None:
        body = u.mission.target_body
        mx, my = body.position(u.sim.time)
        px, py = u.sim.vehicle.x - mx, u.sim.vehicle.y - my
        d = math.hypot(px, py)
        malt = d - body.radius
        sv = self.state_noise * (0.5 + 15.0 * lam)  # m/s
        sp = self.state_noise * (0.02 * malt + 5.0 + 500.0 * lam)  # m
        u.sim.vehicle.vx += self.rng.normal(0.0, sv)
        u.sim.vehicle.vy += self.rng.normal(0.0, sv)
        # radial: keep clear of the ground; tangential: slide along the surface
        dr = self.rng.normal(0.0, 0.3 * sp)
        dt = self.rng.normal(0.0, sp)
        new_alt = max(20.0, malt + dr)
        ang = math.atan2(py, px) + dt / d
        r_new = body.radius + new_alt
        u.sim.vehicle.x = mx + r_new * math.cos(ang)
        u.sim.vehicle.y = my + r_new * math.sin(ang)
        u.sim.vehicle.theta += self.rng.normal(0.0, 0.05 + 0.2 * lam)
        # fuel: a little less or more than the expert had (never below 15%)
        s = u.sim.rocket.stages[u.sim.vehicle.stage]
        f = u.sim.vehicle.fuel * (1.0 + self.rng.normal(0.0, 0.1 * lam))
        f = min(s.prop_mass, max(0.15 * s.prop_mass, f))
        u.sim.vehicle.mass += f - u.sim.vehicle.fuel
        u.sim.vehicle.fuel = f

    # -- the env's hooks (`orbital_gym.env.Start`) -----------------------------

    def begin(
        self,
        u: OrbitalEnv[SiteMission],
        seed: int | None,
        options: dict[str, Any] | None,
        handover: bool,
    ) -> None:
        """Start an episode. `seed` reseeds the start's own RNG. Options:
        `site_angle` (rad) chooses the site; `handover` (the env skipped its
        reset) keeps the vehicle where it is -- the caller flew the mission's
        scripted prefix -- and starts the policy's window there."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if handover:
            self.start_ttl = self.starts.max_ttl
        else:
            self._place(u)
        if options and "site_angle" in options:
            u.mission.site_angle = float(options["site_angle"])
            u.refresh_state()
            u.mission.last_site_d = u.mission.site_distance(u.sim)
        self.t = 0
        # cap_mult * expert time-to-touchdown + slack; an orbit start with a
        # re-randomised site may need a full orbit (~1300 steps) of waiting
        # first, so it gets the whole window (v8 capped those at ttl+400 and
        # taught "a far site is a guaranteed timeout")
        self.cap = (
            self.window
            if (handover or self.nominal or self.start_in_orbit)
            else min(self.window, int(self.cap_mult * self.start_ttl) + self.window_slack)
        )
        self.dv0 = u.sim.vehicle.dv_used

    def tick(self) -> bool:
        """One env step taken; True when the window is used up."""
        self.t += 1
        return self.t >= self.cap

    def time_left(self) -> float:
        """The fraction of the window left (the observation's extra channel)."""
        return (self.cap - self.t) / max(1, self.window)

    def info(self, u: OrbitalEnv[SiteMission], info: dict[str, Any]) -> dict[str, Any]:
        name, term = u.mission.name, info["termination"]
        info["native_return"] = u.episode_return
        info["start_ttl"] = self.start_ttl
        info["level"] = self.level
        info["on_site"] = term == f"landed_{name}_site"
        info["success"] = bool(info["on_site"])
        info["soft"] = term in (f"landed_{name}", f"landed_{name}_site")
        info["site_distance"] = u.mission.site_distance(u.sim)
        info["miss_km"] = info["site_distance"] / 1000.0
        info["rel_speed"] = rel_speed(u)
        info["dv_spent"] = u.sim.vehicle.dv_used - self.dv0
        return info

    def load_entry(self, u: OrbitalEnv[SiteMission], entry: StartEntry) -> None:
        """Put the env at a bank state with its expert site (no noise): what
        behavior cloning pairs with the expert's action."""
        restore(u, entry.snap)
        u.mission.site_angle = entry.site
        u.refresh_state()
        self.start_ttl = entry.ttl
        self.t = 0
        self.cap = min(self.window, entry.ttl + self.window_slack)

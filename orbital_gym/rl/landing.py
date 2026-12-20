"""A powered landing as an RL task: from a low parking orbit around a body
on rails (the moon of ToMoon, the Mars-like target of ToMars) to a soft
touchdown on a randomly placed site.

Why this slice. The scripted orbit-first pilots fly launch, orbit, the
transfer and the capture into a parking orbit deterministically, and the
dynamics never depend on where the site is. Everything before parking-orbit
entry is therefore a fixed, site-independent prefix; everything after it --
choosing WHEN to deorbit and HOW to fly the powered descent so the touchdown
is soft and on the site -- is the part a policy has to learn. This module
poses exactly that, once per mission (`LandingTask`).

What this env changes relative to the raw mission env (none of it touches
the physics; observation, action and reward stay the mission's own, decision
0012; the training aids are wrappers in `rl/wrappers.py`):

  * Start states come from a bank of expert states (every step of the
    pilot's from-orbit segment, for many sites). A curriculum level in
    [0, 1] caps how far before touchdown an episode may begin, so training
    starts with "you are 50 m up, hovering over the site" and ends with
    "you are in orbit, the site is wherever". Expert states are reachable
    by construction; small state noise and site re-randomisation keep the
    policy from memorising the expert's exact tube.
  * The episode has a window (steps from the start state); the observation
    adds the fraction of it left, and running out ends it as "window_limit".

`MoonLandingEnv` / `MarsLandingEnv` fix the task; `MoonLandingFromOrbit` /
`MarsLandingFromOrbit` are the registered practice ids (decision 0012).
"""

from __future__ import annotations

import copy
import json
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from importlib import resources
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..kinematics import wrap_pi as _wrap_pi
from ..registry import to_mars, to_moon
from ..touchdown import TouchdownRules

SNAP_SKIP = ("_renderer",)
POST_CAPTURE = ("moon_orbit", "deorbit", "pdescend")
# the shipped start-state files (orbital_gym/data), see save_bank / load_bank
SCHEMA_VERSION = "1"
BANK_PATH = "moon_v0_starts.npz"
MARS_BANK_PATH = "mars_v0_starts.npz"
MOON_V1_BANK_PATH = "moon_v1_starts.npz"


def _fields(env: Any) -> dict[str, tuple[Any, str]]:
    """The start-state file's key names (the old private env fields) -> where
    each lives now: (object, attribute). Temporary: MIT-898 replaces the file
    format with `StartStates`."""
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


def snapshot(env: Any) -> dict:
    d = {k: copy.deepcopy(getattr(o, a)) for k, (o, a) in _fields(env).items()}
    d["_debris"] = None
    d["_target_theta"] = env.sim.vehicle.theta
    d["_substeps"] = env.sim.substeps
    d["_required_angle"] = env.mission.hold.required
    return d


def restore(env: Any, snap: dict) -> None:
    env.sim.event = None  # a start state is mid-flight: nothing has ended it
    for k, (o, a) in _fields(env).items():
        if k in snap:
            setattr(o, a, copy.deepcopy(snap[k]))


@dataclass
class BankEntry:
    snap: dict
    ttl: int  # expert steps from this state to touchdown
    site: float  # site the expert was flying to
    mode: str  # expert mode at this state
    touch: float = 0.0  # body-frame bearing where that flight actually touched down
    act: object = None  # the expert's env-frame action at this state


@dataclass
class StateBank:
    entries: list = field(default_factory=list)
    prefix_actions: list = field(default_factory=list)  # launch -> orbit entry
    prefix_return: float = 0.0  # native return of the prefix
    handoff: int = 0  # step index of orbit entry
    orbit_entry: dict | None = None  # snapshot at the handoff
    descent_len: int = 0  # longest deorbit->touchdown
    max_ttl: int = 0

    def by_ttl(self):
        if not hasattr(self, "_by_ttl"):
            d: dict[int, list] = {}
            for e in self.entries:
                d.setdefault(e.ttl, []).append(e)
            self._by_ttl = d
            self._ttls = np.array(sorted(d))
        return self._by_ttl, self._ttls


def save_bank(bank: StateBank, path: str, meta: dict[str, str]) -> None:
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
    np.savez_compressed(
        path,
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


def load_bank(name: str = BANK_PATH, task: LandingTask | None = None) -> StateBank:
    """The shipped start states `name` (a file in orbital_gym/data), or the
    npz at that path. `task` is accepted for the old signature and unused."""
    path = name if os.path.exists(name) else str(resources.files("orbital_gym") / "data" / name)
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
                BankEntry(snap, ttl[i], site[i], mode[i], touch[i], np.array(act[i], np.float32))
            )
        return StateBank(
            entries=entries,
            prefix_actions=list(z["prefix_actions"]),
            prefix_return=float(z["prefix_return"]),
            handoff=int(z["handoff"]),
            orbit_entry=entries[int(z["orbit_entry"])].snap,
            descent_len=int(z["descent_len"]),
            max_ttl=int(z["max_ttl"]),
        )


@dataclass(frozen=True)
class LandingTask:
    """One mission's landing leg: the env, the shipped start-state file, the
    outcome names and the reward scales of the body."""

    name: str
    make_env: Callable[
        ..., Any
    ]  # mission env factory (max_episode_steps, hover_control, render_mode)
    max_steps: int  # horizon of the expert flights
    bank_path: str  # start-state file name in orbital_gym/data
    on_site: str  # the mission's on-site termination
    soft: tuple[str, ...]  # every soft-touchdown termination
    site_sigma_max: float  # rad; cap on the descent-start site offset (see LandingEnv)
    window: int  # steps an episode may take from parking-orbit entry


MOON_TASK = LandingTask(
    name="moon",
    make_env=to_moon,
    max_steps=12_000,  # same horizon as the orbit-first expert flights
    bank_path=BANK_PATH,
    on_site="landed_moon_site",
    soft=("landed_moon", "landed_moon_site"),
    # 0.04 rad = 6.4 km = 0.8 site radii. The expert touches down 13-48 km
    # upstream of the ballistic impact point of its post-deorbit states; a
    # site placed at or beyond that point needs a stay-aloft manoeuvre the
    # real from-orbit task never requires (measured, v5: 0-9% on-site for
    # those vs 81-94% upstream)
    site_sigma_max=0.04,
    window=1_800,  # max ttl ~1,300 (one 60 km orbit + the descent) plus slack
)
# v1: the same task under the landing-legs rules (ToMoon-v1); its own bank,
# since the expert's flights end with the 5 s hold
MOON_V1_TASK = replace(
    MOON_TASK,
    name="moon-v1",
    make_env=lambda **kw: to_moon(touchdown=TouchdownRules(), **kw),
    bank_path=MOON_V1_BANK_PATH,
)
# The site-offset cap is 0.8 site radii (the Mars site is 20 km).
MARS_TASK = LandingTask(
    name="mars",
    make_env=to_mars,
    max_steps=20_000,  # the deorbit wait can be a whole 230 km orbit after a step-13.4k capture
    bank_path=MARS_BANK_PATH,
    on_site="landed_mars_site",
    soft=("landed_mars", "landed_mars_site"),
    site_sigma_max=0.047,
    window=5_200,  # max ttl 4,744 (one 230 km orbit + the descent) plus slack
)


class LandingEnv(gym.Env):
    """Parking orbit -> soft touchdown on a random site, for the mission in
    `TASK`. See module docstring."""

    TASK: ClassVar[LandingTask] = MOON_TASK

    metadata: ClassVar[dict[str, Any]] = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(
        self,
        bank: StateBank | str | None = None,
        level: float = 0.0,
        window: int | None = None,
        window_slack: int = 400,
        cap_mult: float = 1.0,
        state_noise: float = 1.0,
        site_noise: float = 1.0,
        site_sigma_max: float | None = None,
        nominal: bool = False,
        render_mode: str | None = None,
        seed: int | None = None,
    ):
        super().__init__()
        self.task = task = self.TASK
        if bank is None:
            bank = task.bank_path
        self.bank = load_bank(bank, task) if isinstance(bank, str) else bank
        self.level = float(level)
        self.window = task.window if window is None else window
        self.window_slack = window_slack
        self.cap_mult = cap_mult
        self.state_noise = state_noise
        self.site_noise = site_noise
        # cap on the descent-start site offset (rad), see the task's note
        self.site_sigma_max = task.site_sigma_max if site_sigma_max is None else site_sigma_max
        self.nominal = nominal  # eval mode: orbit-entry state, no noise
        self.render_mode = render_mode
        self.env = task.make_env(
            max_episode_steps=task.max_steps, hover_control=True, render_mode=render_mode
        )
        self.body = self.env.mission.target_body  # the landing target, on rails
        self._rng = np.random.default_rng(seed)
        self.action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)
        n = self.env.observation_space.shape[0] + 1  # the mission's observation + time left
        self.observation_space = spaces.Box(-20.0, 20.0, (n,), np.float32)
        self._t = 0
        self._cap = self.window
        self._dv0 = 0.0
        self.start_ttl = 0
        self._start_in_orbit = False

    # -- curriculum ----------------------------------------------------------

    def set_level(self, level: float) -> None:
        self.level = float(min(1.0, max(0.0, level)))

    def set_rule_slack(self, slack: float) -> None:
        """Loosen the task's touchdown limits by `slack` m/s (vertical and
        horizontal) for training: a rule curriculum. No-op for a task
        without landing legs. The task's own rules are `TASK`'s env's."""
        base = self.task.make_env().sim.touchdown
        if base is None:
            return
        self.env.sim.touchdown = replace(
            base,
            max_vertical=base.max_vertical + slack,
            max_horizontal=base.max_horizontal + slack,
        )

    def _ttl_cap(self) -> int:
        """How far before touchdown an episode may start, at this level.
        0 -> 15 steps (final metres); 0.5 -> the powered descent up to the
        end of the retro burn; 0.5-0.65 -> the retro burn itself and the
        last ~40 s of coast before it (the commit decision, spread over
        three levels instead of one); 1 -> anywhere in the parking orbit."""
        lam = self.level
        d, T = self.bank.descent_len, self.bank.max_ttl
        d0, d1 = d - 30, d + 40
        if lam <= 0.5:
            return round(15 + (d0 - 15) * (lam / 0.5) ** 1.5)
        if lam <= 0.65:
            return round(d0 + (d1 - d0) * (lam - 0.5) / 0.15)
        return round(d1 + (T - d1) * (lam - 0.65) / 0.35)

    def _sample_entry(self) -> BankEntry:
        by_ttl, ttls = self.bank.by_ttl()
        cap = self._ttl_cap()
        # half the episodes start in the newest 15% of the allowed range
        # (the states the level just opened; at 0.55 that is the retro-burn
        # commit, which a 40% band diluted to ~7% of episodes), the rest
        # anywhere below it (keeps the earlier skills rehearsed)
        if self._rng.random() < 0.5:
            t = self._rng.uniform(0.85 * cap, cap)
        else:
            t = self._rng.uniform(1, cap)
        idx = int(np.searchsorted(ttls, t))
        idx = min(max(idx, 0), len(ttls) - 1)
        cands = by_ttl[int(ttls[idx])]
        return cands[self._rng.integers(len(cands))]

    def _place(self) -> None:
        """Restore a start state (plus noise) and choose the site."""
        u = self.env
        if self.nominal:
            restore(u, self.bank.orbit_entry)
            site = self._rng.uniform(-math.pi, math.pi)
            self.start_ttl = self.bank.max_ttl
        else:
            e = self._sample_entry()
            restore(u, e.snap)
            self.start_ttl = e.ttl
            self._start_in_orbit = e.mode == "moon_orbit"
            lam = self.level
            if e.mode == "moon_orbit":
                site = self._rng.uniform(-math.pi, math.pi)
            else:
                # off-nominal site: a diversion whose size grows with level
                sig = self.site_noise * min(self.site_sigma_max, 0.002 + 0.12 * lam)
                site = e.touch + self._rng.normal(0.0, sig)
            if self.state_noise > 0.0:
                self._perturb(lam)
        u.mission.site_angle = _wrap_pi(site)
        u.mission.last_site_d = u.mission.site_distance(u.sim)
        u.mission.hold.last_angle = math.atan2(u.sim.vehicle.y, u.sim.vehicle.x)
        u.episode_return = 0.0
        u.termination = None
        u.sim.debris = None
        u.trail = [(u.sim.vehicle.x, u.sim.vehicle.y)]
        u.refresh_state()

    def _perturb(self, lam: float) -> None:
        u = self.env
        mx, my = self.body.position(u.sim.time)
        px, py = u.sim.vehicle.x - mx, u.sim.vehicle.y - my
        d = math.hypot(px, py)
        malt = d - self.body.radius
        sv = self.state_noise * (0.5 + 15.0 * lam)  # m/s
        sp = self.state_noise * (0.02 * malt + 5.0 + 500.0 * lam)  # m
        u.sim.vehicle.vx += self._rng.normal(0.0, sv)
        u.sim.vehicle.vy += self._rng.normal(0.0, sv)
        # radial: keep clear of the ground; tangential: slide along the surface
        dr = self._rng.normal(0.0, 0.3 * sp)
        dt = self._rng.normal(0.0, sp)
        new_alt = max(20.0, malt + dr)
        ang = math.atan2(py, px) + dt / d
        r_new = self.body.radius + new_alt
        u.sim.vehicle.x = mx + r_new * math.cos(ang)
        u.sim.vehicle.y = my + r_new * math.sin(ang)
        u.sim.vehicle.theta += self._rng.normal(0.0, 0.05 + 0.2 * lam)
        # fuel: a little less or more than the expert had (never below 15%)
        s = u.sim.rocket.stages[u.sim.vehicle.stage]
        f = u.sim.vehicle.fuel * (1.0 + self._rng.normal(0.0, 0.1 * lam))
        f = min(s.prop_mass, max(0.15 * s.prop_mass, f))
        u.sim.vehicle.mass += f - u.sim.vehicle.fuel
        u.sim.vehicle.fuel = f

    # -- gym API ---------------------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Start an episode. Options: `site_angle` (rad) chooses the site;
        `handover` keeps the vehicle where it is (the caller flew the mission's
        scripted prefix on `self.env`) and starts the policy's window there."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        u = self.env
        handover = bool(options and options.get("handover"))
        if handover:
            self.start_ttl = self.bank.max_ttl
        else:
            self._place()
        if options and "site_angle" in options:
            u.mission.site_angle = float(options["site_angle"])
            u.refresh_state()
            u.mission.last_site_d = u.mission.site_distance(u.sim)
        self._t = 0
        # cap_mult * expert time-to-touchdown + slack; an orbit start with a
        # re-randomised site may need a full orbit (~1300 steps) of waiting
        # first, so it gets the whole window (v8 capped those at ttl+400 and
        # taught "a far site is a guaranteed timeout")
        self._cap = (
            self.window
            if (handover or self.nominal or self._start_in_orbit)
            else min(self.window, int(self.cap_mult * self.start_ttl) + self.window_slack)
        )
        self._dv0 = u.sim.vehicle.dv_used
        return self.observe(), self._info(u.info())

    def load_entry(self, entry: BankEntry) -> np.ndarray:
        """Put the env at a bank state with its expert site (no noise) and
        return the observation there: what behavior cloning pairs with the
        expert's action."""
        u = self.env
        restore(u, entry.snap)
        u.mission.site_angle = entry.site
        u.refresh_state()
        self.start_ttl = entry.ttl
        self._t = 0
        self._cap = min(self.window, entry.ttl + self.window_slack)
        return self.observe()

    def rel_speed(self) -> float:
        """Speed relative to the target body's surface frame (m/s)."""
        u = self.env
        return self.body.relative_speed(
            u.sim.vehicle.x, u.sim.vehicle.y, u.sim.vehicle.vx, u.sim.vehicle.vy, u.sim.time
        )

    def step(self, action):
        """The native step: the mission's own action, reward and termination,
        plus this practice episode's window limit."""
        u = self.env
        _, reward, terminated, truncated, info = u.step(action)
        self._t += 1
        if not terminated and not truncated and self._t >= self._cap:
            truncated = True
            info = dict(info)
            info["termination"] = "window_limit"
        return self.observe(), float(reward), terminated, truncated, self._info(info)

    def observe(self) -> np.ndarray:
        """The native observation: the mission's plus the fraction of the window left."""
        left = (self._cap - self._t) / max(1, self.window)
        return np.concatenate([self.env.observation(), np.array([left], np.float32)])

    def _info(self, info: dict) -> dict:
        info = dict(info)
        info["native_return"] = self.env.episode_return
        info["start_ttl"] = self.start_ttl
        info["level"] = self.level
        info["on_site"] = info["termination"] == self.task.on_site
        info["success"] = bool(info["on_site"])
        info["soft"] = info["termination"] in self.task.soft
        info["site_distance"] = self.env.mission.site_distance(self.env.sim)
        info["miss_km"] = info["site_distance"] / 1000.0
        info["rel_speed"] = self.rel_speed()
        info["dv_spent"] = self.env.sim.vehicle.dv_used - self._dv0
        return info

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()


class MoonLandingEnv(LandingEnv):
    """The moon mission's landing leg (ToMoon, 60 km parking orbit)."""

    TASK = MOON_TASK


class MoonV1LandingEnv(LandingEnv):
    """The moon landing leg under the v1 rules (legs, contact limits, hold)."""

    TASK = MOON_V1_TASK


class MarsLandingEnv(LandingEnv):
    """The Mars mission's landing leg (ToMars, 150 km parking orbit, a thin
    atmosphere on the way down)."""

    TASK = MARS_TASK


class FromOrbit(LandingEnv):
    """A registered practice id: the native landing task (decision 0012). The
    observation is the mission's own plus the time left in the window, the
    action the mission's own (hover-relative exponential throttle, direction
    in the planet-local frame), the reward the mission's own; the training
    aids are wrappers (`rl.wrappers`, `reference_recipe`). The knobs are the
    practice ones: `level` (0 = the last metres before touchdown, 1 = anywhere
    from parking-orbit entry), `site_noise` (how far the site is
    re-randomised from the expert's) and `nominal` (every episode starts at
    parking-orbit entry, no noise: the evaluation distribution). The expert
    state bank is loaded from shipped data (`orbital_gym/data`, made by
    scripts/build_start_states.py)."""

    def __init__(
        self,
        level: float = 1.0,
        site_noise: float = 1.0,
        nominal: bool = False,
        render_mode: str | None = None,
        seed: int | None = None,
        bank: StateBank | str | None = None,
    ):
        super().__init__(
            bank,
            level=level,
            site_noise=site_noise,
            nominal=nominal,
            render_mode=render_mode,
            seed=seed,
        )


class MoonLandingFromOrbit(FromOrbit):
    """`MoonLandingFromOrbit-v0`."""

    TASK = MOON_TASK


class MarsLandingFromOrbit(FromOrbit):
    """`MarsLandingFromOrbit-v0`."""

    TASK = MARS_TASK


class MoonLandingFromOrbitV1(FromOrbit):
    """`MoonLandingFromOrbit-v1`."""

    TASK = MOON_V1_TASK


# the trainable tasks by name (TrainConfig.task, fly_moon_policy --task)
LANDING_ENVS: dict[str, type[LandingEnv]] = {
    "moon": MoonLandingEnv,
    "moon-v1": MoonV1LandingEnv,
    "mars": MarsLandingEnv,
}

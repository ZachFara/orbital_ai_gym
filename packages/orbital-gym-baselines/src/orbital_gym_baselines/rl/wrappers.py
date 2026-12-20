"""The training aids of the landing task, as optional wrappers (decision 0012).

A practice id (`orbital_gym/MoonLandingFromOrbit-v0`, ...) is the native task: the
mission's observation (plus the time left in the window), the mission's
action and the mission's reward. What made the reference result
(`ppo-zem-v15`, EXPERIMENTS.md) learnable is here, one wrapper each:

  * `ShapedLandingReward`: potential-based shaping on site distance,
    body-relative speed and the predicted miss, plus a terminal outcome term;
  * `GuidanceChannels`: the eight zero-effort guidance instruments appended
    to the observation;
  * `LanderActionFrame`: the policy's action in the body-local frame
    (throttle channel mapped to the env's hover-relative one, thrust direction
    as (up, east) relative to the body).

`reference_recipe(env)` composes the three with the reference configuration
and reproduces v15's observations, actions and rewards exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from orbital_gym.env import OrbitalEnv
from orbital_gym.guidance import Guidance
from orbital_gym.kinematics import TWO_PI, elements
from orbital_gym.missions.base import SiteMission
from orbital_gym.starts import LandingFromOrbit, StartEntry, rel_speed

from ..autopilots import MarsAutopilot, MoonAutopilot

LANDING_PILOTS: dict[str, type[MoonAutopilot]] = {"moon": MoonAutopilot, "mars": MarsAutopilot}


def _site_angle(env: OrbitalEnv[SiteMission]) -> float:
    angle = env.mission.site_angle
    assert angle is not None  # set by the mission's reset
    return angle


@dataclass
class RewardConfig:
    w_dist: float = 2.0  # potential weight on site distance
    d_scale: float = 400_000.0  # m; ~orbit-to-far-side distance
    w_speed: float = 1.0  # potential weight on moon-relative speed
    v_scale: float = 1_100.0  # m/s; ~parking-orbit speed
    w_miss: float = 0.0  # potential weight on the predicted (zero-effort) miss
    miss_scale: float = 20_000.0  # m; the site-distance potential is dominated by
    # altitude during a descent, so lateral error gets
    # almost no gradient without this term (v4: policy
    # used a prior on the site's usual place instead
    # of reading the gauge)
    miss_cap: float = 500_000.0  # m; the value used while the coasting path does not
    # reach the surface (periapsis-based "miss" is +-450 km
    # garbage in a near-circular orbit; a constant there
    # makes the first retro impulses reward-neutral, not a dip)
    on_site: float = 10.0  # soft touchdown within the site radius
    soft_base: float = 1.0  # soft touchdown anywhere...
    soft_near: float = 4.0  # ...plus this * exp(-miss / soft_scale)
    soft_scale: float = 20_000.0
    crash_min: float = 4.0  # crash penalty at zero impact speed
    crash_max: float = 10.0  # crash penalty at >= crash_v_ref
    crash_v_ref: float = 300.0
    fail: float = 10.0  # escape / window limit / time limit
    fuel: float = 0.0  # per m/s of delta-v spent
    hover_alt: float = 500.0  # m; below this altitude every step costs...
    hover_cost: float = 0.0  # ...this much (gamma 0.9995 makes dithering at the
    # surface nearly free: v9's mean policy hovered at
    # 2-5 m for 30-150 s shaving a miss already inside
    # the site radius, and drifted off-site doing it)


# the reward of the reference result (run ppo-zem-v15, EXPERIMENTS.md); the
# reference recipe and the trainer's defaults both read it
REFERENCE_REWARD = RewardConfig(w_miss=2.0, fuel=0.0005, hover_cost=0.02, hover_alt=500.0)
REFERENCE_GAMMA = 0.9995

# The reward scales follow the body: d_scale 2.5 radii (orbit to the far
# side), v_scale the parking-orbit speed (934 m/s at 150 km), miss_scale and
# soft_scale 2.5 site radii (the Mars site is 20 km), miss_cap ~3.7 radii.
REWARD_SCALES: dict[str, dict[str, float]] = {
    "mars": dict(
        d_scale=850_000.0,
        v_scale=934.0,
        miss_scale=50_000.0,
        miss_cap=1_250_000.0,
        soft_scale=50_000.0,
    ),
}


def reference_reward(body: str) -> RewardConfig:
    """The reference reward with the scales of the target body ("moon", "mars")."""
    return replace(REFERENCE_REWARD, **REWARD_SCALES.get(body, {}))


def default_reward(body: str) -> RewardConfig:
    """Plain `RewardConfig()` with the scales of the target body."""
    return replace(RewardConfig(), **REWARD_SCALES.get(body, {}))


def practice_env(env: gym.Env[Any, Any]) -> OrbitalEnv[SiteMission]:
    """The practice env (an `OrbitalEnv` with a `LandingFromOrbit` start) under any wrappers."""
    u = env.unwrapped
    if not (isinstance(u, OrbitalEnv) and isinstance(u.start, LandingFromOrbit)):
        raise TypeError(f"the landing wrappers need a practice env, got {type(u).__name__}")
    return u


def landing_start(env: gym.Env[Any, Any]) -> LandingFromOrbit:
    """The practice env's start strategy under any wrappers."""
    start = practice_env(env).start
    assert isinstance(start, LandingFromOrbit)
    return start


class ShapedLandingReward(gym.Wrapper[Any, Any, Any, Any]):
    """Replaces the native reward with potential-based shaping toward the site
    plus a terminal outcome term. The native reward moves to
    `info["native_reward"]`."""

    def __init__(self, env: gym.Env[Any, Any], reward: RewardConfig | None = None) -> None:
        super().__init__(env)
        self.u = practice_env(env)
        self.rc = reward if reward is not None else reference_reward(self.u.mission.name)
        self._phi = 0.0

    def _guidance(self) -> Guidance:
        """The zero-effort landing instruments for the current state (one
        object serves both the observation channels and the potential)."""
        u = self.u
        return Guidance.from_state(u.mission.target_body, u.state, _site_angle(u))

    def _potential(self) -> float:
        u, rc = self.u, self.rc
        v = rel_speed(u)
        phi: float = (
            -rc.w_dist * u.mission.site_distance(u.sim) / rc.d_scale - rc.w_speed * v / rc.v_scale
        )
        # asinh-shaped miss term; in orbit it is the stop-and-drop virtual
        # miss, which gives a continuous timing gradient while coasting toward
        # the right phase (v7-v10 held it constant there and the timing had to
        # come from the terminal reward alone, hundreds of steps away)
        return phi + self._guidance().miss_potential(rc.w_miss, rc.miss_scale)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        self._phi = self._potential()
        return obs, info

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        u, rc = self.u, self.rc
        body, name = u.mission.target_body, u.mission.name
        dv_before = u.sim.vehicle.dv_used
        obs, native, terminated, truncated, info = self.env.step(action)
        term = info["termination"]
        done = terminated or truncated
        phi_new = 0.0 if done else self._potential()
        # difference form, not gamma*phi' - phi: with a negative potential the
        # discounted form pays (1-gamma)*|phi| per step just for staying alive
        # (measured: +15 of the expert's 24 shaped return was loitering credit)
        reward = phi_new - self._phi
        self._phi = phi_new
        reward -= rc.fuel * (u.sim.vehicle.dv_used - dv_before)
        if (
            rc.hover_cost > 0.0
            and not done
            and not u.sim.vehicle.contact  # sitting on the legs is not hovering
            and body.altitude(u.sim.vehicle.x, u.sim.vehicle.y, u.sim.time) < rc.hover_alt
        ):
            reward -= rc.hover_cost
        miss = u.mission.site_distance(u.sim)
        if term == f"landed_{name}_site":
            reward += rc.on_site
        elif term == f"landed_{name}":
            reward += rc.soft_base + rc.soft_near * math.exp(-miss / rc.soft_scale)
        elif term == "crashed":
            f = min(1.0, rel_speed(u) / rc.crash_v_ref)
            reward -= rc.crash_min + (rc.crash_max - rc.crash_min) * f
        elif done:
            reward -= rc.fail
        info = dict(info)
        info["native_reward"] = native
        return obs, float(reward), terminated, truncated, info


class GuidanceChannels(gym.ObservationWrapper[Any, Any, Any]):
    """Appends the eight zero-effort guidance channels (`Guidance.channels`)
    to the observation.

    `phase_pilot` (a pilot class, `LANDING_PILOTS[body]`) adds `N_PHASE` more: when the
    expert would burn to deorbit for the current site, read from the pilot's
    own trigger (`deorbit_phase_error`). Coast starts re-randomise the site, so
    nothing else in the observation says when the burn window opens."""

    N_PHASE = 4
    PHASE_T_SCALE = 3600.0  # s; ~one orbit (Mars parking orbit: 3.3 ks)
    PHASE_MAX_ECC = 0.2  # the parking orbit's own (< 0.08) with margin

    def __init__(
        self, env: gym.Env[Any, Any], phase_pilot: type[MoonAutopilot] | None = None
    ) -> None:
        super().__init__(env)
        self.u = practice_env(env)
        self.phase_pilot = phase_pilot
        n = int(env.observation_space.shape[0]) + Guidance.N_CHANNELS  # type: ignore[index]
        n += self.N_PHASE if phase_pilot is not None else 0
        self.observation_space = spaces.Box(-20.0, 20.0, (n,), np.float32)

    def phase_channels(self, g: Guidance) -> np.ndarray[Any, Any]:
        """[phase error / pi, time to the burn window / 3600 s, window passed
        this orbit, coasting in the parking orbit]; all zero once the craft is
        burning or descending (periapsis below the surface) or not in orbit.
        The phase error is the pilot's: 0 at the burn point, burning while in
        (-DEORBIT_WINDOW, 0]; the time is 0 inside the window, else until it
        next opens (the craft gains on the site at `rate`)."""
        pilot = self.phase_pilot
        assert pilot is not None
        body = g.body
        peri, _apo, energy, ecc = elements(body.mu, body.radius, g.px, g.py, g.wx, g.wy)
        if not g.in_soi or peri <= 0.0 or ecc >= self.PHASE_MAX_ECC:
            return np.zeros(self.N_PHASE)
        h = g.px * g.wy - g.py * g.wx
        sgn = 1.0 if h >= 0.0 else -1.0
        err = pilot.deorbit_phase_error(body, (g.px, g.py), sgn, g.t, g.site_angle)
        passed = err <= -pilot.DEORBIT_WINDOW
        # err falls at the craft's mean motion less the site's (the body's) rate;
        # the mean, not the instantaneous, rate: the orbit is a little eccentric
        n = math.sqrt(body.mu / (-0.5 * body.mu / energy) ** 3)
        rate = n - sgn * g.rotation_rate
        wait = 0.0  # in the window
        if passed or err > 0.0:
            wait = (err + TWO_PI if passed else err) / max(rate, 1e-6)
        t = min(wait / self.PHASE_T_SCALE, 2.0)
        return np.array([err / math.pi, t, float(passed), 1.0])

    def observation(self, observation: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        u = self.u
        guidance = Guidance.from_state(u.mission.target_body, u.state, _site_angle(u))
        parts = [observation, guidance.channels()]
        if self.phase_pilot is not None:
            parts.append(self.phase_channels(guidance))
        return np.concatenate(parts).astype(observation.dtype, copy=False)


class LanderActionFrame(gym.ActionWrapper[Any, Any, Any]):
    """The action in the body-local frame: (throttle, up, east) relative to
    the target body, instead of the env's (throttle, radial, tangential) in
    the planet-local frame, which rotates with the rocket around the body -- a
    pure coordinate nuisance for the network.

    `throttle_map`: "exp" passes the throttle channel straight through (the
    env's throttle = hover * exp(3 a0): a 0.33 action noise is +-1 g of random
    vertical acceleration per second, which made stochastic landings crash and
    the mean policy hover-dither, ppo-curriculum-v2). "lin" maps a0 <= 0
    linearly from engine-off to hover and a0 > 0 quadratically from hover to
    full thrust, so the same noise near hover is a fraction of a g while full
    thrust stays reachable."""

    def __init__(self, env: gym.Env[Any, Any], throttle_map: str = "exp") -> None:
        super().__init__(env)
        if throttle_map not in ("exp", "lin"):
            raise ValueError(f"throttle_map must be 'exp' or 'lin', not {throttle_map!r}")
        self.u = practice_env(env)
        self.throttle_map = throttle_map

    def _body_frame(self) -> tuple[tuple[float, float], tuple[float, float]]:
        u = self.u
        mx, my = u.mission.target_body.position(u.sim.time)
        px, py = u.sim.vehicle.x - mx, u.sim.vehicle.y - my
        d = max(1.0, math.hypot(px, py))
        ux, uy = px / d, py / d
        return (ux, uy), (uy, -ux)  # up, east (matches the obs convention)

    def _throttle_a0(self, a0: float) -> float:
        """Policy throttle channel -> the env's hover-relative a0."""
        if self.throttle_map == "exp":
            return float(a0)
        u = self.u
        hover = max(1e-4, u.sim.hover_throttle())
        t = hover * (1.0 + a0) if a0 <= 0.0 else hover + (1.0 - hover) * a0 * a0
        if t < 0.02 * hover:
            return -1.0  # engine-off deadzone
        return float(np.clip(math.log(t / hover) / u.HOVER_K, -1.0, 1.0))

    def action(self, action: Any) -> np.ndarray[Any, Any]:
        a = np.asarray(action, dtype=np.float64).flatten()
        a[0] = self._throttle_a0(float(np.clip(a[0], -1.0, 1.0)))
        up, east = self._body_frame()
        wx = a[1] * up[0] + a[2] * east[0]
        wy = a[1] * up[1] + a[2] * east[1]
        sim = self.u.sim
        pu, pe = sim.local_frame()[0:2], sim.local_frame()[2:4]
        return np.array([a[0], wx * pu[0] + wy * pu[1], wx * pe[0] + wy * pe[1]], dtype=np.float32)

    def expert_action(self, entry: StartEntry) -> np.ndarray[Any, Any]:
        """The expert's action at a bank state, expressed in THIS frame (and
        throttle map). The env must currently hold that state (call right
        after `LandingFromOrbit.load_entry`)."""
        a = np.asarray(entry.act, dtype=np.float64)
        u = self.u
        hover = max(1e-4, u.sim.hover_throttle())
        thr = 0.0 if a[0] <= -0.98 else min(1.0, hover * math.exp(a[0] * u.HOVER_K))
        if self.throttle_map == "exp":
            a0 = a[0]
        elif thr <= hover:
            a0 = thr / hover - 1.0
        else:
            a0 = math.sqrt((thr - hover) / max(1e-6, 1.0 - hover))
        pu_x, pu_y, pe_x, pe_y = u.sim.local_frame()
        wx, wy = a[1] * pu_x + a[2] * pe_x, a[1] * pu_y + a[2] * pe_y
        up, east = self._body_frame()
        return np.array(
            [np.clip(a0, -1, 1), wx * up[0] + wy * up[1], wx * east[0] + wy * east[1]],
            dtype=np.float32,
        )


class PracticeControls(gym.Wrapper[Any, Any, Any, Any]):
    """The trainer's curriculum knobs on a practice env (reached through
    `env_method`): the start's `level` and a rule slack."""

    def __init__(self, env: gym.Env[Any, Any]) -> None:
        super().__init__(env)
        self.u = practice_env(env)
        self._rules = self.u.sim.touchdown  # the task's own landing rules

    def set_level(self, level: float) -> None:
        landing_start(self).set_level(level)

    def set_rule_slack(self, slack: float) -> None:
        """Loosen the touchdown limits by `slack` m/s (vertical and horizontal) for
        training: a rule curriculum. No-op for a task without landing legs."""
        if self._rules is not None:
            self.u.sim.touchdown = replace(
                self._rules,
                max_vertical=self._rules.max_vertical + slack,
                max_horizontal=self._rules.max_horizontal + slack,
            )


def reference_recipe(
    env: gym.Env[Any, Any],
    *,
    reward: RewardConfig | None = None,
    throttle_map: str = "exp",
    extra_obs: bool = True,
    phase_pilot: type[MoonAutopilot] | None = None,
) -> gym.Env[Any, Any]:
    """The training aids of the reference result (ppo-zem-v15) around a
    practice env, in the order that reproduces its observations, actions and
    rewards exactly. The keywords are the research knobs the trainer exposes;
    their defaults are the reference."""
    env = ShapedLandingReward(env, reward)
    if extra_obs:
        env = GuidanceChannels(env, phase_pilot)
    return LanderActionFrame(env, throttle_map)


def current_obs(env: gym.Env[Any, Any]) -> np.ndarray[Any, Any]:
    """The observation of a (wrapped) practice env as it stands, without
    stepping: the native one through every observation wrapper."""
    chain: list[gym.Env[Any, Any]] = []
    e = env
    while isinstance(e, gym.Wrapper):
        chain.append(e)
        e = e.env
    obs: np.ndarray[Any, Any] = practice_env(env).observation()
    for w in reversed(chain):
        if isinstance(w, gym.ObservationWrapper):
            obs = w.observation(obs)
    return obs

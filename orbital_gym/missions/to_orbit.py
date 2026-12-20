"""TwoStageToOrbit: a 2D two-stage-rocket-to-orbit Gymnasium environment.

The world is a planet-centered 2D plane. You launch from the surface at
position (0, R) with the rocket pointing straight up. Below the atmosphere
cutoff the reward is altitude gained; above it the reward is time spent up
there. Since fuel is finite, the only way to keep collecting the duration
reward is to be moving sideways fast enough to orbit -- the reward function
teaches the gravity turn by itself.

Action space (Box, [-1, 1]), with attitude_control=True (the default):
    a[0]     throttle command, mapped to [0, 1] -- OR, with hover_control=True,
             a hover-relative command: throttle = hover * exp(a[0] * HOVER_K),
             so a[0]=0 is exactly the throttle that cancels local gravity (a
             free hover) and a[0] is symmetric decelerate/descend about it.

             This matters on the high-thrust upper stage: hover throttle is
             ~0.11 there (thrust-to-weight ~9), so with raw throttle the entire
             soft landing lives in a razor-thin band and any action noise is a
             crash. Centering the action on hover puts the safe touchdown at a
             fixed, learnable a[0]=0 regardless of thrust-to-weight, which is
             what makes the knife-edge landing learnable at all.
    a[1:3]   desired thrust DIRECTION in the local frame (radial, tangential);
             the env slews the attitude toward it at up to max_turn_rate. A
             near-zero vector holds the current attitude.
    a[3]     (only when auto_stage=False) fire staging when > 0

Commanding a direction rather than a turn rate matters more than it looks.
With a rate command the attitude is an open-loop integrator: a small, steady
error accumulates until the thrust vector is badly misaligned, which turns a
retro burn into an escape burn. A cloned or half-trained policy could hold a
0.010-MSE fit to the expert and still fly the rocket away from the moon. As a
direction, attitude is a set-point the env closes the loop on, so the same
action error stays a small pointing error instead of compounding.

Legacy rate control (attitude_control=False) keeps the old two-channel layout:
    a[1]  attitude turn-rate command, mapped to [-max_turn_rate, +max_turn_rate]

Observation (Box(9,), float32), all normalized:
    0  altitude / space_altitude
    1  radial (vertical) velocity / v_ref
    2  tangential (horizontal) velocity / v_ref, positive = "east" (+x at pad)
    3  sin(pitch)   pitch = attitude angle above the local horizon
    4  cos(pitch)
    5  propellant fraction remaining in the current stage
    6  current stage index / (num_stages - 1)
    7  current mass / launch mass
    8  fraction of the episode time limit elapsed

where v_ref is the circular orbital velocity just above the atmosphere.

Reward:
    climb  potential-based: climb_reward * d(min(alt, cutoff)) / cutoff.
           Sums to exactly `climb_reward` for reaching the cutoff, refunds on
           the way back down, so it cannot be farmed by hopping.
    space  space_rate per second while altitude > cutoff.
    orbit  orbit_rate per second while in a stable orbit (periapsis above the
           cutoff), scaled by circularity: max(0, 1 - ecc / orbit_ecc_scale).
           Without this term a barely-bound ellipse flung out to a huge
           apoapsis collects the space reward exactly as well as a tidy
           circular orbit; with it, circularizing roughly doubles the pay.
    turn   -turn_penalty per second, scaled by |turn command|. A whisper of
           control cost, applied in step() for every mission, so policies
           don't tumble end over end whenever attitude doesn't matter.
    crash  -crash_penalty on impact above crash_speed.

Termination: crash, gentle landing after flight, guaranteed escape
(hyperbolic trajectory above the atmosphere with no propellant left -- this
closes the "burn straight up and cruise to infinity" exploit), and optionally
stable orbit (periapsis above the atmosphere) with a bonus equal to the
duration-plus-orbit reward the agent would have collected by coasting to the
time limit at its current circularity.
Truncation at max_episode_steps (handled internally).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..bodies import CelestialBody, CircularRails
from ..kinematics import TWO_PI as TWO_PI
from ..kinematics import elements as _elements
from ..kinematics import wrap_pi as _wrap_pi
from ..presets import PLANETS, ROCKETS, Planet, Rocket
from ..simulation import Simulation
from ..state import FlightState
from ..touchdown import TouchdownRules

__all__ = ["TWO_PI", "TwoStageToOrbitEnv", "_elements", "_wrap_pi"]


class _Fwd:
    """An env attribute that lives on the Simulation. Keeps the old private
    names (`_rx`, `_fuel`, ...) working for the missions and tools that still
    read them; MIT-897 moves those readers to `env.sim` and `env.state`."""

    def __init__(self, *path: str) -> None:
        self.path = path

    def _owner(self, env: Any) -> Any:
        obj = env.sim
        for name in self.path[:-1]:
            obj = getattr(obj, name)
        return obj

    def __get__(self, env: Any, _owner_type: Any = None) -> Any:
        if env is None:
            return self
        return getattr(self._owner(env), self.path[-1])

    def __set__(self, env: Any, value: Any) -> None:
        setattr(self._owner(env), self.path[-1], value)


class TwoStageToOrbitEnv(gym.Env):  # type: ignore[type-arg,unused-ignore]
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}  # noqa: RUF012
    # the terminations that count as the mission accomplished (info["success"])
    SUCCESS: ClassVar[tuple[str, ...]] = ("orbit",)
    OBS_SIZE = 9  # subclasses that append observations override this
    HOVER_K = 3.0  # hover_control action gain: a[0]=+-1 is exp(+-3) ~ 20x/0.05x hover
    _site_angle: float | None = None
    state: FlightState

    # static configuration and state, owned by the Simulation
    planet = _Fwd("planet")
    rocket = _Fwd("rocket")
    bodies = _Fwd("bodies")
    planet_soi = _Fwd("planet_soi")
    touchdown = _Fwd("touchdown")
    auto_stage = _Fwd("auto_stage")
    step_duration = _Fwd("step_duration")
    physics_dt = _Fwd("physics_dt")
    crash_speed = _Fwd("crash_speed")
    _substeps = _Fwd("substeps")
    _rx = _Fwd("vehicle", "x")
    _ry = _Fwd("vehicle", "y")
    _vx = _Fwd("vehicle", "vx")
    _vy = _Fwd("vehicle", "vy")
    _theta = _Fwd("vehicle", "theta")
    _stage = _Fwd("vehicle", "stage")
    _fuel = _Fwd("vehicle", "fuel")
    _mass = _Fwd("vehicle", "mass")
    _dv_used = _Fwd("vehicle", "dv_used")
    _throttle_actual = _Fwd("vehicle", "throttle")
    _airborne = _Fwd("vehicle", "airborne")
    _contact = _Fwd("vehicle", "contact")
    _contact_phi = _Fwd("vehicle", "contact_phi")
    _hold = _Fwd("vehicle", "hold")
    _time = _Fwd("time")
    _steps = _Fwd("steps")
    _debris = _Fwd("debris")
    _touchdown_limit = _Fwd("touchdown_limit")

    def __init__(
        self,
        planet: str | Planet = "easy",
        rocket: str | Rocket | None = None,
        auto_stage: bool = True,
        step_duration: float = 1.0,
        physics_dt: float = 0.1,
        max_episode_steps: int = 4000,
        climb_reward: float = 100.0,
        space_rate: float = 1.0,
        orbit_rate: float = 1.0,
        orbit_ecc_scale: float = 0.25,
        turn_penalty: float = 0.01,
        crash_penalty: float = 100.0,
        crash_speed: float = 5.0,
        terminate_on_orbit: bool = False,
        attitude_control: bool = True,
        hover_control: bool = False,
        render_mode: str | None = None,
        *,
        bodies: Sequence[CelestialBody] = (),
        frame: CircularRails | None = None,
        planet_soi: float = math.inf,
        touchdown: TouchdownRules | None = None,
    ):
        planet_obj = PLANETS[planet] if isinstance(planet, str) else planet
        if rocket is None:
            rocket = ROCKETS.get(planet_obj.name, ROCKETS["easy"])
        rocket_obj = ROCKETS[rocket] if isinstance(rocket, str) else rocket
        self.sim = Simulation(
            planet_obj,
            rocket_obj,
            bodies=bodies,
            frame=frame,
            planet_soi=planet_soi,
            touchdown=touchdown,
            auto_stage=auto_stage,
            step_duration=step_duration,
            physics_dt=physics_dt,
            crash_speed=crash_speed,
        )
        self.max_episode_steps = max_episode_steps
        self.climb_reward = climb_reward
        self.space_rate = space_rate
        self.orbit_rate = orbit_rate
        self.orbit_ecc_scale = orbit_ecc_scale
        self.turn_penalty = turn_penalty
        self.crash_penalty = crash_penalty
        self.terminate_on_orbit = terminate_on_orbit
        self.attitude_control = attitude_control
        self.hover_control = hover_control

        self.v_ref = self.planet.circular_velocity(self.planet.space_altitude)

        n_act = (3 if attitude_control else 2) + (0 if auto_stage else 1)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(n_act,), dtype=np.float32)
        self.observation_space = spaces.Box(-20.0, 20.0, shape=(self.OBS_SIZE,), dtype=np.float32)

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        self._renderer: Any = None

        self.reset(seed=None)

    # --- Gym API -------------------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):  # type: ignore[no-untyped-def]
        super().reset(seed=seed)
        self.sim.reset()
        self._target_theta = self._theta  # attitude set-point the env slews to
        self._terminal: str | None = None
        self._episode_return = 0.0
        self.trail: list[tuple[float, float]] = [(self._rx, self._ry)]
        self._refresh_state()
        return self._obs(), self._info()

    def _decode(self, a: np.ndarray[Any, Any]) -> tuple[float, float | None, float, bool]:
        """Action -> (throttle, attitude set-point, turn command, stage?)."""
        sim = self.sim
        if self.hover_control:
            # a[0]=0 is hover; the exp mapping can't reach a true zero, so the
            # bottom of the range is an explicit engine-off (coast) deadzone
            a0 = float(a[0])
            if a0 <= -0.98:
                throttle = 0.0
            else:
                throttle = float(
                    np.clip(sim.hover_throttle() * math.exp(a0 * self.HOVER_K), 0.0, 1.0)
                )
        else:
            throttle = float(np.clip((a[0] + 1.0) * 0.5, 0.0, 1.0))
        attitude: float | None = None
        turn = 0.0
        if self.attitude_control:
            # a[1:3] is the desired thrust direction in the local frame; the
            # set-point is fixed in world axes for the whole step
            ux, uy, tx, ty = sim.local_frame()
            dr, dt_cmd = float(a[1]), float(a[2])
            wx = dr * ux + dt_cmd * tx
            wy = dr * uy + dt_cmd * ty
            self._target_theta = math.atan2(wy, wx) if math.hypot(wx, wy) > 1e-6 else self._theta
            attitude = self._target_theta
            stage_channel = 3
        else:
            turn = float(np.clip(a[1], -1.0, 1.0))
            stage_channel = 2
        fire = not sim.auto_stage and len(a) > stage_channel and bool(a[stage_channel] > 0.0)
        return throttle, attitude, turn, fire

    def step(self, action):  # type: ignore[no-untyped-def]
        assert self._terminal is None, "step() called on a finished episode; call reset()"
        a = np.asarray(action, dtype=np.float64).flatten()
        throttle, attitude, turn, fire = self._decode(a)
        summary = self.sim.step(throttle, attitude=attitude, turn=turn, stage=fire)
        self._terminal = self.sim.event
        self.trail.append((self._rx, self._ry))
        if len(self.trail) > 6000:
            del self.trail[:2000]
        reward = self._step_reward(summary.alt_before, summary.alt_after, summary.space_time)
        reward -= self.turn_penalty * summary.turn * self.step_duration

        if self._terminal == "crashed":
            reward -= self.crash_penalty

        cutoff = self.planet.space_altitude
        peri, _apo, energy, ecc = self.sim.elements()
        if self._terminal is None:
            if (
                summary.alt_after > cutoff
                and self.sim.propellant_left() <= 0.0
                and self.sim.is_escaping()
            ):
                self._terminal = "escaped"
            elif (
                self.terminate_on_orbit
                and summary.alt_after > cutoff
                and energy < 0.0
                and peri > cutoff
            ):
                remaining = max(0, self.max_episode_steps - self._steps)
                circ = max(0.0, 1.0 - ecc / self.orbit_ecc_scale)
                reward += (
                    (self.space_rate + self.orbit_rate * circ) * self.step_duration * remaining
                )
                self._terminal = "orbit"

        terminated = self._terminal is not None
        truncated = not terminated and self._steps >= self.max_episode_steps
        if truncated:
            self._terminal = "time_limit"

        self._episode_return += reward
        self._refresh_state()
        if self.render_mode == "human":
            self.render()
        return self._obs(), float(reward), terminated, truncated, self._info()

    @property
    def renderer(self):  # type: ignore[no-untyped-def]
        """The live `Renderer` (None before the first render), for scripts
        that forward pygame events to it (zoom keys, wheel, buttons)."""
        return self._renderer

    def render(self) -> Any:
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from ..rendering import Renderer

            self._renderer = Renderer(self, self.render_mode)
        return self._renderer.draw(self.state, self._info(), self.trail)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # --- thin names over the Simulation (the other missions still call these) ----

    def _extra_acceleration(
        self, rx: float, ry: float, vx: float, vy: float
    ) -> tuple[float, float]:
        return self.sim.extra_acceleration(rx, ry, vx, vy)

    def _teleport(
        self, rx: float, ry: float, vx: float, vy: float, theta: float | None = None
    ) -> None:
        """Test/debug hook: place the rocket anywhere with a given velocity."""
        self.sim.place(rx, ry, vx, vy, theta)
        self._refresh_state()

    def _altitude(self) -> float:
        return self.sim.altitude()

    def hover_throttle(self) -> float:
        return self.sim.hover_throttle()

    def _local_frame(self) -> tuple[float, float, float, float]:
        return self.sim.local_frame()

    def _pitch(self) -> float:
        return self.sim.pitch()

    def _orbit_elements(self) -> tuple[float, float, float, float]:
        return self.sim.elements()

    def _is_escaping(self) -> bool:
        return self.sim.is_escaping()

    def _propellant_left(self) -> float:
        return self.sim.propellant_left()

    def delta_v_remaining(self) -> float:
        return self.sim.delta_v_remaining()

    def total_delta_v(self) -> float:
        return self.sim.total_delta_v()

    # --- Reward ---------------------------------------------------------------

    def _climb_term(self, alt_before: float, alt_after: float) -> float:
        """Potential-based climb reward; sums to climb_reward for reaching space."""
        cutoff = self.planet.space_altitude
        return float(
            self.climb_reward * (min(alt_after, cutoff) - min(alt_before, cutoff)) / cutoff
        )

    def _step_reward(self, alt_before: float, alt_after: float, space_time: float) -> float:
        """Per-step reward, called after the substeps (terminal already set if
        the rocket landed or crashed this step). Missions override this; the
        turn penalty is applied on top by step(), for every mission."""
        reward = self._climb_term(alt_before, alt_after) + self.space_rate * space_time
        if space_time > 0.0 and self.orbit_rate > 0.0:
            peri, _, energy, ecc = self._orbit_elements()
            if energy < 0.0 and peri > self.planet.space_altitude:
                circ = max(0.0, 1.0 - ecc / self.orbit_ecc_scale)
                reward += self.orbit_rate * circ * space_time
        return reward

    # --- Observation and info ----------------------------------------------------

    def _obs(self) -> np.ndarray:
        ux, uy, tx, ty = self._local_frame()
        vr = self._vx * ux + self._vy * uy
        vt = self._vx * tx + self._vy * ty
        pitch = self._pitch()
        stage_frac = self._stage / max(1, len(self.rocket.stages) - 1)
        obs = np.array(
            [
                self._altitude() / self.planet.space_altitude,
                vr / self.v_ref,
                vt / self.v_ref,
                math.sin(pitch),
                math.cos(pitch),
                self._fuel / self.rocket.stages[self._stage].prop_mass,
                stage_frac,
                self._mass / self.rocket.launch_mass,
                self._steps / self.max_episode_steps,
            ],
            dtype=np.float32,
        )
        return np.clip(obs, -20.0, 20.0)

    def _info(self) -> dict[str, Any]:
        ux, uy, tx, ty = self._local_frame()
        vr = self._vx * ux + self._vy * uy
        vt = self._vx * tx + self._vy * ty
        peri, apo, energy, ecc = self._orbit_elements()
        alt = self._altitude()
        rho = self.planet.density(alt)
        speed = math.hypot(self._vx, self._vy)
        info: dict[str, Any] = {
            "time": self._time,
            "altitude": alt,
            "speed": speed,
            "vr": vr,
            "vt": vt,
            "pitch_deg": math.degrees(self._pitch()),
            "mass": self._mass,
            "stage": self._stage,
            "fuel": self._fuel,
            "periapsis": peri,
            "apoapsis": apo,
            "eccentricity": ecc,
            "circularity": max(0.0, 1.0 - ecc / self.orbit_ecc_scale),
            "energy": energy,
            "dynamic_pressure": 0.5 * rho * speed * speed,
            "dv_used": self._dv_used,
            "dv_remaining": self.delta_v_remaining(),
            "episode_return": self._episode_return,
            "in_space": alt > self.planet.space_altitude,
            "orbit": bool(
                alt > self.planet.space_altitude
                and energy < 0.0
                and peri > self.planet.space_altitude
            ),
            "termination": self._terminal,
        }
        info["success"] = self._success(info["orbit"])
        return info

    def _refresh_state(self) -> None:
        """Build the public `state` snapshot. Called wherever the vehicle moves:
        reset, step, `_teleport`, `set_site_angle`, practice placement."""
        self.state = self.sim.flight_state(site_angle=self._site_angle, termination=self._terminal)

    def _success(self, orbit: bool) -> bool:
        """Mission accomplished: a SUCCESS termination, or, for the mission
        whose goal IS the orbit, still in one when time runs out (the env
        terminates on orbit only with `terminate_on_orbit`)."""
        if self._terminal in self.SUCCESS:
            return True
        return self.SUCCESS == ("orbit",) and self._terminal == "time_limit" and orbit

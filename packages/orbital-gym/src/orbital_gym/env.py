"""OrbitalEnv: one Simulation and one Mission as a Gymnasium environment.

The action space (Box, [-1, 1]), with attitude_control=True (the default):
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
retro burn into an escape burn. As a direction, attitude is a set-point the
env closes the loop on, so the same action error stays a small pointing error
instead of compounding.

Legacy rate control (attitude_control=False) keeps the old two-channel layout:
    a[1]  attitude turn-rate command, mapped to [-max_turn_rate, +max_turn_rate]

The physics is `Simulation`; the rules, observation and info are the
`Mission`'s. This class decodes actions, runs reset and step, renders, and
publishes `state` (a `FlightState`, rebuilt after every reset and step).
"""

from __future__ import annotations

import math
from typing import Any, ClassVar, Generic, Protocol

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from typing_extensions import TypeVar

from .missions.base import Mission
from .simulation import Simulation
from .state import FlightState

# The mission is the env's one type parameter, so `to_mars().mission` is a MarsMission.
# Covariant (the mission is only read); a bare `OrbitalEnv` means any Mission.
M_co = TypeVar("M_co", bound=Mission, covariant=True, default=Mission)


class Start(Protocol):
    """Where and for how long an episode runs, when it is not a launch from the pad
    (`orbital_gym.starts.LandingFromOrbit`). `begin` places the vehicle after the env's
    own reset (`handover`: the env did not reset, the flight goes on from where it is)."""

    def begin(
        self,
        env: OrbitalEnv[Any],
        seed: int | None,
        options: dict[str, Any] | None,
        handover: bool,
    ) -> None: ...

    def tick(self) -> bool:
        """One step taken; True when the start's window is used up."""
        ...

    def time_left(self) -> float: ...

    def info(self, env: OrbitalEnv[Any], info: dict[str, Any]) -> dict[str, Any]: ...


class OrbitalEnv(gym.Env[np.ndarray[Any, Any], np.ndarray[Any, Any]], Generic[M_co]):
    metadata = {  # noqa: RUF012
        "render_modes": ["human", "rgb_array"],
        "render_fps": 30,
    }
    HOVER_K: ClassVar[float] = 3.0  # hover_control gain: a[0]=+-1 is exp(+-3) ~ 20x/0.05x hover

    def __init__(
        self,
        sim: Simulation,
        mission: M_co,
        *,
        attitude_control: bool = True,
        hover_control: bool = False,
        render_mode: str | None = None,
        start: Start | None = None,
    ) -> None:
        self.sim = sim
        self.mission = mission
        mission.bind(sim)
        self.attitude_control = attitude_control
        self.hover_control = hover_control

        n_act = (3 if attitude_control else 2) + (0 if sim.auto_stage else 1)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(n_act,), dtype=np.float32)
        self.observation_space = spaces.Box(
            -20.0, 20.0, shape=(mission.observation_size(sim),), dtype=np.float32
        )

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        self._renderer: Any = None
        self.trail: list[tuple[float, float]] = []
        self.termination: str | None = None
        self.episode_return = 0.0
        self.state: FlightState
        self.start: Start | None = None
        self.reset(seed=None)
        if start is not None:  # the construction reset is a plain launch: it draws nothing
            self.start = start
            n = self.observation_space.shape[0]  # + the window channel
            self.observation_space = spaces.Box(-20.0, 20.0, shape=(n + 1,), dtype=np.float32)

    # --- Gym API -------------------------------------------------------------

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray[Any, Any], dict[str, Any]]:
        super().reset(seed=seed)
        start = self.start
        handover = start is not None and bool(options and options.get("handover"))
        if not handover:
            self.sim.reset()
            self.mission.reset(self.sim, options)
            self.termination = None
            self.episode_return = 0.0
            v = self.sim.vehicle
            self.trail = [(v.x, v.y)]
        if start is not None:
            start.begin(self, seed, options, handover)
        self.refresh_state()
        return self.observation(), self.info()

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
            attitude = math.atan2(wy, wx) if math.hypot(wx, wy) > 1e-6 else sim.vehicle.theta
            stage_channel = 3
        else:
            turn = float(np.clip(a[1], -1.0, 1.0))
            stage_channel = 2
        fire = not sim.auto_stage and len(a) > stage_channel and bool(a[stage_channel] > 0.0)
        return throttle, attitude, turn, fire

    def step(self, action: Any) -> tuple[np.ndarray[Any, Any], float, bool, bool, dict[str, Any]]:
        assert self.termination is None, "step() called on a finished episode; call reset()"
        a = np.asarray(action, dtype=np.float64).flatten()
        throttle, attitude, turn, fire = self._decode(a)
        summary = self.sim.step(throttle, attitude=attitude, turn=turn, stage=fire)
        v = self.sim.vehicle
        self.trail.append((v.x, v.y))
        if len(self.trail) > 6000:
            del self.trail[:2000]
        reward, termination = self.mission.step(self.sim, summary)
        self.termination = termination
        terminated = termination is not None
        truncated = not terminated and self.sim.steps >= self.mission.max_episode_steps
        if truncated:
            self.termination = "time_limit"
        if self.start is not None and self.start.tick() and not terminated and not truncated:
            truncated = True
            self.termination = "window_limit"

        self.episode_return += reward
        self.refresh_state()
        if self.render_mode == "human":
            self.render()
        return self.observation(), float(reward), terminated, truncated, self.info()

    def refresh_state(self) -> None:
        """Rebuild `state`. Called after reset, step and anything that moves the
        vehicle outside a step (`Simulation.place`, a practice start)."""
        self.state = self.sim.flight_state(
            site_angle=self.mission.site_angle, termination=self.termination
        )

    def observation(self) -> np.ndarray[Any, Any]:
        obs = self.mission.observation(self.sim)
        if self.start is None:
            return obs
        return np.concatenate([obs, np.array([self.start.time_left()], np.float32)])

    def info(self) -> dict[str, Any]:
        info = self.mission.info(self.sim)
        info["episode_return"] = self.episode_return
        info["termination"] = self.termination
        info["success"] = self.mission.is_success(self.termination, info["orbit"])
        return info if self.start is None else self.start.info(self, info)

    @property
    def renderer(self) -> Any:
        """The live `Renderer` (None before the first render), for scripts
        that forward pygame events to it (zoom keys, wheel, buttons)."""
        return self._renderer

    def render(self) -> Any:
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from .rendering import Renderer

            self._renderer = Renderer(self.sim, self.render_mode, self.metadata["render_fps"])
        return self._renderer.draw(self.state, self.info(), self.trail)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

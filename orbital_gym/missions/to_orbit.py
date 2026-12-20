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

from ..kinematics import TWO_PI as TWO_PI
from ..kinematics import elements as _elements
from ..kinematics import wrap_pi as _wrap_pi
from ..presets import G0, PLANETS, ROCKETS, Planet, Rocket, total_delta_v
from ..state import FlightState


class TwoStageToOrbitEnv(gym.Env):
    metadata: ClassVar[dict[str, Any]] = {"render_modes": ["human", "rgb_array"], "render_fps": 30}
    # the terminations that count as the mission accomplished (info["success"])
    SUCCESS: ClassVar[tuple[str, ...]] = ("orbit",)
    OBS_SIZE = 9  # subclasses that append observations override this
    HOVER_K = 3.0  # hover_control action gain: a[0]=+-1 is exp(+-3) ~ 20x/0.05x hover
    # class defaults so one state builder serves every mission
    bodies: Sequence[Any] = ()
    planet_soi: float = math.inf
    _site_angle: float | None = None
    _contact = False
    _hold = 0.0
    state: FlightState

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
    ):
        self.planet = PLANETS[planet] if isinstance(planet, str) else planet
        if rocket is None:
            rocket = ROCKETS.get(self.planet.name, ROCKETS["easy"])
        self.rocket = ROCKETS[rocket] if isinstance(rocket, str) else rocket

        self.auto_stage = auto_stage
        self.step_duration = step_duration
        self.physics_dt = physics_dt
        self._substeps = max(1, round(step_duration / physics_dt))
        self.max_episode_steps = max_episode_steps
        self.climb_reward = climb_reward
        self.space_rate = space_rate
        self.orbit_rate = orbit_rate
        self.orbit_ecc_scale = orbit_ecc_scale
        self.turn_penalty = turn_penalty
        self.crash_penalty = crash_penalty
        self.crash_speed = crash_speed
        self.terminate_on_orbit = terminate_on_orbit
        self.attitude_control = attitude_control
        self.hover_control = hover_control

        self.v_ref = self.planet.circular_velocity(self.planet.space_altitude)

        n_act = (3 if attitude_control else 2) + (0 if auto_stage else 1)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(n_act,), dtype=np.float32)
        self.observation_space = spaces.Box(-20.0, 20.0, shape=(self.OBS_SIZE,), dtype=np.float32)

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        self._renderer = None

        self.reset(seed=None)

    # --- Gym API -------------------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        p = self.planet
        self._rx, self._ry = 0.0, p.radius
        self._vx, self._vy = 0.0, 0.0
        self._theta = math.pi / 2.0  # pointing straight up (local vertical)
        self._target_theta = self._theta  # attitude set-point the env slews to
        self._stage = 0
        self._fuel = self.rocket.stages[0].prop_mass
        self._mass = self.rocket.launch_mass
        self._dv_used = 0.0
        self._steps = 0
        self._time = 0.0
        self._throttle_actual = 0.0
        self._airborne = False
        self._terminal: str | None = None
        self._episode_return = 0.0
        self._debris: dict | None = None
        self.trail: list[tuple[float, float]] = [(self._rx, self._ry)]
        self._refresh_state()
        return self._obs(), self._info()

    def step(self, action):
        assert self._terminal is None, "step() called on a finished episode; call reset()"
        a = np.asarray(action, dtype=np.float64).flatten()
        if self.hover_control:
            # a[0]=0 is hover; the exp mapping can't reach a true zero, so the
            # bottom of the range is an explicit engine-off (coast) deadzone
            a0 = float(a[0])
            if a0 <= -0.98:
                throttle = 0.0
            else:
                throttle = float(
                    np.clip(self.hover_throttle() * math.exp(a0 * self.HOVER_K), 0.0, 1.0)
                )
        else:
            throttle = float(np.clip((a[0] + 1.0) * 0.5, 0.0, 1.0))
        max_rate = self.rocket.max_turn_rate
        turn_rate = 0.0
        if self.attitude_control:
            # a[1:3] is the desired thrust direction in the local frame; the
            # set-point is fixed in world axes for the whole step
            ux, uy, tx, ty = self._local_frame()
            dr, dt_cmd = float(a[1]), float(a[2])
            wx = dr * ux + dt_cmd * tx
            wy = dr * uy + dt_cmd * ty
            self._target_theta = math.atan2(wy, wx) if math.hypot(wx, wy) > 1e-6 else self._theta
            stage_channel = 3
        else:
            turn_cmd = float(np.clip(a[1], -1.0, 1.0))
            turn_rate = turn_cmd * max_rate
            stage_channel = 2
        if not self.auto_stage and len(a) > stage_channel and a[stage_channel] > 0.0:
            self._next_stage()

        theta_before = self._theta
        alt_before = self._altitude()
        space_time = 0.0
        for _ in range(self._substeps):
            if self.attitude_control:
                # slew toward the set-point, rate-limited, without overshoot
                err = _wrap_pi(self._target_theta - self._theta)
                turn_rate = max(-max_rate, min(max_rate, err / self.physics_dt))
            self._substep(throttle, turn_rate)
            if self._altitude() > self.planet.space_altitude:
                space_time += self.physics_dt
            if self._terminal is not None:
                break

        self._steps += 1
        self.trail.append((self._rx, self._ry))
        if len(self.trail) > 6000:
            del self.trail[:2000]
        alt_after = self._altitude()
        cutoff = self.planet.space_altitude
        reward = self._step_reward(alt_before, alt_after, space_time)
        if self.attitude_control:
            # cost the slew actually performed: same "whisper of control cost"
            # as the rate command, but there is no rate to read off the action
            slew = abs(_wrap_pi(self._theta - theta_before)) / max(
                1e-9, max_rate * self.step_duration
            )
            reward -= self.turn_penalty * min(1.0, slew) * self.step_duration
        else:
            reward -= self.turn_penalty * abs(turn_cmd) * self.step_duration

        if self._terminal == "crashed":
            reward -= self.crash_penalty

        peri, _apo, energy, ecc = self._orbit_elements()
        if self._terminal is None:
            if alt_after > cutoff and self._propellant_left() <= 0.0 and self._is_escaping():
                self._terminal = "escaped"
            elif self.terminate_on_orbit and alt_after > cutoff and energy < 0.0 and peri > cutoff:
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
    def renderer(self):
        """The live `Renderer` (None before the first render), for scripts
        that forward pygame events to it (zoom keys, wheel, buttons)."""
        return self._renderer

    def render(self):
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from ..rendering import Renderer

            self._renderer = Renderer(self, self.render_mode)
        return self._renderer.draw(self.state, self._info(), self.trail)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # --- Physics ------------------------------------------------------------

    def _extra_acceleration(
        self, rx: float, ry: float, vx: float, vy: float
    ) -> tuple[float, float]:
        """Mission-specific acceleration term (default none).

        Subclasses can override this to add third-body gravity, SRP, etc.
        Returned values are added to translational acceleration in m/s^2.
        """
        return 0.0, 0.0

    def _substep(self, throttle: float, turn_rate: float) -> None:
        dt = self.physics_dt
        p = self.planet
        self._theta = self._theta + turn_rate * dt

        rx, ry, vx, vy = self._rx, self._ry, self._vx, self._vy
        rn = math.hypot(rx, ry)
        alt = rn - p.radius

        g = -p.mu / (rn * rn * rn)
        ax, ay = g * rx, g * ry
        ax_extra, ay_extra = self._extra_acceleration(rx, ry, vx, vy)
        ax += ax_extra
        ay += ay_extra

        stage = self.rocket.stages[self._stage]
        self._throttle_actual = 0.0
        if throttle > 0.0 and self._fuel > 0.0:
            force = throttle * stage.thrust
            mdot = force / (stage.isp * G0)
            burn = min(self._fuel, mdot * dt)
            force *= burn / (mdot * dt)
            m0 = self._mass
            self._fuel -= burn
            self._mass -= burn
            self._dv_used += stage.isp * G0 * math.log(m0 / self._mass)
            acc = force / self._mass
            ax += acc * math.cos(self._theta)
            ay += acc * math.sin(self._theta)
            self._throttle_actual = force / stage.thrust

        rho = p.density(alt)
        if rho > 0.0:
            speed = math.hypot(vx, vy)
            k = -0.5 * rho * stage.cd_area * speed / self._mass
            ax += k * vx
            ay += k * vy

        vx += ax * dt
        vy += ay * dt
        rx += vx * dt
        ry += vy * dt

        rn = math.hypot(rx, ry)
        if rn <= p.radius:
            ux, uy = rx / rn, ry / rn
            impact_speed = -(vx * ux + vy * uy)
            rx, ry = ux * p.radius, uy * p.radius
            vx = vy = 0.0
            if impact_speed > self.crash_speed:
                self._terminal = "crashed"
            elif self._airborne:
                self._terminal = "landed"

        self._rx, self._ry, self._vx, self._vy = rx, ry, vx, vy
        self._time += dt
        if rn - p.radius > 100.0:
            self._airborne = True

        d = self._debris
        if d is not None:  # the jettisoned stage falls ballistically (visual only)
            dn = math.hypot(d["rx"], d["ry"])
            gd = -p.mu / (dn * dn * dn)
            ax_d, ay_d = gd * d["rx"], gd * d["ry"]
            rho_d = p.density(dn - p.radius)
            if rho_d > 0.0:
                sp = math.hypot(d["vx"], d["vy"])
                kd = -0.5 * rho_d * d["cd_area"] * sp / d["mass"]
                ax_d += kd * d["vx"]
                ay_d += kd * d["vy"]
            d["vx"] += ax_d * dt
            d["vy"] += ay_d * dt
            d["rx"] += d["vx"] * dt
            d["ry"] += d["vy"] * dt
            d["theta"] += d["spin"] * dt
            d["age"] += dt
            if math.hypot(d["rx"], d["ry"]) <= p.radius or d["age"] > 300.0:
                self._debris = None

        if self.auto_stage and self._fuel <= 0.0 and self._stage < len(self.rocket.stages) - 1:
            self._next_stage()

    def _next_stage(self) -> None:
        if self._stage >= len(self.rocket.stages) - 1:
            return
        dropped = self.rocket.stages[self._stage]
        self._debris = {
            "rx": self._rx,
            "ry": self._ry,
            "vx": self._vx - 3.0 * math.cos(self._theta),
            "vy": self._vy - 3.0 * math.sin(self._theta),
            "theta": self._theta,
            "spin": 0.5 if self._steps % 2 else -0.5,
            "age": 0.0,
            "cd_area": dropped.cd_area,
            "mass": max(1.0, dropped.dry_mass),
        }
        self._mass -= dropped.dry_mass + self._fuel
        self._stage += 1
        self._fuel = self.rocket.stages[self._stage].prop_mass

    # --- Reward ---------------------------------------------------------------

    def _climb_term(self, alt_before: float, alt_after: float) -> float:
        """Potential-based climb reward; sums to climb_reward for reaching space."""
        cutoff = self.planet.space_altitude
        return self.climb_reward * (min(alt_after, cutoff) - min(alt_before, cutoff)) / cutoff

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

    # --- Derived quantities ---------------------------------------------------

    def _altitude(self) -> float:
        return math.hypot(self._rx, self._ry) - self.planet.radius

    def _gravity_mag(self) -> float:
        """Magnitude of the total local gravitational acceleration (planet plus
        any mission body, e.g. the moon). This is what a hover must cancel."""
        rn = math.hypot(self._rx, self._ry)
        gp = -self.planet.mu / (rn * rn * rn)
        gx, gy = gp * self._rx, gp * self._ry
        ex, ey = self._extra_acceleration(self._rx, self._ry, self._vx, self._vy)
        return math.hypot(gx + ex, gy + ey)

    def hover_throttle(self) -> float:
        """Throttle that cancels local gravity at full thrust-vector alignment.
        The neutral point of hover_control (a[0]=0)."""
        a_max = self.rocket.stages[self._stage].thrust / self._mass
        return min(1.0, self._gravity_mag() / a_max) if a_max > 0.0 else 1.0

    def _local_frame(self):
        """Unit vectors: radial (up) and tangential ("east", +x at the pad)."""
        rn = math.hypot(self._rx, self._ry)
        ux, uy = self._rx / rn, self._ry / rn
        return ux, uy, uy, -ux

    def _pitch(self) -> float:
        """Attitude angle above the local horizon, in (-pi, pi]."""
        _ux, _uy, tx, ty = self._local_frame()
        return _wrap_pi(self._theta - math.atan2(ty, tx))

    def _orbit_elements(self):
        """Returns (periapsis_alt, apoapsis_alt, specific_energy, eccentricity)
        relative to the planet. Apoapsis is +inf on escape trajectories.
        """
        p = self.planet
        return _elements(p.mu, p.radius, self._rx, self._ry, self._vx, self._vy)

    def _is_escaping(self) -> bool:
        """Guaranteed to leave: hyperbolic relative to the planet. Missions
        with more bodies override this -- near a moon the planet-centric
        elements say nothing about where the rocket is actually headed."""
        return self._orbit_elements()[2] >= 0.0

    def _propellant_left(self) -> float:
        upper = sum(s.prop_mass for s in self.rocket.stages[self._stage + 1 :])
        return self._fuel + upper

    def delta_v_remaining(self) -> float:
        """Ideal delta-v left, from the current mass and remaining propellant."""
        dv = 0.0
        m = self._mass
        fuel = self._fuel
        for i in range(self._stage, len(self.rocket.stages)):
            s = self.rocket.stages[i]
            dv += s.isp * G0 * math.log(m / (m - fuel))
            m -= fuel + s.dry_mass
            if i + 1 < len(self.rocket.stages):
                fuel = self.rocket.stages[i + 1].prop_mass
        return dv

    def total_delta_v(self) -> float:
        """Ideal delta-v of the full rocket at launch (Tsiolkovsky)."""
        return total_delta_v(self.rocket)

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

    def _soi_name(self) -> str:
        """The sphere of influence the rocket is in: the smallest non-star body
        it is inside, else the star once past the planet's own sphere, else
        "planet"."""
        t = self._time
        for body in sorted((b for b in self.bodies if b.kind != "star"), key=lambda b: b.soi):
            if body.in_soi(self._rx, self._ry, t):
                return str(body.name)
        if math.hypot(self._rx, self._ry) > self.planet_soi:
            for body in self.bodies:
                if body.kind == "star":
                    return str(body.name)
        return "planet"

    def _refresh_state(self) -> None:
        """Build the public `state` snapshot. Called wherever the vehicle moves:
        reset, step, `_teleport`, `set_site_angle`, practice placement."""
        peri, apo, energy, ecc = self._orbit_elements()
        d = self._debris
        self.state = FlightState(
            time=self._time,
            step=self._steps,
            x=self._rx,
            y=self._ry,
            vx=self._vx,
            vy=self._vy,
            theta=self._theta,
            throttle=self._throttle_actual,
            stage=self._stage,
            fuel=self._fuel,
            mass=self._mass,
            dv_used=self._dv_used,
            dv_remaining=self.delta_v_remaining(),
            a_max=self.rocket.stages[self._stage].thrust / self._mass,
            hover_throttle=self.hover_throttle(),
            altitude=self._altitude(),
            periapsis=peri,
            apoapsis=apo,
            energy=energy,
            eccentricity=ecc,
            soi=self._soi_name(),
            contact=self._contact,
            hold=self._hold,
            debris=None if d is None else (d["rx"], d["ry"], d["theta"]),
            site_angle=self._site_angle,
            termination=self._terminal,
        )

    def _success(self, orbit: bool) -> bool:
        """Mission accomplished: a SUCCESS termination, or, for the mission
        whose goal IS the orbit, still in one when time runs out (the env
        terminates on orbit only with `terminate_on_orbit`)."""
        if self._terminal in self.SUCCESS:
            return True
        return self.SUCCESS == ("orbit",) and self._terminal == "time_limit" and orbit

    # Test/debug hook: place the rocket anywhere with a given velocity.
    def _teleport(self, rx, ry, vx, vy, theta=None):
        self._rx, self._ry, self._vx, self._vy = rx, ry, vx, vy
        if theta is not None:
            self._theta = theta
        self._airborne = self._altitude() > 100.0
        self._refresh_state()

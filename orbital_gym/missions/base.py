"""Mission: the rules of one environment (decision 0011, section 5).

A mission reads the `Simulation` and never integrates anything: it owns the
reward, the terminations, the observation and the info. `OrbitHold` is the
orbit-hold helper three missions share; `SiteMission` is the shared part of
the moon and Mars missions (fly to a site on a target body and land).

The floating-point order of every expression is the order the old hook
hierarchy used; the parity gate and the replays pin it bit for bit.
"""

from __future__ import annotations

import math
from typing import Any, ClassVar

import numpy as np

from ..bodies import CelestialBody
from ..kinematics import TWO_PI, wrap_pi
from ..simulation import Simulation, StepSummary


class OrbitHold:
    """Sweeping a stable orbit for a fraction of a revolution, paid by the
    circularity-weighted angle swept."""

    def __init__(self, required_angle: float, reward: float, ecc_scale: float) -> None:
        self.required = required_angle
        self.reward = reward
        self.ecc_scale = ecc_scale
        self.swept = 0.0
        self.done = False
        self.last_angle = math.pi / 2.0

    def reset(self) -> None:
        self.swept = 0.0
        self.done = False
        self.last_angle = math.pi / 2.0  # polar angle of the pad

    def sweep(self, x: float, y: float) -> float:
        """The angle swept since the last call; updates `last_angle`."""
        ang = math.atan2(y, x)
        d_ang = abs(wrap_pi(ang - self.last_angle))
        self.last_angle = ang
        return d_ang

    def pay(self, sim: Simulation, alt_after: float, d_ang: float) -> float:
        """In a stable orbit: add the circularity-weighted sweep, return the
        reward for it, and set `done` once the required angle is held."""
        cutoff = sim.planet.space_altitude
        peri, _, energy, ecc = sim.elements()
        if not (alt_after > cutoff and energy < 0.0 and peri > cutoff):
            return 0.0
        circ = max(0.0, 1.0 - ecc / self.ecc_scale)
        held_before = min(self.swept, self.required)
        self.swept += d_ang * circ
        held_after = min(self.swept, self.required)
        paid = self.reward * (held_after - held_before) / self.required
        if self.swept >= self.required:
            self.done = True
        return paid

    def complete(self, x: float, y: float) -> None:
        """Practice starts: the hold is already served."""
        self.swept = self.required
        self.done = True
        self.last_angle = math.atan2(y, x)

    @property
    def progress(self) -> float:
        return min(1.0, self.swept / self.required)


class Mission:
    SUCCESS: ClassVar[tuple[str, ...]] = ("orbit",)  # terminations that count as info["success"]
    OBS_SIZE: ClassVar[int] = 9
    site_angle: float | None = None  # SiteMission sets it
    cutoff: float = 0.0  # the space altitude of the world (bind)

    def __init__(
        self,
        *,
        max_episode_steps: int,
        climb_reward: float = 100.0,
        space_rate: float = 1.0,
        orbit_rate: float = 1.0,
        orbit_ecc_scale: float = 0.25,
        turn_penalty: float = 0.01,
        crash_penalty: float = 100.0,
    ) -> None:
        self.max_episode_steps = max_episode_steps
        self.climb_reward = climb_reward
        self.space_rate = space_rate
        self.orbit_rate = orbit_rate
        self.orbit_ecc_scale = orbit_ecc_scale
        self.turn_penalty = turn_penalty
        self.crash_penalty = crash_penalty

    def observation_size(self, sim: Simulation) -> int:
        return self.OBS_SIZE

    def reset(self, sim: Simulation, options: dict[str, Any] | None) -> None:
        """Start an episode: the Simulation is already on the pad."""

    # --- one step ---------------------------------------------------------------

    def step(self, sim: Simulation, s: StepSummary) -> tuple[float, str | None]:
        """Reward and termination after one env step (the physics may already
        have ended it: `sim.event`). The turn penalty, the crash penalty and the
        escape guard apply to every mission, on top of its own `_progress`."""
        reward, termination = self._progress(sim, s, sim.event)
        reward -= self.turn_penalty * s.turn * sim.step_duration
        if termination == "crashed":
            reward -= self.crash_penalty
        if (
            termination is None
            and s.alt_after > sim.planet.space_altitude
            and sim.propellant_left() <= 0.0
            and sim.is_escaping()
        ):
            termination = "escaped"
        return reward, termination

    def _progress(
        self, sim: Simulation, s: StepSummary, termination: str | None
    ) -> tuple[float, str | None]:
        raise NotImplementedError

    def climb_term(self, s: StepSummary) -> float:
        """Potential-based climb reward; sums to climb_reward for reaching space."""
        cutoff = self.cutoff
        return self.climb_reward * (min(s.alt_after, cutoff) - min(s.alt_before, cutoff)) / cutoff

    def ascent_reward(self, sim: Simulation, s: StepSummary) -> float:
        """Climb, time in space and the circularity-weighted orbit reward."""
        reward = self.climb_term(s) + self.space_rate * s.space_time
        if s.space_time > 0.0 and self.orbit_rate > 0.0:
            peri, _, energy, ecc = sim.elements()
            if energy < 0.0 and peri > sim.planet.space_altitude:
                circ = max(0.0, 1.0 - ecc / self.orbit_ecc_scale)
                reward += self.orbit_rate * circ * s.space_time
        return reward

    def bind(self, sim: Simulation) -> None:
        """Called once by the env: caches what depends on the world."""
        self.cutoff = sim.planet.space_altitude

    # --- observation and info ---------------------------------------------------------

    def observation(self, sim: Simulation) -> np.ndarray[Any, Any]:
        """The 9-value launch panel, normalized."""
        v = sim.vehicle
        ux, uy, tx, ty = sim.local_frame()
        vr = v.vx * ux + v.vy * uy
        vt = v.vx * tx + v.vy * ty
        pitch = sim.pitch()
        stages = sim.rocket.stages
        v_ref = sim.planet.circular_velocity(sim.planet.space_altitude)
        obs = np.array(
            [
                sim.altitude() / sim.planet.space_altitude,
                vr / v_ref,
                vt / v_ref,
                math.sin(pitch),
                math.cos(pitch),
                v.fuel / stages[v.stage].prop_mass,
                v.stage / max(1, len(stages) - 1),
                v.mass / sim.rocket.launch_mass,
                sim.steps / self.max_episode_steps,
            ],
            dtype=np.float32,
        )
        return np.clip(obs, -20.0, 20.0)

    def info(self, sim: Simulation) -> dict[str, Any]:
        """The base keys, with the orbit elements about the sphere of influence
        the vehicle is in (KSP-style frame switch)."""
        v = sim.vehicle
        ux, uy, tx, ty = sim.local_frame()
        vr = v.vx * ux + v.vy * uy
        vt = v.vx * tx + v.vy * ty
        peri, apo, energy, ecc = sim.elements()
        alt = sim.altitude()
        rho = sim.planet.density(alt)
        speed = math.hypot(v.vx, v.vy)
        space = sim.planet.space_altitude
        info: dict[str, Any] = {
            "time": sim.time,
            "altitude": alt,
            "speed": speed,
            "vr": vr,
            "vt": vt,
            "pitch_deg": math.degrees(sim.pitch()),
            "mass": v.mass,
            "stage": v.stage,
            "fuel": v.fuel,
            "periapsis": peri,
            "apoapsis": apo,
            "eccentricity": ecc,
            "circularity": max(0.0, 1.0 - ecc / self.orbit_ecc_scale),
            "energy": energy,
            "dynamic_pressure": 0.5 * rho * speed * speed,
            "dv_used": v.dv_used,
            "dv_remaining": sim.delta_v_remaining(),
            "in_space": alt > space,
            "orbit": bool(alt > space and energy < 0.0 and peri > space),
        }
        body = sim.soi_body()
        if body is None:
            info["soi"] = "planet"
        else:
            peri, apo, energy, ecc = body.elements(v.x, v.y, v.vx, v.vy, sim.time)
            info["soi"] = body.name
            info["periapsis"] = peri
            info["apoapsis"] = apo
            info["eccentricity"] = ecc
            info["energy"] = energy
            info["circularity"] = max(0.0, 1.0 - ecc / self.orbit_ecc_scale)
            info["orbit"] = bool(energy < 0.0 and peri > 0.0)
        return info

    def is_success(self, termination: str | None, orbit: bool) -> bool:
        """Mission accomplished: a SUCCESS termination, or, for the mission
        whose goal IS the orbit, still in one when time runs out."""
        if termination in self.SUCCESS:
            return True
        return self.SUCCESS == ("orbit",) and termination == "time_limit" and orbit


class SiteMission(Mission):
    """Fly to a site on `target_body` and land (the moon and Mars missions)."""

    def __init__(
        self,
        target_body: CelestialBody,
        *,
        default_site_angle: float,
        orbit_fraction: float,
        hold_reward: float,
        transfer_reward: float,
        site_bonus: float,
        land_bonus: float,
        site_radius: float,
        landing_speed: float,
        **base: Any,
    ) -> None:
        super().__init__(**base)
        assert target_body.rails is not None
        self.target_body = target_body
        self.default_site_angle = default_site_angle
        self.hold = OrbitHold(max(1e-6, orbit_fraction * TWO_PI), hold_reward, self.orbit_ecc_scale)
        self.transfer_reward = transfer_reward
        self.site_bonus = site_bonus
        self.land_bonus = land_bonus
        self.site_radius = site_radius
        self.landing_speed = landing_speed
        self.d_scale = target_body.rails.radius
        self.last_site_d = 0.0

    @property
    def name(self) -> str:
        return self.target_body.name

    @property
    def transfer(self) -> bool:
        return self.hold.done

    def _site(self) -> float:
        assert self.site_angle is not None
        return self.site_angle

    def reset(self, sim: Simulation, options: dict[str, Any] | None) -> None:
        # The landing site is settable per episode (goal-conditioned training
        # randomizes it): options={"site_angle": rad} overrides the preset,
        # otherwise the last one holds. Dynamics never depend on the site.
        if options and "site_angle" in options:
            self.site_angle = float(options["site_angle"])
        elif self.site_angle is None:
            self.site_angle = self.default_site_angle
        self.hold.reset()
        self.last_site_d = 0.0
        self.last_site_d = self.site_distance(sim)

    def site_distance(self, sim: Simulation) -> float:
        """Straight-line distance (m) from the rocket to the landing site."""
        sx, sy = self.target_body.site_world(sim.time, self._site())
        return math.hypot(sim.vehicle.x - sx, sim.vehicle.y - sy)

    def start_transfer(self, sim: Simulation) -> None:
        """The orbit hold is served: phase 2 (the practice start reuses this)."""
        self.hold.complete(sim.vehicle.x, sim.vehicle.y)
        self.last_site_d = self.site_distance(sim)

    def _touch_down(
        self, sim: Simulation, termination: str | None
    ) -> tuple[float, str | None] | None:
        """The target's surface. None: not decided this step."""
        body = self.target_body
        v = sim.vehicle
        if sim.touchdown is not None:
            return self._legs_step(sim, termination)
        if body.distance(v.x, v.y, sim.time) <= body.radius:
            mvx, mvy = body.velocity(sim.time)
            rel_speed = math.hypot(v.vx - mvx, v.vy - mvy)
            if rel_speed > self.landing_speed:
                return 0.0, "crashed"
            if self.site_distance(sim) <= self.site_radius:
                return self.site_bonus, f"landed_{self.name}_site"
            return self.land_bonus, f"landed_{self.name}"
        return None

    def _legs_step(
        self, sim: Simulation, termination: str | None
    ) -> tuple[float, str | None] | None:
        """v1: the landing decision once the hold has run out. None while
        airborne (the normal shaping applies); 0.0 for a crash the substeps found."""
        rules = sim.touchdown
        assert rules is not None
        if termination == "crashed":
            return 0.0, termination
        if not sim.vehicle.contact:
            return None
        if sim.vehicle.hold >= rules.hold_seconds:
            if self.site_distance(sim) <= self.site_radius:
                return self.site_bonus, f"landed_{self.name}_site"
            return self.land_bonus, f"landed_{self.name}"
        return 0.0, termination

    def _progress(
        self, sim: Simulation, s: StepSummary, termination: str | None
    ) -> tuple[float, str | None]:
        v = sim.vehicle
        for body in sim.bodies:  # flying into a star is a crash
            if body.kind == "star" and body.distance(v.x, v.y, sim.time) <= body.radius:
                return 0.0, "crashed"
        landed = self._touch_down(sim, termination)
        if landed is not None:
            return landed

        d_ang = self.hold.sweep(v.x, v.y)
        if not self.hold.done:
            reward = self.ascent_reward(sim, s)
            reward += self.hold.pay(sim, s.alt_after, d_ang)
            if self.hold.swept >= self.hold.required:
                self.last_site_d = self.site_distance(sim)
            return reward, termination

        # Transfer phase: potential-based progress toward the site only. The
        # duration rewards must stop here, or loitering in orbit to the time
        # limit strictly beats landing.
        site_d = self.site_distance(sim)
        reward = self.transfer_reward * (self.last_site_d - site_d) / self.d_scale
        self.last_site_d = site_d
        return reward, termination

    # --- shared observation and info pieces ------------------------------------------

    def _target_local(self, sim: Simulation) -> tuple[float, float, float, float, float, float]:
        """(px, py, d, vr, vt, malt): position about the target, distance, the
        target-relative radial and tangential speeds, altitude above it."""
        body = self.target_body
        v = sim.vehicle
        mx, my = body.position(sim.time)
        mvx, mvy = body.velocity(sim.time)
        px, py = v.x - mx, v.y - my
        d = max(1.0, math.hypot(px, py))
        ux, uy = px / d, py / d
        vr = (v.vx - mvx) * ux + (v.vy - mvy) * uy
        vt = (v.vx - mvx) * uy - (v.vy - mvy) * ux
        malt = max(0.0, d - body.radius)
        return px, py, d, vr, vt, malt

    def landing_panel(self, sim: Simulation) -> list[float]:
        """The 15 lander instruments: what a landing actually controls, in
        target-local terms (the base panel is planet-framed)."""
        body = self.target_body
        v = sim.vehicle
        px, py, d, vr_m, vt_m, malt = self._target_local(sim)
        ux, uy = px / d, py / d
        pitch_m = wrap_pi(v.theta - math.atan2(-ux, uy))
        dsite = wrap_pi(body.angle(sim.time) + self._site() - math.atan2(py, px))

        g_m = body.mu / (d * d)
        a_max = sim.rocket.stages[v.stage].thrust / v.mass
        need = (vr_m * vr_m + vt_m * vt_m) / (2.0 * max(malt, 1.0))
        tti = min(malt / max(1.0, -vr_m), 10_000.0)
        in_soi = d <= body.soi
        impacting, miss = (
            body.impact(v.x, v.y, v.vx, v.vy, sim.time, self._site()) if in_soi else (False, 0.0)
        )
        return [
            math.log1p(malt / 1_000.0),  # altitude, log: resolves 600 km and 600 m alike
            min(malt, 20_000.0) / 20_000.0,  # ...linear over the last 20 km
            vr_m / 1_000.0,  # target-relative sink/climb rate
            vt_m / 1_000.0,  # target-relative ground speed
            math.sin(pitch_m),  # attitude above the target's
            math.cos(pitch_m),  # local horizon
            math.sin(dsite),  # site angle around the target,
            math.cos(dsite),  # from the rocket's position
            sim.delta_v_remaining() / sim.total_delta_v(),
            min(2.0, g_m / a_max) / 2.0,  # throttle that hovers
            min(2.0, need / max(a_max - g_m, 1e-3)) / 2.0,  # suicide-burn margin: 0.5 = last moment
            math.log1p(tti) / 9.0,  # time to surface at this sink rate (log-scaled)
            1.0 if impacting else 0.0,  # coasting path hits the target
            math.sin(miss) if in_soi else 0.0,
            math.cos(miss) if in_soi else 0.0,  # predicted touchdown vs the site
        ]

    def legs_panel(self, sim: Simulation) -> list[float]:
        """v1: on the legs, and the hold progress."""
        rules = sim.touchdown
        assert rules is not None
        v = sim.vehicle
        return [1.0 if v.contact else 0.0, min(1.0, v.hold / rules.hold_seconds)]

    def site_info(self, sim: Simulation) -> dict[str, Any]:
        """The `{name}_*` keys the moon and Mars missions share."""
        body = self.target_body
        v = sim.vehicle
        name = self.name
        mx, my = body.position(sim.time)
        sx, sy = body.site_world(sim.time, self._site())
        mvx, mvy = body.velocity(sim.time)
        info: dict[str, Any] = {
            f"{name}_x": mx,
            f"{name}_y": my,
            f"{name}_radius": body.radius,
            f"{name}_distance": body.distance(v.x, v.y, sim.time),
            "site_angle": self.site_angle,
            f"{name}_site_x": sx,
            f"{name}_site_y": sy,
            f"{name}_site_distance": self.site_distance(sim),
            "orbit_progress": self.hold.progress,
            "transfer": self.hold.done,
            f"{name}_rel_speed": math.hypot(v.vx - mvx, v.vy - mvy),
            f"{name}_soi": body.soi,
        }
        impacting, miss = body.impact(v.x, v.y, v.vx, v.vy, sim.time, self._site())
        info[f"{name}_impact"] = impacting
        # signed surface arc from the site to the predicted touchdown point
        info[f"{name}_impact_miss"] = miss * body.radius
        return info

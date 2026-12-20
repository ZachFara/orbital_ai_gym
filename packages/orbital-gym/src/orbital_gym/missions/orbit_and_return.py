"""OrbitAndReturn: reach a stable orbit, hold it, then land back on the pad.

Same world, rocket, physics, and action space as TwoStageToOrbit. The mission
has two phases with different rewards, switching irreversibly the moment the
rocket has swept `orbit_fraction` of a revolution (default half) around the
planet while in a stable orbit (periapsis above the atmosphere):

Phase 1 -- get up and hold orbit:
    climb   the same potential-based climb reward as TwoStageToOrbit
            (sums to climb_reward for reaching the atmosphere cutoff).
    orbit   orbit_reward, paid per radian of stable orbit swept, summing to
            exactly orbit_reward when the required angle is complete.
            Deliberately angle-based, not time-based: a per-second reward
            would make "loiter in space until the time limit" strictly
            better than coming home, and would pay more for slower, more
            eccentric orbits. Progress accrues scaled by the same
            circularity measure the base mission rewards,
            max(0, 1 - ecc / orbit_ecc_scale): a circular orbit completes
            the hold in exactly the required angle, a sloppy ellipse takes
            proportionally longer, and ecc >= orbit_ecc_scale doesn't
            count as holding orbit at all.

Phase 2 -- come home:
    descent potential-based on the straight-line distance to the launch pad
            at (0, R): descent_reward * d(distance) / (2 R). Getting closer
            pays, drifting away refunds, so it cannot be farmed.
    landing on a soft touchdown (impact below crash_speed), a bonus of
            land_bonus * exp(-downrange / land_decay), where downrange is the
            surface arc distance to the pad. Touching down within pad_radius
            terminates as "landed_on_pad" instead of "landed".
    crash   -crash_penalty, as in the base mission.

No reward accrues for staying in space after the phase switch, so with any
discounting the only thing left worth doing is flying home.

Observation: the base 9 values plus
    9   sin(pad bearing)   bearing = polar angle of the rocket minus the
    10  cos(pad bearing)   pad's angle; 0 means directly above the pad
    11  orbit-hold progress, min(1, swept / required); 1 means phase 2

Termination adds "landed_on_pad" to the base reasons. terminate_on_orbit is
not available here (orbit is the midpoint of this mission, not the end).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..kinematics import TWO_PI, wrap_pi
from ..simulation import Simulation, StepSummary
from .base import Mission, OrbitHold


class ReturnMission(Mission):
    SUCCESS = ("landed_on_pad",)
    OBS_SIZE = 12

    def __init__(
        self,
        *,
        orbit_fraction: float = 0.5,
        orbit_reward: float = 100.0,
        descent_reward: float = 100.0,
        land_bonus: float = 300.0,
        land_decay: float = 10_000.0,
        pad_radius: float = 500.0,
        **base: Any,
    ) -> None:
        super().__init__(**base)
        self.hold = OrbitHold(orbit_fraction * TWO_PI, orbit_reward, self.orbit_ecc_scale)
        self.descent_reward = descent_reward
        self.land_bonus = land_bonus
        self.land_decay = land_decay
        self.pad_radius = pad_radius
        self.last_pad_d = 0.0
        self.d_scale = 0.0

    def bind(self, sim: Simulation) -> None:
        super().bind(sim)
        self.d_scale = 2.0 * sim.planet.radius

    def reset(self, sim: Simulation, options: dict[str, Any] | None) -> None:
        self.hold.reset()
        self.last_pad_d = 0.0

    @property
    def returning(self) -> bool:
        return self.hold.done

    def _progress(
        self, sim: Simulation, s: StepSummary, termination: str | None
    ) -> tuple[float, str | None]:
        v = sim.vehicle
        d_ang = self.hold.sweep(v.x, v.y)
        if not self.hold.done:
            reward = self.climb_term(s)
            reward += self.hold.pay(sim, s.alt_after, d_ang)
            if self.hold.swept >= self.hold.required:
                self.last_pad_d = self.pad_distance(sim)
            return reward, termination
        d = self.pad_distance(sim)
        reward = self.descent_reward * (self.last_pad_d - d) / self.d_scale
        self.last_pad_d = d
        if termination == "landed":
            downrange = self.pad_downrange(sim)
            reward += self.land_bonus * math.exp(-downrange / self.land_decay)
            if downrange <= self.pad_radius:
                termination = "landed_on_pad"
        return reward, termination

    # --- derived quantities -----------------------------------------------------

    def pad_bearing(self, sim: Simulation) -> float:
        v = sim.vehicle
        return wrap_pi(math.atan2(v.y, v.x) - math.pi / 2.0)

    def pad_distance(self, sim: Simulation) -> float:
        """Straight-line distance to the pad at (0, R)."""
        v = sim.vehicle
        return math.hypot(v.x, v.y - sim.planet.radius)

    def pad_downrange(self, sim: Simulation) -> float:
        """Arc distance along the surface to the pad."""
        return sim.planet.radius * abs(self.pad_bearing(sim))

    def observation(self, sim: Simulation) -> np.ndarray[Any, Any]:
        bearing = self.pad_bearing(sim)
        extra = np.array(
            [math.sin(bearing), math.cos(bearing), self.hold.progress], dtype=np.float32
        )
        return np.concatenate([super().observation(sim), extra])

    def info(self, sim: Simulation) -> dict[str, Any]:
        info = super().info(sim)
        info["pad_bearing"] = self.pad_bearing(sim)
        info["pad_distance"] = self.pad_distance(sim)
        info["pad_downrange"] = self.pad_downrange(sim)
        info["orbit_progress"] = self.hold.progress
        info["returning"] = self.hold.done
        return info

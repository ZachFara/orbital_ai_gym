"""ToMoon: launch, circularize, hold orbit, then transfer to a lunar site.

This mission inherits the same ascent/orbit shaping as TwoStageToOrbit:
- potential-based climb reward
- in-space duration reward
- circularity-weighted orbit reward
- tiny turn penalty from the base step() path

After holding a stable orbit for `orbit_fraction` of a revolution (default half),
phase 2 begins and the reward switches to potential-based progress toward a
site on an orbiting moon -- and the base duration rewards stop, exactly as in
OrbitAndReturn: if space time kept paying, loitering to the time limit would
strictly beat landing (a trained policy demonstrated this before the fix).
A soft touchdown (relative speed <= moon_landing_speed) within
moon_site_radius of the site ends as "landed_moon_site" (+moon_site_bonus);
soft anywhere else on the moon ends as "landed_moon" (+moon_land_bonus);
anything harder is a crash. Third-body moon gravity is included via the base
mission's _extra_acceleration() hook.

Inside the moon's sphere of influence (Laplace radius) the frame of
reference switches, KSP-style: info's periapsis/apoapsis/eccentricity
become moon-relative, and the escape guard is suspended -- planet-centric
elements say nothing about where a rocket deep in the moon's gravity is
actually headed (on a fast-railed moon a lander braking onto the surface
is outright planet-hyperbolic, and the guard used to call it "escaped"
moments before touchdown the instant its tank ran dry).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..bodies import CelestialBody
from ..kinematics import wrap_pi
from ..simulation import Simulation
from .base import SiteMission


class MoonMission(SiteMission):
    SUCCESS = ("landed_moon_site",)
    OBS_SIZE = 30

    def __init__(
        self,
        moon_body: CelestialBody,
        *,
        default_site_angle: float,
        orbit_fraction: float = 0.5,
        hold_reward: float = 100.0,
        transfer_reward: float = 400.0,
        moon_site_bonus: float = 500.0,
        moon_land_bonus: float = 250.0,
        moon_site_radius: float = 8_000.0,
        moon_landing_speed: float = 25.0,
        **base: Any,
    ) -> None:
        super().__init__(
            moon_body,
            default_site_angle=default_site_angle,
            orbit_fraction=orbit_fraction,
            hold_reward=hold_reward,
            transfer_reward=transfer_reward,
            site_bonus=moon_site_bonus,
            land_bonus=moon_land_bonus,
            site_radius=moon_site_radius,
            landing_speed=moon_landing_speed,
            **base,
        )

    def observation_size(self, sim: Simulation) -> int:
        return self.OBS_SIZE + (0 if sim.touchdown is None else 2)

    def _bearings(self, sim: Simulation) -> tuple[float, float]:
        """Bearings of the moon and of the site from the rocket, off the local horizon."""
        v = sim.vehicle
        body = self.target_body
        mx, my = body.position(sim.time)
        sx, sy = body.site_world(sim.time, self._site())
        here = math.atan2(v.y, v.x)
        return (
            wrap_pi(math.atan2(my - v.y, mx - v.x) - here),
            wrap_pi(math.atan2(sy - v.y, sx - v.x) - here),
        )

    def observation(self, sim: Simulation) -> np.ndarray[Any, Any]:
        moon_b, site_b = self._bearings(sim)
        progress = 1.0 if self.hold.done else self.hold.progress
        _px, _py, dist, *_ = self._target_local(sim)
        values = [
            math.sin(moon_b),
            math.cos(moon_b),
            dist / self.d_scale,
            math.sin(site_b),
            math.cos(site_b),
            progress,
            *self.landing_panel(sim),
        ]
        extras = np.array(values, dtype=np.float32)
        base = super().observation(sim)
        if sim.touchdown is None:
            return np.concatenate([base, extras])
        legs = np.array(self.legs_panel(sim), dtype=np.float32)
        return np.concatenate([base, extras, legs])

    def info(self, sim: Simulation) -> dict[str, Any]:
        info = super().info(sim)
        info.update(self.site_info(sim))
        moon_b, site_b = self._bearings(sim)
        info["moon_bearing"] = moon_b
        info["moon_site_bearing"] = site_b
        if sim.touchdown is not None:
            info["contact"] = sim.vehicle.contact
            info["hold_progress"] = min(1.0, sim.vehicle.hold / sim.touchdown.hold_seconds)
            info["touchdown_limit"] = sim.touchdown_limit
        return info

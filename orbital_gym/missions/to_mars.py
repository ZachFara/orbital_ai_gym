"""ToMars: launch, hold a parking orbit, escape the planet, cross the star
system on a transfer orbit, and land on a site on a Mars-like planet.

The "insane" rung. Everything ToMoon asks for, plus:

  * a **star** at the center of the system. The launch planet circles it on
    rails; so does the target. The simulation runs in the launch planet's
    (non-rotating, translating) frame, which the base env already assumes,
    and the star and the target enter as *tidal* accelerations: the pull on
    the rocket minus the pull on the planet. That is exact for a planet in
    free fall on a Keplerian circle, and it means the parking orbit is
    really perturbed by the star (the planet's Hill radius is ~2.7 planet
    radii in the "easy" system), the departure really is a hyperbolic
    escape, and the cruise really is a heliocentric conic.
  * a **three-stage rocket** (`ROCKETS["mars"]`, ~11.7 km/s).
  * a **departure window**: the target leads the planet by a phase angle that
    only works for a Hohmann-class transfer during a window; miss it and the
    next one is a planetary year away, far beyond the episode.
  * a target with a **thin atmosphere** (drag on the target-relative
    velocity), so a steep arrival is braked a little for free and a shallow
    one is not.

Phases and reward mirror ToMoon: the base climb / space / orbit shaping,
`hold_reward` for `orbit_fraction` of a revolution, then (duration rewards
off) `transfer_reward` paid as potential-based progress toward the landing
site, scaled by the target's orbit radius; `mars_site_bonus` for a soft
touchdown within `mars_site_radius`, `mars_land_bonus` anywhere else on the
target, the crash penalty otherwise. Flying into the star is a crash.
Spheres of influence are KSP-style Laplace radii: inside the target's the
published elements go target-relative; outside the planet's they go
heliocentric; the escape guard fires only on a star-hyperbolic trajectory
with an empty tank.

The star and the target are `CelestialBody` objects (`self.bodies`); the
renderer, the pilots and the RL layer read them through that interface.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..bodies import CelestialBody, CircularRails
from ..kinematics import elements, wrap_pi
from ..presets import Planet, StarSystem
from ..simulation import Simulation
from .base import SiteMission


def mars_system(
    planet: Planet, system: StarSystem, target_phase0: float | None = None
) -> tuple[list[CelestialBody], CircularRails, float]:
    """(bodies, frame, planet_soi): the star (no rails of its own, seen from
    the planet's moving frame) and the target, both tidal (their pull on the
    planet is subtracted), the launch planet's own rails about the star, and
    the planet's sphere of influence."""
    phase0 = system.target_phase0 if target_phase0 is None else float(target_phase0)
    home_rails = CircularRails(
        system.home_orbit_radius, system.home_orbit_period, system.home_phase0
    )
    sun = CelestialBody(
        "sun",
        "star",
        system.star.radius,
        system.star.mu,
        soi=math.inf,
        frame=home_rails,
        tidal=True,
        soft_radius_fraction=1.0,
    )
    target = CelestialBody.from_preset(
        "mars", "planet", system.target, system.star.mu, frame=home_rails, phase0=phase0, tidal=True
    )
    planet_soi = system.home_orbit_radius * (planet.mu / system.star.mu) ** 0.4
    return [sun, target], home_rails, planet_soi


class MarsMission(SiteMission):
    SUCCESS = ("landed_mars_site",)
    OBS_SIZE = 43

    def __init__(
        self,
        system: StarSystem,
        bodies: list[CelestialBody],
        frame: CircularRails,
        planet_soi: float,
        *,
        target_phase0: float | None = None,
        orbit_fraction: float = 0.25,
        hold_reward: float = 100.0,
        transfer_reward: float = 400.0,
        mars_site_bonus: float = 500.0,
        mars_land_bonus: float = 250.0,
        mars_site_radius: float = 20_000.0,
        mars_landing_speed: float = 25.0,
        **base: Any,
    ) -> None:
        self.sun_body, target_body = bodies
        super().__init__(
            target_body,
            default_site_angle=system.target.site_angle,
            orbit_fraction=orbit_fraction,
            hold_reward=hold_reward,
            transfer_reward=transfer_reward,
            site_bonus=mars_site_bonus,
            land_bonus=mars_land_bonus,
            site_radius=mars_site_radius,
            landing_speed=mars_landing_speed,
            **base,
        )
        self.system = system
        self.star = system.star
        self.target = system.target
        self.home_r = system.home_orbit_radius
        self.home_rails = frame
        self.planet_soi = planet_soi
        self.target_phase0 = system.target_phase0 if target_phase0 is None else float(target_phase0)
        self.v_home = math.sqrt(self.star.mu / self.home_r)

    def reset(self, sim: Simulation, options: dict[str, Any] | None) -> None:
        if options and "target_phase0" in options:
            # the only place a mission writes Simulation configuration
            self.target_phase0 = float(options["target_phase0"])
            bodies, _frame, _soi = mars_system(sim.planet, self.system, self.target_phase0)
            self.sun_body, self.target_body = bodies
            sim.bodies = bodies
        super().reset(sim, options)

    # --- frames ---------------------------------------------------------------------

    def rocket_helio(self, sim: Simulation) -> tuple[float, float, float, float]:
        """Rocket position and velocity relative to the star."""
        v = sim.vehicle
        hx, hy = self.home_rails.position(sim.time)
        hvx, hvy = self.home_rails.velocity(sim.time)
        return v.x + hx, v.y + hy, v.vx + hvx, v.vy + hvy

    def helio_elements(self, sim: Simulation) -> tuple[float, float, float, float]:
        x, y, vx, vy = self.rocket_helio(sim)
        return elements(self.star.mu, self.star.radius, x, y, vx, vy)

    def _soi(self, sim: Simulation) -> str:
        body = sim.soi_body()
        return "planet" if body is None else str(body.name)

    # --- observation ----------------------------------------------------------------

    def observation(self, sim: Simulation) -> np.ndarray[Any, Any]:
        v = sim.vehicle
        body = self.target_body
        x, y, vx, vy = self.rocket_helio(sim)
        r2 = self.target.orbit_radius
        hp, ha, _henergy, hecc = self.helio_elements(sim)
        home_angle = self.home_rails.angle(sim.time)
        vdir = math.atan2(vy, vx) if math.hypot(vx, vy) > 1.0 else home_angle + math.pi / 2
        assert body.rails is not None
        mhx, mhy = body.rails.position(sim.time)
        mars_b = wrap_pi(math.atan2(mhy - y, mhx - x) - vdir)
        sx, sy = body.site_world(sim.time, self._site())
        hx, hy = self.home_rails.position(sim.time)
        site_b = wrap_pi(math.atan2(sy + hy - y, sx + hx - x) - vdir)
        progress = 1.0 if self.hold.done else self.hold.progress
        lead = wrap_pi(body.angle(sim.time) - home_angle)

        _px, _py, _d, vr_m, vt_m, malt = self._target_local(sim)
        rho = self.target.density(malt)
        q = 0.5 * rho * (vr_m * vr_m + vt_m * vt_m)
        soi = self._soi(sim)

        extras = np.array(
            [
                x / r2,
                y / r2,  # heliocentric position
                vx / self.v_home,
                vy / self.v_home,  # heliocentric velocity
                min(3.0, max(0.0, (hp + self.star.radius) / r2)),  # helio periapsis / r2
                min(3.0, (ha + self.star.radius) / r2) if math.isfinite(ha) else 3.0,
                min(2.0, hecc),
                math.sin(mars_b),
                math.cos(mars_b),  # target bearing vs velocity
                min(3.0, body.distance(v.x, v.y, sim.time) / r2),
                math.sin(site_b),
                math.cos(site_b),
                progress,
                math.sin(lead),
                math.cos(lead),  # target's lead angle: the window
                *self.landing_panel(sim),
                1.0 if soi == "planet" else 0.0,
                1.0 if soi == "sun" else 0.0,
                1.0 if soi == "mars" else 0.0,
                min(1.0, q / 2_000.0),  # dynamic pressure at the target
            ],
            dtype=np.float32,
        )
        return np.concatenate([super().observation(sim), np.clip(extras, -20.0, 20.0)])

    def info(self, sim: Simulation) -> dict[str, Any]:
        info = super().info(sim)
        info.update(self.site_info(sim))
        body = self.target_body
        v = sim.vehicle
        d = body.distance(v.x, v.y, sim.time)
        info["mars_altitude"] = d - self.target.radius
        info["planet_soi"] = self.planet_soi
        info["sun_distance"] = self.sun_body.distance(v.x, v.y, sim.time)
        info["lead_angle"] = wrap_pi(body.angle(sim.time) - self.home_rails.angle(sim.time))
        return info

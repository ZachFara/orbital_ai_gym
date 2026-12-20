"""FlightState: the frozen public snapshot of one env step (decision 0011).

The renderer and the pilots read this, never the env's private fields. It
imports nothing from the package.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FlightState:
    # clock
    time: float  # s of simulated time since launch
    step: int  # env steps taken (the restored count in a practice episode)
    # vehicle, in the simulation frame (launch-planet centred, non-rotating;
    # in ToMars the frame moves with the planet on its rails)
    x: float
    y: float
    vx: float
    vy: float
    theta: float  # thrust axis, world angle (rad)
    throttle: float  # throttle delivered on the last substep, 0..1
    stage: int  # index into rocket.stages
    fuel: float  # kg left in the current stage
    mass: float  # kg
    dv_used: float  # m/s, ideal, delivered so far
    dv_remaining: float  # m/s, ideal, left
    a_max: float  # m/s^2, thrust acceleration at full throttle now
    hover_throttle: float  # throttle that cancels local gravity (hover_control's a[0] = 0)
    # where it is
    altitude: float  # above the launch planet's surface
    periapsis: float  # planet-centric elements: periapsis altitude,
    apoapsis: float  #   apoapsis altitude (inf when open),
    energy: float  #   specific energy,
    eccentricity: float  #   eccentricity
    soi: str  # "planet" or the CelestialBody.name of the sphere it is in
    # contact (v1 landing legs, decision 0010); False / 0.0 without them
    contact: bool
    hold: float  # s held on the legs
    # visual only
    debris: tuple[float, float, float] | None  # jettisoned stage (x, y, theta)
    # mission
    site_angle: float | None  # landing site on the target body (body frame, rad)
    termination: str | None  # same value as info["termination"]

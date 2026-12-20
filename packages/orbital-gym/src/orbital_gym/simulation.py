"""Simulation: the physics of one vehicle in one world (decision 0011, section 4.1).

Gravity from a list of bodies, semi-implicit Euler substeps, drag, thrust with
propellant burn, the attitude rate limit, staging (auto and manual), the falling
debris, contact with the surface (and the v1 landing legs) and the escape guard.
It knows nothing about rewards: a mission reads it after every `step`.

The floating-point order of every sum here is the order the old environment used;
the parity gate (`make parity`) pins it bit for bit.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

from .bodies import CelestialBody, CircularRails
from .kinematics import elements as _elements
from .kinematics import wrap_pi
from .presets import G0, Planet, Rocket, total_delta_v
from .state import FlightState
from .touchdown import TouchdownRules

Vec = tuple[float, float]


@dataclass
class VehicleState:
    """Everything a start state must restore."""

    x: float
    y: float
    vx: float
    vy: float
    theta: float
    stage: int
    fuel: float
    mass: float
    throttle: float = 0.0  # delivered, last substep
    dv_used: float = 0.0
    airborne: bool = False
    contact: bool = False  # on the legs
    contact_phi: float = 0.0  # contact bearing in the body frame
    hold: float = 0.0  # s on the legs with the engine off


@dataclass
class Debris:
    """The jettisoned stage, falling ballistically (visual only)."""

    x: float
    y: float
    vx: float
    vy: float
    theta: float
    spin: float
    age: float
    cd_area: float
    mass: float


@dataclass(frozen=True)
class StepSummary:
    """What one env step did, for the mission."""

    alt_before: float
    alt_after: float
    space_time: float  # s above space_altitude during the step
    turn: float  # turn effort 0..1 the turn penalty charges


class Simulation:
    def __init__(
        self,
        planet: Planet,
        rocket: Rocket,
        *,
        bodies: Sequence[CelestialBody] = (),
        frame: CircularRails | None = None,
        planet_soi: float = math.inf,
        touchdown: TouchdownRules | None = None,
        auto_stage: bool = True,
        step_duration: float = 1.0,
        physics_dt: float = 0.1,
        crash_speed: float = 5.0,
    ) -> None:
        self.planet = planet
        self.rocket = rocket
        self.bodies: list[CelestialBody] = list(bodies)
        self.frame = frame
        self.planet_soi = planet_soi
        self.touchdown = touchdown
        self.auto_stage = auto_stage
        self.step_duration = step_duration
        self.physics_dt = physics_dt
        self.substeps = max(1, round(step_duration / physics_dt))
        self.crash_speed = crash_speed
        if touchdown is not None and len(self._non_stars()) != 1:
            raise ValueError("touchdown legs need exactly one non-star body in `bodies`")
        self.time = 0.0
        self.steps = 0
        self.event: str | None = None
        self.touchdown_limit: str | None = None
        self.debris: Debris | None = None
        self.vehicle = self._pad()

    # --- driving it -----------------------------------------------------------

    def _pad(self) -> VehicleState:
        return VehicleState(
            x=0.0,
            y=self.planet.radius,
            vx=0.0,
            vy=0.0,
            theta=math.pi / 2.0,  # straight up (local vertical)
            stage=0,
            fuel=self.rocket.stages[0].prop_mass,
            mass=self.rocket.launch_mass,
        )

    def reset(self) -> None:
        """Vehicle on the pad, clock zero, debris and event cleared."""
        self.vehicle = self._pad()
        self.time = 0.0
        self.steps = 0
        self.event = None
        self.touchdown_limit = None
        self.debris = None

    def step(
        self,
        throttle: float,
        *,
        attitude: float | None = None,
        turn: float = 0.0,
        stage: bool = False,
    ) -> StepSummary:
        """One env step. With `attitude` each substep slews toward that world
        angle at the rate limit; otherwise `turn` (-1..1) is a turn-rate command."""
        v = self.vehicle
        max_rate = self.rocket.max_turn_rate
        turn_rate = turn * max_rate
        if stage:
            self._next_stage()
        theta_before = v.theta
        alt_before = self.altitude()
        space_time = 0.0
        for _ in range(self.substeps):
            if attitude is not None:
                # slew toward the set-point, rate-limited, without overshoot
                err = wrap_pi(attitude - v.theta)
                turn_rate = max(-max_rate, min(max_rate, err / self.physics_dt))
            self._substep(throttle, turn_rate)
            if self.altitude() > self.planet.space_altitude:
                space_time += self.physics_dt
            if self.event is not None:
                break
        self.steps += 1
        if self.touchdown is not None and self.event is None and v.contact:
            self._hold_clock(self.touchdown)
        if attitude is not None:
            # the slew actually performed, as a fraction of the most it could
            slew = abs(wrap_pi(v.theta - theta_before)) / max(1e-9, max_rate * self.step_duration)
            effort = min(1.0, slew)
        else:
            effort = abs(turn)
        return StepSummary(alt_before, self.altitude(), space_time, effort)

    def place(self, x: float, y: float, vx: float, vy: float, theta: float | None = None) -> None:
        """Test/debug hook: put the vehicle anywhere with a given velocity."""
        v = self.vehicle
        v.x, v.y, v.vx, v.vy = x, y, vx, vy
        if theta is not None:
            v.theta = theta
        v.airborne = self.altitude() > 100.0

    def restore(self, vehicle: VehicleState, time: float, steps: int) -> None:
        """Practice starts: resume from a stored vehicle state and clock."""
        self.vehicle = replace(vehicle)
        self.time = time
        self.steps = steps
        self.event = None
        self.debris = None

    def flight_state(self, *, site_angle: float | None, termination: str | None) -> FlightState:
        v = self.vehicle
        peri, apo, energy, ecc = self.elements()
        d = self.debris
        soi = self.soi_body()
        return FlightState(
            time=self.time,
            step=self.steps,
            x=v.x,
            y=v.y,
            vx=v.vx,
            vy=v.vy,
            theta=v.theta,
            throttle=v.throttle,
            stage=v.stage,
            fuel=v.fuel,
            mass=v.mass,
            dv_used=v.dv_used,
            dv_remaining=self.delta_v_remaining(),
            a_max=self.rocket.stages[v.stage].thrust / v.mass,
            hover_throttle=self.hover_throttle(),
            altitude=self.altitude(),
            periapsis=peri,
            apoapsis=apo,
            energy=energy,
            eccentricity=ecc,
            soi="planet" if soi is None else str(soi.name),
            contact=v.contact,
            hold=v.hold,
            debris=None if d is None else (d.x, d.y, d.theta),
            site_angle=site_angle,
            termination=termination,
        )

    # --- one physics substep --------------------------------------------------

    def _substep(self, throttle: float, turn_rate: float) -> None:
        v = self.vehicle
        dt = self.physics_dt
        p = self.planet
        v.theta = v.theta + turn_rate * dt

        rx, ry, vx, vy = v.x, v.y, v.vx, v.vy
        rn = math.hypot(rx, ry)
        alt = rn - p.radius

        g = -p.mu / (rn * rn * rn)
        ax, ay = g * rx, g * ry
        ax_extra, ay_extra = self.extra_acceleration(rx, ry, vx, vy)
        ax += ax_extra
        ay += ay_extra

        tx, ty = self._burn(throttle, dt)
        ax += tx
        ay += ty

        rho = p.density(alt)
        if rho > 0.0:
            speed = math.hypot(vx, vy)
            k = -0.5 * rho * self.rocket.stages[v.stage].cd_area * speed / v.mass
            ax += k * vx
            ay += k * vy

        vx += ax * dt
        vy += ay * dt
        rx += vx * dt
        ry += vy * dt

        rx, ry, vx, vy = self._surface_contact(rx, ry, vx, vy)
        v.x, v.y, v.vx, v.vy = rx, ry, vx, vy
        self.time += dt
        if math.hypot(rx, ry) - p.radius > 100.0:
            v.airborne = True

        if self.debris is not None:
            self._fall_debris(self.debris, dt)

        if self.auto_stage and v.fuel <= 0.0 and v.stage < len(self.rocket.stages) - 1:
            self._next_stage()
        if self.touchdown is not None and self.event is None:
            self._legs_contact(self.touchdown)

    def _burn(self, throttle: float, dt: float) -> Vec:
        """Burn propellant for one substep; returns the thrust acceleration."""
        v = self.vehicle
        stage = self.rocket.stages[v.stage]
        v.throttle = 0.0
        if not (throttle > 0.0 and v.fuel > 0.0):
            return 0.0, 0.0
        force = throttle * stage.thrust
        mdot = force / (stage.isp * G0)
        burn = min(v.fuel, mdot * dt)
        force *= burn / (mdot * dt)
        m0 = v.mass
        v.fuel -= burn
        v.mass -= burn
        v.dv_used += stage.isp * G0 * math.log(m0 / v.mass)
        acc = force / v.mass
        v.throttle = force / stage.thrust
        return acc * math.cos(v.theta), acc * math.sin(v.theta)

    def _surface_contact(
        self, rx: float, ry: float, vx: float, vy: float
    ) -> tuple[float, float, float, float]:
        """The launch planet's surface: a hard hit crashes, a gentle one after
        flight lands. The vehicle stops where it touched."""
        p = self.planet
        rn = math.hypot(rx, ry)
        if rn <= p.radius:
            ux, uy = rx / rn, ry / rn
            impact_speed = -(vx * ux + vy * uy)
            rx, ry = ux * p.radius, uy * p.radius
            vx = vy = 0.0
            if impact_speed > self.crash_speed:
                self.event = "crashed"
            elif self.vehicle.airborne:
                self.event = "landed"
        return rx, ry, vx, vy

    def _fall_debris(self, d: Debris, dt: float) -> None:
        p = self.planet
        dn = math.hypot(d.x, d.y)
        gd = -p.mu / (dn * dn * dn)
        ax_d, ay_d = gd * d.x, gd * d.y
        rho_d = p.density(dn - p.radius)
        if rho_d > 0.0:
            sp = math.hypot(d.vx, d.vy)
            kd = -0.5 * rho_d * d.cd_area * sp / d.mass
            ax_d += kd * d.vx
            ay_d += kd * d.vy
        d.vx += ax_d * dt
        d.vy += ay_d * dt
        d.x += d.vx * dt
        d.y += d.vy * dt
        d.theta += d.spin * dt
        d.age += dt
        if math.hypot(d.x, d.y) <= p.radius or d.age > 300.0:
            self.debris = None

    def _next_stage(self) -> None:
        v = self.vehicle
        if v.stage >= len(self.rocket.stages) - 1:
            return
        dropped = self.rocket.stages[v.stage]
        self.debris = Debris(
            x=v.x,
            y=v.y,
            vx=v.vx - 3.0 * math.cos(v.theta),
            vy=v.vy - 3.0 * math.sin(v.theta),
            theta=v.theta,
            spin=0.5 if self.steps % 2 else -0.5,
            age=0.0,
            cd_area=dropped.cd_area,
            mass=max(1.0, dropped.dry_mass),
        )
        v.mass -= dropped.dry_mass + v.fuel
        v.stage += 1
        v.fuel = self.rocket.stages[v.stage].prop_mass

    # --- v1 landing legs ---------------------------------------------------------

    def _legs_body(self) -> CelestialBody:
        return self._non_stars()[0]

    def _legs_frame(self) -> tuple[float, float, float, float, float, float]:
        """(vr, vt, tilt, a_thrust, g_m, d): body-relative radial and tangential
        speeds, tilt off the local vertical, thrust acceleration, local gravity
        and the distance to the body's centre."""
        v = self.vehicle
        body = self._legs_body()
        mx, my = body.position(self.time)
        mvx, mvy = body.velocity(self.time)
        px, py = v.x - mx, v.y - my
        d = max(1.0, math.hypot(px, py))
        ux, uy = px / d, py / d
        vr = (v.vx - mvx) * ux + (v.vy - mvy) * uy
        vt = (v.vx - mvx) * uy - (v.vy - mvy) * ux
        tilt = wrap_pi(v.theta - math.atan2(uy, ux))
        a_thrust = v.throttle * self.rocket.stages[v.stage].thrust / v.mass
        return vr, vt, tilt, a_thrust, body.mu / (d * d), d

    def _legs_contact(self, rules: TouchdownRules) -> None:
        """Per substep: contact against the limits, lift-off, resting on the legs."""
        v = self.vehicle
        body = self._legs_body()
        vr, vt, tilt, a_thrust, g_m, d = self._legs_frame()
        if not v.contact:
            if d > body.radius:
                return
            self.touchdown_limit = rules.violated(vr, vt, tilt)
            if self.touchdown_limit is not None:
                self.event = "crashed"
                return
            v.contact = True
            v.hold = 0.0
            mx, my = body.position(self.time)
            v.contact_phi = wrap_pi(math.atan2(v.y - my, v.x - mx) - body.angle(self.time))
            self._settle(body)
            return
        if a_thrust * math.cos(tilt) > g_m:
            v.contact = False  # lift-off: free flight resumes, the hold restarts
            v.hold = 0.0
            return
        self._settle(body)

    def _settle(self, body: CelestialBody) -> None:
        """Rest on the legs: carried round with the (tidally locked) body, at
        rest in the body-centred frame, so a lander at rest reads zero speed
        and lifts off with no sideways kick."""
        v = self.vehicle
        a = body.angle(self.time) + v.contact_phi
        mx, my = body.position(self.time)
        v.x, v.y = mx + body.radius * math.cos(a), my + body.radius * math.sin(a)
        v.vx, v.vy = body.velocity(self.time)

    def _hold_clock(self, rules: TouchdownRules) -> None:
        """Per step, on the legs: the hold runs while the engine is effectively off."""
        v = self.vehicle
        _vr, _vt, _tilt, a_thrust, g_m, _d = self._legs_frame()
        if a_thrust < rules.engine_off_fraction * g_m:
            v.hold += self.step_duration
        else:
            v.hold = 0.0  # the engine came on: start the hold over

    # --- bodies and frames --------------------------------------------------------

    def _non_stars(self) -> list[CelestialBody]:
        return [b for b in self.bodies if b.kind != "star"]

    def extra_acceleration(self, x: float, y: float, vx: float, vy: float) -> Vec:
        """Pull of the other bodies, then their atmospheres' drag."""
        ax = ay = 0.0
        t = self.time
        for body in self.bodies:
            gx, gy = body.gravity(x, y, t)
            ax += gx
            ay += gy
        cd_area = self.rocket.stages[self.vehicle.stage].cd_area
        dx = dy = 0.0
        for body in self.bodies:
            bx, by = body.drag(x, y, vx, vy, t, cd_area, self.vehicle.mass)
            dx += bx
            dy += by
        return ax + dx, ay + dy

    def soi_body(self) -> CelestialBody | None:
        """The sphere of influence the vehicle is in: the smallest non-star body
        it is inside, else the star once past the planet's own sphere, else
        None (the launch planet)."""
        v = self.vehicle
        for body in sorted(self._non_stars(), key=lambda b: b.soi):
            if body.in_soi(v.x, v.y, self.time):
                return body
        if math.hypot(v.x, v.y) > self.planet_soi:
            for body in self.bodies:
                if body.kind == "star":
                    return body
        return None

    def is_escaping(self) -> bool:
        """Guaranteed to leave for good. Never inside a body's sphere (a landing
        may be imminent); otherwise hyperbolic about the star if there is one,
        else about the planet."""
        soi = self.soi_body()
        if soi is not None and soi.kind != "star":
            return False
        v = self.vehicle
        for body in self.bodies:
            if body.kind == "star":
                return body.elements(v.x, v.y, v.vx, v.vy, self.time)[2] >= 0.0
        return self.elements()[2] >= 0.0

    # --- derived quantities -------------------------------------------------------

    def altitude(self) -> float:
        v = self.vehicle
        return math.hypot(v.x, v.y) - self.planet.radius

    def elements(self) -> tuple[float, float, float, float]:
        """(periapsis_alt, apoapsis_alt, specific_energy, eccentricity) about the
        planet. Apoapsis is +inf on escape trajectories."""
        v = self.vehicle
        p = self.planet
        return _elements(p.mu, p.radius, v.x, v.y, v.vx, v.vy)

    def local_frame(self) -> tuple[float, float, float, float]:
        """Unit vectors: radial (up) and tangential ("east", +x at the pad)."""
        v = self.vehicle
        rn = math.hypot(v.x, v.y)
        ux, uy = v.x / rn, v.y / rn
        return ux, uy, uy, -ux

    def pitch(self) -> float:
        """Attitude angle above the local horizon, in (-pi, pi]."""
        _ux, _uy, tx, ty = self.local_frame()
        return wrap_pi(self.vehicle.theta - math.atan2(ty, tx))

    def _gravity_mag(self) -> float:
        """Magnitude of the total local acceleration without thrust (planet plus
        the other bodies' pull and drag): what a hover must cancel."""
        v = self.vehicle
        rn = math.hypot(v.x, v.y)
        gp = -self.planet.mu / (rn * rn * rn)
        gx, gy = gp * v.x, gp * v.y
        ex, ey = self.extra_acceleration(v.x, v.y, v.vx, v.vy)
        return math.hypot(gx + ex, gy + ey)

    def hover_throttle(self) -> float:
        """Throttle that cancels local gravity at full thrust-vector alignment."""
        v = self.vehicle
        a_max = self.rocket.stages[v.stage].thrust / v.mass
        return min(1.0, self._gravity_mag() / a_max) if a_max > 0.0 else 1.0

    def propellant_left(self) -> float:
        v = self.vehicle
        return v.fuel + sum(s.prop_mass for s in self.rocket.stages[v.stage + 1 :])

    def delta_v_remaining(self) -> float:
        """Ideal delta-v left, from the current mass and remaining propellant."""
        v = self.vehicle
        dv = 0.0
        m = v.mass
        fuel = v.fuel
        for i in range(v.stage, len(self.rocket.stages)):
            s = self.rocket.stages[i]
            dv += s.isp * G0 * math.log(m / (m - fuel))
            m -= fuel + s.dry_mass
            if i + 1 < len(self.rocket.stages):
                fuel = self.rocket.stages[i + 1].prop_mass
        return dv

    def total_delta_v(self) -> float:
        """Ideal delta-v of the full rocket at launch (Tsiolkovsky)."""
        return total_delta_v(self.rocket)

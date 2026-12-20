/**
 * Simulation: the planet-centred 2D physics of a staged rocket (decision 0011).
 *
 * Owns VehicleState (the rocket) and FlightState (episode bookkeeping) and
 * advances them in fixed substeps. It knows nothing about rewards, observations
 * or missions; a Mission reads the state and decides what it means.
 */

import { elements, wrapPi } from "./kinematics";
import { G0, Planet, Rocket, totalDeltaV } from "./presets";

export type Terminal = string | null;

export interface Debris {
  rx: number;
  ry: number;
  vx: number;
  vy: number;
  theta: number;
  spin: number;
  age: number;
  cdArea: number;
  mass: number;
}

export interface VehicleState {
  rx: number;
  ry: number;
  vx: number;
  vy: number;
  theta: number;
  targetTheta: number;
  stage: number;
  fuel: number;
  mass: number;
  dvUsed: number;
  throttleActual: number;
  airborne: boolean;
  debris: Debris | null;
}

export interface FlightState {
  time: number;
  steps: number;
  terminal: Terminal;
  episodeReturn: number;
  trail: [number, number][];
}

export interface SimulationOptions {
  autoStage: boolean;
  physicsDt: number;
  crashSpeed: number;
}

export type ExtraAcceleration = (rx: number, ry: number, vx: number, vy: number) => [number, number];

export class Simulation {
  vehicle!: VehicleState;
  flight!: FlightState;
  /** Mission-specific acceleration (third-body gravity, a target's atmosphere); set by the Mission. */
  extra: ExtraAcceleration | null = null;

  constructor(
    readonly planet: Planet,
    readonly rocket: Rocket,
    readonly opts: SimulationOptions,
  ) {
    this.reset();
  }

  reset(): void {
    const p = this.planet;
    const theta = Math.PI / 2.0; // straight up
    this.vehicle = {
      rx: 0.0,
      ry: p.radius,
      vx: 0.0,
      vy: 0.0,
      theta,
      targetTheta: theta,
      stage: 0,
      fuel: this.rocket.stages[0].propMass,
      mass: this.rocket.launchMass,
      dvUsed: 0.0,
      throttleActual: 0.0,
      airborne: false,
      debris: null,
    };
    this.flight = {
      time: 0.0,
      steps: 0,
      terminal: null,
      episodeReturn: 0.0,
      trail: [[0.0, p.radius]],
    };
  }

  // --- physics ---------------------------------------------------------------

  substep(throttle: number, turnRate: number): void {
    const dt = this.opts.physicsDt;
    const p = this.planet;
    const v = this.vehicle;
    v.theta = v.theta + turnRate * dt;

    let { rx, ry, vx, vy } = v;
    let rn = Math.hypot(rx, ry);
    const alt = rn - p.radius;

    const g = -p.mu / (rn * rn * rn);
    let ax = g * rx;
    let ay = g * ry;
    if (this.extra !== null) {
      const [ex, ey] = this.extra(rx, ry, vx, vy);
      ax += ex;
      ay += ey;
    }

    const stage = this.rocket.stages[v.stage];
    v.throttleActual = 0.0;
    if (throttle > 0.0 && v.fuel > 0.0) {
      let force = throttle * stage.thrust;
      const mdot = force / (stage.isp * G0);
      const burn = Math.min(v.fuel, mdot * dt);
      force *= burn / (mdot * dt);
      const m0 = v.mass;
      v.fuel -= burn;
      v.mass -= burn;
      v.dvUsed += stage.isp * G0 * Math.log(m0 / v.mass);
      const acc = force / v.mass;
      ax += acc * Math.cos(v.theta);
      ay += acc * Math.sin(v.theta);
      v.throttleActual = force / stage.thrust;
    }

    const rho = p.density(alt);
    if (rho > 0.0) {
      const speed = Math.hypot(vx, vy);
      const k = (-0.5 * rho * stage.cdArea * speed) / v.mass;
      ax += k * vx;
      ay += k * vy;
    }

    vx += ax * dt;
    vy += ay * dt;
    rx += vx * dt;
    ry += vy * dt;

    rn = Math.hypot(rx, ry);
    if (rn <= p.radius) {
      const ux = rx / rn;
      const uy = ry / rn;
      const impactSpeed = -(vx * ux + vy * uy);
      rx = ux * p.radius;
      ry = uy * p.radius;
      vx = vy = 0.0;
      if (impactSpeed > this.opts.crashSpeed) this.flight.terminal = "crashed";
      else if (v.airborne) this.flight.terminal = "landed";
    }

    v.rx = rx;
    v.ry = ry;
    v.vx = vx;
    v.vy = vy;
    this.flight.time += dt;
    if (rn - p.radius > 100.0) v.airborne = true;

    this.stepDebris(dt);

    if (this.opts.autoStage && v.fuel <= 0.0 && v.stage < this.rocket.stages.length - 1) {
      this.nextStage();
    }
  }

  /** The jettisoned stage falls ballistically (visual only). */
  private stepDebris(dt: number): void {
    const d = this.vehicle.debris;
    if (d === null) return;
    const p = this.planet;
    const dn = Math.hypot(d.rx, d.ry);
    const gd = -p.mu / (dn * dn * dn);
    let axD = gd * d.rx;
    let ayD = gd * d.ry;
    const rhoD = p.density(dn - p.radius);
    if (rhoD > 0.0) {
      const sp = Math.hypot(d.vx, d.vy);
      const kd = (-0.5 * rhoD * d.cdArea * sp) / d.mass;
      axD += kd * d.vx;
      ayD += kd * d.vy;
    }
    d.vx += axD * dt;
    d.vy += ayD * dt;
    d.rx += d.vx * dt;
    d.ry += d.vy * dt;
    d.theta += d.spin * dt;
    d.age += dt;
    if (Math.hypot(d.rx, d.ry) <= p.radius || d.age > 300.0) this.vehicle.debris = null;
  }

  nextStage(): void {
    const v = this.vehicle;
    if (v.stage >= this.rocket.stages.length - 1) return;
    const dropped = this.rocket.stages[v.stage];
    v.debris = {
      rx: v.rx,
      ry: v.ry,
      vx: v.vx - 3.0 * Math.cos(v.theta),
      vy: v.vy - 3.0 * Math.sin(v.theta),
      theta: v.theta,
      spin: this.flight.steps % 2 ? 0.5 : -0.5,
      age: 0.0,
      cdArea: dropped.cdArea,
      mass: Math.max(1.0, dropped.dryMass),
    };
    v.mass -= dropped.dryMass + v.fuel;
    v.stage += 1;
    v.fuel = this.rocket.stages[v.stage].propMass;
  }

  // --- derived quantities ------------------------------------------------------

  altitude(): number {
    return Math.hypot(this.vehicle.rx, this.vehicle.ry) - this.planet.radius;
  }

  /** Local gravity magnitude (planet plus the mission's extra bodies): what a hover must cancel. */
  gravityMag(): number {
    const { rx, ry } = this.vehicle;
    const rn = Math.hypot(rx, ry);
    const gp = -this.planet.mu / (rn * rn * rn);
    const [ex, ey] = this.extra === null ? [0, 0] : this.extra(rx, ry, this.vehicle.vx, this.vehicle.vy);
    return Math.hypot(gp * rx + ex, gp * ry + ey);
  }

  /** Throttle that cancels local gravity: the neutral point of hover control. */
  hoverThrottle(): number {
    const aMax = this.rocket.stages[this.vehicle.stage].thrust / this.vehicle.mass;
    return aMax > 0.0 ? Math.min(1.0, this.gravityMag() / aMax) : 1.0;
  }

  /** Unit vectors: radial (up) and tangential ("east", +x at the pad). */
  localFrame(): [number, number, number, number] {
    const { rx, ry } = this.vehicle;
    const rn = Math.hypot(rx, ry);
    const ux = rx / rn;
    const uy = ry / rn;
    return [ux, uy, uy, -ux];
  }

  /** Attitude above the local horizon, in (-pi, pi]. */
  pitch(): number {
    const [, , tx, ty] = this.localFrame();
    return wrapPi(this.vehicle.theta - Math.atan2(ty, tx));
  }

  /** [periapsisAlt, apoapsisAlt, specificEnergy, eccentricity] about the planet. */
  orbitElements(): [number, number, number, number] {
    const { rx, ry, vx, vy } = this.vehicle;
    return elements(this.planet.mu, this.planet.radius, rx, ry, vx, vy);
  }

  propellantLeft(): number {
    let upper = 0;
    for (const s of this.rocket.stages.slice(this.vehicle.stage + 1)) upper += s.propMass;
    return this.vehicle.fuel + upper;
  }

  deltaVRemaining(): number {
    let dv = 0.0;
    let m = this.vehicle.mass;
    let fuel = this.vehicle.fuel;
    const stages = this.rocket.stages;
    for (let i = this.vehicle.stage; i < stages.length; i++) {
      dv += stages[i].isp * G0 * Math.log(m / (m - fuel));
      m -= fuel + stages[i].dryMass;
      if (i + 1 < stages.length) fuel = stages[i + 1].propMass;
    }
    return dv;
  }

  totalDeltaV(): number {
    return totalDeltaV(this.rocket);
  }
}

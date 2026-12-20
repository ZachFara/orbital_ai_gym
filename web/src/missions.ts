/**
 * Missions: what the simulation's state means (reward, observation, extra
 * termination, info). TwoStageToOrbit is the base; OrbitAndReturn adds a
 * second phase. Ports of orbital_gym/missions/{to_orbit,orbit_and_return}.py.
 */

import { TWO_PI, wrapPi } from "./kinematics";
import type { Simulation } from "./simulation";

export interface MissionOptions {
  maxEpisodeSteps: number;
  climbReward: number;
  spaceRate: number;
  orbitRate: number;
  orbitEccScale: number;
  crashPenalty: number;
  terminateOnOrbit: boolean;
  stepDuration: number;
}

/** Per-episode overrides: the landing site (rad, in the body frame) and, for ToMars, the target's phase. */
export interface ResetOptions {
  siteAngle?: number;
  targetPhase0?: number;
}

export type Info = Record<string, number | boolean | string | null>;

export abstract class Mission {
  abstract obsSize: number;
  /** Terminations that count as the mission accomplished. */
  readonly success: readonly string[] = ["orbit"];

  constructor(
    protected sim: Simulation,
    readonly o: MissionOptions,
  ) {}

  /** Called by the env's reset, before the first observation. */
  reset(_options?: ResetOptions): void {}

  /** Called after every physics substep (landing-leg contact). */
  afterSubstep(): void {}

  /** Per-step reward after the substeps (terminal already set on landing/crash). */
  stepReward(altBefore: number, altAfter: number, spaceTime: number): number {
    const sim = this.sim;
    let reward = this.climbTerm(altBefore, altAfter) + this.o.spaceRate * spaceTime;
    if (spaceTime > 0.0 && this.o.orbitRate > 0.0) {
      const [peri, , energy, ecc] = sim.orbitElements();
      if (energy < 0.0 && peri > sim.planet.spaceAltitude) {
        const circ = Math.max(0.0, 1.0 - ecc / this.o.orbitEccScale);
        reward += this.o.orbitRate * circ * spaceTime;
      }
    }
    return reward;
  }

  /** Potential-based climb reward; sums to climbReward for reaching space. */
  climbTerm(altBefore: number, altAfter: number): number {
    const cutoff = this.sim.planet.spaceAltitude;
    return (this.o.climbReward * (Math.min(altAfter, cutoff) - Math.min(altBefore, cutoff))) / cutoff;
  }

  /** Escape / orbit terminations, applied after the reward. Returns the reward bonus. */
  postStep(altAfter: number): number {
    const sim = this.sim;
    const cutoff = sim.planet.spaceAltitude;
    if (sim.flight.terminal !== null) return 0.0;
    const [peri, , energy, ecc] = sim.orbitElements();
    if (altAfter > cutoff && sim.propellantLeft() <= 0.0 && this.isEscaping()) {
      sim.flight.terminal = "escaped";
    } else if (this.o.terminateOnOrbit && altAfter > cutoff && energy < 0.0 && peri > cutoff) {
      const remaining = Math.max(0, this.o.maxEpisodeSteps - sim.flight.steps);
      const circ = Math.max(0.0, 1.0 - ecc / this.o.orbitEccScale);
      sim.flight.terminal = "orbit";
      return (this.o.spaceRate + this.o.orbitRate * circ) * this.o.stepDuration * remaining;
    }
    return 0.0;
  }

  isEscaping(): boolean {
    return this.sim.orbitElements()[2] >= 0.0;
  }

  /** float32 observation, clipped to [-20, 20]. */
  obs(): Float32Array {
    const sim = this.sim;
    const v = sim.vehicle;
    const [ux, uy, tx, ty] = sim.localFrame();
    const vr = v.vx * ux + v.vy * uy;
    const vt = v.vx * tx + v.vy * ty;
    const pitch = sim.pitch();
    const nStages = sim.rocket.stages.length;
    const vref = sim.planet.circularVelocity(sim.planet.spaceAltitude);
    const raw = [
      sim.altitude() / sim.planet.spaceAltitude,
      vr / vref,
      vt / vref,
      Math.sin(pitch),
      Math.cos(pitch),
      v.fuel / sim.rocket.stages[v.stage].propMass,
      v.stage / Math.max(1, nStages - 1),
      v.mass / sim.rocket.launchMass,
      sim.flight.steps / this.o.maxEpisodeSteps,
    ];
    const out = new Float32Array(this.obsSize);
    // float32 cast first, then clip, as numpy does (the bounds are exact in float32)
    raw.forEach((x, i) => (out[i] = Math.max(-20, Math.min(20, Math.fround(x)))));
    return out;
  }

  info(): Info {
    const sim = this.sim;
    const v = sim.vehicle;
    const [ux, uy, tx, ty] = sim.localFrame();
    const [peri, apo, energy, ecc] = sim.orbitElements();
    const alt = sim.altitude();
    const rho = sim.planet.density(alt);
    const speed = Math.hypot(v.vx, v.vy);
    const orbit = alt > sim.planet.spaceAltitude && energy < 0.0 && peri > sim.planet.spaceAltitude;
    const terminal = sim.flight.terminal;
    return {
      time: sim.flight.time,
      altitude: alt,
      speed,
      vr: v.vx * ux + v.vy * uy,
      vt: v.vx * tx + v.vy * ty,
      pitchDeg: (sim.pitch() * 180) / Math.PI,
      mass: v.mass,
      stage: v.stage,
      fuel: v.fuel,
      periapsis: peri,
      apoapsis: apo,
      eccentricity: ecc,
      circularity: Math.max(0.0, 1.0 - ecc / this.o.orbitEccScale),
      energy,
      dynamicPressure: 0.5 * rho * speed * speed,
      dvUsed: v.dvUsed,
      dvRemaining: sim.deltaVRemaining(),
      episodeReturn: sim.flight.episodeReturn,
      inSpace: alt > sim.planet.spaceAltitude,
      orbit,
      termination: terminal,
      success: this.isSuccess(orbit),
    };
  }

  protected isSuccess(orbit: boolean): boolean {
    const t = this.sim.flight.terminal;
    if (t !== null && this.success.includes(t)) return true;
    return this.success.length === 1 && this.success[0] === "orbit" && t === "time_limit" && orbit;
  }
}

export class TwoStageToOrbit extends Mission {
  obsSize = 9;
}

export interface OrbitAndReturnOptions {
  orbitFraction: number;
  orbitReward: number;
  descentReward: number;
  landBonus: number;
  landDecay: number;
  padRadius: number;
}

export class OrbitAndReturn extends Mission {
  obsSize = 12;
  override readonly success = ["landed_on_pad"];
  private orbitAngle = 0.0;
  private returning = false;
  private lastAng = Math.PI / 2.0;
  private lastPadD = 0.0;
  private readonly requiredAngle: number;
  private readonly dScale: number;

  constructor(
    sim: Simulation,
    o: MissionOptions,
    private r: OrbitAndReturnOptions,
  ) {
    super(sim, o);
    this.requiredAngle = r.orbitFraction * TWO_PI;
    this.dScale = 2.0 * sim.planet.radius;
  }

  override reset(): void {
    this.orbitAngle = 0.0;
    this.returning = false;
    this.lastAng = Math.PI / 2.0; // polar angle of the pad
    this.lastPadD = 0.0;
  }

  override stepReward(altBefore: number, altAfter: number, _spaceTime: number): number {
    const sim = this.sim;
    const ang = Math.atan2(sim.vehicle.ry, sim.vehicle.rx);
    const dAng = Math.abs(wrapPi(ang - this.lastAng));
    this.lastAng = ang;

    if (!this.returning) {
      let reward = this.climbTerm(altBefore, altAfter);
      const cutoff = sim.planet.spaceAltitude;
      const [peri, , energy, ecc] = sim.orbitElements();
      if (altAfter > cutoff && energy < 0.0 && peri > cutoff) {
        const circ = Math.max(0.0, 1.0 - ecc / this.o.orbitEccScale);
        const heldBefore = Math.min(this.orbitAngle, this.requiredAngle);
        this.orbitAngle += dAng * circ;
        const heldAfter = Math.min(this.orbitAngle, this.requiredAngle);
        reward += (this.r.orbitReward * (heldAfter - heldBefore)) / this.requiredAngle;
        if (this.orbitAngle >= this.requiredAngle) {
          this.returning = true;
          this.lastPadD = this.padDistance();
        }
      }
      return reward;
    }

    const d = this.padDistance();
    let reward = (this.r.descentReward * (this.lastPadD - d)) / this.dScale;
    this.lastPadD = d;
    if (sim.flight.terminal === "landed") {
      const downrange = this.padDownrange();
      reward += this.r.landBonus * Math.exp(-downrange / this.r.landDecay);
      if (downrange <= this.r.padRadius) sim.flight.terminal = "landed_on_pad";
    }
    return reward;
  }

  private padBearing(): number {
    return wrapPi(Math.atan2(this.sim.vehicle.ry, this.sim.vehicle.rx) - Math.PI / 2.0);
  }

  private padDistance(): number {
    return Math.hypot(this.sim.vehicle.rx, this.sim.vehicle.ry - this.sim.planet.radius);
  }

  private padDownrange(): number {
    return this.sim.planet.radius * Math.abs(this.padBearing());
  }

  private progress(): number {
    return Math.min(1.0, this.orbitAngle / this.requiredAngle);
  }

  override obs(): Float32Array {
    const base = super.obs();
    const bearing = this.padBearing();
    base.set([Math.sin(bearing), Math.cos(bearing), this.progress()], 9);
    return base;
  }

  override info(): Info {
    return {
      ...super.info(),
      padBearing: this.padBearing(),
      padDistance: this.padDistance(),
      padDownrange: this.padDownrange(),
      orbitProgress: this.progress(),
      returning: this.returning,
    };
  }
}

/** OrbitalEnv: the Gym-style reset/step loop over a Simulation and a Mission (port of TwoStageToOrbitEnv.step). */

import { wrapPi } from "./kinematics";
import { Mission, OrbitAndReturn, TwoStageToOrbit, type Info, type MissionOptions } from "./missions";
import { PLANETS, ROCKETS, type Planet, type Rocket } from "./presets";
import { Simulation, type FlightState, type VehicleState } from "./simulation";

/** Hover control: throttle = hover * exp(a0 * HOVER_K). */
const HOVER_K = 3.0;

export interface EnvOptions {
  planet?: string | Planet;
  rocket?: string | Rocket;
  autoStage?: boolean;
  stepDuration?: number;
  physicsDt?: number;
  maxEpisodeSteps?: number;
  climbReward?: number;
  spaceRate?: number;
  orbitRate?: number;
  orbitEccScale?: number;
  turnPenalty?: number;
  crashPenalty?: number;
  crashSpeed?: number;
  terminateOnOrbit?: boolean;
  attitudeControl?: boolean;
  hoverControl?: boolean;
  // OrbitAndReturn only
  orbitFraction?: number;
  orbitReward?: number;
  descentReward?: number;
  landBonus?: number;
  landDecay?: number;
  padRadius?: number;
}

export interface EnvState {
  vehicle: Readonly<VehicleState>;
  flight: Readonly<FlightState>;
}

export interface StepResult {
  obs: Float32Array;
  reward: number;
  terminated: boolean;
  truncated: boolean;
  info: Info;
  state: EnvState;
}

export class OrbitalEnv {
  readonly sim: Simulation;
  readonly mission: Mission;
  readonly planet: Planet;
  readonly rocket: Rocket;
  readonly actionSize: number;
  private readonly substeps: number;
  private readonly opts: Required<
    Pick<
      EnvOptions,
      "stepDuration" | "physicsDt" | "maxEpisodeSteps" | "turnPenalty" | "crashPenalty" | "autoStage" | "attitudeControl" | "hoverControl"
    >
  >;

  constructor(id: string, options: EnvOptions = {}) {
    const isReturn = id === "OrbitAndReturn-v0";
    if (!isReturn && id !== "TwoStageToOrbit-v0") throw new Error(`unknown env id: ${id}`);
    const planet = options.planet ?? "easy";
    this.planet = typeof planet === "string" ? PLANETS[planet] : planet;
    const rocket = options.rocket ?? (ROCKETS[this.planet.name] ?? ROCKETS.easy);
    this.rocket = typeof rocket === "string" ? ROCKETS[rocket] : rocket;

    const o = (this.opts = {
      autoStage: options.autoStage ?? true,
      stepDuration: options.stepDuration ?? 1.0,
      physicsDt: options.physicsDt ?? 0.1,
      maxEpisodeSteps: options.maxEpisodeSteps ?? (isReturn ? 5000 : 4000),
      turnPenalty: options.turnPenalty ?? 0.01,
      crashPenalty: options.crashPenalty ?? 100.0,
      attitudeControl: options.attitudeControl ?? true,
      hoverControl: options.hoverControl ?? false,
    });
    this.substeps = Math.max(1, Math.round(o.stepDuration / o.physicsDt));
    this.actionSize = (o.attitudeControl ? 3 : 2) + (o.autoStage ? 0 : 1);

    this.sim = new Simulation(this.planet, this.rocket, {
      autoStage: o.autoStage,
      physicsDt: o.physicsDt,
      crashSpeed: options.crashSpeed ?? 5.0,
    });
    const m: MissionOptions = {
      maxEpisodeSteps: o.maxEpisodeSteps,
      climbReward: options.climbReward ?? 100.0,
      spaceRate: options.spaceRate ?? 1.0,
      orbitRate: options.orbitRate ?? 1.0,
      orbitEccScale: options.orbitEccScale ?? 0.25,
      crashPenalty: o.crashPenalty,
      terminateOnOrbit: isReturn ? false : (options.terminateOnOrbit ?? false),
      stepDuration: o.stepDuration,
    };
    this.mission = isReturn
      ? new OrbitAndReturn(this.sim, m, {
          orbitFraction: options.orbitFraction ?? 0.5,
          orbitReward: options.orbitReward ?? 100.0,
          descentReward: options.descentReward ?? 100.0,
          landBonus: options.landBonus ?? 300.0,
          landDecay: options.landDecay ?? 10_000.0,
          padRadius: options.padRadius ?? 500.0,
        })
      : new TwoStageToOrbit(this.sim, m);
  }

  /** The planet-centred physics is deterministic: neither mission draws random numbers, so `seed` has no effect. */
  reset(_seed?: number): { obs: Float32Array; info: Info; state: EnvState } {
    this.sim.reset();
    this.mission.reset();
    return { obs: this.mission.obs(), info: this.mission.info(), state: this.state() };
  }

  step(action: ArrayLike<number>): StepResult {
    const { sim, mission, opts } = this;
    if (sim.flight.terminal !== null) throw new Error("step() called on a finished episode; call reset()");
    const a = Array.from(action);
    const v = sim.vehicle;
    const maxRate = this.rocket.maxTurnRate;

    let throttle: number;
    if (opts.hoverControl) {
      throttle = a[0] <= -0.98 ? 0.0 : Math.min(1, Math.max(0, sim.hoverThrottle() * Math.exp(a[0] * HOVER_K)));
    } else {
      throttle = Math.min(1, Math.max(0, (a[0] + 1.0) * 0.5));
    }

    let turnRate = 0.0;
    let turnCmd = 0.0;
    let stageChannel: number;
    if (opts.attitudeControl) {
      // a[1:3] is the desired thrust direction (radial, tangential); fixed in world axes for the whole step
      const [ux, uy, tx, ty] = sim.localFrame();
      const wx = a[1] * ux + a[2] * tx;
      const wy = a[1] * uy + a[2] * ty;
      v.targetTheta = Math.hypot(wx, wy) > 1e-6 ? Math.atan2(wy, wx) : v.theta;
      stageChannel = 3;
    } else {
      turnCmd = Math.min(1, Math.max(-1, a[1]));
      turnRate = turnCmd * maxRate;
      stageChannel = 2;
    }
    if (!opts.autoStage && a.length > stageChannel && a[stageChannel] > 0.0) sim.nextStage();

    const thetaBefore = v.theta;
    const altBefore = sim.altitude();
    let spaceTime = 0.0;
    for (let i = 0; i < this.substeps; i++) {
      if (opts.attitudeControl) {
        const err = wrapPi(v.targetTheta - v.theta);
        turnRate = Math.max(-maxRate, Math.min(maxRate, err / opts.physicsDt));
      }
      sim.substep(throttle, turnRate);
      if (sim.altitude() > this.planet.spaceAltitude) spaceTime += opts.physicsDt;
      if (sim.flight.terminal !== null) break;
    }

    const f = sim.flight;
    f.steps += 1;
    f.trail.push([v.rx, v.ry]);
    if (f.trail.length > 6000) f.trail.splice(0, 2000);
    const altAfter = sim.altitude();
    let reward = mission.stepReward(altBefore, altAfter, spaceTime);
    if (opts.attitudeControl) {
      const slew = Math.abs(wrapPi(v.theta - thetaBefore)) / Math.max(1e-9, maxRate * opts.stepDuration);
      reward -= opts.turnPenalty * Math.min(1.0, slew) * opts.stepDuration;
    } else {
      reward -= opts.turnPenalty * Math.abs(turnCmd) * opts.stepDuration;
    }
    if (f.terminal === "crashed") reward -= opts.crashPenalty;
    reward += mission.postStep(altAfter);

    const terminated = f.terminal !== null;
    const truncated = !terminated && f.steps >= opts.maxEpisodeSteps;
    if (truncated) f.terminal = "time_limit";
    f.episodeReturn += reward;
    return { obs: mission.obs(), reward, terminated, truncated, info: mission.info(), state: this.state() };
  }

  state(): EnvState {
    return { vehicle: this.sim.vehicle, flight: this.sim.flight };
  }
}

export function makeEnv(id: string, options: EnvOptions = {}): OrbitalEnv {
  return new OrbitalEnv(id, options);
}

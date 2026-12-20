/**
 * The training aids of the landing task as optional wrappers (port of orbital_gym_baselines/rl/wrappers.py, decision
 * 0012). A PracticeEnv is the native task; `referenceRecipe(practice)` composes the shaped reward, the guidance
 * channels and the lander action frame that the trained policies (ppo-zem-v15, ppo-v1-legs-ft2) were trained on.
 */

import { shortId } from "./ids";
import type { Env, EnvState, StepResult } from "./env";
import { Guidance } from "./guidance";
import type { Info, ResetOptions } from "./missions";
import type { PracticeEnv } from "./practice";

export interface RewardConfig {
  wDist: number;
  dScale: number;
  wSpeed: number;
  vScale: number;
  wMiss: number;
  missScale: number;
  onSite: number;
  softBase: number;
  softNear: number;
  softScale: number;
  crashMin: number;
  crashMax: number;
  crashVRef: number;
  fail: number;
  fuel: number;
  hoverAlt: number;
  hoverCost: number;
}

/** The reference reward (EXPERIMENTS.md, ppo-zem-v15). */
export const REFERENCE_REWARD: RewardConfig = {
  wDist: 2.0,
  dScale: 400_000.0,
  wSpeed: 1.0,
  vScale: 1_100.0,
  wMiss: 2.0,
  missScale: 20_000.0,
  onSite: 10.0,
  softBase: 1.0,
  softNear: 4.0,
  softScale: 20_000.0,
  crashMin: 4.0,
  crashMax: 10.0,
  crashVRef: 300.0,
  fail: 10.0,
  fuel: 0.0005,
  hoverAlt: 500.0,
  hoverCost: 0.02,
};

/** The reference reward with the scales of the practice id's body. */
export function referenceReward(id: string): RewardConfig {
  return shortId(id).startsWith("Mars")
    ? { ...REFERENCE_REWARD, dScale: 850_000.0, vScale: 934.0, missScale: 50_000.0, softScale: 50_000.0 }
    : REFERENCE_REWARD;
}

type Reset = { obs: Float32Array; info: Info; state: EnvState };

function guidanceOf(p: PracticeEnv): Guidance {
  const sim = p.inner.sim;
  const { vehicle: v, flight: f } = sim;
  return new Guidance(
    p.landing.targetBody, f.time, v.rx, v.ry, v.vx, v.vy, p.landing.siteAngle,
    sim.rocket.stages[v.stage].thrust / v.mass, sim.deltaVRemaining(),
  );
}

/** Potential-based shaping toward the site plus a terminal outcome term; the native reward goes to info.nativeReward. */
export class ShapedLandingReward implements Env {
  readonly actionSize = 3;
  private phi = 0.0;

  constructor(
    private readonly env: Env,
    readonly practice: PracticeEnv,
    readonly rc: RewardConfig = referenceReward(practice.id),
  ) {}

  private potential(): number {
    const { rc, practice: p } = this;
    const phi = (-rc.wDist * p.landing.siteDistance()) / rc.dScale - (rc.wSpeed * p.relSpeed()) / rc.vScale;
    // asinh-shaped miss term: in orbit the stop-and-drop virtual miss, a continuous timing gradient while coasting
    return phi + guidanceOf(p).missPotential(rc.wMiss, rc.missScale);
  }

  reset(seed?: number, options?: ResetOptions): Reset {
    const r = this.env.reset(seed, options);
    this.phi = this.potential();
    return r;
  }

  step(action: ArrayLike<number>): StepResult {
    const { rc, practice: p } = this;
    const { vehicle: v, flight: f } = p.inner.sim;
    const dvBefore = v.dvUsed;
    const r = this.env.step(action);
    const done = r.terminated || r.truncated;
    const term = r.info.termination as string | null;
    const phiNew = done ? 0.0 : this.potential();
    // difference form, not gamma*phi' - phi: a negative potential would pay for staying alive
    let reward = phiNew - this.phi;
    this.phi = phiNew;
    reward -= rc.fuel * (v.dvUsed - dvBefore);
    const onLegs = (p.landing as { contact?: boolean }).contact === true;
    if (rc.hoverCost > 0.0 && !done && !onLegs && p.landing.targetBody.altitude(v.rx, v.ry, f.time) < rc.hoverAlt) {
      reward -= rc.hoverCost;
    }
    const miss = p.landing.siteDistance();
    if (term === p.task.onSite) reward += rc.onSite;
    else if (term !== null && p.task.soft.includes(term)) reward += rc.softBase + rc.softNear * Math.exp(-miss / rc.softScale);
    else if (term === "crashed") reward -= rc.crashMin + (rc.crashMax - rc.crashMin) * Math.min(1.0, p.relSpeed() / rc.crashVRef);
    else if (done) reward -= rc.fail;
    return { ...r, reward, info: { ...r.info, nativeReward: r.reward } };
  }
}

/** Appends the eight zero-effort guidance channels to the observation. */
export class GuidanceChannels implements Env {
  readonly actionSize = 3;

  constructor(
    private readonly env: Env,
    readonly practice: PracticeEnv,
  ) {}

  private extend(obs: Float32Array): Float32Array {
    const out = new Float32Array(obs.length + Guidance.N_CHANNELS);
    out.set(obs);
    out.set(guidanceOf(this.practice).channels(), obs.length);
    return out;
  }

  reset(seed?: number, options?: ResetOptions): Reset {
    const r = this.env.reset(seed, options);
    return { ...r, obs: this.extend(r.obs) };
  }

  step(action: ArrayLike<number>): StepResult {
    const r = this.env.step(action);
    return { ...r, obs: this.extend(r.obs) };
  }
}

/**
 * The policy's (throttle, up, east) in the body frame -> the env's (throttle, radial, tangential), float32.
 * Only the "exp" throttle map (the throttle channel passes straight through, clipped), the one the shipped
 * policies use.
 */
export class LanderActionFrame implements Env {
  readonly actionSize = 3;

  constructor(
    private readonly env: Env,
    readonly practice: PracticeEnv,
  ) {}

  action(action: ArrayLike<number>): number[] {
    const sim = this.practice.inner.sim;
    const v = sim.vehicle;
    const a0 = Math.min(1, Math.max(-1, action[0]));
    const [mx, my] = this.practice.landing.targetBody.position(sim.flight.time);
    const px = v.rx - mx;
    const py = v.ry - my;
    const d = Math.max(1.0, Math.hypot(px, py));
    const upx = px / d;
    const upy = py / d;
    const wx = action[1] * upx + action[2] * upy; // east = (uy, -ux)
    const wy = action[1] * upy + action[2] * -upx;
    const [ux, uy, tx, ty] = sim.localFrame();
    return [a0, wx * ux + wy * uy, wx * tx + wy * ty].map(Math.fround);
  }

  reset(seed?: number, options?: ResetOptions): Reset {
    return this.env.reset(seed, options);
  }

  step(action: ArrayLike<number>): StepResult {
    return this.env.step(this.action(action));
  }
}

export interface RecipeOptions {
  reward?: RewardConfig;
  /** Append the guidance channels (default true). */
  extraObs?: boolean;
}

/** The training aids of the reference result around a practice env: v15's observations, actions and rewards. */
export function referenceRecipe(practice: PracticeEnv, o: RecipeOptions = {}): Env {
  let env: Env = new ShapedLandingReward(practice, practice, o.reward);
  if (o.extraObs ?? true) env = new GuidanceChannels(env, practice);
  return new LanderActionFrame(env, practice);
}

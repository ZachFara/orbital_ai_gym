/**
 * The practice ids MoonLandingFromOrbit-v0/-v1 and MarsLandingFromOrbit-v0: a powered landing from a parking
 * orbit, started from shipped expert states (port of orbital_gym/rl/landing.py: LandingEnv, FromOrbit).
 *
 * Reset picks a start state with numpy's RNG (see rng.ts), so a seed gives the same episode as Python. The
 * start-state banks are web/data/*.bin.gz, made from orbital_gym/data/*.npz by web/scripts/build_starts.py.
 */

import type { EnvState, Env, StepResult } from "./env";
import { OrbitalEnv } from "./env";
import { Guidance } from "./guidance";
import { wrapPi } from "./kinematics";
import type { Info, ResetOptions } from "./missions";
import type { Landing } from "./moonMars";
import { Generator } from "./rng";

// --- the start-state bank ---------------------------------------------------------

export interface BankHeader {
  version: number;
  bank: string;
  n: number;
  orbitEntry: number;
  descentLen: number;
  maxTtl: number;
  const: Record<string, number>;
  columns: string[];
}

/** Expert states for every step of the pilot's from-orbit segment, for many sites. */
export class StartBank {
  readonly byTtl = new Map<number, number[]>();
  readonly ttls: number[];

  constructor(
    readonly header: BankHeader,
    private readonly cols: Record<string, Float64Array>,
  ) {
    const ttl = this.column("ttl");
    for (let i = 0; i < header.n; i++) {
      const rows = this.byTtl.get(ttl(i));
      if (rows) rows.push(i);
      else this.byTtl.set(ttl(i), [i]);
    }
    this.ttls = [...this.byTtl.keys()].sort((a, b) => a - b);
  }

  column(name: string): (i: number) => number {
    const c = this.cols[name];
    if (c) return (i) => c[i];
    const k = this.header.const[name];
    if (k === undefined) throw new Error(`start bank has no column ${name}`);
    return () => k;
  }

  get(name: string, i: number): number {
    return this.column(name)(i);
  }
}

/** Parse a bank file (see web/scripts/build_starts.py); gzip is detected and undone with DecompressionStream. */
export async function parseBank(data: ArrayBuffer | Uint8Array): Promise<StartBank> {
  let bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
  if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
    const stream = new Blob([bytes as BlobPart]).stream().pipeThrough(new DecompressionStream("gzip"));
    bytes = new Uint8Array(await new Response(stream).arrayBuffer());
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const hlen = view.getUint32(0, true);
  const header: BankHeader = JSON.parse(new TextDecoder().decode(bytes.subarray(4, 4 + hlen)));
  if (header.version !== 1) throw new Error(`unsupported start bank version ${header.version}`);
  let off = 4 + hlen + ((8 - ((4 + hlen) % 8)) % 8);
  const cols: Record<string, Float64Array> = {};
  for (const name of header.columns) {
    // copy: the slice need not be 8-aligned in the caller's buffer
    cols[name] = new Float64Array(bytes.slice(off, off + 8 * header.n).buffer);
    off += 8 * header.n;
  }
  return new StartBank(header, cols);
}

export async function loadBank(url: string | URL): Promise<StartBank> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`cannot load ${url}: ${r.status}`);
  return parseBank(await r.arrayBuffer());
}

// --- tasks and reward -----------------------------------------------------------------

interface RewardConfig {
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

/** The reference reward (EXPERIMENTS.md, ppo-zem-v15) that the registered practice ids freeze. */
const REFERENCE: RewardConfig = {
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

interface Task {
  mission: "ToMoon-v0" | "ToMoon-v1" | "ToMars-v0";
  maxSteps: number;
  onSite: string;
  soft: string[];
  siteSigmaMax: number; // rad; cap on the descent-start site offset
  window: number; // steps an episode may take from parking-orbit entry
  reward: RewardConfig;
}

const MOON: Task = {
  mission: "ToMoon-v0",
  maxSteps: 12_000,
  onSite: "landed_moon_site",
  soft: ["landed_moon", "landed_moon_site"],
  siteSigmaMax: 0.04,
  window: 1_800,
  reward: REFERENCE,
};

export const PRACTICE_TASKS: Record<string, Task> = {
  "MoonLandingFromOrbit-v0": MOON,
  "MoonLandingFromOrbit-v1": { ...MOON, mission: "ToMoon-v1" },
  "MarsLandingFromOrbit-v0": {
    mission: "ToMars-v0",
    maxSteps: 20_000,
    onSite: "landed_mars_site",
    soft: ["landed_mars", "landed_mars_site"],
    siteSigmaMax: 0.047,
    window: 5_200,
    reward: { ...REFERENCE, dScale: 850_000.0, vScale: 934.0, missScale: 50_000.0, softScale: 50_000.0 },
  },
};

export interface PracticeOptions {
  /** Start-state bank for this id (parseBank/loadBank of web/data/{moon_v0,moon_v1,mars_v0}.bin.gz). */
  bank: StartBank;
  /** 0 = the last metres before touchdown, 1 = anywhere from parking-orbit entry. */
  level?: number;
  /** How far the site is re-randomised from the expert's. */
  siteNoise?: number;
  /** Include the eight zero-effort guidance channels. */
  extraObs?: boolean;
  /** Every episode starts at parking-orbit entry, no noise: the evaluation distribution. */
  nominal?: boolean;
  seed?: number;
}

const STATE_NOISE = 1.0;
const WINDOW_SLACK = 400;

/** Python's round(): half to even. */
function pyRound(x: number): number {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

export class PracticeEnv implements Env {
  readonly actionSize = 3;
  readonly inner: OrbitalEnv;
  readonly bank: StartBank;
  private readonly task: Task;
  private readonly landing: Landing;
  private rng: Generator;
  private readonly level: number;
  private readonly siteNoise: number;
  private readonly extraObs: boolean;
  private readonly nominal: boolean;
  private t = 0;
  private cap: number;
  private phi = 0.0;
  private dv0 = 0.0;
  private startTtl = 0;
  private startInOrbit = false;

  constructor(
    readonly id: string,
    o: PracticeOptions,
  ) {
    const task = PRACTICE_TASKS[id];
    if (!task) throw new Error(`unknown practice id: ${id}`);
    this.task = task;
    this.bank = o.bank;
    this.level = o.level ?? 1.0;
    this.siteNoise = o.siteNoise ?? 1.0;
    this.extraObs = o.extraObs ?? true;
    this.nominal = o.nominal ?? false;
    this.inner = new OrbitalEnv(task.mission, { maxEpisodeSteps: task.maxSteps, hoverControl: true });
    this.landing = this.inner.mission as Landing;
    this.rng = new Generator(o.seed ?? Math.floor(Math.random() * 2 ** 32));
    this.cap = task.window;
  }

  // --- start states ----------------------------------------------------------------

  /** How far before touchdown (in expert steps) an episode may start at this level. */
  private ttlCap(): number {
    const lam = this.level;
    const d = this.bank.header.descentLen;
    const T = this.bank.header.maxTtl;
    const d0 = d - 30;
    const d1 = d + 40;
    if (lam <= 0.5) return pyRound(15 + (d0 - 15) * (lam / 0.5) ** 1.5);
    if (lam <= 0.65) return pyRound(d0 + ((d1 - d0) * (lam - 0.5)) / 0.15);
    return pyRound(d1 + ((T - d1) * (lam - 0.65)) / 0.35);
  }

  private sampleEntry(): number {
    const { ttls, byTtl } = this.bank;
    const cap = this.ttlCap();
    // half the episodes start in the newest 15% of the allowed range, the rest anywhere below it
    const t = this.rng.random() < 0.5 ? this.rng.uniform(0.85 * cap, cap) : this.rng.uniform(1, cap);
    let lo = 0; // searchsorted, side left
    let hi = ttls.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (ttls[mid] < t) lo = mid + 1;
      else hi = mid;
    }
    const cands = byTtl.get(ttls[Math.min(Math.max(lo, 0), ttls.length - 1)])!;
    return cands[this.rng.integers(cands.length)];
  }

  /** Put row `i` of the bank into the simulation and the mission. */
  private restore(i: number): void {
    const b = this.bank;
    const g = (k: string) => b.get(k, i);
    const { vehicle: v, flight: f } = this.inner.sim;
    Object.assign(v, {
      rx: g("rx"), ry: g("ry"), vx: g("vx"), vy: g("vy"), theta: g("theta"), targetTheta: g("targetTheta"),
      stage: g("stage"), fuel: g("fuel"), mass: g("mass"), dvUsed: g("dvUsed"), throttleActual: g("throttleActual"),
      airborne: g("airborne") !== 0, debris: null,
    });
    f.time = g("time");
    f.steps = g("steps");
    const m = this.landing as Landing & { contact?: boolean; hold?: number; contactPhi?: number };
    m.orbitAngle = g("orbitAngle");
    m.transfer = g("transfer") !== 0;
    if ("contact" in m) {
      m.contact = g("contact") !== 0;
      m.hold = g("hold");
      m.contactPhi = g("contactPhi");
    }
  }

  private place(): void {
    const { vehicle: v, flight: f } = this.inner.sim;
    let site: number;
    if (this.nominal) {
      this.restore(this.bank.header.orbitEntry);
      site = this.rng.uniform(-Math.PI, Math.PI);
      this.startTtl = this.bank.header.maxTtl;
    } else {
      const i = this.sampleEntry();
      this.restore(i);
      this.startTtl = this.bank.get("ttl", i);
      this.startInOrbit = this.bank.get("isOrbit", i) !== 0;
      const lam = this.level;
      if (this.startInOrbit) {
        site = this.rng.uniform(-Math.PI, Math.PI);
      } else {
        // off-nominal site: a diversion whose size grows with level
        const sig = this.siteNoise * Math.min(this.task.siteSigmaMax, 0.002 + 0.12 * lam);
        site = this.bank.get("touch", i) + this.rng.normal(0.0, sig);
      }
      if (STATE_NOISE > 0.0) this.perturb(lam);
    }
    this.landing.setSiteAngle(wrapPi(site));
    this.landing.lastSiteD = this.landing.siteDistance();
    this.landing.lastAng = Math.atan2(v.ry, v.rx);
    f.episodeReturn = 0.0;
    f.terminal = null;
    v.debris = null;
    f.trail = [[v.rx, v.ry]];
  }

  private perturb(lam: number): void {
    const sim = this.inner.sim;
    const { vehicle: v, flight: f } = sim;
    const body = this.landing.targetBody;
    const [mx, my] = body.position(f.time);
    const px = v.rx - mx;
    const py = v.ry - my;
    const d = Math.hypot(px, py);
    const malt = d - body.radius;
    const sv = STATE_NOISE * (0.5 + 15.0 * lam); // m/s
    const sp = STATE_NOISE * (0.02 * malt + 5.0 + 500.0 * lam); // m
    v.vx += this.rng.normal(0.0, sv);
    v.vy += this.rng.normal(0.0, sv);
    // radial: keep clear of the ground; tangential: slide along the surface
    const dr = this.rng.normal(0.0, 0.3 * sp);
    const dt = this.rng.normal(0.0, sp);
    const newAlt = Math.max(20.0, malt + dr);
    const ang = Math.atan2(py, px) + dt / d;
    const rNew = body.radius + newAlt;
    v.rx = mx + rNew * Math.cos(ang);
    v.ry = my + rNew * Math.sin(ang);
    v.theta += this.rng.normal(0.0, 0.05 + 0.2 * lam);
    v.targetTheta = v.theta;
    // fuel: a little less or more than the expert had (never below 15%)
    const s = sim.rocket.stages[v.stage];
    let fuel = v.fuel * (1.0 + this.rng.normal(0.0, 0.1 * lam));
    fuel = Math.min(s.propMass, Math.max(0.15 * s.propMass, fuel));
    v.mass += fuel - v.fuel;
    v.fuel = fuel;
  }

  // --- Gym API ----------------------------------------------------------------------

  reset(seed?: number, options?: ResetOptions): { obs: Float32Array; info: Info; state: EnvState } {
    if (seed !== undefined) this.rng = new Generator(seed);
    this.place();
    const u = this.landing;
    if (options?.siteAngle !== undefined) {
      u.setSiteAngle(options.siteAngle);
      u.lastSiteD = u.siteDistance();
    }
    this.t = 0;
    // an orbit start with a re-randomised site may need a full orbit of waiting first, so it gets the whole window
    this.cap =
      this.nominal || this.startInOrbit
        ? this.task.window
        : Math.min(this.task.window, Math.trunc(this.startTtl) + WINDOW_SLACK);
    this.phi = this.potential();
    this.dv0 = this.inner.sim.vehicle.dvUsed;
    return { obs: this.obs(), info: this.info(this.inner.mission.info(), 0.0), state: this.inner.state() };
  }

  private guidance(): Guidance {
    const { vehicle: v, flight: f } = this.inner.sim;
    const sim = this.inner.sim;
    return new Guidance(
      this.landing.targetBody, f.time, v.rx, v.ry, v.vx, v.vy, this.landing.siteAngle,
      sim.rocket.stages[v.stage].thrust / v.mass, sim.deltaVRemaining(),
    );
  }

  private relSpeed(): number {
    const { vehicle: v, flight: f } = this.inner.sim;
    return this.landing.targetBody.relativeSpeed(v.rx, v.ry, v.vx, v.vy, f.time);
  }

  private potential(): number {
    const rc = this.task.reward;
    const phi = (-rc.wDist * this.landing.siteDistance()) / rc.dScale - (rc.wSpeed * this.relSpeed()) / rc.vScale;
    // asinh-shaped miss term: in orbit the stop-and-drop virtual miss, a continuous timing gradient while coasting
    return phi + this.guidance().missPotential(rc.wMiss, rc.missScale);
  }

  /** The policy's (throttle, up, east) in the body frame -> the env's (throttle, radial, tangential), float32. */
  private envAction(action: ArrayLike<number>): number[] {
    const sim = this.inner.sim;
    const v = sim.vehicle;
    const a0 = Math.min(1, Math.max(-1, action[0])); // 'exp' throttle map: passed straight through
    const [mx, my] = this.landing.targetBody.position(sim.flight.time);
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

  step(action: ArrayLike<number>): StepResult {
    const u = this.inner;
    const rc = this.task.reward;
    const dvBefore = u.sim.vehicle.dvUsed;
    const r = u.step(this.envAction(action));
    this.t += 1;
    let term = r.info.termination as string | null;
    let truncated = r.truncated;
    let info = r.info;
    if (!r.terminated && !truncated && this.t >= this.cap) {
      truncated = true;
      term = "window_limit";
      info = { ...info, termination: term };
    }
    const done = r.terminated || truncated;
    const phiNew = done ? 0.0 : this.potential();
    // difference form, not gamma*phi' - phi: a negative potential would pay for staying alive
    let reward = phiNew - this.phi;
    this.phi = phiNew;
    const { vehicle: v, flight: f } = u.sim;
    reward -= rc.fuel * (v.dvUsed - dvBefore);
    const onLegs = (this.landing as Landing & { contact?: boolean }).contact === true;
    if (rc.hoverCost > 0.0 && !done && !onLegs && this.landing.targetBody.altitude(v.rx, v.ry, f.time) < rc.hoverAlt) {
      reward -= rc.hoverCost;
    }
    const miss = this.landing.siteDistance();
    if (term === this.task.onSite) reward += rc.onSite;
    else if (term !== null && this.task.soft.includes(term)) reward += rc.softBase + rc.softNear * Math.exp(-miss / rc.softScale);
    else if (term === "crashed") reward -= rc.crashMin + (rc.crashMax - rc.crashMin) * Math.min(1.0, this.relSpeed() / rc.crashVRef);
    else if (done) reward -= rc.fail;
    return { obs: this.obs(), reward, terminated: r.terminated, truncated, info: this.info(info, r.reward), state: r.state };
  }

  private obs(): Float32Array {
    const base = this.inner.mission.obs();
    const n = base.length;
    const out = new Float32Array(n + 1 + (this.extraObs ? Guidance.N_CHANNELS : 0));
    out.set(base);
    out[n] = (this.cap - this.t) / Math.max(1, this.task.window);
    if (this.extraObs) out.set(this.guidance().channels(), n + 1);
    return out;
  }

  private info(info: Info, nativeReward: number): Info {
    const u = this.inner.sim;
    const term = info.termination as string | null;
    const onSite = term === this.task.onSite;
    const siteDistance = this.landing.siteDistance();
    return {
      ...info,
      nativeReward,
      nativeReturn: u.flight.episodeReturn,
      startTtl: this.startTtl,
      level: this.level,
      onSite,
      success: onSite,
      soft: term !== null && this.task.soft.includes(term),
      siteDistance,
      missKm: siteDistance / 1000.0,
      relSpeed: this.relSpeed(),
      dvSpent: u.vehicle.dvUsed - this.dv0,
    };
  }
}

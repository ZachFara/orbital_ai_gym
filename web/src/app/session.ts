/** One run: the env, who is flying it (keyboard/touch, recorded autopilot, trained policy, or a shared log), and its action log. */

import { makeEnv, type Env, type OrbitalEnv } from "../env";
import type { Info } from "../missions";
import { PRACTICE_TASKS, PracticeEnv, parseBank } from "../practice";
import { parsePolicy, type Policy } from "../policy";
import { referenceRecipe } from "../recipe";
import type { VehicleState } from "../simulation";
import { interpolate } from "../render/source";
import { byId } from "./catalog";
import { shortId } from "../ids";
import { MAX_LOG_STEPS, type RunState } from "./state";

// Heavy assets are separate lazy chunks: only the picked mission's replay, bank and policy are ever fetched.
const replays = import.meta.glob("../../../tests/golden/replays/*.json.gz", { query: "?url", import: "default" }) as Record<string, () => Promise<string>>;
const data = import.meta.glob("../../data/*.bin.gz", { query: "?url", import: "default" }) as Record<string, () => Promise<string>>;
const find = (m: Record<string, () => Promise<string>>, name: string) => Object.entries(m).find(([k]) => k.endsWith(`/${name}`))?.[1];

async function fetchBytes(load: (() => Promise<string>) | undefined, what: string): Promise<Uint8Array> {
  if (!load) throw new Error(`${what} is not part of this build`);
  const r = await fetch(await load());
  if (!r.ok) throw new Error(`cannot load ${what}: ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
}

async function gunzipIfNeeded(b: Uint8Array): Promise<Uint8Array> {
  if (b[0] !== 0x1f || b[1] !== 0x8b) return b; // some servers already undo the gzip
  return new Uint8Array(await new Response(new Blob([b as BlobPart]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
}

interface Replay {
  actions: Float32Array;
  dim: number;
  site: number;
}
async function loadReplay(id: string): Promise<Replay> {
  const g = JSON.parse(new TextDecoder().decode(await gunzipIfNeeded(await fetchBytes(find(replays, `${shortId(id)}.json.gz`), `the ${id} autopilot`))));
  const buf = Uint8Array.from(atob(g.actions_f32_b64), (c) => c.charCodeAt(0));
  return { actions: new Float32Array(buf.buffer), dim: g.action_dim, site: g.site };
}

/** What the player is commanding this frame. */
export interface Control {
  throttle: number; // 0..1
  heading: number; // rad from the local vertical toward east
  stage: boolean; // staging request (consumed by the step)
}

export const HAS_REPLAY = (id: string): boolean => !byId(id)?.practice;
export const HAS_POLICY = (id: string): boolean => !!byId(id)?.practice?.policy;
const q = (x: number) => Math.max(-127, Math.min(127, Math.round(x * 127)));

export class Session {
  info!: Info;
  prev!: VehicleState;
  prevTime = 0;
  acc = 0;
  stepNo = 0;
  ended = false;
  termination: string | null = null;
  /** The Fly log: int8 rows of [a0, radial, tangential, stage]. */
  readonly log: Int8Array[] = [];
  private obs!: Float32Array;
  inner!: OrbitalEnv;
  private env!: Env;
  private replay?: Replay;
  private policy?: Policy;
  private sharedLog?: Int8Array[];
  private practice = false;
  /** Practice runs start mid-mission: report this run's own time and dv. */
  t0 = 0;
  private dv0 = 0;

  private constructor(readonly cfg: RunState) {}

  /** `cfg.mode` "fly" with a `log` replays that flight; "auto" replays the recorded Python pilot; "ai" runs the policy. */
  static async create(cfg: RunState): Promise<Session> {
    const s = new Session(cfg);
    await s.init();
    return s;
  }

  get playing(): "fly" | "log" | "auto" | "ai" {
    return this.cfg.mode === "fly" && this.sharedLog ? "log" : this.cfg.mode;
  }
  get autoStage(): boolean {
    return !(this.cfg.mode === "fly" || this.sharedLog) || this.practice;
  }

  private async init(): Promise<void> {
    const { env: id, mode } = this.cfg;
    const m = byId(id);
    if (!m) throw new Error(`unknown mission ${id}`);
    this.practice = !!m.practice;
    let siteOpt: { siteAngle: number } | undefined = this.cfg.site === undefined ? undefined : { siteAngle: this.cfg.site };
    if (this.practice) {
      const bank = await parseBank(await fetchBytes(find(data, `${m.practice!.bank}.bin.gz`), "start states"));
      // the reference recipe: the body-frame actions of the keys and the policy, and the observations it was trained on
      const practice = new PracticeEnv(id, { bank, nominal: true });
      this.env = referenceRecipe(practice);
      this.inner = practice.inner;
      siteOpt = undefined; // a practice site comes from the seed
      if (mode === "ai") {
        if (!m.practice!.policy) throw new Error("no trained AI for this mission yet");
        this.policy = await parsePolicy(await fetchBytes(find(data, `${m.practice!.policy}.bin.gz`), "the trained AI"));
      }
    } else {
      if (mode === "ai") throw new Error("the trained AI only lands the practice missions");
      if (mode === "auto") {
        this.replay = await loadReplay(id);
        siteOpt = { siteAngle: this.replay.site };
      }
      const flying = mode === "fly";
      this.env = makeEnv(id, flying ? { autoStage: false, maxEpisodeSteps: MAX_LOG_STEPS } : {});
      this.inner = this.env as OrbitalEnv;
    }
    if (mode === "fly" && this.cfg.log?.length) this.sharedLog = this.cfg.log;
    const r = this.env.reset(this.cfg.seed, siteOpt);
    this.info = r.info;
    this.obs = r.obs;
    this.prev = { ...this.inner.sim.vehicle };
    this.prevTime = this.inner.sim.flight.time;
    this.t0 = this.prevTime;
    this.dv0 = this.inner.sim.vehicle.dvUsed;
  }

  /** The landing-site angle of this run (so Share can pin it), for the missions that have one. */
  get site(): number | undefined {
    return (this.inner.mission as unknown as { siteAngle?: number }).siteAngle;
  }

  private nextAction(c: Control): number[] {
    const mode = this.playing;
    if (mode === "ai") return this.policy!.act(this.obs);
    if (mode === "auto") {
      const r = this.replay!;
      if (this.stepNo >= r.actions.length / r.dim) return [-1, 1, 0];
      return Array.from(r.actions.subarray(this.stepNo * r.dim, (this.stepNo + 1) * r.dim));
    }
    let row: Int8Array;
    if (mode === "log") row = this.sharedLog![this.stepNo] ?? Int8Array.of(-127, 127, 0, 0);
    else {
      const v = this.inner.sim.vehicle;
      const spent = v.fuel <= 0 && v.stage < this.inner.rocket.stages.length - 1;
      const t = this.practice ? (c.throttle < 0.02 ? -1 : (c.throttle - 0.4) * 1.67) : c.throttle * 2 - 1;
      row = Int8Array.of(q(Math.max(-1, Math.min(1, t))), q(Math.cos(c.heading)), q(Math.sin(c.heading)), c.stage || spent ? 1 : 0);
      this.log.push(row);
    }
    return Array.from(row, (x) => x / 127);
  }

  step(c: Control): void {
    if (this.ended) return;
    this.prev = { ...this.inner.sim.vehicle, debris: this.inner.sim.vehicle.debris && { ...this.inner.sim.vehicle.debris } };
    this.prevTime = this.inner.sim.flight.time;
    const r = this.env.step(this.nextAction(c));
    this.stepNo++;
    this.info = r.info;
    this.obs = r.obs;
    if (r.terminated || r.truncated) {
      this.ended = true;
      this.termination = (r.info.termination as string | null) ?? "time_limit";
    }
  }

  /** Advance by `steps` sim steps (fractional carry), at most `cap` per call. */
  advance(steps: number, c: Control, cap = 400): void {
    if (this.ended) return;
    this.acc += steps;
    for (let n = 0; this.acc >= 1 && n < cap && !this.ended; n++, this.acc -= 1) this.step(c);
    if (this.ended) this.acc = 1;
  }

  /** The vehicle and clock to draw (interpolated between the last two steps). */
  view(): { vehicle: VehicleState; time: number } {
    const a = this.ended ? 1 : Math.min(1, this.acc);
    const cur = this.inner.sim;
    return { vehicle: interpolate(this.prev, cur.vehicle, a), time: this.prevTime + (cur.flight.time - this.prevTime) * a };
  }

  stats(): { termination: string; ret: number; dv: number; time: number; success: boolean } {
    const { flight, vehicle } = this.inner.sim;
    return { termination: this.termination ?? "", ret: flight.episodeReturn, dv: vehicle.dvUsed - this.dv0, time: flight.time - this.t0, success: this.info.success === true };
  }
}

export { PRACTICE_TASKS };

/// <reference types="vite/client" />
/** Dev page: mission picker, keyboard flight, replayed demo flights, warp. `npm run dev`. */

import { makeEnv, type Env, type OrbitalEnv } from "../env";
import type { Info } from "../missions";
import { PRACTICE_TASKS, PracticeEnv, parseBank } from "../practice";
import { LanderActionFrame } from "../recipe";
import { Renderer } from "../render/renderer";
import { interpolate, sourceFromEnv } from "../render/source";
import type { VehicleState } from "../simulation";

const MISSIONS = ["TwoStageToOrbit-v0", "OrbitAndReturn-v0", "ToMoon-v0", "ToMoon-v1", "ToMars-v0", ...Object.keys(PRACTICE_TASKS)];
const BANKS: Record<string, string> = { "MoonLandingFromOrbit-v0": "moon_v0", "MoonLandingFromOrbit-v1": "moon_v1", "MarsLandingFromOrbit-v0": "mars_v0" };
const WARPS = [10, 40, 160]; // steps (= simulated seconds) per real second
const q = new URLSearchParams(location.search);

// Recorded Python-pilot flights (tests/golden/replays) and the practice start banks (web/data): both are static assets.
const replayUrls = import.meta.glob("../../../tests/golden/replays/*.json.gz", { query: "?url", import: "default", eager: true }) as Record<string, string>;
const bankUrls = import.meta.glob("../../data/*.bin.gz", { query: "?url", import: "default", eager: true }) as Record<string, string>;
const assetUrl = (m: Record<string, string>, name: string) => Object.entries(m).find(([k]) => k.endsWith(`/${name}`))?.[1];

interface Replay {
  actions: Float32Array;
  dim: number;
  site: number;
}
async function loadReplay(id: string): Promise<Replay | null> {
  const url = assetUrl(replayUrls, `${id}.json.gz`);
  if (!url) return null;
  const r = await fetch(url);
  if (!r.ok) return null;
  const raw = new Uint8Array(await r.arrayBuffer());
  // the dev server may already have undone the gzip (Content-Encoding), so look at the magic bytes
  const gz = raw[0] === 0x1f && raw[1] === 0x8b;
  const g = await new Response(gz ? new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip")) : raw).json();
  const buf = Uint8Array.from(atob(g.actions_f32_b64), (c) => c.charCodeAt(0));
  return { actions: new Float32Array(buf.buffer), dim: g.action_dim, site: g.site };
}

const canvas = document.getElementById("view") as HTMLCanvasElement;
const bar = document.getElementById("bar") as HTMLElement;
const renderer = new Renderer(canvas);

let id = MISSIONS.includes(q.get("env") ?? "") ? (q.get("env") as string) : MISSIONS[0];
let env!: Env;
let inner!: OrbitalEnv;
let replay: Replay | null = null;
let demo = false;
let touchDevice = matchMedia("(pointer: coarse)").matches;
let warp = Number(q.get("warp") ?? 2) - 1;
let info!: Info;
let prev!: VehicleState;
let prevTime = 0;
let acc = 0;
let stepNo = 0;
let phi = 0; // heading from vertical toward east, rad
let throttle = 0;
let loading = 0;
const keys = new Set<string>();
const hasReplay = () => replay !== null;

async function start(): Promise<void> {
  const token = ++loading;
  const practice = id in PRACTICE_TASKS;
  replay = practice ? null : await loadReplay(id);
  let e: Env;
  if (practice) {
    const url = assetUrl(bankUrls, `${BANKS[id]}.bin.gz`)!;
    const bank = await parseBank(await (await fetch(url)).arrayBuffer());
    const p = new PracticeEnv(id, { bank, nominal: true });
    e = new LanderActionFrame(p, p); // body-frame actions (up, east) for the keys
  } else e = makeEnv(id);
  if (token !== loading) return;
  env = e;
  inner = e instanceof LanderActionFrame ? e.practice.inner : (e as OrbitalEnv);
  info = e.reset(0, replay && /Mo|Ma/.test(id) ? { siteAngle: replay.site } : undefined).info;
  demo = replay !== null && (q.has("demo") ? q.get("demo") !== "0" : touchDevice);
  prev = { ...inner.sim.vehicle };
  prevTime = inner.sim.flight.time;
  acc = 0;
  stepNo = 0;
  phi = 0;
  throttle = 0;
  renderer.reset();
  renderer.actionHint = "R to fly again";
  buildBar();
}

function stepOnce(): void {
  prevTime = inner.sim.flight.time;
  prev = { ...inner.sim.vehicle, debris: inner.sim.vehicle.debris && { ...inner.sim.vehicle.debris } };
  let a: number[];
  if (demo && replay && stepNo < replay.actions.length / replay.dim) a = Array.from(replay.actions.subarray(stepNo * replay.dim, (stepNo + 1) * replay.dim));
  else if (env instanceof LanderActionFrame) a = [throttle > 0 ? throttle * 2 - 1 : -1, Math.cos(phi), Math.sin(phi)]; // hover-relative throttle
  else a = [throttle * 2 - 1, Math.cos(phi), Math.sin(phi)];
  stepNo++;
  info = env.step(a).info;
}

function buildBar(): void {
  bar.replaceChildren();
  const sel = document.createElement("select");
  for (const m of MISSIONS) sel.add(new Option(m.replace(/-v\d$/, (v) => v), m, false, m === id));
  sel.onchange = () => {
    id = sel.value;
    void start();
  };
  const mk = (label: string, title: string, fn: () => void, on = false) => {
    const b = document.createElement("button");
    b.textContent = label;
    b.title = title;
    b.className = on ? "on" : "";
    b.onclick = () => {
      fn();
      buildBar();
      (document.activeElement as HTMLElement | null)?.blur();
    };
    bar.append(b);
  };
  bar.append(sel);
  if (hasReplay()) mk(demo ? "Demo" : "Fly", "toggle the recorded demo flight (D)", () => (demo = !demo), demo);
  WARPS.forEach((w, i) => mk(`${i + 1}\u00d7`, `${w}\u00d7 real time (${i + 1})`, () => (warp = i), warp === i));
  mk("Restart", "R", () => void start());
}

addEventListener("keydown", (e) => {
  if (!env || renderer.handleKey(e)) return;
  const k = e.key.toLowerCase();
  if (k === " ") {
    throttle = throttle > 0 ? 0 : 1;
    e.preventDefault();
  } else if (k === "s") {
    if (!demo && inner.sim.flight.terminal === null) inner.sim.nextStage();
  } else if (k === "r") void start();
  else if (k === "d" && hasReplay()) {
    demo = !demo;
    buildBar();
  } else if (k >= "1" && k <= "3") {
    warp = Number(k) - 1;
    buildBar();
  } else if (k.startsWith("arrow")) {
    keys.add(k);
    e.preventDefault();
  }
});
addEventListener("keyup", (e) => keys.delete(e.key.toLowerCase()));

let last = 0;
function frame(now: number): void {
  requestAnimationFrame(frame);
  if (!env) return;
  const dt = last ? Math.min(0.1, (now - last) / 1000) : 0;
  last = now;
  if (keys.has("arrowleft")) phi -= dt * 0.9;
  if (keys.has("arrowright")) phi += dt * 0.9;
  if (keys.has("arrowup")) throttle = Math.min(1, throttle + dt);
  if (keys.has("arrowdown")) throttle = Math.max(0, throttle - dt);

  const terminal = () => inner.sim.flight.terminal !== null;
  if (!terminal()) {
    acc += dt * WARPS[warp];
    for (let n = 0; acc >= 1 && n < 400 && !terminal(); n++, acc -= 1) stepOnce();
    if (terminal()) acc = 1;
  }
  const a = terminal() ? 1 : Math.min(1, acc);
  const v = interpolate(prev, inner.sim.vehicle, a);
  const time = prevTime + (inner.sim.flight.time - prevTime) * a;
  renderer.draw(sourceFromEnv(inner, info, v, time), now);
}

addEventListener("resize", () => (renderer.bottomInset = innerWidth < 640 ? 84 : 0));
renderer.bottomInset = innerWidth < 640 ? 84 : 0;
void start();

// Test hook: fast-forward the simulation (steps) following the demo or the held controls.
(window as unknown as { __gym: unknown }).__gym = {
  skip(steps: number) {
    for (let t = 0; t < steps && !inner.sim.flight.terminal; t++) stepOnce();
    prev = { ...inner.sim.vehicle };
    prevTime = inner.sim.flight.time;
    acc = 0;
  },
  setDemo(on: boolean) {
    demo = on && hasReplay();
    buildBar();
  },
  get info() {
    return info;
  },
  renderer,
};
requestAnimationFrame(frame);

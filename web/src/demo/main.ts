/** Dev page: mission picker, keyboard flight, scripted demo, warp. `npm run dev`. */

import { makeEnv, type OrbitalEnv } from "../env";
import type { Info } from "../missions";
import { Renderer } from "../render/renderer";
import { interpolate, sourceFromEnv } from "../render/source";
import type { VehicleState } from "../simulation";
import { DEMO_STEP, demoAction, type PilotState } from "./autopilot";

const MISSIONS = ["TwoStageToOrbit-v0", "OrbitAndReturn-v0"];
const WARPS = [5, 20, 80]; // simulated seconds per real second
const q = new URLSearchParams(location.search);

const canvas = document.getElementById("view") as HTMLCanvasElement;
const bar = document.getElementById("bar") as HTMLElement;
const renderer = new Renderer(canvas);

let id = MISSIONS.includes(q.get("env") ?? "") ? (q.get("env") as string) : MISSIONS[0];
let demo = q.has("demo") ? q.get("demo") !== "0" : matchMedia("(pointer: coarse)").matches;
let warp = Number(q.get("warp") ?? (demo ? 2 : 1)) - 1;
let env!: OrbitalEnv;
let info!: Info;
let prev!: VehicleState;
let pilot!: PilotState;
let acc = 0;
let phi = 0; // heading from vertical toward east, rad
let throttle = 0;
const keys = new Set<string>();

function start(): void {
  env = makeEnv(id, { stepDuration: DEMO_STEP, maxEpisodeSteps: 100_000 });
  info = env.reset(0).info;
  prev = { ...env.sim.vehicle };
  pilot = { burn: false, done: false };
  acc = 0;
  phi = 0;
  throttle = 0;
  renderer.reset();
  renderer.actionHint = "R to fly again";
  buildBar();
}

function stepOnce(): void {
  prev = { ...env.sim.vehicle, debris: env.sim.vehicle.debris && { ...env.sim.vehicle.debris } };
  const a = demo ? demoAction(env, info, pilot) : [throttle * 2 - 1, Math.cos(phi), Math.sin(phi)];
  info = env.step(a).info;
}

function buildBar(): void {
  bar.replaceChildren();
  const sel = document.createElement("select");
  for (const m of MISSIONS) sel.add(new Option(m.replace("-v0", ""), m, false, m === id));
  sel.onchange = () => {
    id = sel.value;
    start();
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
  mk(demo ? "Demo" : "Fly", "toggle scripted demo (D)", () => (demo = !demo), demo);
  WARPS.forEach((w, i) => mk(`${i + 1}\u00d7`, `${w}\u00d7 real time (${i + 1})`, () => (warp = i), warp === i));
  mk("Restart", "R", start);
}

addEventListener("keydown", (e) => {
  if (renderer.handleKey(e)) return;
  const k = e.key.toLowerCase();
  if (k === " ") {
    throttle = throttle > 0 ? 0 : 1;
    e.preventDefault();
  } else if (k === "s") {
    if (!demo && env.sim.flight.terminal === null) env.sim.nextStage();
  } else if (k === "r") start();
  else if (k === "d") {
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
  const dt = last ? Math.min(0.1, (now - last) / 1000) : 0;
  last = now;
  if (keys.has("arrowleft")) phi -= dt * 0.9;
  if (keys.has("arrowright")) phi += dt * 0.9;
  if (keys.has("arrowup")) throttle = Math.min(1, throttle + dt);
  if (keys.has("arrowdown")) throttle = Math.max(0, throttle - dt);

  const terminal = () => env.sim.flight.terminal !== null;
  if (!terminal()) {
    acc += (dt * WARPS[warp]) / DEMO_STEP;
    for (let n = 0; acc >= 1 && n < 400 && !terminal(); n++, acc -= 1) stepOnce();
    if (terminal()) acc = 1;
  }
  const v = interpolate(prev, env.sim.vehicle, terminal() ? 1 : Math.min(1, acc));
  renderer.draw(sourceFromEnv(env, info, v), now);
  requestAnimationFrame(frame);
}

function resizeBar(): void {
  renderer.bottomInset = innerWidth < 640 ? 84 : 0;
}
addEventListener("resize", resizeBar);
resizeBar();
start();

// Test hook: fast-forward the simulation (seconds) with the demo pilot or hold the current controls.
(window as unknown as { __gym: unknown }).__gym = {
  skip(seconds: number) {
    for (let t = 0; t < seconds / DEMO_STEP && env.sim.flight.terminal === null; t++) stepOnce();
    prev = { ...env.sim.vehicle };
    acc = 0;
  },
  setDemo(on: boolean) {
    demo = on;
    buildBar();
  },
  get info() {
    return info;
  },
  renderer,
};
requestAnimationFrame(frame);

/// <reference types="vite/client" />
/** The web app: start screen, fly or watch a mission, end screen, shareable runs. */

import { wrapPi } from "../kinematics";
import { BANNERS } from "../render/hud";
import { Renderer } from "../render/renderer";
import { sourceFromEnv } from "../render/source";
import { CLIP_SIZES, pickMime, recordClip, type ClipShape } from "./clip";
import { byId, DIFFICULTY, MISSIONS, type MissionInfo } from "./catalog";
import { HAS_POLICY, HAS_REPLAY, Session, type Control } from "./session";
import { shortId } from "../ids";
import { decodeHash, encodeHash, type RunState } from "./state";
import "./style.css";

const FLY_WARPS = [1, 3, 8]; // sim steps (seconds) per real second
const WATCH_WARPS = [10, 40, 160];
const dev = new URLSearchParams(location.search).has("dev");
const touch = matchMedia("(pointer: coarse)").matches || new URLSearchParams(location.search).has("touch");

function el(tag: string, props: Record<string, unknown> = {}, ...kids: (Node | string | null | false)[]): HTMLElement {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") e.className = v as string;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v as EventListener);
    else if (v !== false && v !== undefined) e.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of kids) if (c) e.append(c);
  return e;
}

const canvas = document.getElementById("view") as HTMLCanvasElement;
const root = document.getElementById("app") as HTMLElement;
const renderer = new Renderer(canvas);
renderer.banner = false;
document.body.classList.toggle("touch", touch);

let session: Session | null = null;
let cfg: RunState | null = null;
let warp = 1;
let ctl: Control = { throttle: 0, heading: 0, stage: false };
let endTimer = 0;
let endScheduled = false;
let token = 0;
const keys = new Set<string>();
const held = new Set<string>(); // touch buttons

// --- screens ---------------------------------------------------------------------------

function clear(): void {
  root.replaceChildren();
  clearTimeout(endTimer);
}

const dots = (n: number) => el("span", { class: "dots", title: DIFFICULTY[n], "aria-label": DIFFICULTY[n] }, ...[1, 2, 3, 4].map((i) => el("i", { class: i <= n ? "on" : "" })));

function start(m: MissionInfo, mode: RunState["mode"]): void {
  void run({ env: m.id, seed: Math.floor(Math.random() * 10_000), mode });
}

function menu(): void {
  token++;
  session = null;
  cfg = null;
  history.replaceState(null, "", location.pathname + location.search);
  clear();
  document.body.classList.remove("running");
  const card = (m: MissionInfo) =>
    el("article", { class: "card" },
      el("div", { class: "card-head" }, el("h3", {}, m.title), dots(m.difficulty)),
      el("p", { class: "goal" }, m.goal),
      el("p", { class: "blurb" }, m.blurb),
      el("div", { class: "actions" },
        el("button", { class: "primary", onclick: () => start(m, "fly") }, "Fly"),
        HAS_REPLAY(m.id) && el("button", { onclick: () => start(m, "auto") }, "Watch autopilot"),
        el("button", { disabled: !HAS_POLICY(m.id), title: HAS_POLICY(m.id) ? "" : "No trained AI for this mission yet", onclick: () => start(m, "ai") }, "Watch AI"),
      ));
  const missions = MISSIONS.filter((m) => !m.practice);
  const practice = MISSIONS.filter((m) => m.practice);
  root.append(
    el("main", { class: "menu" },
      el("header", {},
        el("h1", {}, "Orbital Gym"),
        el("p", { class: "pitch" }, "Fly a rocket to orbit, the Moon or Mars. Or sit back and watch an AI land it."),
      ),
      el("h2", {}, "Missions"),
      el("section", { class: "grid" }, ...missions.map(card)),
      el("h2", {}, "Landing practice", el("small", {}, "start in orbit, just land")),
      el("section", { class: "grid" }, ...practice.map(card)),
      el("section", { class: "controls" },
        el("h2", {}, "Controls"),
        el("div", { class: "keys" },
          el("div", {}, el("kbd", {}, "\u2190"), el("kbd", {}, "\u2192"), " steer"),
          el("div", {}, el("kbd", {}, "Space"), " engine on / off"),
          el("div", {}, el("kbd", {}, "\u2191"), el("kbd", {}, "\u2193"), " trim throttle"),
          el("div", {}, el("kbd", {}, "S"), " drop the empty stage"),
          el("div", {}, el("kbd", {}, "1"), el("kbd", {}, "2"), el("kbd", {}, "3"), " speed"),
          el("div", {}, el("kbd", {}, "F"), " follow the rocket"),
          el("div", {}, el("kbd", {}, "T"), " target and impact marks"),
          el("div", {}, el("kbd", {}, "Esc"), " menu"),
        ),
        el("p", { class: "hint" }, "Scroll or pinch to zoom, drag to look around. On a phone use the on-screen sliders and buttons."),
      ),
      el("footer", {}, "Everything runs in your browser. Runs are shareable: the link holds the mission, the start and your flight."),
    ),
  );
}

function bar(): HTMLElement {
  const m = byId(cfg!.env)!;
  const warps = session!.playing === "fly" ? FLY_WARPS : WATCH_WARPS;
  const tag = { fly: "FLYING", log: "WATCHING A SHARED FLIGHT", auto: "WATCHING THE AUTOPILOT", ai: "WATCHING THE AI" }[session!.playing];
  const b = el("div", { class: "bar" },
    el("button", { title: "Menu (Esc)", onclick: menu }, "\u2630"),
    el("span", { class: "tag" }, tag),
    ...warps.map((_, i) => el("button", { class: i === warp ? "on" : "", title: `speed ${i + 1}`, onclick: () => { warp = i; renderBar(); } }, `${i + 1}\u00d7`)),
    el("button", { title: "Restart (R)", onclick: () => void run({ ...cfg!, log: undefined }) }, "\u21bb"),
  );
  if (dev) {
    const sel = el("select", { onchange: (e: Event) => void run({ env: (e.target as HTMLSelectElement).value, seed: 0, mode: cfg!.mode }) }) as HTMLSelectElement;
    for (const x of MISSIONS) sel.add(new Option(shortId(x.id), x.id, false, x.id === m.id));
    b.append(sel);
  }
  return b;
}

function renderBar(): void {
  root.querySelector(".bar")?.replaceWith(bar());
}

function touchControls(): HTMLElement {
  const hold = (name: string, label: string, cls = "") =>
    el("button", { class: `big ${cls}`, "aria-label": name, onpointerdown: (e: Event) => { (e.target as Element).setPointerCapture?.((e as PointerEvent).pointerId); held.add(name); }, onpointerup: () => held.delete(name), onpointercancel: () => held.delete(name), onlostpointercapture: () => held.delete(name) }, label);
  const slider = el("input", { type: "range", min: 0, max: 100, value: Math.round(ctl.throttle * 100), "aria-label": "throttle", oninput: (e: Event) => (ctl.throttle = Number((e.target as HTMLInputElement).value) / 100) }) as HTMLInputElement;
  slider.id = "throttle";
  const stage = byId(cfg!.env)!.practice ? null : el("button", { class: "big", onclick: () => (ctl.stage = true) }, "STAGE");
  return el("div", { class: "touchbar" }, hold("left", "\u25c0"), hold("right", "\u25b6"), el("label", {}, "THROTTLE", slider), stage);
}

function endCard(): void {
  const s = session!;
  const st = s.stats();
  const [title, colour] = BANNERS[st.termination] ?? [(st.termination || "time_limit").replace(/_/g, " ").toUpperCase(), [214, 220, 235]];
  const m = byId(cfg!.env)!;
  const watching = s.playing !== "fly";
  const mins = Math.floor(st.time / 60);
  const stat = (k: string, v: string) => el("div", {}, el("b", {}, v), el("span", {}, k));
  const aiOk = HAS_POLICY(m.id);
  const share = el("button", { onclick: () => void shareRun(share) }, "Share");
  root.querySelector(".end")?.remove();
  root.append(
    el("div", { class: "end", role: "dialog", "aria-label": "Result" },
      el("p", { class: "kicker" }, m.title),
      el("h2", { style: `color: rgb(${colour.join(",")})` }, title),
      el("div", { class: "stats" }, stat("return", st.ret.toFixed(1)), stat("\u0394v used", `${Math.round(st.dv)} m/s`), stat("time", `${mins}:${String(Math.floor(st.time % 60)).padStart(2, "0")}`)),
      el("div", { class: "actions" },
        el("button", { class: "primary", onclick: () => void run({ ...cfg!, log: undefined, mode: watching && s.playing === "log" ? "fly" : cfg!.mode }) }, s.playing === "log" ? "Fly it yourself" : "Retry"),
        aiOk && s.playing !== "ai" && el("button", { onclick: () => void run({ env: cfg!.env, seed: cfg!.seed, mode: "ai" }) }, "Watch AI"),
        share,
        el("button", { onclick: menu }, "Menu"),
      ),
      pickMime() && el("div", { class: "actions clips" }, el("span", {}, "Save clip"), ...(Object.keys(CLIP_SIZES) as ClipShape[]).map((k) => clipButton(k))),
    ),
  );
}

function clipButton(shape: ClipShape): HTMLElement {
  const label = shape === "wide" ? "16:9" : "Square";
  const b = el("button", { title: `${CLIP_SIZES[shape].join("\u00d7")}, about 15 s`, onclick: () => void saveClip(b, shape, label) }, label);
  return b;
}

let recording = false;
async function saveClip(btn: HTMLElement, shape: ClipShape, label: string): Promise<void> {
  if (recording || !session) return;
  recording = true;
  const state: RunState = { ...cfg!, log: session.playing === "fly" ? session.log : cfg!.log };
  try {
    const clip = await recordClip(state, shape, (p) => (btn.textContent = `${Math.round(p * 100)}%`));
    if (dev) (window as unknown as { __app: { lastClip?: Blob } }).__app.lastClip = clip.blob; // test hook, ?dev only
    const a = el("a", { href: URL.createObjectURL(clip.blob), download: `orbital-gym-${state.env}-${state.seed}-${shape}.${clip.ext}` });
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.getAttribute("href")!), 10_000);
    toast(`Saved ${(clip.blob.size / 1024).toFixed(0)} kB ${clip.ext.toUpperCase()}`);
  } catch (e) {
    toast(e instanceof Error ? e.message : "Could not save the clip");
  } finally {
    recording = false;
    btn.textContent = label;
  }
}

let toastTimer = 0;
function toast(msg: string): void {
  root.querySelector(".toast")?.remove();
  root.append(el("div", { class: "toast", role: "status" }, msg));
  clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => root.querySelector(".toast")?.remove(), 2600);
}

async function shareRun(btn: HTMLElement): Promise<void> {
  const s = session!;
  const state: RunState = { ...cfg!, site: s.site, log: s.playing === "fly" ? s.log : s.playing === "log" ? cfg!.log : undefined };
  const hash = await encodeHash(state);
  const url = location.origin + location.pathname + hash;
  const withLog = hash.includes("&log=");
  try {
    await navigator.clipboard.writeText(url);
    toast(withLog ? "Link copied: it replays your flight" : "Link copied: same start, your own flight");
  } catch {
    window.prompt("Copy this link", url);
  }
  btn.textContent = "Copied";
  setTimeout(() => (btn.textContent = "Share"), 1500);
}

// --- running ------------------------------------------------------------------------------

async function run(next: RunState): Promise<void> {
  const my = ++token;
  clear();
  root.append(el("div", { class: "loading" }, el("div", { class: "spinner" }), "Loading\u2026"));
  document.body.classList.add("running");
  let s: Session;
  try {
    s = await Session.create(next);
  } catch (e) {
    if (my !== token) return;
    menu();
    toast(e instanceof Error ? e.message : "Could not start that run");
    return;
  }
  if (my !== token) return;
  session = s;
  cfg = next;
  const m = byId(next.env)!;
  warp = s.playing === "fly" ? (m.practice ? 0 : 1) : m.watchWarp;
  ctl = { throttle: 0, heading: 0, stage: false };
  endScheduled = false;
  renderer.reset();
  renderer.timeOffset = s.t0;
  // the address bar always names this exact start, so a reload or a copied URL reproduces it
  history.replaceState(null, "", location.pathname + location.search + (await encodeHash({ env: next.env, seed: next.seed, mode: next.mode, site: s.site })));
  clear();
  root.append(bar());
  if (touch && s.playing === "fly") root.append(touchControls());
  const compact = innerWidth < 640;
  renderer.bottomInset = (compact ? 44 : 0) + (touch && s.playing === "fly" ? 96 : 0);
  document.body.classList.toggle("withtouch", touch && s.playing === "fly");
}

addEventListener("keydown", (e) => {
  if (!session) return;
  if (renderer.handleKey(e)) return;
  const k = e.key.toLowerCase();
  if (k === "escape") menu();
  else if (k === "r") void run({ ...cfg!, log: undefined });
  else if (k >= "1" && k <= "3") {
    warp = Number(k) - 1;
    renderBar();
  } else if (session.playing === "fly") {
    if (k === " ") {
      ctl.throttle = ctl.throttle > 0 ? 0 : 1;
      syncSlider();
      e.preventDefault();
    } else if (k === "s") ctl.stage = true;
    else if (k.startsWith("arrow")) {
      keys.add(k);
      e.preventDefault();
    }
  }
});
addEventListener("keyup", (e) => keys.delete(e.key.toLowerCase()));
addEventListener("blur", () => keys.clear());

function syncSlider(): void {
  const sl = document.getElementById("throttle") as HTMLInputElement | null;
  if (sl) sl.value = String(Math.round(ctl.throttle * 100));
}

let last = 0;
function frame(now: number): void {
  requestAnimationFrame(frame);
  const dt = last ? Math.min(0.1, (now - last) / 1000) : 0;
  last = now;
  const s = session;
  if (!s) {
    canvas.style.visibility = "hidden";
    return;
  }
  canvas.style.visibility = "visible";
  if (s.playing === "fly" && !s.ended) {
    if (keys.has("arrowleft") || held.has("left")) ctl.heading -= dt * 0.9;
    if (keys.has("arrowright") || held.has("right")) ctl.heading += dt * 0.9;
    if (keys.has("arrowup")) ctl.throttle = Math.min(1, ctl.throttle + dt);
    if (keys.has("arrowdown")) ctl.throttle = Math.max(0, ctl.throttle - dt);
    if (keys.has("arrowup") || keys.has("arrowdown")) syncSlider();
  }
  const warps = s.playing === "fly" ? FLY_WARPS : WATCH_WARPS;
  if (!frozen) s.advance(dt * warps[warp], ctl);
  ctl.stage = false;
  if (s.ended && !endScheduled && !frozen) {
    endScheduled = true;
    endTimer = window.setTimeout(endCard, 1400);
  }
  const v = s.view();
  renderer.draw(sourceFromEnv(s.inner, s.info, v.vehicle, v.time), now);
}

addEventListener("resize", () => {
  if (session) renderer.bottomInset = (innerWidth < 640 ? 44 : 0) + (touch && session.playing === "fly" ? 96 : 0);
});

// --- boot -------------------------------------------------------------------------------------

/** `?preview`: a frozen moon-landing close-up with the title, for scripts/make_preview.sh (the link-preview image). */
let frozen = false;
async function preview(): Promise<void> {
  // the AI's moon landing: the one scene with a trained lander (no Mars AI yet)
  const cfgP: RunState = { env: "orbital_gym/MoonLandingFromOrbit-v1", seed: 7, mode: "ai" };
  const probe = await Session.create(cfgP);
  let at = 0;
  let best = Infinity;
  while (!probe.ended) {
    probe.step(ctl);
    const v = probe.inner.sim.vehicle;
    const moon = sourceFromEnv(probe.inner, probe.info).bodies?.[0]; // altitude and "up" are the moon's, not the launch planet's
    if (!moon) continue;
    const [mx, my] = moon.position(probe.inner.sim.flight.time);
    const alt = Math.hypot(v.rx - mx, v.ry - my) - moon.radius;
    const tilt = Math.abs(wrapPi(v.theta - Math.atan2(v.ry - my, v.rx - mx)));
    if (alt < 14 && v.throttleActual > 0.05 && tilt < best) (best = tilt), (at = probe.stepNo);
  }
  const s = await Session.create(cfgP); // the same flight, stopped just above the surface with the engine lit
  while (s.stepNo < (at || probe.stepNo - 6)) s.step(ctl);
  renderer.timeOffset = s.t0;
  session = s;
  cfg = cfgP;
  frozen = true;
  renderer.clean = true;
  renderer.hero = { frac: 0.3, x: 0.7, y: 0.5 };
  renderer.reset();
  document.body.classList.add("running");
  root.append(el("div", { class: "previewshade" }), el("div", { class: "previewtitle" }, el("h1", {}, "Orbital Gym"), el("p", {}, "Fly a rocket to orbit, the Moon or Mars. Or watch an AI land it.")));
}

(async () => {
  requestAnimationFrame(frame);
  if (new URLSearchParams(location.search).has("preview")) return void (await preview());
  const link = await decodeHash(location.hash);
  if (link && byId(link.env)) void run(link);
  else menu();
})();
addEventListener("hashchange", async () => {
  const link = await decodeHash(location.hash);
  if (link && byId(link.env) && JSON.stringify([link.env, link.seed, link.mode, link.site, link.log?.length]) !== JSON.stringify(cfg && [cfg.env, cfg.seed, cfg.mode, cfg.site, cfg.log?.length])) void run(link);
});

(window as unknown as { __app: unknown }).__app = {
  skip(steps: number) {
    session?.advance(steps, ctl, steps);
  },
  get session() {
    return session;
  },
  renderer,
};

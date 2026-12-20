/**
 * Canvas renderer: the Python look (rendering.py + HUD, PR #21) plus the polished-viewer specs
 * (camera MIT-189, wayfinding MIT-904, landing close-up MIT-905, rockets MIT-183, trails MIT-907).
 * Reads a RenderSource (public FlightState + what the mission publishes); never touches the simulation.
 */

import type { CelestialBody } from "../bodies";
import { Guidance } from "../guidance";
import { elements, impactPoint } from "../kinematics";
import { AutoFramer, Camera, edgeMarker, type FrameInput } from "./camera";
import { clamp, css, fmt, km, mix, type Rect, type RGB } from "./format";
import { COLORS, drawHud, label, panel, text, textWidth, type HudData } from "./hud";
import { orbitPath } from "./orbit";
import { buildRocketGeom, drawDebris, drawRocket, rocketScale, stackLength, type RocketGeom } from "./rocket";
import { reliefAmplitude, ridgeHeight, seedOf, starField } from "./terrain";
import type { RenderSource } from "./types";

const SPACE: RGB = [5, 7, 16];
const SKY: RGB = [96, 154, 209];
const MARS_SKY: RGB = [208, 162, 130];
const STAR: RGB = [150, 156, 178];
const PAD: RGB = [150, 152, 160];
const PAD_DARK: RGB = [96, 98, 106];
const SPACE_LINE: RGB = [96, 118, 190];
const TRAIL: RGB = [110, 205, 215];
const SITE: RGB = [255, 214, 110];
const SUN: RGB = [255, 214, 96];
const SYSTEM_ORBIT: RGB = [70, 80, 110];

interface Palette {
  ground: RGB;
  dark: RGB;
  edge: RGB;
}
const PAL_LAUNCH: Palette = { ground: [56, 80, 58], dark: [44, 62, 46], edge: [116, 146, 116] };
const PAL_MOON: Palette = { ground: [128, 132, 144], dark: [98, 102, 114], edge: [184, 190, 204] };
const PAL_MARS: Palette = { ground: [112, 62, 44], dark: [88, 48, 36], edge: [222, 156, 120] };

interface SBody {
  name: string;
  launch: boolean;
  cx: number;
  cy: number;
  radius: number;
  pal: Palette;
  atmo: { top: number; color: RGB } | null;
  seed: number;
  siteAngle: number | null; // world angle of the landing site / pad about the body centre
  body: CelestialBody | null;
}

interface Soi {
  name: string;
  cx: number;
  cy: number;
  mu: number;
  radius: number;
  body: CelestialBody | null;
  vx: number;
  vy: number;
}

export const ZOOM_STEP = 1.25;

export class Renderer {
  readonly camera = new Camera();
  private framer = new AutoFramer();
  /** Target arrow and predicted-touchdown overlays (T toggles). */
  overlays = true;
  /** Shown on the end banner (the host decides what restarts). */
  actionHint = "";
  /** Pixels at the bottom the host page covers (its own controls); HUD and buttons stay above it. */
  bottomInset = 0;
  /** Draw the end-of-flight banner (a host with its own end screen turns it off). */
  banner = true;
  /** Clock zero for the HUD (a practice run starts mid-mission, but its t should start at 0). */
  timeOffset = 0;
  /** Only the world: no HUD, buttons, scale bar, trail, wayfinding or banner (stills and title cards). */
  clean = false;
  /** Fixed hero framing, upright about the local vertical: the rocket is `frac` of the height tall at (x, y) in 0..1. */
  hero: { frac: number; x: number; y: number } | null = null;
  private ctx: CanvasRenderingContext2D;
  private w = 960;
  private h = 720;
  private dpr = 1;
  private stars = starField();
  private src!: RenderSource;
  private geom: { rocket: object; g: RocketGeom } | null = null;
  private last = 0;
  private taken: Rect[] = [];
  private legs = 0;
  private glow = 0;
  private lastReturning = false;
  private cutPoint: [number, number] | null = null;
  private pointers = new Map<number, { x: number; y: number }>();
  private cleanup: (() => void)[] = [];

  /** `size` makes an offscreen renderer of that exact pixel size (clip export): no DOM listeners, no devicePixelRatio. */
  constructor(
    private canvas: HTMLCanvasElement,
    private size?: [number, number],
  ) {
    this.ctx = canvas.getContext("2d")!;
    this.resize();
    if (!size) this.attach();
  }

  // --- lifecycle / input ------------------------------------------------------

  resize(): void {
    const r = this.size ? { width: this.size[0], height: this.size[1] } : this.canvas.getBoundingClientRect();
    this.w = Math.max(200, r.width || 960);
    this.h = Math.max(200, r.height || 720);
    this.dpr = this.size ? 1 : window.devicePixelRatio || 1;
    this.canvas.width = Math.round(this.w * this.dpr);
    this.canvas.height = Math.round(this.h * this.dpr);
    this.camera.resize(this.w, this.h);
  }

  /** Start of a new flight: snap the camera and drop per-flight effects. */
  reset(): void {
    this.camera.snap();
    this.framer = new AutoFramer();
    this.cutPoint = null;
    this.glow = 0;
    this.legs = 0;
    this.lastReturning = false;
  }

  destroy(): void {
    this.cleanup.forEach((f) => f());
  }

  private on(el: HTMLElement | Window, ev: string, fn: (e: any) => void, opts?: AddEventListenerOptions): void {
    el.addEventListener(ev, fn, opts);
    this.cleanup.push(() => el.removeEventListener(ev, fn, opts));
  }

  private buttons(): { label: string; rect: Rect; run: () => void }[] {
    const s = 34;
    const x = this.w - s - 10;
    const y = this.h - this.bottomInset - 3 * (s + 6) - 4;
    const c = this.camera;
    return [
      { label: "+", rect: { x, y, w: s, h: s }, run: () => c.zoomAbout(this.w / 2, this.h / 2, ZOOM_STEP) },
      { label: "\u2212", rect: { x, y: y + s + 6, w: s, h: s }, run: () => c.zoomAbout(this.w / 2, this.h / 2, 1 / ZOOM_STEP) },
      { label: "\u25ce", rect: { x, y: y + 2 * (s + 6), w: s, h: s }, run: () => c.focus() },
    ];
  }

  private attach(): void {
    const cv = this.canvas;
    this.on(window, "resize", () => this.resize());
    this.on(
      cv,
      "wheel",
      (e: WheelEvent) => {
        e.preventDefault();
        const k = e.deltaMode === 1 ? 33 : 1;
        const f = Math.exp(-e.deltaY * k * (e.ctrlKey ? 0.01 : 0.0016));
        const r = cv.getBoundingClientRect();
        this.camera.zoomAbout(e.clientX - r.left, e.clientY - r.top, f);
      },
      { passive: false },
    );
    this.on(cv, "pointerdown", (e: PointerEvent) => {
      const r = cv.getBoundingClientRect();
      const p = { x: e.clientX - r.left, y: e.clientY - r.top };
      const hit = this.buttons().find((b) => p.x >= b.rect.x && p.x <= b.rect.x + b.rect.w && p.y >= b.rect.y && p.y <= b.rect.y + b.rect.h);
      if (hit) return hit.run();
      cv.setPointerCapture(e.pointerId);
      this.pointers.set(e.pointerId, p);
    });
    this.on(cv, "pointermove", (e: PointerEvent) => {
      const prev = this.pointers.get(e.pointerId);
      if (!prev) return;
      const r = cv.getBoundingClientRect();
      const p = { x: e.clientX - r.left, y: e.clientY - r.top };
      if (this.pointers.size === 1) {
        this.camera.panBy(p.x - prev.x, p.y - prev.y);
      } else if (this.pointers.size === 2) {
        const other = [...this.pointers.entries()].find(([id]) => id !== e.pointerId)![1];
        const d0 = Math.hypot(prev.x - other.x, prev.y - other.y);
        const d1 = Math.hypot(p.x - other.x, p.y - other.y);
        const mx = (p.x + other.x) / 2;
        const my = (p.y + other.y) / 2;
        this.camera.panBy((p.x - prev.x) / 2, (p.y - prev.y) / 2);
        if (d0 > 1) this.camera.zoomAbout(mx, my, d1 / d0);
      }
      this.pointers.set(e.pointerId, p);
    });
    const up = (e: PointerEvent) => this.pointers.delete(e.pointerId);
    this.on(cv, "pointerup", up);
    this.on(cv, "pointercancel", up);
    this.on(window, "keydown", (e: KeyboardEvent) => this.handleKey(e));
  }

  /** Viewer keys: F focus, + / - / 0 zoom, T overlays. Returns whether the key was consumed. */
  handleKey(e: KeyboardEvent): boolean {
    if (e.metaKey || e.ctrlKey || e.altKey) return false;
    const c = this.camera;
    switch (e.key) {
      case "f":
      case "F":
        c.focus();
        return true;
      case "+":
      case "=":
        c.zoomAbout(this.w / 2, this.h / 2, ZOOM_STEP);
        return true;
      case "-":
      case "_":
        c.zoomAbout(this.w / 2, this.h / 2, 1 / ZOOM_STEP);
        return true;
      case "0":
        c.focus();
        return true;
      case "t":
      case "T":
        this.overlays = !this.overlays;
        return true;
    }
    return false;
  }

  // --- scene model ----------------------------------------------------------------

  private bodies(): readonly CelestialBody[] {
    return this.src.bodies ?? [];
  }

  /** The body whose sphere of influence the rocket is in (secondary bodies win; a star only once outside the planet's own). */
  private soi(): Soi {
    const { vehicle: v, flight, planet } = this.src;
    const t = flight.time;
    const bodies = this.bodies();
    for (const b of [...bodies].filter((b) => b.kind !== "star").sort((a, b) => a.soi - b.soi)) {
      if (b.inSoi(v.rx, v.ry, t)) {
        const [bx, by] = b.position(t);
        const [bvx, bvy] = b.velocity(t);
        return { name: b.name, cx: bx, cy: by, mu: b.mu, radius: b.radius, body: b, vx: bvx, vy: bvy };
      }
    }
    if (Math.hypot(v.rx, v.ry) > (this.src.planetSoi ?? Infinity)) {
      for (const b of bodies) {
        if (b.kind === "star") {
          const [bx, by] = b.position(t);
          const [bvx, bvy] = b.velocity(t);
          return { name: b.name, cx: bx, cy: by, mu: b.mu, radius: b.radius, body: b, vx: bvx, vy: bvy };
        }
      }
    }
    return { name: "planet", cx: 0, cy: 0, mu: planet.mu, radius: planet.radius, body: null, vx: 0, vy: 0 };
  }

  private systemSpan(): number {
    const r = this.src.systemOrbitRadii ?? [];
    return r.length ? 1.05 * Math.max(...r) : 0;
  }

  private surfaceBodies(): SBody[] {
    const { planet, flight } = this.src;
    const out: SBody[] = [
      {
        name: planet.name, launch: true, cx: 0, cy: 0, radius: planet.radius, pal: PAL_LAUNCH,
        atmo: { top: 1.25 * planet.spaceAltitude, color: SKY }, seed: seedOf(planet.name),
        siteAngle: Math.PI / 2, body: null,
      },
    ];
    const t = flight.time;
    for (const b of this.bodies()) {
      if (b.kind === "star") continue;
      const [cx, cy] = b.position(t);
      const sa = this.src.siteAngle;
      out.push({
        name: b.name, launch: false, cx, cy, radius: b.radius, pal: b.kind === "moon" ? PAL_MOON : PAL_MARS,
        atmo: b.atmosphere ? { top: 1.25 * b.atmosphere.spaceAltitude, color: MARS_SKY } : null,
        seed: seedOf(b.name), siteAngle: sa === undefined ? null : b.angle(t) + sa, body: b,
      });
    }
    return out;
  }

  private geometry(): RocketGeom {
    if (!this.geom || this.geom.rocket !== this.src.rocket) this.geom = { rocket: this.src.rocket, g: buildRocketGeom(this.src.rocket) };
    return this.geom.g;
  }

  /** Per-frame facts about the rocket relative to the body it is in. */
  private situation(soi: Soi) {
    const { vehicle: v } = this.src;
    const rx = v.rx - soi.cx;
    const ry = v.ry - soi.cy;
    const vx = v.vx - soi.vx;
    const vy = v.vy - soi.vy;
    const r = Math.hypot(rx, ry);
    const isStar = soi.body?.kind === "star";
    const [peri, apo] = elements(soi.mu, soi.radius, rx, ry, vx, vy);
    return { rx, ry, vx, vy, r, alt: r - soi.radius, vr: (rx * vx + ry * vy) / r, peri, apo, isStar };
  }

  private spaceAlt(soi: Soi): number {
    if (soi.body === null) return this.src.planet.spaceAltitude;
    return soi.body.atmosphere?.spaceAltitude ?? 0.3 * soi.radius;
  }

  private frameInput(soi: Soi, sit: ReturnType<Renderer["situation"]>): FrameInput {
    const { vehicle: v, info, flight } = this.src;
    const c = this.spaceAlt(soi);
    const alt = Math.max(0, sit.alt);
    let mapBlend = Math.max(0, Math.min(1, (sit.peri + 0.15 * c) / (0.6 * c)), Math.min(1, (alt - 0.9 * c) / (1.8 * c)));
    const apoEff = Math.min(Number.isFinite(sit.apo) ? sit.apo : 3 * soi.radius, 3 * soi.radius);
    let mapSpan = 1.15 * (soi.radius + Math.max(apoEff, c));
    let focusBlend = 0;
    if (soi.body !== null && !sit.isStar) {
      focusBlend = 1;
      mapSpan = 1.15 * (soi.radius + Math.max(sit.r - soi.radius, 0.35 * soi.radius));
    } else if (sit.isStar) {
      focusBlend = 1;
      mapBlend = 1;
      mapSpan = 1.15 * Math.max(sit.r, this.systemSpan());
    }
    return {
      rx: v.rx, ry: v.ry, alt, vr: sit.vr, returning: info.returning === true, terminal: flight.terminal !== null,
      rocketSpan: Math.max(1500, 900 + 1.9 * alt), mapSpan, mapBlend, focus: [soi.cx, soi.cy], focusBlend,
      up: [sit.rx / sit.r, sit.ry / sit.r],
    };
  }

  // --- frame -------------------------------------------------------------------------

  draw(src: RenderSource, nowMs: number): void {
    this.src = src;
    const dt = this.last ? clamp((nowMs - this.last) / 1000, 0, 0.1) : 0;
    this.last = nowMs;
    const ctx = this.ctx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);

    const soi = this.soi();
    const sit = this.situation(soi);
    const cam = this.camera;
    cam.maxSpan = Math.max(3 * this.systemSpan(), 12 * src.planet.radius);
    cam.update(this.framer.update(this.frameInput(soi, sit), dt), dt);
    this.updateEffects(sit, dt);
    if (this.hero) this.applyHero(sit);

    const u = this.w < 640 ? 0.68 : 1;
    this.taken = [
      { x: 0, y: 0, w: 300 * u, h: 280 * u },
      { x: this.w - 200 * u, y: 0, w: 200 * u, h: 140 * u },
      ...(u === 1 ? [{ x: 300, y: 0, w: this.w - 500, h: 66 }] : [{ x: 0, y: this.h - this.bottomInset - 80, w: this.w, h: 80 }]),
    ];

    ctx.fillStyle = css(SPACE);
    ctx.fillRect(0, 0, this.w, this.h);
    for (const [sx, sy, r, b] of this.stars) {
      ctx.fillStyle = css(STAR, b);
      ctx.fillRect(sx * this.w, sy * this.h, r, r);
    }
    const sbs = this.surfaceBodies();
    for (const sb of sbs) this.drawBody(sb);
    this.drawSpaceLine();
    this.drawOrbit(soi, sit);
    this.drawStars();
    this.drawSecondaryMarkers(sbs);
    if (!this.clean) this.drawTrail();
    this.drawVehicle(soi, sit);
    if (this.clean) return;
    this.drawWayfinding(soi, sit);

    this.drawHudLayer(soi, sit);
    this.drawControls();
    this.drawOffscreen();
  }

  private applyHero(sit: ReturnType<Renderer["situation"]>): void {
    const { vehicle: v } = this.src;
    const c = this.camera;
    const length = stackLength(this.geometry(), v.stage);
    c.mode = "manual";
    c.rot = Math.atan2(sit.rx, sit.ry); // local up is screen up
    c.span = c.w / 2 / ((this.hero!.frac * c.h) / length);
    c.cx = v.rx;
    c.cy = v.ry;
    const [wx, wy] = c.toWorld(this.hero!.x * c.w, this.hero!.y * c.h);
    c.cx += v.rx - wx;
    c.cy += v.ry - wy;
  }

  private updateEffects(sit: ReturnType<Renderer["situation"]>, dt: number): void {
    const { info, flight, vehicle: v, planet } = this.src;
    // legs: stowed in flight, deployed near the ground on the way down (or once down)
    const want = sit.alt < 800 && (sit.vr < 2 || flight.terminal !== null || info.returning === true) ? 1 : 0;
    this.legs += (want - this.legs) * (1 - Math.exp(-dt / 0.6));
    // reentry glow ~ dynamic pressure x speed
    const speed = Math.hypot(v.vx, v.vy);
    const q = typeof info.dynamicPressure === "number" ? info.dynamicPressure : 0;
    const ref = 8e6 * (planet.circularVelocity(0) / 2426) ** 3;
    const g = sit.vr < 0 ? clamp((((q * speed) / ref) - 0.2) * 1.25, 0, 1) : 0;
    this.glow += (g - this.glow) * (1 - Math.exp(-dt / 0.4));
    // trail: dim everything before a phase change
    const returning = info.returning === true;
    if (returning !== this.lastReturning) {
      this.cutPoint = flight.trail[flight.trail.length - 1] ?? null;
      this.lastReturning = returning;
    }
    if (flight.steps === 0) this.cutPoint = null;
  }

  // --- world layers --------------------------------------------------------------------

  private visible(cx: number, cy: number, radius: number): boolean {
    const c = this.camera;
    const reach = (Math.max(this.w, this.h) / c.ppm) * 0.75 + radius;
    return Math.hypot(c.cx - cx, c.cy - cy) < reach + radius * 0.0 + 1;
  }

  private surfaceAngles(sb: SBody, radius: number): [number, number] {
    const c = this.camera;
    const dx = c.cx - sb.cx;
    const dy = c.cy - sb.cy;
    const a0 = Math.hypot(dx, dy) < 1 ? Math.PI / 2 : Math.atan2(dy, dx);
    return [a0, Math.min(Math.PI, (1.5 * (Math.max(this.w, this.h) / c.ppm)) / radius + 0.06)];
  }

  /** Fill everything at or below `radius` about the body centre: a circle, or an arc polygon when huge. */
  private fillBelow(sb: SBody, radius: number, color: RGB, edge?: RGB): void {
    const ctx = this.ctx;
    const c = this.camera;
    const rpx = radius * c.ppm;
    ctx.fillStyle = css(color);
    if (rpx < 1.3 * Math.max(this.w, this.h)) {
      const [x, y] = c.toScreen(sb.cx, sb.cy);
      ctx.beginPath();
      ctx.arc(x, y, rpx, 0, Math.PI * 2);
      ctx.fill();
      if (edge) {
        ctx.strokeStyle = css(edge);
        ctx.lineWidth = 2;
        ctx.stroke();
      }
      return;
    }
    const [a0, half] = this.surfaceAngles(sb, radius);
    const n = 72;
    const at = (rr: number, a: number): [number, number] => c.toScreen(sb.cx + rr * Math.cos(a), sb.cy + rr * Math.sin(a));
    const inner = Math.max(0.05 * radius, radius - 8 * (this.w / c.ppm));
    ctx.beginPath();
    for (let i = 0; i <= n; i++) {
      const [x, y] = at(radius, a0 - half + (2 * half * i) / n);
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    for (const a of [a0 + half, a0 - half]) ctx.lineTo(...at(inner, a));
    ctx.closePath();
    ctx.fill();
    if (edge) {
      ctx.strokeStyle = css(edge);
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let i = 0; i <= n; i++) {
        const [x, y] = at(radius, a0 - half + (2 * half * i) / n);
        i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      }
      ctx.stroke();
    }
  }

  private drawBody(sb: SBody): void {
    const c = this.camera;
    const ctx = this.ctx;
    const top = sb.radius + (sb.atmo?.top ?? 0);
    if (!this.visible(sb.cx, sb.cy, top)) return;
    if (sb.atmo) {
      const n = 20;
      for (let i = n - 1; i >= 0; i--) {
        const alt = sb.atmo.top * ((i + 1) / n) ** 1.35;
        this.fillBelow(sb, sb.radius + alt, mix(sb.atmo.color, SPACE, (alt / sb.atmo.top) ** 0.65));
      }
    }
    const [cx, cy] = c.toScreen(sb.cx, sb.cy);
    const rpx = sb.radius * c.ppm;
    if (rpx < 3 && !sb.launch) {
      ctx.fillStyle = css(sb.pal.ground); // keep tiny bodies visible
      ctx.beginPath();
      ctx.arc(cx, cy, 3, 0, Math.PI * 2);
      ctx.fill();
    }
    // relief ridges (behind the ground line), only where they are big enough to read
    if (c.ppm > 0.012 && rpx > 200 && !this.hero) this.drawRidges(sb); // hero framing is metres wide: relief would wall off the sky
    this.fillBelow(sb, sb.radius, sb.pal.ground, sb.pal.edge);
    if (rpx > 4 && rpx < 1.3 * Math.max(this.w, this.h)) this.shade(sb, cx, cy, rpx);
    if (c.ppm > 0.012 && rpx > 200) this.drawSite(sb);
    if (!sb.launch && sb.body) {
      const soiPx = sb.body.soi * c.ppm;
      if (1.4 * rpx < soiPx && soiPx < 2500) {
        ctx.strokeStyle = css(SPACE_LINE);
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(cx, cy, soiPx, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
  }

  /** A terminator from the star direction (or a fixed light), so a moon is not a flat disc. */
  private shade(sb: SBody, cx: number, cy: number, rpx: number): void {
    const ctx = this.ctx;
    const star = this.bodies().find((b) => b.kind === "star");
    let lx = -0.6;
    let ly = 0.8;
    if (star) {
      const [sx, sy] = star.position(this.src.flight.time);
      const d = Math.hypot(sx - sb.cx, sy - sb.cy) || 1;
      lx = (sx - sb.cx) / d;
      ly = (sy - sb.cy) / d;
    }
    const cr = Math.cos(this.camera.rot);
    const sr = Math.sin(this.camera.rot);
    [lx, ly] = [lx * cr - ly * sr, lx * sr + ly * cr]; // light direction on screen
    const g = ctx.createLinearGradient(cx + lx * rpx, cy - ly * rpx, cx - lx * rpx, cy + ly * rpx);
    g.addColorStop(0, "rgba(0,0,10,0)");
    g.addColorStop(0.5, "rgba(0,0,10,0.05)");
    g.addColorStop(0.85, "rgba(0,0,12,0.55)");
    g.addColorStop(1, "rgba(0,0,12,0.7)");
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, rpx, 0, Math.PI * 2);
    ctx.clip();
    ctx.fillStyle = g;
    ctx.fillRect(cx - rpx, cy - rpx, 2 * rpx, 2 * rpx);
    ctx.restore();
  }

  private drawRidges(sb: SBody): void {
    const c = this.camera;
    const ctx = this.ctx;
    const [a0, half] = this.surfaceAngles(sb, sb.radius);
    const amp = reliefAmplitude(sb.radius);
    const aSite = sb.siteAngle ?? Math.PI / 2;
    const flat = [0];
    const n = 120;
    for (const layer of [1, 0]) {
      ctx.fillStyle = css(layer ? mix(sb.pal.dark, SPACE, 0.25) : sb.pal.dark);
      ctx.beginPath();
      for (let i = 0; i <= n; i++) {
        const a = a0 - half + (2 * half * i) / n;
        const arc = sb.radius * (a - aSite);
        const hgt = ridgeHeight(sb.seed, arc, amp, layer, flat) + (layer ? 12 : 0);
        const [x, y] = c.toScreen(sb.cx + (sb.radius + hgt) * Math.cos(a), sb.cy + (sb.radius + hgt) * Math.sin(a));
        i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      }
      for (const a of [a0 + half, a0 - half]) {
        const [x, y] = c.toScreen(sb.cx + sb.radius * 0.995 * Math.cos(a), sb.cy + sb.radius * 0.995 * Math.sin(a));
        ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.fill();
    }
  }

  /** The launch pad (planet) or the landing-site flag (other bodies). */
  private drawSite(sb: SBody): void {
    const c = this.camera;
    const ctx = this.ctx;
    if (sb.siteAngle === null) return;
    const R = sb.radius;
    const at = (arc: number, up: number): [number, number] => {
      const a = sb.siteAngle! + arc / R;
      return c.toScreen(sb.cx + (R + up) * Math.cos(a), sb.cy + (R + up) * Math.sin(a));
    };
    const poly = (pts: [number, number][], col: RGB) => {
      ctx.fillStyle = css(col);
      ctx.beginPath();
      pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.closePath();
      ctx.fill();
    };
    if (sb.launch) {
      poly([at(-70, 0), at(70, 0), at(70, -24), at(-70, -24)], PAD);
      poly([at(-58, 64), at(-46, 64), at(-46, 0), at(-58, 0)], PAD_DARK);
      if (c.ppm < 0.05) label(ctx, "pad", COLORS.dim, ...at(70, 4), this.taken);
    } else {
      const [bx, by] = at(0, 0);
      const [tx, ty] = at(0, 22);
      ctx.strokeStyle = css(SITE);
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(bx, by);
      ctx.lineTo(tx, ty);
      ctx.stroke();
      poly([[tx, ty], at(14, 17), at(0, 12)].map(([x, y]) => [x, y] as [number, number]), SITE);
    }
  }

  private drawSpaceLine(): void {
    const { planet, vehicle: v } = this.src;
    const c = this.camera;
    const sb = this.surfaceBodies()[0];
    const radius = planet.radius + planet.spaceAltitude;
    if (!this.visible(0, 0, radius)) return;
    const [a0, half] = this.surfaceAngles(sb, radius);
    const n = Math.max(48, Math.floor(half * 200));
    const ctx = this.ctx;
    ctx.strokeStyle = css(SPACE_LINE);
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i < n; i += 2) {
      const aa = a0 - half + (2 * half * i) / n;
      const bb = a0 - half + (2 * half * (i + 1)) / n;
      const [x1, y1] = c.toScreen(radius * Math.cos(aa), radius * Math.sin(aa));
      const [x2, y2] = c.toScreen(radius * Math.cos(bb), radius * Math.sin(bb));
      if (Math.abs(x1) < 3000 && Math.abs(y1) < 3000) {
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
      }
    }
    ctx.stroke();
    const ang = Math.atan2(v.ry, v.rx);
    const [lx, ly] = c.toScreen(radius * Math.cos(ang), radius * Math.sin(ang));
    if (lx > 20 && lx < this.w - 20 && ly > 20 && ly < this.h - 20) label(ctx, `space ${fmt(planet.spaceAltitude / 1000)} km`, SPACE_LINE, lx + 8, ly - 18, this.taken);
  }

  private drawOrbit(soi: Soi, sit: ReturnType<Renderer["situation"]>): void {
    const { planet } = this.src;
    const isStar = sit.isStar;
    const path = orbitPath({
      mu: soi.mu, bodyR: soi.radius, bx: soi.cx, by: soi.cy, rx: sit.rx, ry: sit.ry, vx: sit.vx, vy: sit.vy,
      minApo: soi.body ? 0.05 * soi.radius : 0.3 * planet.spaceAltitude,
      rLim: isStar ? 3 * this.systemSpan() : soi.body ? soi.body.soi : 3.2 * planet.radius,
    });
    if (!path) return;
    const ctx = this.ctx;
    const c = this.camera;
    ctx.strokeStyle = css(COLORS.orbit);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    let pen = false;
    for (const [x, y] of path.pts) {
      const [sx, sy] = c.toScreen(x, y);
      if (Math.abs(sx) > 4000 || Math.abs(sy) > 4000) {
        pen = false;
        continue;
      }
      pen ? ctx.lineTo(sx, sy) : ctx.moveTo(sx, sy);
      pen = true;
    }
    ctx.stroke();
    const marks: [[number, number] | null, number, string][] = [[path.ap, path.apoAlt, "Ap"], [path.pe, path.periAlt, "Pe"]];
    for (const [pos, alt, name] of marks) {
      if (!pos || alt <= 0) continue;
      const [sx, sy] = c.toScreen(...pos);
      if (sx < 10 || sy < 10 || sx > this.w - 10 || sy > this.h - 10) continue;
      ctx.fillStyle = css(COLORS.orbit);
      ctx.beginPath();
      ctx.arc(sx, sy, 4, 0, Math.PI * 2);
      ctx.fill();
      label(ctx, `${name} ${fmt(alt / 1000)}k`, COLORS.orbit, sx + 6, sy - 16, this.taken);
    }
  }

  /** Stars (suns) with the system's orbit circles. */
  private drawStars(): void {
    const ctx = this.ctx;
    const c = this.camera;
    for (const b of this.bodies()) {
      if (b.kind !== "star") continue;
      const [sx, sy] = c.toScreen(...b.position(this.src.flight.time));
      for (const radius of this.src.systemOrbitRadii ?? []) {
        const rpx = radius * c.ppm;
        if (rpx > 20 && rpx < 20000) {
          ctx.strokeStyle = css(SYSTEM_ORBIT);
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.arc(sx, sy, rpx, 0, Math.PI * 2);
          ctx.stroke();
        }
      }
      if (sx > -400 && sx < this.w + 400 && sy > -400 && sy < this.h + 400) {
        const r = Math.max(4, b.radius * c.ppm);
        ctx.fillStyle = css(SUN, 0.25);
        ctx.beginPath();
        ctx.arc(sx, sy, r * 1.8, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = css(SUN);
        ctx.beginPath();
        ctx.arc(sx, sy, r, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  private drawSecondaryMarkers(sbs: SBody[]): void {
    const c = this.camera;
    for (const sb of sbs) {
      if (sb.launch) continue;
      const [x, y] = c.toScreen(sb.cx, sb.cy);
      if (sb.radius * c.ppm < 200 && x > 0 && x < this.w && y > 0 && y < this.h) label(this.ctx, sb.name.replace(/_/g, " "), COLORS.dim, x + 8, y + sb.radius * c.ppm + 4, this.taken);
    }
  }

  private drawTrail(): void {
    const { flight } = this.src;
    const trail = flight.trail;
    const step = Math.max(1, Math.floor(trail.length / 1200));
    const pts: [number, number][] = [];
    for (let i = 0; i < trail.length; i += step) pts.push(trail[i]);
    if (trail.length) pts.push(trail[trail.length - 1]);
    const n = pts.length;
    if (n < 2) return;
    const cutIdx = this.cutPoint ? pts.findIndex((p) => p === this.cutPoint) : -1;
    const ctx = this.ctx;
    const c = this.camera;
    ctx.lineWidth = 1.5;
    let prev: [number, number] | null = null;
    // batch segments into 8 alpha buckets so we stroke 8 paths, not 1200
    const buckets: [number, number, number, number][][] = Array.from({ length: 8 }, () => []);
    pts.forEach((p, i) => {
      const s = c.toScreen(p[0], p[1]);
      const ok = Math.abs(s[0]) < 4000 && Math.abs(s[1]) < 4000;
      if (prev && ok) {
        const age = i / n; // 0 old .. 1 new
        let a = 0.06 + 0.9 * age ** 1.6;
        if (cutIdx >= 0 && i <= cutIdx) a *= 0.2;
        buckets[Math.min(7, Math.floor(a * 8))].push([prev[0], prev[1], s[0], s[1]]);
      }
      prev = ok ? s : null;
    });
    buckets.forEach((segs, b) => {
      if (!segs.length) return;
      ctx.strokeStyle = css(TRAIL, (b + 0.5) / 8);
      ctx.beginPath();
      for (const [x1, y1, x2, y2] of segs) {
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
      }
      ctx.stroke();
    });
  }

  private drawVehicle(soi: Soi, sit: ReturnType<Renderer["situation"]>): void {
    const { vehicle: v, flight, planet } = this.src;
    const c = this.camera;
    const ctx = this.ctx;
    const g = this.geometry();
    const length = stackLength(g, v.stage);
    const { k } = rocketScale(length, c.ppm, 22);
    const [sx, sy] = c.toScreen(v.rx, v.ry);

    const d = v.debris;
    if (d) {
      const [dx, dy] = c.toScreen(d.rx, d.ry);
      if (dx > -200 && dx < this.w + 200 && dy > -200 && dy < this.h + 200) {
        drawDebris({ ctx, x: dx, y: dy, theta: d.theta + c.rot, k }, g, Math.max(0, v.stage - 1));
      }
    }
    // reentry glow: a hot streak behind the vehicle, along its velocity
    if (this.glow > 0.02) {
      const [bx, by] = c.toScreen(v.rx - v.vx, v.ry - v.vy); // one second back along the path, on screen
      const bl = Math.hypot(bx - sx, by - sy) || 1;
      const dirx = (bx - sx) / bl;
      const diry = (by - sy) / bl;
      const rpx = Math.max(14, length * k) * (1.2 + 1.8 * this.glow);
      const grad = ctx.createRadialGradient(sx, sy, 0, sx, sy, rpx);
      grad.addColorStop(0, `rgba(255,200,120,${0.85 * this.glow})`);
      grad.addColorStop(0.45, `rgba(255,110,50,${0.45 * this.glow})`);
      grad.addColorStop(1, "rgba(255,80,30,0)");
      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(sx, sy, rpx, 0, Math.PI * 2);
      ctx.fill();
      const tail = ctx.createLinearGradient(sx, sy, sx + dirx * rpx * 2.6, sy + diry * rpx * 2.6);
      tail.addColorStop(0, `rgba(255,150,70,${0.7 * this.glow})`);
      tail.addColorStop(1, "rgba(255,90,30,0)");
      ctx.strokeStyle = tail;
      ctx.lineWidth = Math.max(4, rpx * 0.5);
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(sx + dirx * rpx * 2.6, sy + diry * rpx * 2.6);
      ctx.stroke();
      ctx.restore();
    }
    const vacuum = 1 - clamp(planet.density(Math.max(0, sit.alt)) / planet.rho0, 0, 1);
    const flicker = 1 + 0.22 * (Math.random() - 0.5);
    drawRocket({ ctx, x: sx, y: sy, theta: v.theta + c.rot, k }, g, {
      stage: v.stage,
      throttle: flight.terminal === null ? v.throttleActual : 0,
      vacuum: soi.body === null ? vacuum : 1 - clamp((soi.body.atmosphere?.density(Math.max(0, sit.alt)) ?? 0) / (soi.body.atmosphere?.rho0 || 1), 0, 1),
      legs: (this.src.legs ?? this.src.info.returning !== undefined) ? this.legs : undefined,
      flicker,
    });
    // ship marker: easy to spot when the vehicle is a few pixels long
    if (length * c.ppm < 14) {
      ctx.strokeStyle = css(COLORS.accent);
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(sx, sy, 11, 0, Math.PI * 2);
      ctx.stroke();
    }
  }

  // --- wayfinding (MIT-904) ------------------------------------------------------------------

  private drawWayfinding(soi: Soi, sit: ReturnType<Renderer["situation"]>): void {
    if (!this.overlays) return;
    const { planet, vehicle: v, info, flight } = this.src;
    const ctx = this.ctx;
    const c = this.camera;

    // predicted touchdown: the conic's impact point on the surface
    let impact = this.src.impact;
    if (impact === undefined && flight.terminal === null && v.airborne && sit.alt > 50 && (info.returning === true || sit.vr < 0)) {
      if (soi.body === null) {
        const [hit, miss] = impactPoint(planet.mu, planet.radius, v.rx, v.ry, v.vx, v.vy, Math.PI / 2);
        if (hit) {
          const a = Math.PI / 2 + miss;
          impact = { x: planet.radius * Math.cos(a), y: planet.radius * Math.sin(a), missM: planet.radius * Math.abs(miss) };
        }
      } else if (!sit.isStar) {
        // any other body: Guidance's conic impact, drawn where it meets the (tidally locked) surface
        const b = soi.body;
        const site = this.src.siteAngle ?? 0;
        const g = new Guidance(b, flight.time, v.rx, v.ry, v.vx, v.vy, site, 0, 0);
        if (g.impact.reaches && Number.isFinite(g.impact.dt)) {
          const miss = g.actualMiss;
          const a = b.angle(flight.time) + site + miss / b.radius;
          impact = { x: soi.cx + b.radius * Math.cos(a), y: soi.cy + b.radius * Math.sin(a), missM: Math.abs(miss) };
        }
      }
    }
    if (impact) {
      const [x, y] = c.toScreen(impact.x, impact.y);
      const col: RGB = impact.missM <= 500 ? COLORS.good : impact.missM <= 5000 ? [255, 190, 80] : COLORS.bad;
      if (x > -20 && x < this.w + 20 && y > -20 && y < this.h + 20) {
        ctx.strokeStyle = css(col);
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(x - 7, y - 7);
        ctx.lineTo(x + 7, y + 7);
        ctx.moveTo(x + 7, y - 7);
        ctx.lineTo(x - 7, y + 7);
        ctx.stroke();
        label(ctx, `impact ${km(impact.missM)}`, col, x + 10, y - 22, this.taken);
      }
    }

    // target arrow
    let target = this.src.target;
    if (target === undefined && info.returning === true && soi.body === null) target = { x: 0, y: planet.radius, label: "pad" };
    if (!target || flight.terminal !== null) return;
    const [tx, ty] = c.toScreen(target.x, target.y);
    const dist = Math.hypot(target.x - v.rx, target.y - v.ry);
    const e = edgeMarker(this.w, this.h, 26, tx, ty);
    ctx.fillStyle = css([255, 214, 110]);
    ctx.strokeStyle = css([255, 214, 110]);
    if (!e) {
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(tx, ty, 14, 0, Math.PI * 2);
      ctx.stroke();
      label(ctx, `${target.label} ${km(dist)}`, [255, 214, 110], tx + 18, ty - 8, this.taken);
    } else this.arrow(e.x, e.y, e.angle, `${target.label} ${km(dist)}`, [255, 214, 110]);
  }

  private arrow(x: number, y: number, angle: number, text_: string, color: RGB): void {
    const ctx = this.ctx;
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(angle);
    ctx.fillStyle = css(color);
    ctx.beginPath();
    ctx.moveTo(14, 0);
    ctx.lineTo(-8, 9);
    ctx.lineTo(-3, 0);
    ctx.lineTo(-8, -9);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
    const tw = textWidth(ctx, text_, 13);
    const tx = clamp(x - Math.cos(angle) * (tw / 2 + 18) - tw / 2, 6, this.w - tw - 6);
    const ty = clamp(y - Math.sin(angle) * 22 - 8, 6, this.h - 24);
    panel(ctx, tx - 4, ty - 2, tw + 8, 18, 0.55);
    text(ctx, text_, tx, ty, 13, color);
  }

  private drawOffscreen(): void {
    const v = this.src.vehicle;
    const [sx, sy] = this.camera.toScreen(v.rx, v.ry);
    const e = edgeMarker(this.w, this.h, 26, sx, sy);
    if (e) this.arrow(e.x, e.y, e.angle, "rocket", COLORS.accent);
  }

  // --- HUD ---------------------------------------------------------------------------------------

  private drawHudLayer(soi: Soi, sit: ReturnType<Renderer["situation"]>): void {
    const { info, vehicle: v, rocket, flight } = this.src;
    const num = (k: string): number => (typeof info[k] === "number" ? (info[k] as number) : 0);
    const head = soi.body === null
      ? { altKm: num("altitude") / 1000, speed: num("speed"), vr: num("vr"), vt: num("vt") }
      : {
          altKm: (sit.isStar ? sit.r : sit.alt) / 1000,
          speed: Math.hypot(sit.vx, sit.vy),
          vr: sit.vr,
          vt: -(sit.rx * sit.vy - sit.ry * sit.vx) / sit.r,
        };
    const [phase, goal, phaseColor] = this.status(soi);
    const data: HudData = {
      ...head,
      apo: soi.body === null ? num("apoapsis") : sit.apo,
      peri: soi.body === null ? num("periapsis") : sit.peri,
      dvRemaining: num("dvRemaining"),
      time: num("time") - this.timeOffset,
      stage: v.stage,
      stageCount: rocket.stages.length,
      episodeReturn: flight.episodeReturn,
      fuels: rocket.stages.map((s, i) => (i === v.stage ? v.fuel / s.propMass : i < v.stage ? 0 : 1)),
      throttle: v.throttleActual,
      phase, goal, phaseColor,
      terminal: flight.terminal,
      returning: info.returning === true,
      padDownrangeM: typeof info.padDownrange === "number" ? info.padDownrange : null,
    };
    drawHud(this.ctx, this.w, this.h - this.bottomInset, data, [], this.actionHint, this.banner);
  }

  private status(soi: Soi): [string, string, RGB] {
    const { info } = this.src;
    const returning = info.returning === true;
    let phase: string;
    if (soi.body) phase = soi.body.kind === "star" ? "INTERPLANETARY" : `${soi.name.replace(/_/g, " ").toUpperCase()} SOI`;
    else if (info.orbit) phase = "ORBIT";
    else if (info.inSpace) phase = "IN SPACE";
    else if (returning) phase = "DESCENT";
    else if ((info.altitude as number) < 1 && (info.speed as number) < 1) phase = "ON THE PAD";
    else phase = "ASCENT";
    const site = (info.moonSiteDistance ?? info.marsSiteDistance) as number | undefined;
    const hold = typeof info.orbitProgress === "number" ? `Hold orbit ${Math.round(info.orbitProgress * 100)}%` : null;
    let goal: string;
    if (site !== undefined) {
      const target = info.moonSiteDistance !== undefined ? "the Moon" : "Mars";
      if (soi.body && soi.body.kind !== "star") goal = `Land on the site \u00b7 ${km(site)}`;
      else if (info.transfer) goal = `Fly to ${target}`;
      else goal = info.orbit && hold ? hold : "Reach orbit";
    } else if (returning) {
      goal = `${info.inSpace ? "Return to the pad" : "Land on the pad"} \u00b7 ${km(info.padDownrange as number)}`;
    } else if (info.orbit) goal = hold ?? "Orbit reached";
    else goal = "Reach orbit";
    return [phase, goal, phase === "ORBIT" ? COLORS.good : COLORS.accent];
  }

  private drawControls(): void {
    const ctx = this.ctx;
    for (const b of this.buttons()) {
      panel(ctx, b.rect.x, b.rect.y, b.rect.w, b.rect.h, 0.7);
      text(ctx, b.label, b.rect.x + b.rect.w / 2, b.rect.y + 6, 20, COLORS.text, "center", "600");
    }
    if (this.camera.mode === "manual") {
      const compact = this.w < 640;
      const msg = compact ? "MANUAL \u00b7 tap \u25ce" : "MANUAL \u00b7 F to follow the rocket";
      const tw = textWidth(ctx, msg, 13, "700") + 20;
      const x = compact ? 10 : this.w - tw - 54;
      const y = (compact ? this.h - 120 : this.h - 38) - this.bottomInset;
      panel(ctx, x, y, tw, 26, 0.75);
      text(ctx, msg, x + tw / 2, y + 6, 13, [255, 190, 80], "center", "700");
    }
    // scale bar
    const ppm = this.camera.ppm;
    const nice = [1, 2, 5].flatMap((m) => [-1, 0, 1, 2, 3, 4, 5, 6, 7, 8].map((e) => m * 10 ** e)).sort((a, b) => a - b).find((m) => m * ppm >= 60) ?? 1e9;
    const px = nice * ppm;
    const x0 = this.w < 640 ? 10 : this.w / 2 - px / 2;
    // on a phone the objective panel sits bottom-left: keep the scale bar above it
    const y0 = this.h - (this.w < 640 ? 84 : 18) - this.bottomInset;
    ctx.strokeStyle = css(COLORS.dim);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(x0, y0 - 4);
    ctx.lineTo(x0, y0);
    ctx.lineTo(x0 + px, y0);
    ctx.lineTo(x0 + px, y0 - 4);
    ctx.stroke();
    text(ctx, nice >= 1000 ? `${nice / 1000} km` : `${nice} m`, x0 + px / 2, y0 - 18, 12, COLORS.dim, "center");
  }
}

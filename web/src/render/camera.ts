/**
 * Camera: world <-> screen math, Auto/Manual modes (MIT-189), and the calm Auto framer.
 *
 * World is y-up metres; screen is y-down CSS pixels. `span` is the half-width of the view in metres.
 * Manual input (zoom, pan) turns Auto off; `focus()` turns it back on and the camera glides home.
 */

import { clamp, lerp } from "./format";

export const MIN_SPAN = 100; // half-width, so ~200 m across

export type CameraMode = "auto" | "manual";

export interface Frame {
  cx: number;
  cy: number;
  span: number;
  /** View rotation (rad): world is turned counter-clockwise by this much on screen. Landing close-ups use it to put "up" up. */
  rot?: number;
}

const wrapAngle = (a: number): number => Math.atan2(Math.sin(a), Math.cos(a));

export class Camera {
  cx = 0;
  cy = 0;
  span = 1500;
  rot = 0;
  mode: CameraMode = "auto";
  maxSpan = 1e9;
  private frameSet = false;

  constructor(
    public w = 960,
    public h = 720,
  ) {}

  get ppm(): number {
    return this.w / 2 / this.span;
  }

  resize(w: number, h: number): void {
    this.w = w;
    this.h = h;
  }

  toScreen(x: number, y: number): [number, number] {
    const k = this.ppm;
    const dx = x - this.cx;
    const dy = y - this.cy;
    const c = Math.cos(this.rot);
    const s = Math.sin(this.rot);
    return [(dx * c - dy * s) * k + this.w / 2, -(dx * s + dy * c) * k + this.h / 2];
  }

  toWorld(sx: number, sy: number): [number, number] {
    const k = this.ppm;
    const rx = (sx - this.w / 2) / k;
    const ry = -(sy - this.h / 2) / k;
    const c = Math.cos(this.rot);
    const s = Math.sin(this.rot);
    return [rx * c + ry * s + this.cx, -rx * s + ry * c + this.cy];
  }

  private clampSpan(s: number): number {
    return clamp(s, MIN_SPAN, this.maxSpan);
  }

  /** Zoom by `factor` (>1 zooms in) keeping the world point under (sx, sy) fixed. Switches to Manual. */
  zoomAbout(sx: number, sy: number, factor: number): void {
    this.mode = "manual";
    const [wx, wy] = this.toWorld(sx, sy);
    this.span = this.clampSpan(this.span / factor);
    const [wx2, wy2] = this.toWorld(sx, sy);
    this.cx += wx - wx2;
    this.cy += wy - wy2;
  }

  /** Drag the view by a screen delta (the world follows the finger). Switches to Manual. */
  panBy(dxPx: number, dyPx: number): void {
    this.mode = "manual";
    const [ax, ay] = this.toWorld(this.w / 2, this.h / 2);
    const [bx, by] = this.toWorld(this.w / 2 - dxPx, this.h / 2 - dyPx);
    this.cx += bx - ax;
    this.cy += by - ay;
  }

  /** Forget the current framing: the next update snaps (new flight). */
  snap(): void {
    this.frameSet = false;
    this.mode = "auto";
  }

  /** Back to the rocket: Auto on, the framer glides the camera there. */
  focus(): void {
    this.mode = "auto";
  }

  /** Advance one frame. In Auto the camera eases to `target`; in Manual it stays where the user left it. */
  update(target: Frame, dt: number): void {
    if (!this.frameSet) {
      this.cx = target.cx;
      this.cy = target.cy;
      this.span = this.clampSpan(target.span);
      this.rot = target.rot ?? 0;
      this.frameSet = true;
      this.lastTarget = { ...target };
      return;
    }
    if (this.mode === "manual") {
      this.lastTarget = { ...target };
      return;
    }
    // Ease the offset from the moving target, not the position, so a fast rocket never lags off screen.
    const prev = this.lastTarget ?? target;
    const decay = Math.exp(-dt / 0.45);
    this.cx = target.cx + (this.cx - prev.cx) * decay;
    this.cy = target.cy + (this.cy - prev.cy) * decay;
    const lsOff = (Math.log(this.span) - Math.log(prev.span)) * Math.exp(-dt / 0.55);
    this.span = this.clampSpan(Math.exp(Math.log(target.span) + lsOff));
    this.rot = (target.rot ?? 0) + wrapAngle(this.rot - (prev.rot ?? 0)) * Math.exp(-dt / 0.7);
    this.lastTarget = { ...target };
  }
  private lastTarget: Frame | null = null;
}

// --- Auto framing ----------------------------------------------------------------

export const LEVEL_BASE = 40; // smallest Auto span (m), a landing touchdown
const HYSTERESIS = 0.8; // in octaves: a level holds until the wanted span is 0.8 octaves away

/** Discrete zoom ladder (one octave per rung) with hysteresis; returns the rung index. */
export function pickLevel(wantedSpan: number, current: number | null): number {
  const x = Math.log2(Math.max(wantedSpan, 1) / LEVEL_BASE);
  if (current !== null && Math.abs(x - current) < HYSTERESIS) return current;
  return Math.max(0, Math.round(x));
}

export const levelSpan = (level: number): number => LEVEL_BASE * 2 ** level;

export interface FrameInput {
  rx: number;
  ry: number;
  /** Altitude above the nearest surface body, and its vertical speed. */
  alt: number;
  vr: number;
  returning: boolean;
  terminal: boolean;
  /** Rocket-view half-width (without close-up) and the whole-body map span. */
  rocketSpan: number;
  mapSpan: number;
  /** 0 = rocket view, 1 = map view (target, unsmoothed). */
  mapBlend: number;
  /** Surface-body centre the map view is centred on (target), and "radially up" at the rocket. */
  focus: [number, number];
  focusBlend: number;
  up: [number, number];
  /** Floor so the rocket never leaves the screen during the map blend. */
  minSpan?: number;
}

/** Stateful Auto framer: smoothed blends, landing close-up, discrete zoom levels. No lurch, no continuous zoom. */
export class AutoFramer {
  blend = 0;
  fblend = 0;
  landing = false;
  level: number | null = null;
  private init = false;

  update(inp: FrameInput, dt: number): Frame {
    if (!this.init) {
      this.blend = inp.mapBlend;
      this.fblend = inp.focusBlend;
      this.init = true;
    } else {
      this.blend += (inp.mapBlend - this.blend) * (1 - Math.exp(-dt / 1.6));
      this.fblend += (inp.focusBlend - this.fblend) * (1 - Math.exp(-dt / 1.2));
    }

    // Sticky landing close-up: low and coming down (or flying a return), until clearly climbing away.
    if (!this.landing && inp.alt < 3000 && (inp.vr < -1 || (inp.returning && inp.alt < 1500))) this.landing = true;
    else if (this.landing && !inp.terminal && (inp.alt > 4500 || (inp.vr > 1 && !inp.returning))) this.landing = false;

    let wanted: number;
    if (this.landing && this.blend < 0.5) wanted = clamp(45 + 2.0 * inp.alt, LEVEL_BASE, 4000);
    else wanted = Math.exp(lerp(Math.log(inp.rocketSpan), Math.log(inp.mapSpan), this.blend));
    this.level = pickLevel(wanted, this.level);
    let span = levelSpan(this.level);
    // never let the map-blend geometry push the rocket off screen
    const d = Math.hypot(inp.rx - this.fblend * inp.focus[0], inp.ry - this.fblend * inp.focus[1]);
    span = Math.max(span, 1.9 * this.blend * d, inp.minSpan ?? 0);

    const m = this.blend;
    const bias = (this.landing ? 0.3 : 0.18) * span * (1 - m);
    const fx = this.fblend * inp.focus[0];
    const fy = this.fblend * inp.focus[1];
    return {
      cx: lerp(inp.rx + inp.up[0] * bias, fx, m),
      cy: lerp(inp.ry + inp.up[1] * bias, fy, m),
      span,
      // landing close-up: turn the view so the local vertical is screen-up
      rot: this.landing && this.blend < 0.5 ? Math.PI / 2 - Math.atan2(inp.up[1], inp.up[0]) : 0,
    };
  }
}

/** Where to draw an edge-of-screen marker for a point (sx, sy) outside the inset screen; null when it is inside. */
export function edgeMarker(w: number, h: number, inset: number, sx: number, sy: number): { x: number; y: number; angle: number } | null {
  if (sx >= inset && sx <= w - inset && sy >= inset && sy <= h - inset) return null;
  const dx = sx - w / 2;
  const dy = sy - h / 2;
  const hx = w / 2 - inset;
  const hy = h / 2 - inset;
  const t = Math.min(dx === 0 ? Infinity : hx / Math.abs(dx), dy === 0 ? Infinity : hy / Math.abs(dy));
  return { x: w / 2 + dx * t, y: h / 2 + dy * t, angle: Math.atan2(dy, dx) };
}

/** The HUD pass (PR #21 port): readouts, stage/throttle bars, objective line, end banner. CSS-pixel layout. */

import { css, fmt, freeSpot, km, type Rect, type RGB } from "./format";

export const COLORS = {
  text: [214, 220, 235] as RGB,
  dim: [178, 186, 206] as RGB,
  barBg: [40, 45, 60] as RGB,
  fuel: [118, 200, 122] as RGB,
  throttle: [255, 170, 70] as RGB,
  good: [98, 200, 120] as RGB,
  bad: [235, 100, 90] as RGB,
  accent: [120, 170, 255] as RGB,
  orbit: [168, 156, 235] as RGB,
};

const FONT = `ui-sans-serif, -apple-system, "Helvetica Neue", Arial, sans-serif`;

export function text(ctx: CanvasRenderingContext2D, s: string, x: number, y: number, size: number, color: RGB, align: CanvasTextAlign = "left", weight = "500"): void {
  ctx.font = `${weight} ${size}px ${FONT}`;
  ctx.textAlign = align;
  ctx.textBaseline = "top";
  ctx.fillStyle = css(color);
  ctx.fillText(s, x, y);
}

export function textWidth(ctx: CanvasRenderingContext2D, s: string, size: number, weight = "500"): number {
  ctx.font = `${weight} ${size}px ${FONT}`;
  return ctx.measureText(s).width;
}

export function panel(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, alpha = 0.6): void {
  ctx.fillStyle = `rgba(10,13,24,${alpha})`;
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, 6);
  ctx.fill();
}

export interface HudData {
  altKm: number;
  speed: number;
  vr: number;
  vt: number;
  apo: number;
  peri: number;
  dvRemaining: number;
  time: number;
  stage: number;
  stageCount: number;
  episodeReturn: number;
  /** Fuel fraction per stage (current, spent, full). */
  fuels: number[];
  throttle: number;
  phase: string;
  goal: string;
  phaseColor: RGB;
  terminal: string | null;
  returning: boolean;
  padDownrangeM: number | null;
}

export const BANNERS: Record<string, [string, RGB]> = {
  crashed: ["CRASHED", COLORS.bad],
  landed: ["LANDED", COLORS.text],
  landed_on_pad: ["LANDED ON THE PAD", COLORS.good],
  landed_moon: ["LANDED ON THE MOON", COLORS.good],
  landed_moon_site: ["LANDED ON THE SITE", COLORS.good],
  landed_mars: ["LANDED ON MARS", COLORS.good],
  landed_mars_site: ["LANDED ON THE SITE", COLORS.good],
  escaped: ["ESCAPED THE PLANET", COLORS.orbit],
  orbit: ["STABLE ORBIT", COLORS.good],
  time_limit: ["TIME'S UP", COLORS.text],
};

/** Draws the HUD and appends every panel rect to `taken` so map labels keep clear of it. */
export function drawHud(ctx: CanvasRenderingContext2D, w: number, h: number, d: HudData, taken: Rect[], actionHint: string, banner = true): void {
  const compact = w < 640;
  const u = compact ? 0.68 : 1;
  const T = COLORS.text;
  const D = COLORS.dim;

  // left: altitude and speed big, then the details that apply right now
  const rows: [string, string][] = [[`vr ${fmt(d.vr, 0, true)}`, `vt ${fmt(d.vt, 0, true)}`]];
  if (Number.isFinite(d.apo) && d.apo >= 1000) rows.push([`Ap ${km(d.apo)}`, d.peri >= 0 ? `Pe ${km(d.peri)}` : ""]);
  rows.push([`dv ${fmt(d.dvRemaining)}`, `t ${fmt(d.time)} s`]);
  rows.push([`stage ${d.stage + 1}/${d.stageCount}`, `R ${fmt(d.episodeReturn, 1)}`]);
  const lw = 280 * u;
  const lh = (104 + 24 * rows.length) * u;
  panel(ctx, 10, 10, lw, lh);
  text(ctx, `${fmt(d.altKm, 1)} km`, 24 * u, 18 * u, 52 * u * 0.8, T, "left", "600");
  text(ctx, `${fmt(d.speed)} m/s`, 24 * u, 56 * u, 52 * u * 0.8, T, "left", "600");
  let y = 100 * u;
  for (const [l, r] of rows) {
    text(ctx, l, 24 * u, y, 17 * u, D);
    text(ctx, r, 150 * u, y, 17 * u, D);
    y += 24 * u;
  }
  taken.push({ x: 0, y: 0, w: lw + 20, h: lh + 20 });

  // right: fuel per stage and the throttle
  const n = d.stageCount;
  const rw = 190 * u;
  const rh = (20 + 24 * (n + 1)) * u;
  const rx = w - rw - 10;
  panel(ctx, rx, 10, rw, rh);
  let by = 20 * u;
  const bar = (label: string, frac: number, color: RGB, bright: boolean) => {
    text(ctx, label, rx + 8 * u, by, 14 * u, bright ? T : D);
    ctx.fillStyle = css(COLORS.barBg);
    ctx.beginPath();
    ctx.roundRect(rx + 80 * u, by + 1, 100 * u, 13 * u, 3);
    ctx.fill();
    if (frac > 0) {
      ctx.fillStyle = css(color);
      ctx.beginPath();
      ctx.roundRect(rx + 80 * u, by + 1, 100 * u * Math.min(1, frac), 13 * u, 3);
      ctx.fill();
    }
    by += 24 * u;
  };
  d.fuels.forEach((f, i) => bar(`Stage ${i + 1}`, f, COLORS.fuel, i === d.stage));
  bar("Throttle", d.throttle, COLORS.throttle, true);
  taken.push({ x: rx - 10, y: 0, w: rw + 20, h: rh + 20 });

  // objective: top centre, or bottom left on a phone where the top is full
  if (d.terminal === null) {
    const phW = textWidth(ctx, d.phase, 13 * u, "600");
    const obW = textWidth(ctx, d.goal, 21 * u);
    const bw = Math.min(w - 20, Math.max(phW, obW) + 32 * u);
    const bx = compact ? 10 : w / 2 - bw / 2;
    const byy = compact ? h - 62 * u - 10 : 10;
    panel(ctx, bx, byy, bw, 56 * u, 0.67);
    text(ctx, d.phase, bx + bw / 2, byy + 8 * u, 13 * u, d.phaseColor, "center", "700");
    text(ctx, d.goal, bx + bw / 2, byy + 28 * u, 21 * u, T, "center");
    taken.push({ x: bx - 6, y: byy - 6, w: bw + 12, h: 68 * u });
  } else if (banner) {
    const [msg, color] = BANNERS[d.terminal] ?? [d.terminal.toUpperCase(), T];
    let sub = `return ${fmt(d.episodeReturn, 1)}`;
    if (d.returning && d.padDownrangeM !== null && ["landed", "landed_on_pad", "crashed"].includes(d.terminal)) sub += `   ${km(d.padDownrangeM)} from pad`;
    const bw = Math.max(textWidth(ctx, msg, 30 * u, "700"), textWidth(ctx, sub, 17 * u)) + 48;
    const y0 = h * 0.26; // high enough not to cover a landing close-up
    panel(ctx, w / 2 - bw / 2, y0, bw, 90, 0.75);
    text(ctx, msg, w / 2, y0 + 12, 30 * u, color, "center", "700");
    text(ctx, sub, w / 2, y0 + 48, 17 * u, D, "center");
    if (actionHint) text(ctx, actionHint, w / 2, y0 + 70, 13 * u, D, "center");
    taken.push({ x: w / 2 - bw / 2, y: y0, w: bw, h: 90 });
  }
}

/** A map label placed clear of everything in `taken`, or skipped when there is no room. */
export function label(ctx: CanvasRenderingContext2D, s: string, color: RGB, x: number, y: number, taken: Rect[]): void {
  const w = textWidth(ctx, s, 13) + 4;
  const spot = freeSpot({ x: Math.round(x), y: Math.round(y), w, h: 16 }, taken);
  if (!spot) return;
  text(ctx, s, spot.x + 2, spot.y, 13, color);
  taken.push({ x: spot.x - 2, y: spot.y - 1, w: spot.w + 4, h: spot.h + 2 });
}

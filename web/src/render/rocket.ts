/** Original rocket designs generated from the Rocket preset (MIT-183): stage lengths from propellant, legs, plume. */

import type { Rocket } from "../presets";
import { clamp, css, mix, type RGB } from "./format";

export interface StageGeom {
  y0: number; // base of the stage in the full stack (m)
  y1: number; // top of the stage
  w: number; // diameter
  vacuum: boolean; // large vacuum-optimised bell
}

export interface RocketGeom {
  stages: StageGeom[];
  noseLen: number;
  total: number;
  look: Look;
}

interface Look {
  body: RGB;
  accent: RGB;
  nose: "cone" | "ogive" | "capsule";
  fins: "fins" | "grid" | "none";
}

const LOOKS: Record<string, Look> = {
  easy: { body: [236, 238, 244], accent: [214, 84, 70], nose: "cone", fins: "fins" },
  moon: { body: [232, 226, 208], accent: [230, 176, 70], nose: "capsule", fins: "fins" },
  mars: { body: [222, 150, 110], accent: [70, 60, 56], nose: "ogive", fins: "fins" },
  earth: { body: [240, 240, 244], accent: [40, 46, 60], nose: "ogive", fins: "grid" },
};
const FALLBACK: Look = LOOKS.easy;

/** Stage lengths come from propellant volume (850 kg/m3) in a tank of the stage's diameter. */
export function buildRocketGeom(rocket: Rocket): RocketGeom {
  const d = 0.55 * Math.cbrt(rocket.launchMass / 1000);
  let y = 0;
  const stages: StageGeom[] = rocket.stages.map((s, i) => {
    const w = d * (i === 0 ? 1 : 0.88);
    const len = 0.9 * w + s.propMass / (850 * Math.PI * (w / 2) ** 2);
    const g = { y0: y, y1: y + len, w, vacuum: s.isp >= 330 };
    y += len;
    return g;
  });
  const top = stages[stages.length - 1].w;
  const look = LOOKS[rocket.name] ?? FALLBACK;
  const noseLen = (look.nose === "capsule" ? 1.4 : 2.3) * top;
  return { stages, noseLen, total: y + noseLen, look };
}

/** Length (m) of the stack from the base of stage `stage` to the nose tip. */
export const stackLength = (g: RocketGeom, stage: number): number => g.total - g.stages[stage].y0;

type Ctx = CanvasRenderingContext2D;

function poly(ctx: Ctx, pts: [number, number][], fill: string): void {
  ctx.fillStyle = fill;
  ctx.beginPath();
  pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.closePath();
  ctx.fill();
}

const SHADE: RGB = [90, 96, 112];

function drawStage(ctx: Ctx, g: RocketGeom, i: number, x0: number, withFins: boolean): void {
  const s = g.stages[i];
  const a = s.y0 - x0;
  const b = s.y1 - x0;
  const hw = s.w / 2;
  const { body, accent, fins } = g.look;
  const col = i === 0 ? mix(body, SHADE, 0.12) : body;
  if (s.vacuum) {
    poly(ctx, [[a, 0.28 * hw], [a + 0.5 * s.w, 0.8 * hw], [a + 0.5 * s.w, -0.8 * hw], [a, -0.28 * hw]], css(SHADE));
  } else {
    poly(ctx, [[a, 0.3 * hw], [a + 0.28 * s.w, 0.5 * hw], [a + 0.28 * s.w, -0.5 * hw], [a, -0.3 * hw]], css(SHADE));
  }
  poly(ctx, [[a + 0.15 * s.w, hw], [b, hw], [b, -hw], [a + 0.15 * s.w, -hw]], css(col));
  poly(ctx, [[a + 0.15 * s.w, -0.45 * hw], [b, -0.45 * hw], [b, -hw], [a + 0.15 * s.w, -hw]], css(mix(col, SHADE, 0.35)));
  // accent band under the stage top and a dark interstage ring
  poly(ctx, [[b - 0.55 * s.w, hw], [b - 0.3 * s.w, hw], [b - 0.3 * s.w, -hw], [b - 0.55 * s.w, -hw]], css(accent));
  poly(ctx, [[b - 0.1 * s.w, hw], [b, hw], [b, -hw], [b - 0.1 * s.w, -hw]], css(mix(col, [20, 22, 30], 0.6)));
  if (withFins && i === 0 && fins !== "none") {
    const fl = 1.3 * s.w;
    for (const sg of [1, -1]) {
      if (fins === "fins") poly(ctx, [[a + 0.15 * s.w, sg * hw], [a + 0.15 * s.w + fl, sg * hw], [a - 0.05 * s.w, sg * (hw + 0.7 * s.w)]], css(accent));
      else poly(ctx, [[b - 0.9 * s.w, sg * hw], [b - 0.55 * s.w, sg * hw], [b - 0.55 * s.w, sg * (hw + 0.35 * s.w)], [b - 0.9 * s.w, sg * (hw + 0.35 * s.w)]], css(accent));
    }
  }
}

function drawNose(ctx: Ctx, g: RocketGeom, x0: number): void {
  const top = g.stages[g.stages.length - 1];
  const hw = top.w / 2;
  const base = top.y1 - x0;
  const L = g.noseLen;
  const c = css(g.look.body);
  const pts: [number, number][] = [];
  if (g.look.nose === "cone") pts.push([base, hw], [base + L, 0], [base, -hw]);
  else {
    const n = 8;
    const up: [number, number][] = [];
    for (let k = 0; k <= n; k++) {
      const t = k / n;
      const prof = g.look.nose === "capsule" ? Math.sqrt(1 - t * t * 0.9) * (1 - 0.35 * t) : 1 - t ** 1.7;
      up.push([base + t * L * (g.look.nose === "capsule" ? 0.9 : 1), hw * prof]);
    }
    pts.push(...up, ...up.map(([x, y]): [number, number] => [x, -y]).reverse());
  }
  poly(ctx, pts, c);
  poly(ctx, pts.filter(([, y]) => y <= 0).concat([[base, 0]]), css(mix(g.look.body, SHADE, 0.3)));
}

export interface RocketPaint {
  ctx: Ctx;
  x: number; // screen position of the base of the lowest stage
  y: number;
  theta: number;
  /** Screen pixels per metre including any minimum-size boost. */
  k: number;
}

function withFrame(p: RocketPaint, f: () => void): void {
  p.ctx.save();
  p.ctx.translate(p.x, p.y);
  p.ctx.rotate(-p.theta);
  p.ctx.scale(p.k, -p.k);
  f();
  p.ctx.restore();
}

export interface RocketPose {
  stage: number;
  throttle: number;
  /** 0 = air, 1 = vacuum: widens the plume. */
  vacuum: number;
  /** 0 stowed .. 1 deployed; undefined when the vehicle has no legs. */
  legs?: number;
  flicker: number;
}

/** Draw the stack from `pose.stage` up, with legs and plume. Frame: +x nose, origin at the base. */
export function drawRocket(p: RocketPaint, g: RocketGeom, pose: RocketPose): void {
  withFrame(p, () => {
    const ctx = p.ctx;
    const x0 = g.stages[pose.stage].y0;
    const s0 = g.stages[pose.stage];
    if (pose.throttle > 0) {
      const len = stackLength(g, pose.stage) * 0.4 * (0.35 + 1.4 * pose.throttle) * pose.flicker * (1 + 0.6 * pose.vacuum);
      const wd = s0.w * (0.38 + 0.9 * pose.vacuum) * (0.6 + 0.4 * pose.throttle);
      poly(ctx, [[0.05, wd], [0.05, -wd], [-len, 0]], "rgba(255,150,60,0.85)");
      poly(ctx, [[0.05, wd * 0.55], [0.05, -wd * 0.55], [-0.55 * len, 0]], "rgba(255,226,130,0.95)");
    }
    if (pose.legs !== undefined) {
      const f = pose.legs;
      const hw = s0.w / 2;
      const len = s0.y1 - s0.y0;
      ctx.strokeStyle = css(mix(g.look.body, SHADE, 0.55));
      ctx.lineWidth = Math.max(0.12, 0.06 * s0.w);
      for (const sg of [1, -1]) {
        const footX = (1 - f) * 0.4 * len;
        const footY = sg * (hw + f * 0.75 * s0.w + (1 - f) * 0.03 * s0.w);
        ctx.beginPath();
        ctx.moveTo(0.42 * len, sg * hw);
        ctx.lineTo(footX, footY);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(0.18 * len, sg * hw);
        ctx.lineTo(0.42 * len, sg * hw);
        ctx.stroke();
      }
    }
    for (let i = pose.stage; i < g.stages.length; i++) drawStage(ctx, g, i, x0, true);
    drawNose(ctx, g, x0);
  });
}

/** The jettisoned stage, tumbling on its own. */
export function drawDebris(p: RocketPaint, g: RocketGeom, stage: number): void {
  withFrame(p, () => {
    const s = g.stages[Math.max(0, Math.min(stage, g.stages.length - 1))];
    drawStage(p.ctx, g, Math.max(0, Math.min(stage, g.stages.length - 1)), s.y0 + (s.y1 - s.y0) / 2, true);
  });
}

/** Pixels per metre for the vehicle: true scale when close, a minimum length when far. */
export function rocketScale(lengthM: number, ppm: number, minPx = 20): { k: number; boosted: boolean } {
  const px = lengthM * ppm;
  return px >= minPx ? { k: ppm, boosted: false } : { k: clamp(minPx / lengthM, ppm, Infinity), boosted: true };
}

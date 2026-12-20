/**
 * Zero-effort guidance instruments for a powered landing on a body on rails (port of orbital_gym/guidance.py):
 * where and how fast the coasting conic hits the surface, the signed miss between the predicted touchdown
 * and the site (blended with a stop-and-drop virtual miss while the path does not reach the surface), and
 * whether full thrust can still stop the fall.
 */

import type { CelestialBody } from "./bodies";
import { TWO_PI, copysign, pyMod, wrapPi } from "./kinematics";

export interface ConicImpact {
  reaches: boolean; // does the path ahead reach r = body radius?
  dt: number; // seconds until it does (or until the next periapsis; Infinity if never)
  speed: number; // speed there (vis-viva)
  vr: number; // radial component there (negative = downward)
  vt: number; // tangential component there (angular momentum)
}

const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));
const no = (v2: number): ConicImpact => ({ reaches: false, dt: Infinity, speed: Math.sqrt(v2), vr: 0.0, vt: Math.sqrt(v2) });

/** Coast the body-relative state (p, w) along its two-body conic to the surface. */
export function conicImpact(mu: number, R: number, px: number, py: number, wx: number, wy: number): ConicImpact {
  const r = Math.hypot(px, py);
  const v2 = wx * wx + wy * wy;
  const rv = px * wx + py * wy;
  const h = px * wy - py * wx;
  const ex = ((v2 - mu / r) * px - rv * wx) / mu;
  const ey = ((v2 - mu / r) * py - rv * wy) / mu;
  const e = Math.hypot(ex, ey);
  const pp = (h * h) / mu;
  if (r <= R) return { reaches: true, dt: 0.0, speed: Math.sqrt(v2), vr: rv / Math.max(r, 1.0), vt: h / Math.max(r, 1.0) };
  if (e < 1e-9 || pp < 1e-6) {
    if (pp < 1e-6) {
      // radial drop: straight down, dt from energy
      const vimp = Math.sqrt(Math.max(0.0, v2 + 2.0 * mu * (1.0 / R - 1.0 / r)));
      const dt = rv <= 0 ? (2.0 * (r - R)) / Math.max(1e-3, vimp + Math.max(0.0, -rv / r)) : Infinity;
      return { reaches: rv <= 0.0, dt, speed: vimp, vr: -vimp, vt: 0.0 };
    }
    return no(v2);
  }
  const f0 = copysign(Math.acos(clamp((pp / r - 1.0) / e, -1.0, 1.0)), rv);
  const cosFi = (pp / R - 1.0) / e;
  const reaches = cosFi <= 1.0;
  let ft: number;
  let rT: number;
  if (reaches) {
    ft = -Math.acos(clamp(cosFi, -1.0, 1.0)); // descending crossing of r = R
    if (e >= 1.0 && f0 > ft) return no(v2); // hyperbolic and already past it: outbound
    rT = R;
  } else {
    ft = 0.0; // next periapsis
    if (e >= 1.0 && rv > 0.0) return no(v2);
    rT = pp / (1.0 + e);
  }
  let dt: number;
  if (e < 1.0) {
    const a = pp / (1.0 - e * e);
    const n = Math.sqrt(mu / (a * a * a));
    const meanAnom = (f: number): number => {
      const ea = 2.0 * Math.atan2(Math.sqrt(1.0 - e) * Math.sin(f / 2.0), Math.sqrt(1.0 + e) * Math.cos(f / 2.0));
      return ea - e * Math.sin(ea);
    };
    dt = pyMod(meanAnom(ft) - meanAnom(f0), TWO_PI) / n;
  } else {
    const a = pp / (e * e - 1.0);
    const n = Math.sqrt(mu / (a * a * a));
    const meanAnom = (f: number): number => {
      const t = clamp(Math.sqrt((e - 1.0) / (e + 1.0)) * Math.tan(f / 2.0), -0.999999, 0.999999);
      const ha = 2.0 * Math.atanh(t);
      return e * Math.sinh(ha) - ha;
    };
    dt = Math.max(0.0, (meanAnom(ft) - meanAnom(f0)) / n);
  }
  const vimp = Math.sqrt(Math.max(0.0, v2 + 2.0 * mu * (1.0 / rT - 1.0 / r)));
  const vt = h / rT;
  const vr = -Math.sqrt(Math.max(0.0, vimp * vimp - vt * vt));
  return { reaches, dt, speed: vimp, vr, vt };
}

const BLEND_SPEED = 300.0; // m/s of horizontal speed over which virtual -> actual miss
const BURN_FRACTION = 0.9; // of aMax assumed for the stop-and-drop burn
const FALL_FACTOR = 1.2; // powered descent takes longer than free fall

/** Landing instruments for one rocket state relative to one body; `aMax` is the thrust acceleration now. */
export class Guidance {
  static readonly N_CHANNELS = 8;
  readonly px: number;
  readonly py: number;
  readonly wx: number;
  readonly wy: number;
  readonly d: number;
  readonly altitude: number;
  readonly inSoi: boolean;
  readonly g: number;
  readonly rotationRate: number;
  private _impact?: ConicImpact;

  constructor(
    readonly body: CelestialBody,
    readonly t: number,
    rx: number,
    ry: number,
    vx: number,
    vy: number,
    readonly siteAngle: number,
    readonly aMax: number,
    readonly dvRemaining: number,
  ) {
    [this.px, this.py, this.wx, this.wy] = body.relative(rx, ry, vx, vy, t);
    this.d = Math.max(1.0, Math.hypot(this.px, this.py));
    this.altitude = this.d - body.radius;
    this.inSoi = this.d <= body.soi;
    this.g = body.mu / (this.d * this.d);
    this.rotationRate = body.rails ? body.rails.rate : 0.0;
  }

  get impact(): ConicImpact {
    return (this._impact ??= conicImpact(this.body.mu, this.body.radius, this.px, this.py, this.wx, this.wy));
  }

  /** Signed surface distance (m) from the site to the conic's impact point, the tidally locked site moving meanwhile. */
  get actualMiss(): number {
    const [bx, by] = this.body.position(this.t);
    const [bvx, bvy] = this.body.velocity(this.t);
    const [, miss] = this.body.impact(this.px + bx, this.py + by, this.wx + bvx, this.wy + bvy, this.t, this.siteAngle);
    return wrapPi(miss - this.rotationRate * this.impact.dt) * this.body.radius;
  }

  /** Signed (counter-clockwise positive) tangential speed about the body. */
  get horizontalSpeed(): number {
    return (this.px * this.wy - this.py * this.wx) / this.d;
  }

  /** Signed surface distance from the site to the touchdown of a standard stop-and-drop started now. */
  get virtualMiss(): number {
    const vT = this.horizontalSpeed;
    const aH = BURN_FRACTION * this.aMax;
    const tB = Math.abs(vT) / Math.max(1.0, aH);
    const tF = FALL_FACTOR * Math.sqrt((2.0 * Math.max(0.0, this.altitude)) / this.g);
    const thetaTd = Math.atan2(this.py, this.px) + ((vT / this.d) * tB) / 2.0;
    const thetaSiteTd = this.body.angle(this.t) + this.siteAngle + this.rotationRate * (tB + tF);
    return wrapPi(thetaTd - thetaSiteTd) * this.body.radius;
  }

  /** [signed predicted miss in m, whether the coasting path reaches the surface]. */
  get zem(): [number, boolean] {
    const imp = this.impact;
    if (!imp.reaches || !Number.isFinite(imp.dt)) return [this.virtualMiss, false];
    const lam = Math.min(1.0, Math.abs(this.horizontalSpeed) / BLEND_SPEED);
    return [lam * this.virtualMiss + (1.0 - lam) * this.actualMiss, true];
  }

  /** Stopping distance at full thrust over the altitude: > 1 means the fall can no longer be stopped. */
  get stopRatio(): number {
    const aNet = Math.max(0.5, this.aMax - this.g);
    return this.impact.speed ** 2 / (2.0 * aNet * Math.max(1.0, this.altitude));
  }

  /** Delta-v of the retro burn that kills the impact speed, gravity loss included. */
  get brakeDv(): number {
    const aNet = Math.max(0.5, this.aMax - this.g);
    return this.impact.speed * (1.0 + this.g / aNet);
  }

  /** The eight guidance channels of the RL observation; zero outside the body's sphere of influence. */
  channels(): number[] {
    if (!this.inSoi) return new Array(Guidance.N_CHANNELS).fill(0.0);
    const imp = this.impact;
    const [mSigned] = this.zem;
    return [
      imp.speed / 1_000.0,
      imp.vr / 1_000.0,
      imp.vt / 1_000.0,
      Math.log1p(Math.min(imp.dt, 20_000.0)) / 10.0,
      Math.asinh(mSigned / 5_000.0) / 3.0,
      Math.min(2.0, this.stopRatio) / 2.0,
      Math.min(2.0, this.brakeDv / Math.max(1.0, this.dvRemaining)) / 2.0,
      imp.reaches ? 1.0 : 0.0,
    ];
  }

  /** The shaping potential's miss term (asinh-shaped); zero outside the sphere of influence. */
  missPotential(weight: number, scale: number): number {
    if (weight <= 0.0 || !this.inSoi) return 0.0;
    const [mSigned] = this.zem;
    return (-weight * Math.asinh(Math.abs(mSigned) / (0.25 * scale))) / 3.0;
  }
}

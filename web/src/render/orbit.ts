/** Trajectory conic about a body (port of Renderer._orbit_path): full ellipse when bound, forward arc when open. */

export interface OrbitPath {
  pts: [number, number][];
  pe: [number, number];
  ap: [number, number] | null;
  periAlt: number;
  /** -1 when the path is open (no apoapsis). */
  apoAlt: number;
}

export interface OrbitInput {
  mu: number;
  bodyR: number;
  /** Body centre in world coordinates. */
  bx: number;
  by: number;
  /** Rocket position and velocity relative to the body (position) / in the body's frame (velocity). */
  rx: number;
  ry: number;
  vx: number;
  vy: number;
  /** Smallest apoapsis altitude worth drawing, and how far an open path is traced. */
  minApo: number;
  rLim: number;
}

export function orbitPath(o: OrbitInput): OrbitPath | null {
  const { mu, bodyR, bx, by, rx, ry, vx, vy } = o;
  const r = Math.hypot(rx, ry);
  const v2 = vx * vx + vy * vy;
  const energy = 0.5 * v2 - mu / r;
  const rv = rx * vx + ry * vy;
  const ex = ((v2 - mu / r) * rx - rv * vx) / mu;
  const ey = ((v2 - mu / r) * ry - rv * vy) / mu;
  const e = Math.hypot(ex, ey);
  const w = Math.atan2(ey, ex);
  const h = rx * vy - ry * vx;
  const p = (h * h) / mu;
  const periAlt = e > 1e-9 ? p / (1 + e) - bodyR : r - bodyR;
  const pe: [number, number] = [bx + (periAlt + bodyR) * Math.cos(w), by + (periAlt + bodyR) * Math.sin(w)];

  if (energy < 0 && e <= 0.985) {
    const a = -mu / (2 * energy);
    const apoAlt = a * (1 + e) - bodyR;
    if (apoAlt < o.minApo) return null;
    const pts: [number, number][] = [];
    for (let k = 0; k <= 360; k++) {
      const nu = (2 * Math.PI * k) / 360;
      const rr = (a * (1 - e * e)) / (1 + e * Math.cos(nu));
      pts.push([bx + rr * Math.cos(w + nu), by + rr * Math.sin(w + nu)]);
    }
    return { pts, pe, ap: pts[180], periAlt, apoAlt };
  }

  if (e < 1e-9) return null;
  const sgn = h >= 0 ? 1 : -1;
  const acos = (x: number) => Math.acos(Math.max(-1, Math.min(1, x)));
  let nu0 = acos((p / r - 1) / e);
  if (rv < 0) nu0 = -nu0;
  let nuLim = acos((p / o.rLim - 1) / e);
  if (e > 1) nuLim = Math.min(nuLim, Math.acos(-1 / e) - 0.02);
  if (nuLim <= nu0) return null;
  const pts: [number, number][] = [];
  for (let k = 0; k <= 128; k++) {
    const nu = nu0 + ((nuLim - nu0) * k) / 128;
    const rr = p / (1 + e * Math.cos(nu));
    if (rr < 0 || rr > 1.05 * o.rLim) break;
    pts.push([bx + rr * Math.cos(w + sgn * nu), by + rr * Math.sin(w + sgn * nu)]);
    if (rr < bodyR) break; // ends at the surface: no ghost path out the far side
  }
  if (pts.length < 2) return null;
  return { pts, pe, ap: null, periAlt, apoAlt: -1 };
}

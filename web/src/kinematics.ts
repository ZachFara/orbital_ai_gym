/** Pure two-body kinematics (port of orbital_gym/kinematics.py). */

export const TWO_PI = 2.0 * Math.PI;

/** Python's float `%`: the result takes the sign of the divisor. */
export function pyMod(x: number, m: number): number {
  const r = x % m;
  return r !== 0 && r < 0 !== m < 0 ? r + m : r;
}

/** Wrap an angle into (-pi, pi]. */
export function wrapPi(angle: number): number {
  return pyMod(angle + Math.PI, TWO_PI) - Math.PI;
}

const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));

/** (periapsisAlt, apoapsisAlt, specificEnergy, eccentricity); apoapsis is +Infinity on escape. */
export function elements(
  mu: number,
  bodyRadius: number,
  rx: number,
  ry: number,
  vx: number,
  vy: number,
): [number, number, number, number] {
  const rn = Math.hypot(rx, ry);
  const v2 = vx * vx + vy * vy;
  const energy = 0.5 * v2 - mu / rn;
  const h = rx * vy - ry * vx;
  const ecc2 = 1.0 + (2.0 * energy * h * h) / (mu * mu);
  const ecc = Math.sqrt(Math.max(0.0, ecc2));
  if (energy >= 0.0) {
    const peri = ecc > 0 ? (h * h) / mu / (1.0 + ecc) - bodyRadius : rn - bodyRadius;
    return [peri, Infinity, energy, ecc];
  }
  const sma = -mu / (2.0 * energy);
  return [sma * (1.0 - ecc) - bodyRadius, sma * (1.0 + ecc) - bodyRadius, energy, ecc];
}

/** Where the body-relative conic through (p, w) meets the surface: [impacting, signed miss angle]. */
export function impactPoint(
  mu: number,
  bodyRadius: number,
  px: number,
  py: number,
  wx: number,
  wy: number,
  siteAngle: number,
): [boolean, number] {
  const r = Math.hypot(px, py);
  const thetaR = Math.atan2(py, px);
  if (r <= bodyRadius) return [true, wrapPi(thetaR - siteAngle)];
  const h = px * wy - py * wx;
  const v2 = wx * wx + wy * wy;
  const rv = px * wx + py * wy;
  const ex = ((v2 - mu / r) * px - rv * wx) / mu;
  const ey = ((v2 - mu / r) * py - rv * wy) / mu;
  const ecc = Math.hypot(ex, ey);
  if (ecc < 1e-9 || Math.abs(h) < 1.0) {
    return [Math.abs(h) < 1.0, wrapPi(thetaR - siteAngle)];
  }
  const pParam = (h * h) / mu;
  // Python's copysign(x, rv): sign of rv, with -0.0 counting as negative
  const sign = (x: number) => (x < 0 || Object.is(x, -0) ? -1 : 1);
  const f0 = sign(rv) * Math.acos(clamp((pParam / r - 1.0) / ecc, -1.0, 1.0));
  const sgn = sign(h);
  const cosFi = (pParam / bodyRadius - 1.0) / ecc;
  if (cosFi > 1.0) {
    if (0.5 * v2 - mu / r >= 0.0 && rv > 0.0) return [false, wrapPi(thetaR - siteAngle)];
    return [false, wrapPi(thetaR + sgn * pyMod(-f0, TWO_PI) - siteAngle)];
  }
  const fi = Math.acos(clamp(cosFi, -1.0, 1.0));
  return [true, wrapPi(thetaR + sgn * pyMod(-fi - f0, TWO_PI) - siteAngle)];
}

/** Python's math.copysign: the sign bit of `s` (so -0.0 counts as negative). */
export function copysign(x: number, s: number): number {
  return s < 0 || Object.is(s, -0) ? -Math.abs(x) : Math.abs(x);
}

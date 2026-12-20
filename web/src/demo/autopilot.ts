/** A small scripted pilot (gravity turn, circularise, hold, deorbit, suicide burn) so the view can be watched hands-off. */

import type { OrbitalEnv } from "../env";

const DEG = Math.PI / 180;

/** Action [throttle -1..1, radial, tangential] for the next step. */
/** Deorbit when the pad is this many degrees ahead; tuned for the easy planet at stepDuration 0.5 (lands on the pad). */
export const WINDOW_DEG = 102.8;
export const DEMO_STEP = 0.5;

export interface PilotState {
  burn: boolean;
  done: boolean;
  landing?: boolean;
}

export function demoAction(env: OrbitalEnv, info: Record<string, unknown>, state?: PilotState): number[] {
  const sim = env.sim;
  const v = sim.vehicle;
  const p = sim.planet;
  const [ux, uy, tx, ty] = sim.localFrame();
  const alt = sim.altitude();
  const vr = v.vx * ux + v.vy * uy;
  const vt = v.vx * tx + v.vy * ty;
  const speed = Math.hypot(v.vx, v.vy);
  const returning = info.returning === true;
  const dir = (phi: number) => [Math.cos(phi), Math.sin(phi)]; // phi from vertical, toward +tangential
  const act = (thr: number, d: number[]) => [thr * 2 - 1, d[0], d[1]];
  const [peri, apo] = sim.orbitElements();
  const targetApo = 1.25 * p.spaceAltitude;

  if (!returning) {
    if (apo < targetApo && peri < p.spaceAltitude * 0.5 && !(alt > p.spaceAltitude && vr < 0)) {
      // powered ascent: straight up, then a gravity turn that follows the climb
      const phi = alt < 800 ? 0 : Math.min(88 * DEG, 88 * DEG * ((alt - 800) / (0.55 * p.spaceAltitude)) ** 0.8);
      return act(1, dir(phi));
    }
    // coast to the top, then burn prograde to circularise
    if (peri < p.spaceAltitude * 1.05 && (vr < 15 || apo - alt < 1500)) {
      const phi = Math.atan2(vt, vr);
      if (alt > 0.7 * p.spaceAltitude) return act(1, dir(phi));
    }
    return act(0, dir(Math.atan2(vt, vr)));
  }

  // returning: deorbit burn at the right spot, coast through the air, then a suicide burn
  const ang = Math.atan2(v.ry, v.rx);
  const toPad = (((Math.PI / 2 - ang) * Math.sign(-vt || 1)) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI);
  const s = speed || 1;
  const retro = [(-v.vx * ux - v.vy * uy) / s, (-v.vx * tx - v.vy * ty) / s];
  const st = state ?? { burn: false, done: false };
  if (!st.done && alt > 30_000) {
    if (peri < 8_000) st.done = true;
    else if (st.burn || toPad < DEG * WINDOW_DEG) {
      st.burn = true;
      return act(1, retro);
    }
    return act(0, retro);
  }
  st.done = true;
  if (alt > 25_000) return act(0, retro); // coast; the air does most of the braking
  const aMax = sim.rocket.stages[v.stage].thrust / v.mass;
  const g = sim.gravityMag();
  // continuous suicide burn: decelerate at the rate that stops at the ground, retrograde while fast, upright at the end
  const sinG = Math.max(0.25, -vr / (speed || 1)); // path angle: the way to the ground is longer than the altitude
  const ground = Math.max(1, alt - 3) / sinG;
  const need = speed < 3 && vr > -3 ? 0.9 * g : (K_MARGIN * speed * speed) / (2 * ground) + K_G * g * sinG;
  if (need >= 0.75 * aMax && speed < 400) st.landing = true;
  const thr = st.landing && speed > 1.5 ? Math.min(1, need / aMax) : 0;
  return act(thr, speed > 40 ? retro : [1, 0]);
}

const K_MARGIN = 1.4;
const K_G = 1;

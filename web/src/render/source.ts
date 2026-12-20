import type { OrbitalEnv } from "../env";
import type { Info } from "../missions";
import type { VehicleState } from "../simulation";
import { wrapPi } from "../kinematics";
import { OrbitAndReturn } from "../missions";
import { ToMars, ToMoon } from "../moonMars";
import type { RenderSource } from "./types";

/** Adapt an env (any mission) to what the renderer reads. `info` and `vehicle` may be overridden (interpolated). */
export function sourceFromEnv(env: OrbitalEnv, info: Info, vehicle: Readonly<VehicleState> = env.sim.vehicle, time = env.sim.flight.time): RenderSource {
  const m = env.mission;
  const src: RenderSource = {
    planet: env.planet,
    rocket: env.rocket,
    vehicle,
    // bodies on rails move kilometres per second: the clock must match the interpolated vehicle
    flight: time === env.sim.flight.time ? env.sim.flight : { ...env.sim.flight, time },
    info,
    legs: m instanceof OrbitAndReturn || (m instanceof ToMoon && m.touchdown !== null),
  };
  const t = time;
  const { rx, ry } = vehicle;
  if (m instanceof ToMoon) {
    const b = m.moonBody;
    src.bodies = [b];
    src.siteAngle = m.siteAngle;
    src.target = b.inSoi(rx, ry, t) ? { label: "site", ...xy(b.siteWorld(t, m.siteAngle)) } : { label: "moon", ...xy(b.position(t)) };
  } else if (m instanceof ToMars) {
    const b = m.targetBody;
    src.bodies = [m.sunBody, b];
    src.planetSoi = m.planetSoi;
    src.systemOrbitRadii = [m.system.homeOrbitRadius, m.system.target.orbitRadius];
    src.siteAngle = m.siteAngle;
    src.target = b.inSoi(rx, ry, t) ? { label: "site", ...xy(b.siteWorld(t, m.siteAngle)) } : { label: "Mars", ...xy(b.position(t)) };
  }
  return src;
}

const xy = ([x, y]: [number, number]) => ({ x, y });

/** Blend two vehicle snapshots for a render between sim steps (a = 0 .. 1). Discrete fields come from the newer one. */
export function interpolate(prev: Readonly<VehicleState>, cur: Readonly<VehicleState>, a: number): VehicleState {
  const l = (x: number, y: number) => x + (y - x) * a;
  return {
    ...cur,
    rx: l(prev.rx, cur.rx),
    ry: l(prev.ry, cur.ry),
    vx: l(prev.vx, cur.vx),
    vy: l(prev.vy, cur.vy),
    theta: prev.theta + wrapPi(cur.theta - prev.theta) * a,
    throttleActual: l(prev.throttleActual, cur.throttleActual),
    debris:
      cur.debris && prev.debris
        ? { ...cur.debris, rx: l(prev.debris.rx, cur.debris.rx), ry: l(prev.debris.ry, cur.debris.ry), theta: prev.debris.theta + wrapPi(cur.debris.theta - prev.debris.theta) * a }
        : cur.debris,
  };
}

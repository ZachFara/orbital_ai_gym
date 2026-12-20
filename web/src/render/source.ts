import type { OrbitalEnv } from "../env";
import type { Info } from "../missions";
import type { VehicleState } from "../simulation";
import { wrapPi } from "../kinematics";
import type { RenderSource } from "./types";

/** Adapt an env (TwoStageToOrbit / OrbitAndReturn) to what the renderer reads. `info` and `vehicle` may be overridden (interpolated). */
export function sourceFromEnv(env: OrbitalEnv, info: Info, vehicle: Readonly<VehicleState> = env.sim.vehicle): RenderSource {
  return {
    planet: env.planet,
    rocket: env.rocket,
    vehicle,
    flight: env.sim.flight,
    info,
    legs: env.mission.info().returning !== undefined, // v1 touchdown rules: the return mission lands on legs
  };
}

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

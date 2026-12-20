import type { CelestialBody } from "../bodies";
import type { Planet, Rocket } from "../presets";
import type { FlightState, VehicleState } from "../simulation";
import type { Info } from "../missions";

export interface Target {
  x: number;
  y: number;
  label: string;
}

/** Predicted touchdown: the surface point the coasting conic hits, and its distance from the site (m). */
export interface ImpactMarker {
  x: number;
  y: number;
  missM: number;
}

/**
 * Everything the renderer reads: the public FlightState plus what the mission publishes.
 * `OrbitalEnv` satisfies it through `sourceFromEnv`; MIT-932's moon/Mars envs fill the optional fields.
 */
export interface RenderSource {
  planet: Planet;
  rocket: Rocket;
  vehicle: Readonly<VehicleState>;
  flight: Readonly<FlightState>;
  info: Readonly<Info>;
  /** Secondary bodies (moon, target planet, star), positions in the launch-planet frame. */
  bodies?: readonly CelestialBody[];
  /** Radius of the launch planet's sphere of influence in a star system. */
  planetSoi?: number;
  systemOrbitRadii?: readonly number[];
  /** Landing-site angle on the secondary bodies (rad). */
  siteAngle?: number;
  /** Current mission target; defaults to the pad while an OrbitAndReturn is returning. */
  target?: Target | null;
  /** Predicted touchdown from the mission's guidance; defaults to a conic computed for the launch planet. */
  impact?: ImpactMarker | null;
  /** Draw landing legs (the v1 touchdown rules). */
  legs?: boolean;
}

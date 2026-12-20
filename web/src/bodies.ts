/** Celestial bodies on rails (port of orbital_gym/bodies.py). */

import { TWO_PI, elements, impactPoint } from "./kinematics";
import type { Moon, OrbitingBody } from "./presets";

export type Vec = [number, number];

export class CircularRails {
  constructor(
    readonly radius: number,
    readonly period: number,
    readonly phase0 = 0.0,
  ) {}
  get rate(): number {
    return TWO_PI / this.period;
  }
  angle(t: number): number {
    return this.phase0 + this.rate * t;
  }
  position(t: number): Vec {
    const a = this.angle(t);
    return [this.radius * Math.cos(a), this.radius * Math.sin(a)];
  }
  velocity(t: number): Vec {
    const a = this.angle(t);
    const s = this.rate * this.radius;
    return [-s * Math.sin(a), s * Math.cos(a)];
  }
}

export class Atmosphere {
  constructor(
    readonly rho0: number,
    readonly scaleHeight: number,
    readonly spaceAltitude: number,
  ) {}
  density(altitude: number): number {
    if (this.rho0 <= 0.0 || altitude >= this.spaceAltitude) return 0.0;
    return this.rho0 * Math.exp(-Math.max(0.0, altitude) / this.scaleHeight);
  }
}

export interface BodyInit {
  name: string;
  kind: "moon" | "planet" | "star";
  radius: number;
  mu: number;
  soi: number;
  rails?: CircularRails;
  frame?: CircularRails;
  atmosphere?: Atmosphere;
  tidal?: boolean;
  softRadiusFraction?: number;
}

export class CelestialBody {
  readonly name: string;
  readonly kind: string;
  readonly radius: number;
  readonly mu: number;
  readonly soi: number;
  readonly rails?: CircularRails;
  readonly frame?: CircularRails;
  readonly atmosphere?: Atmosphere;
  readonly tidal: boolean;
  readonly soft2: number;

  constructor(init: BodyInit) {
    this.name = init.name;
    this.kind = init.kind;
    this.radius = init.radius;
    this.mu = init.mu;
    this.soi = init.soi;
    this.rails = init.rails;
    this.frame = init.frame;
    this.atmosphere = init.atmosphere;
    this.tidal = init.tidal ?? false;
    this.soft2 = ((init.softRadiusFraction ?? 0.25) * init.radius) ** 2;
  }

  static fromPreset(
    name: string,
    kind: "moon" | "planet" | "star",
    preset: OrbitingBody | Moon,
    primaryMu: number,
    opts: { frame?: CircularRails; phase0?: number; tidal?: boolean } = {},
  ): CelestialBody {
    const soi = preset.orbitRadius * (preset.mu / primaryMu) ** 0.4;
    const o = preset as Partial<OrbitingBody>;
    const atmosphere =
      o.rho0 !== undefined && o.rho0 > 0.0
        ? new Atmosphere(o.rho0, o.scaleHeight as number, o.spaceAltitude as number)
        : undefined;
    return new CelestialBody({
      name,
      kind,
      radius: preset.radius,
      mu: preset.mu,
      soi,
      rails: new CircularRails(preset.orbitRadius, preset.orbitPeriod, opts.phase0 ?? 0.0),
      frame: opts.frame,
      atmosphere,
      tidal: opts.tidal,
    });
  }

  angle(t: number): number {
    return this.rails ? this.rails.angle(t) : 0.0;
  }

  position(t: number): Vec {
    let [x, y] = this.rails ? this.rails.position(t) : [0.0, 0.0];
    if (this.frame) {
      const [fx, fy] = this.frame.position(t);
      x -= fx;
      y -= fy;
    }
    return [x, y];
  }

  velocity(t: number): Vec {
    let [vx, vy] = this.rails ? this.rails.velocity(t) : [0.0, 0.0];
    if (this.frame) {
      const [fvx, fvy] = this.frame.velocity(t);
      vx -= fvx;
      vy -= fvy;
    }
    return [vx, vy];
  }

  siteWorld(t: number, siteAngle: number): Vec {
    const [bx, by] = this.position(t);
    const a = this.angle(t) + siteAngle;
    return [bx + this.radius * Math.cos(a), by + this.radius * Math.sin(a)];
  }

  relative(rx: number, ry: number, vx: number, vy: number, t: number): [number, number, number, number] {
    const [bx, by] = this.position(t);
    const [bvx, bvy] = this.velocity(t);
    return [rx - bx, ry - by, vx - bvx, vy - bvy];
  }

  distance(rx: number, ry: number, t: number): number {
    const [bx, by] = this.position(t);
    return Math.hypot(rx - bx, ry - by);
  }

  altitude(rx: number, ry: number, t: number): number {
    return this.distance(rx, ry, t) - this.radius;
  }

  inSoi(rx: number, ry: number, t: number): boolean {
    return this.distance(rx, ry, t) <= this.soi;
  }

  relativeSpeed(rx: number, ry: number, vx: number, vy: number, t: number): number {
    const [, , wx, wy] = this.relative(rx, ry, vx, vy, t);
    return Math.hypot(wx, wy);
  }

  /** Body-relative velocity as (radial, tangential); radial is up, tangential clockwise-positive. */
  radialTangential(rx: number, ry: number, vx: number, vy: number, t: number): Vec {
    const [px, py, wx, wy] = this.relative(rx, ry, vx, vy, t);
    const d = Math.max(1.0, Math.hypot(px, py));
    const ux = px / d;
    const uy = py / d;
    return [wx * ux + wy * uy, wx * uy - wy * ux];
  }

  elements(rx: number, ry: number, vx: number, vy: number, t: number) {
    const [px, py, wx, wy] = this.relative(rx, ry, vx, vy, t);
    return elements(this.mu, this.radius, px, py, wx, wy);
  }

  impact(rx: number, ry: number, vx: number, vy: number, t: number, siteAngle: number): [boolean, number] {
    const [px, py, wx, wy] = this.relative(rx, ry, vx, vy, t);
    return impactPoint(this.mu, this.radius, px, py, wx, wy, this.angle(t) + siteAngle);
  }

  gravity(rx: number, ry: number, t: number): Vec {
    const [bx, by] = this.position(t);
    const dx = bx - rx;
    const dy = by - ry;
    const r2 = Math.max(dx * dx + dy * dy, this.soft2);
    const inv = this.mu / (r2 * Math.sqrt(r2));
    let ax = dx * inv;
    let ay = dy * inv;
    if (this.tidal) {
      const b2 = bx * bx + by * by;
      const invb = this.mu / (b2 * Math.sqrt(b2));
      ax -= bx * invb;
      ay -= by * invb;
    }
    return [ax, ay];
  }

  drag(rx: number, ry: number, vx: number, vy: number, t: number, cdArea: number, mass: number): Vec {
    if (!this.atmosphere) return [0.0, 0.0];
    const [px, py, wx, wy] = this.relative(rx, ry, vx, vy, t);
    const rho = this.atmosphere.density(Math.hypot(px, py) - this.radius);
    if (rho <= 0.0) return [0.0, 0.0];
    const speed = Math.hypot(wx, wy);
    const k = (-0.5 * rho * cdArea * speed) / mass;
    return [k * wx, k * wy];
  }

  density(altitude: number): number {
    return this.atmosphere ? this.atmosphere.density(altitude) : 0.0;
  }
}

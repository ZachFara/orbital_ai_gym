/** Planet and rocket presets (port of orbital_gym/presets.py). SI units; Isp in seconds, g0 = 9.80665. */

export const G0 = 9.80665;

export class Planet {
  constructor(
    readonly name: string,
    readonly radius: number,
    readonly mu: number,
    readonly rho0: number,
    readonly scaleHeight: number,
    readonly spaceAltitude: number,
  ) {}
  get surfaceGravity(): number {
    return this.mu / this.radius ** 2;
  }
  circularVelocity(altitude: number): number {
    return Math.sqrt(this.mu / (this.radius + altitude));
  }
  density(altitude: number): number {
    if (altitude >= this.spaceAltitude || altitude < 0.0) {
      return altitude >= this.spaceAltitude ? 0.0 : this.rho0;
    }
    return this.rho0 * Math.exp(-altitude / this.scaleHeight);
  }
}

export interface Moon {
  name: string;
  radius: number;
  mu: number;
  orbitRadius: number;
  orbitPeriod: number;
  siteAngle: number;
}

export interface Star {
  name: string;
  radius: number;
  mu: number;
}

/** A planet on circular rails around a star (landing target with its own thin atmosphere). */
export interface OrbitingBody {
  name: string;
  radius: number;
  mu: number;
  orbitRadius: number;
  orbitPeriod: number;
  siteAngle: number;
  rho0: number;
  scaleHeight: number;
  spaceAltitude: number;
}

export interface StarSystem {
  name: string;
  star: Star;
  homeOrbitRadius: number;
  homeOrbitPeriod: number;
  target: OrbitingBody;
  homePhase0: number;
  targetPhase0: number;
}

export interface Stage {
  dryMass: number;
  propMass: number;
  thrust: number;
  isp: number;
  cdArea: number;
}

export class Rocket {
  constructor(
    readonly name: string,
    readonly stages: readonly Stage[],
    readonly maxTurnRate: number,
  ) {}
  get launchMass(): number {
    return this.stages.reduce((m, s) => m + (s.dryMass + s.propMass), 0);
  }
}

export function stageDeltaV(rocket: Rocket, index: number): number {
  const m0 = rocket.stages.slice(index).reduce((m, s) => m + (s.dryMass + s.propMass), 0);
  const m1 = m0 - rocket.stages[index].propMass;
  return rocket.stages[index].isp * G0 * Math.log(m0 / m1);
}

export function totalDeltaV(rocket: Rocket): number {
  let dv = 0;
  for (let i = 0; i < rocket.stages.length; i++) dv += stageDeltaV(rocket, i);
  return dv;
}

const rad = (deg: number) => (deg * Math.PI) / 180;
const keplerPeriod = (r: number, mu: number) => 2.0 * Math.PI * Math.sqrt(r ** 3 / mu);

export const PLANETS: Record<string, Planet> = {
  easy: new Planet("easy", 600_000.0, 3.5316e12, 1.225, 5_600.0, 70_000.0),
  earth: new Planet("earth", 6_371_000.0, 3.986004418e14, 1.225, 8_500.0, 100_000.0),
};

export const MOONS: Record<string, Moon> = {
  easy: {
    name: "easy_moon",
    radius: 160_000.0,
    mu: 2.4e11,
    orbitRadius: 2_400_000.0,
    orbitPeriod: keplerPeriod(2_400_000.0, PLANETS.easy.mu),
    siteAngle: 0.0,
  },
  earth: {
    name: "earth_moon_arcade",
    radius: 700_000.0,
    mu: 8.0e12,
    orbitRadius: 18_000_000.0,
    orbitPeriod: keplerPeriod(18_000_000.0, PLANETS.earth.mu),
    siteAngle: 0.0,
  },
};

const SUN_MU = 1.0e15;
const HOME_R = 1.71e7;
const MARS_R = 2.6e7;

export const STARS: Record<string, Star> = {
  easy: { name: "easy_sun", radius: 1.2e6, mu: SUN_MU },
};

export const SYSTEMS: Record<string, StarSystem> = {
  easy: {
    name: "easy_system",
    star: STARS.easy,
    homeOrbitRadius: HOME_R,
    homeOrbitPeriod: keplerPeriod(HOME_R, SUN_MU),
    target: {
      name: "easy_mars",
      radius: 340_000.0,
      mu: 4.28e11,
      orbitRadius: MARS_R,
      orbitPeriod: keplerPeriod(MARS_R, SUN_MU),
      siteAngle: 0.0,
      rho0: 0.015,
      scaleHeight: 9_000.0,
      spaceAltitude: 50_000.0,
    },
    homePhase0: 0.0,
    targetPhase0: rad(72.0),
  },
};

export const ROCKETS: Record<string, Rocket> = {
  easy: new Rocket(
    "easy",
    [
      { dryMass: 3_000.0, propMass: 15_000.0, thrust: 350_000.0, isp: 280.0, cdArea: 8.0 },
      { dryMass: 1_000.0, propMass: 2_000.0, thrust: 60_000.0, isp: 320.0, cdArea: 3.0 },
    ],
    rad(15.0),
  ),
  moon: new Rocket(
    "moon",
    [
      { dryMass: 6_200.0, propMass: 31_000.0, thrust: 740_000.0, isp: 280.0, cdArea: 13.0 },
      { dryMass: 1_000.0, propMass: 6_000.0, thrust: 137_000.0, isp: 350.0, cdArea: 5.0 },
    ],
    rad(15.0),
  ),
  mars: new Rocket(
    "mars",
    [
      { dryMass: 7_000.0, propMass: 36_000.0, thrust: 950_000.0, isp: 285.0, cdArea: 14.0 },
      { dryMass: 1_500.0, propMass: 9_000.0, thrust: 160_000.0, isp: 340.0, cdArea: 5.0 },
      { dryMass: 700.0, propMass: 2_600.0, thrust: 40_000.0, isp: 350.0, cdArea: 3.0 },
    ],
    rad(15.0),
  ),
  earth: new Rocket(
    "earth",
    [
      { dryMass: 22_000.0, propMass: 400_000.0, thrust: 7_500_000.0, isp: 288.0, cdArea: 25.0 },
      { dryMass: 5_500.0, propMass: 55_000.0, thrust: 900_000.0, isp: 345.0, cdArea: 8.0 },
    ],
    rad(15.0),
  ),
};

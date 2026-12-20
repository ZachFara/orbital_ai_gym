/**
 * ToMoon (v0 and, with TouchdownRules, v1) and ToMars: ports of orbital_gym/missions/{to_moon,to_mars}.py
 * and orbital_gym/touchdown.py. Both are a TwoStageToOrbit ascent, a parking-orbit hold, then potential-based
 * progress toward a landing site on a body on rails; the third bodies enter the physics through
 * Simulation.extra.
 */

import { CelestialBody, CircularRails } from "./bodies";
import { TWO_PI, elements, wrapPi } from "./kinematics";
import { Mission, type Info, type MissionOptions, type ResetOptions } from "./missions";
import { Moon, MOONS, SYSTEMS, type StarSystem } from "./presets";
import type { Simulation } from "./simulation";

/** Landing legs (decision 0010): contact limits and the hold with the engine effectively off. */
export class TouchdownRules {
  constructor(
    readonly maxVertical = 5.0,
    readonly maxHorizontal = 3.0,
    readonly maxTiltDeg = 15.0,
    readonly holdSeconds = 5.0,
    readonly engineOffFraction = 0.1,
  ) {}

  /** The first limit a contact breaks (vr negative = down, tilt in rad off the vertical), or null. */
  violated(vr: number, vt: number, tilt: number): string | null {
    if (-vr > this.maxVertical) return "vertical";
    if (Math.abs(vt) > this.maxHorizontal) return "horizontal";
    if (Math.abs(tilt) > (this.maxTiltDeg * Math.PI) / 180) return "tilt";
    return null;
  }
}

export interface LandingOptions {
  orbitFraction: number;
  holdReward: number;
  transferReward: number;
  siteBonus: number;
  landBonus: number;
  siteRadius: number;
  landingSpeed: number;
}

/** What ToMoon and ToMars share: the hold/transfer phases and the landing on `targetBody`. */
export abstract class Landing extends Mission {
  targetBody!: CelestialBody;
  siteAngle = 0.0;
  orbitAngle = 0.0;
  transfer = false;
  lastAng = Math.PI / 2.0;
  lastSiteD = 0.0;
  protected readonly requiredAngle: number;
  protected abstract readonly dScale: number;
  protected abstract readonly targetRadius: number;

  constructor(
    sim: Simulation,
    o: MissionOptions,
    protected l: LandingOptions,
  ) {
    super(sim, o);
    this.requiredAngle = Math.max(1e-6, l.orbitFraction * TWO_PI);
    sim.extra = (rx, ry, vx, vy) => this.extraAcceleration(rx, ry, vx, vy);
  }

  protected abstract extraAcceleration(rx: number, ry: number, vx: number, vy: number): [number, number];

  override reset(options?: ResetOptions): void {
    if (options?.siteAngle !== undefined) this.siteAngle = options.siteAngle;
    this.orbitAngle = 0.0;
    this.transfer = false;
    this.lastAng = Math.PI / 2.0;
    this.lastSiteD = this.siteDistance();
  }

  setSiteAngle(a: number): void {
    this.siteAngle = a;
  }

  siteDistance(): number {
    const [sx, sy] = this.targetBody.siteWorld(this.sim.flight.time, this.siteAngle);
    return Math.hypot(this.sim.vehicle.rx - sx, this.sim.vehicle.ry - sy);
  }

  protected progress(): number {
    return this.transfer ? 1.0 : Math.min(1.0, this.orbitAngle / this.requiredAngle);
  }

  /** The ascent shaping, the orbit hold, then (duration rewards off) progress toward the site. */
  protected phaseReward(altBefore: number, altAfter: number, spaceTime: number): number {
    const sim = this.sim;
    const v = sim.vehicle;
    const ang = Math.atan2(v.ry, v.rx);
    const dAng = Math.abs(wrapPi(ang - this.lastAng));
    this.lastAng = ang;
    if (!this.transfer) {
      let reward = super.stepReward(altBefore, altAfter, spaceTime);
      const cutoff = sim.planet.spaceAltitude;
      const [peri, , energy, ecc] = sim.orbitElements();
      if (altAfter > cutoff && energy < 0.0 && peri > cutoff) {
        const circ = Math.max(0.0, 1.0 - ecc / this.o.orbitEccScale);
        const heldBefore = Math.min(this.orbitAngle, this.requiredAngle);
        this.orbitAngle += dAng * circ;
        const heldAfter = Math.min(this.orbitAngle, this.requiredAngle);
        reward += (this.l.holdReward * (heldAfter - heldBefore)) / this.requiredAngle;
        if (this.orbitAngle >= this.requiredAngle) {
          this.transfer = true;
          this.lastSiteD = this.siteDistance();
        }
      }
      return reward;
    }
    // The base duration rewards stop here: loitering in orbit to the time limit would beat landing.
    const siteD = this.siteDistance();
    const reward = (this.l.transferReward * (this.lastSiteD - siteD)) / this.dScale;
    this.lastSiteD = siteD;
    return reward;
  }

  /** The target-local instruments shared by both observation panels. */
  protected panel() {
    const sim = this.sim;
    const v = sim.vehicle;
    const t = sim.flight.time;
    const b = this.targetBody;
    const [mx, my] = b.position(t);
    const [mvx, mvy] = b.velocity(t);
    const px = v.rx - mx;
    const py = v.ry - my;
    const d = Math.max(1.0, Math.hypot(px, py));
    const ux = px / d;
    const uy = py / d;
    const vr = (v.vx - mvx) * ux + (v.vy - mvy) * uy;
    const vt = (v.vx - mvx) * uy - (v.vy - mvy) * ux;
    const malt = Math.max(0.0, d - this.targetRadius);
    const pitch = wrapPi(v.theta - Math.atan2(-ux, uy));
    const dsite = wrapPi(b.angle(t) + this.siteAngle - Math.atan2(py, px));
    const g = b.mu / (d * d);
    const aMax = sim.rocket.stages[v.stage].thrust / v.mass;
    const need = (vr * vr + vt * vt) / (2.0 * Math.max(malt, 1.0));
    const tti = Math.min(malt / Math.max(1.0, -vr), 10_000.0);
    const inSoi = d <= b.soi;
    const [impacting, miss] = inSoi ? b.impact(v.rx, v.ry, v.vx, v.vy, t, this.siteAngle) : [false, 0.0];
    return { d, vr, vt, malt, pitch, dsite, g, aMax, need, tti, inSoi, impacting, miss, ux, uy, px, py };
  }

  /** The eight "landing computer" channels both panels end with (after dsite). */
  protected landingChannels(p: ReturnType<Landing["panel"]>): number[] {
    const sim = this.sim;
    return [
      Math.log1p(p.malt / 1_000.0),
      Math.min(p.malt, 20_000.0) / 20_000.0,
      p.vr / 1_000.0,
      p.vt / 1_000.0,
      Math.sin(p.pitch),
      Math.cos(p.pitch),
      Math.sin(p.dsite),
      Math.cos(p.dsite),
      sim.deltaVRemaining() / sim.totalDeltaV(),
      Math.min(2.0, p.g / p.aMax) / 2.0,
      Math.min(2.0, p.need / Math.max(p.aMax - p.g, 1e-3)) / 2.0,
      Math.log1p(p.tti) / 9.0,
      p.impacting ? 1.0 : 0.0,
      p.inSoi ? Math.sin(p.miss) : 0.0,
      p.inSoi ? Math.cos(p.miss) : 0.0,
    ];
  }
}

export class ToMoon extends Landing {
  override readonly success = ["landed_moon_site"];
  obsSize: number;
  readonly moon: Moon;
  readonly moonBody: CelestialBody;
  readonly moonSoi: number;
  contact = false;
  hold = 0.0;
  contactPhi = 0.0;
  touchdownLimit: string | null = null;
  protected readonly dScale: number;
  protected readonly targetRadius: number;

  constructor(
    sim: Simulation,
    o: MissionOptions,
    l: LandingOptions,
    moon: Moon,
    readonly touchdown: TouchdownRules | null,
  ) {
    super(sim, o, l);
    this.moon = moon;
    this.moonBody = this.targetBody = CelestialBody.fromPreset("moon", "moon", moon, sim.planet.mu);
    this.moonSoi = this.moonBody.soi;
    this.dScale = moon.orbitRadius;
    this.targetRadius = moon.radius;
    this.siteAngle = moon.siteAngle;
    this.obsSize = touchdown === null ? 30 : 32;
  }

  protected extraAcceleration(rx: number, ry: number): [number, number] {
    return this.moonBody.gravity(rx, ry, this.sim.flight.time);
  }

  override reset(options?: ResetOptions): void {
    this.contact = false;
    this.hold = 0.0;
    this.contactPhi = 0.0;
    this.touchdownLimit = null;
    super.reset(options);
  }

  private moonWorld() {
    return this.moonBody.position(this.sim.flight.time);
  }
  private moonAngle(): number {
    return this.moonBody.angle(this.sim.flight.time);
  }
  private moonDistance(): number {
    const v = this.sim.vehicle;
    return this.moonBody.distance(v.rx, v.ry, this.sim.flight.time);
  }
  private bearing(x: number, y: number): number {
    const v = this.sim.vehicle;
    return wrapPi(Math.atan2(y - v.ry, x - v.rx) - Math.atan2(v.ry, v.rx));
  }
  private moonBearing(): number {
    const [mx, my] = this.moonWorld();
    return this.bearing(mx, my);
  }
  private siteBearing(): number {
    const [sx, sy] = this.moonBody.siteWorld(this.sim.flight.time, this.siteAngle);
    return this.bearing(sx, sy);
  }
  private inMoonSoi(): boolean {
    const v = this.sim.vehicle;
    return this.moonBody.inSoi(v.rx, v.ry, this.sim.flight.time);
  }
  private moonElements() {
    const v = this.sim.vehicle;
    return this.moonBody.elements(v.rx, v.ry, v.vx, v.vy, this.sim.flight.time);
  }

  // Never declare an escape inside the moon's SOI: the rocket may be about to land.
  override isEscaping(): boolean {
    return this.inMoonSoi() ? false : super.isEscaping();
  }

  // --- v1: landing legs and the touchdown hold --------------------------------

  /** [vr, vt, tilt, aThrust, gMoon, d]: moon-relative speeds, tilt off the local vertical, thrust accel, local gravity, distance. */
  private legsFrame(): [number, number, number, number, number, number] {
    const v = this.sim.vehicle;
    const [mx, my] = this.moonWorld();
    const [mvx, mvy] = this.moonBody.velocity(this.sim.flight.time);
    const px = v.rx - mx;
    const py = v.ry - my;
    const d = Math.max(1.0, Math.hypot(px, py));
    const ux = px / d;
    const uy = py / d;
    const vr = (v.vx - mvx) * ux + (v.vy - mvy) * uy;
    const vt = (v.vx - mvx) * uy - (v.vy - mvy) * ux;
    const tilt = wrapPi(v.theta - Math.atan2(uy, ux));
    const aThrust = (v.throttleActual * this.sim.rocket.stages[v.stage].thrust) / v.mass;
    return [vr, vt, tilt, aThrust, this.moon.mu / (d * d), d];
  }

  override afterSubstep(): void {
    if (this.touchdown !== null && this.sim.flight.terminal === null) this.legsContact(this.touchdown);
  }

  private legsContact(rules: TouchdownRules): void {
    const [vr, vt, tilt, aThrust, gM, d] = this.legsFrame();
    if (!this.contact) {
      if (d > this.moon.radius) return;
      this.touchdownLimit = rules.violated(vr, vt, tilt);
      if (this.touchdownLimit !== null) {
        this.sim.flight.terminal = "crashed";
        return;
      }
      this.contact = true;
      this.hold = 0.0;
      const [mx, my] = this.moonWorld();
      const v = this.sim.vehicle;
      this.contactPhi = wrapPi(Math.atan2(v.ry - my, v.rx - mx) - this.moonAngle());
      this.settle();
      return;
    }
    if (aThrust * Math.cos(tilt) > gM) {
      this.contact = false; // lift-off: free flight resumes and the hold clock resets
      this.hold = 0.0;
      return;
    }
    this.settle();
  }

  /** Per step: the hold clock while on the legs, the landing once it runs out; null while airborne. */
  private legsStep(rules: TouchdownRules): number | null {
    if (this.sim.flight.terminal === "crashed") return 0.0;
    if (!this.contact) return null;
    const [, , , aThrust, gM] = this.legsFrame();
    if (aThrust < rules.engineOffFraction * gM) this.hold += this.o.stepDuration;
    else this.hold = 0.0;
    if (this.hold >= rules.holdSeconds) {
      if (this.siteDistance() <= this.l.siteRadius) {
        this.sim.flight.terminal = "landed_moon_site";
        return this.l.siteBonus;
      }
      this.sim.flight.terminal = "landed_moon";
      return this.l.landBonus;
    }
    return 0.0;
  }

  /** Rest on the legs: the contact bearing, carried round with the tidally locked moon, at rest in the moon-centred frame. */
  private settle(): void {
    const v = this.sim.vehicle;
    const a = this.moonAngle() + this.contactPhi;
    const [mx, my] = this.moonWorld();
    v.rx = mx + this.moon.radius * Math.cos(a);
    v.ry = my + this.moon.radius * Math.sin(a);
    [v.vx, v.vy] = this.moonBody.velocity(this.sim.flight.time);
  }

  // --- reward / observation / info ------------------------------------------------

  override stepReward(altBefore: number, altAfter: number, spaceTime: number): number {
    const sim = this.sim;
    const v = sim.vehicle;
    if (this.touchdown !== null) {
      const legs = this.legsStep(this.touchdown);
      if (legs !== null) return legs;
    } else if (this.moonDistance() <= this.moon.radius) {
      const [mvx, mvy] = this.moonBody.velocity(sim.flight.time);
      const relSpeed = Math.hypot(v.vx - mvx, v.vy - mvy);
      if (relSpeed > this.l.landingSpeed) {
        sim.flight.terminal = "crashed";
        return 0.0;
      }
      if (this.siteDistance() <= this.l.siteRadius) {
        sim.flight.terminal = "landed_moon_site";
        return this.l.siteBonus;
      }
      sim.flight.terminal = "landed_moon";
      return this.l.landBonus;
    }
    return this.phaseReward(altBefore, altAfter, spaceTime);
  }

  override obs(): Float32Array {
    const out = super.obs();
    const p = this.panel();
    const moonB = this.moonBearing();
    const siteB = this.siteBearing();
    const c = this.landingChannels(p);
    const extras = [
      Math.sin(moonB),
      Math.cos(moonB),
      p.d / this.moon.orbitRadius,
      Math.sin(siteB),
      Math.cos(siteB),
      this.progress(),
      ...c, // malt log/linear, vr, vt, pitch, dsite, dv, hover, suicide margin, tti, impacting, miss
    ];
    out.set(extras, 9);
    if (this.touchdown !== null) {
      out[30] = this.contact ? 1.0 : 0.0;
      out[31] = Math.min(1.0, this.hold / this.touchdown.holdSeconds);
    }
    return out;
  }

  override info(): Info {
    const info = super.info();
    const sim = this.sim;
    const v = sim.vehicle;
    const t = sim.flight.time;
    const [mx, my] = this.moonWorld();
    const [sx, sy] = this.moonBody.siteWorld(t, this.siteAngle);
    info.moonX = mx;
    info.moonY = my;
    info.moonRadius = this.moon.radius;
    info.moonDistance = this.moonDistance();
    info.moonBearing = this.moonBearing();
    info.siteAngle = this.siteAngle;
    info.moonSiteX = sx;
    info.moonSiteY = sy;
    info.moonSiteDistance = this.siteDistance();
    info.moonSiteBearing = this.siteBearing();
    info.orbitProgress = Math.min(1.0, this.orbitAngle / this.requiredAngle);
    info.transfer = this.transfer;
    const [mvx, mvy] = this.moonBody.velocity(t);
    info.moonRelSpeed = Math.hypot(v.vx - mvx, v.vy - mvy);
    info.moonSoi = this.moonSoi;
    const [impacting, miss] = this.moonBody.impact(v.rx, v.ry, v.vx, v.vy, t, this.siteAngle);
    info.moonImpact = impacting;
    info.moonImpactMiss = miss * this.moon.radius;
    if (this.inMoonSoi()) {
      const [peri, apo, energy, ecc] = this.moonElements();
      info.soi = "moon";
      info.periapsis = peri;
      info.apoapsis = apo;
      info.eccentricity = ecc;
      info.energy = energy;
      info.circularity = Math.max(0.0, 1.0 - ecc / this.o.orbitEccScale);
      info.orbit = energy < 0.0 && peri > 0.0;
    } else {
      info.soi = "planet";
    }
    if (this.touchdown !== null) {
      info.contact = this.contact;
      info.holdProgress = Math.min(1.0, this.hold / this.touchdown.holdSeconds);
      info.touchdownLimit = this.touchdownLimit;
    }
    return info;
  }
}

export interface MarsOptions {
  system: StarSystem;
  targetPhase0?: number;
}

export class ToMars extends Landing {
  override readonly success = ["landed_mars_site"];
  obsSize = 43;
  readonly system: StarSystem;
  readonly homeRails: CircularRails;
  readonly planetSoi: number;
  readonly vHome: number;
  readonly targetPhase0Init: number;
  sunBody!: CelestialBody;
  marsSoi = 0;
  protected readonly dScale: number;
  protected readonly targetRadius: number;
  private bodies!: CelestialBody[];
  private phase0: number;

  constructor(sim: Simulation, o: MissionOptions, l: LandingOptions, m: MarsOptions) {
    super(sim, o, l);
    const sys = (this.system = m.system);
    this.phase0 = this.targetPhase0Init = m.targetPhase0 ?? sys.targetPhase0;
    this.homeRails = new CircularRails(sys.homeOrbitRadius, sys.homeOrbitPeriod, sys.homePhase0);
    this.planetSoi = sys.homeOrbitRadius * (sim.planet.mu / sys.star.mu) ** 0.4;
    this.vHome = Math.sqrt(sys.star.mu / sys.homeOrbitRadius);
    this.dScale = sys.target.orbitRadius;
    this.targetRadius = sys.target.radius;
    this.siteAngle = sys.target.siteAngle;
    this.buildBodies();
  }

  /** The star (no rails, seen from the planet's moving frame) and the target, both tidal. */
  private buildBodies(): void {
    const { star, target } = this.system;
    this.sunBody = new CelestialBody({
      name: "sun",
      kind: "star",
      radius: star.radius,
      mu: star.mu,
      soi: Infinity,
      frame: this.homeRails,
      tidal: true,
      softRadiusFraction: 1.0,
    });
    this.targetBody = CelestialBody.fromPreset("mars", "planet", target, star.mu, {
      frame: this.homeRails,
      phase0: this.phase0,
      tidal: true,
    });
    this.bodies = [this.sunBody, this.targetBody];
    this.marsSoi = this.targetBody.soi;
  }

  override reset(options?: ResetOptions): void {
    if (options?.targetPhase0 !== undefined) {
      this.phase0 = options.targetPhase0;
      this.buildBodies();
    }
    super.reset(options);
  }

  protected extraAcceleration(rx: number, ry: number, vx: number, vy: number): [number, number] {
    const sim = this.sim;
    const t = sim.flight.time;
    let ax = 0.0;
    let ay = 0.0;
    for (const body of this.bodies) {
      const [gx, gy] = body.gravity(rx, ry, t);
      ax += gx;
      ay += gy;
    }
    const [dx, dy] = this.targetBody.drag(rx, ry, vx, vy, t, sim.rocket.stages[sim.vehicle.stage].cdArea, sim.vehicle.mass);
    return [ax + dx, ay + dy];
  }

  /** Rocket position and velocity relative to the star. */
  rocketHelio(): [number, number, number, number] {
    const v = this.sim.vehicle;
    const t = this.sim.flight.time;
    const [hx, hy] = this.homeRails.position(t);
    const [hvx, hvy] = this.homeRails.velocity(t);
    return [v.rx + hx, v.ry + hy, v.vx + hvx, v.vy + hvy];
  }

  private marsDistance(): number {
    const v = this.sim.vehicle;
    return this.targetBody.distance(v.rx, v.ry, this.sim.flight.time);
  }
  private sunDistance(): number {
    const v = this.sim.vehicle;
    return this.sunBody.distance(v.rx, v.ry, this.sim.flight.time);
  }
  soi(): "mars" | "planet" | "sun" {
    const v = this.sim.vehicle;
    if (this.targetBody.inSoi(v.rx, v.ry, this.sim.flight.time)) return "mars";
    return Math.hypot(v.rx, v.ry) <= this.planetSoi ? "planet" : "sun";
  }
  private helioElements() {
    const [x, y, vx, vy] = this.rocketHelio();
    return elements(this.system.star.mu, this.system.star.radius, x, y, vx, vy);
  }

  // Only a star-hyperbolic trajectory (and not inside the target's SOI) counts as leaving for good.
  override isEscaping(): boolean {
    if (this.soi() === "mars") return false;
    return this.helioElements()[2] >= 0.0;
  }

  override stepReward(altBefore: number, altAfter: number, spaceTime: number): number {
    const sim = this.sim;
    const v = sim.vehicle;
    const t = sim.flight.time;
    if (this.sunDistance() <= this.system.star.radius) {
      sim.flight.terminal = "crashed";
      return 0.0;
    }
    if (this.marsDistance() <= this.system.target.radius) {
      const [mvx, mvy] = this.targetBody.velocity(t);
      if (Math.hypot(v.vx - mvx, v.vy - mvy) > this.l.landingSpeed) {
        sim.flight.terminal = "crashed";
        return 0.0;
      }
      if (this.siteDistance() <= this.l.siteRadius) {
        sim.flight.terminal = "landed_mars_site";
        return this.l.siteBonus;
      }
      sim.flight.terminal = "landed_mars";
      return this.l.landBonus;
    }
    return this.phaseReward(altBefore, altAfter, spaceTime);
  }

  override obs(): Float32Array {
    const out = super.obs();
    const sim = this.sim;
    const t = sim.flight.time;
    const sys = this.system;
    const [x, y, vx, vy] = this.rocketHelio();
    const r2 = sys.target.orbitRadius;
    const [hp, ha, , hecc] = this.helioElements();
    const homeAngle = this.homeRails.angle(t);
    const vdir = Math.hypot(vx, vy) > 1.0 ? Math.atan2(vy, vx) : homeAngle + Math.PI / 2;
    const [mhx, mhy] = this.targetBody.rails!.position(t);
    const marsB = wrapPi(Math.atan2(mhy - y, mhx - x) - vdir);
    const [sx, sy] = this.targetBody.siteWorld(t, this.siteAngle);
    const [hx, hy] = this.homeRails.position(t);
    const siteB = wrapPi(Math.atan2(sy + hy - y, sx + hx - x) - vdir);
    const lead = wrapPi(this.targetBody.angle(t) - homeAngle);
    const p = this.panel();
    const rho = this.targetBody.density(p.malt);
    const q = 0.5 * rho * (p.vr * p.vr + p.vt * p.vt);
    const soi = this.soi();
    const c = this.landingChannels(p);
    const extras = [
      x / r2,
      y / r2,
      vx / this.vHome,
      vy / this.vHome,
      Math.min(3.0, Math.max(0.0, (hp + sys.star.radius) / r2)),
      Number.isFinite(ha) ? Math.min(3.0, (ha + sys.star.radius) / r2) : 3.0,
      Math.min(2.0, hecc),
      Math.sin(marsB),
      Math.cos(marsB),
      Math.min(3.0, this.marsDistance() / r2),
      Math.sin(siteB),
      Math.cos(siteB),
      this.progress(),
      Math.sin(lead),
      Math.cos(lead),
      ...c.slice(0, 15), // malt .. miss, same order as ToMoon's tail
      soi === "planet" ? 1.0 : 0.0,
      soi === "sun" ? 1.0 : 0.0,
      soi === "mars" ? 1.0 : 0.0,
      Math.min(1.0, q / 2_000.0),
    ];
    // float32 first, then clip, as numpy does
    extras.forEach((e, i) => (out[9 + i] = Math.max(-20, Math.min(20, Math.fround(e)))));
    return out;
  }

  override info(): Info {
    const info = super.info();
    const sim = this.sim;
    const v = sim.vehicle;
    const t = sim.flight.time;
    const tgt = this.system.target;
    const [mx, my] = this.targetBody.position(t);
    const [sx, sy] = this.targetBody.siteWorld(t, this.siteAngle);
    const [mvx, mvy] = this.targetBody.velocity(t);
    const d = this.marsDistance();
    Object.assign(info, {
      marsX: mx,
      marsY: my,
      marsRadius: tgt.radius,
      marsDistance: d,
      marsAltitude: d - tgt.radius,
      marsSiteX: sx,
      marsSiteY: sy,
      marsSiteDistance: this.siteDistance(),
      marsRelSpeed: Math.hypot(v.vx - mvx, v.vy - mvy),
      marsSoi: this.marsSoi,
      planetSoi: this.planetSoi,
      sunDistance: this.sunDistance(),
      leadAngle: wrapPi(this.targetBody.angle(t) - this.homeRails.angle(t)),
      orbitProgress: Math.min(1.0, this.orbitAngle / this.requiredAngle),
      transfer: this.transfer,
      siteAngle: this.siteAngle,
    });
    const [impacting, miss] = this.targetBody.impact(v.rx, v.ry, v.vx, v.vy, t, this.siteAngle);
    info.marsImpact = impacting;
    info.marsImpactMiss = miss * tgt.radius;
    const soi = this.soi();
    info.soi = soi;
    let el: [number, number, number, number] | null = null;
    if (soi === "mars") el = this.targetBody.elements(v.rx, v.ry, v.vx, v.vy, t);
    else if (soi === "sun") el = this.helioElements();
    if (el !== null) {
      const [peri, apo, energy, ecc] = el;
      info.periapsis = peri;
      info.apoapsis = apo;
      info.eccentricity = ecc;
      info.energy = energy;
      info.circularity = Math.max(0.0, 1.0 - ecc / this.o.orbitEccScale);
      info.orbit = energy < 0.0 && peri > 0.0;
    }
    return info;
  }
}

export { MOONS, SYSTEMS };

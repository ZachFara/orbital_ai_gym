import { describe, expect, it } from "vitest";
import { CelestialBody, MOONS, PLANETS, impactPoint, makeEnv, wrapPi } from "../src";

describe("kinematics", () => {
  it("wrapPi follows Python's modulo for negative angles", () => {
    expect(wrapPi(-3 * Math.PI + 0.1)).toBeCloseTo(0.1 - Math.PI, 12);
    expect(wrapPi(3.5)).toBeCloseTo(3.5 - 2 * Math.PI, 12);
  });
  it("a radial drop impacts straight below", () => {
    const [hit, miss] = impactPoint(1e12, 1e5, 0, 2e5, 0, -10, Math.PI / 2);
    expect(hit).toBe(true);
    expect(miss).toBeCloseTo(0, 12);
  });
});

describe("bodies", () => {
  it("a moon on rails sits at its orbit radius with the Keplerian period", () => {
    const moon = CelestialBody.fromPreset("moon", "moon", MOONS.easy, PLANETS.easy.mu);
    expect(Math.hypot(...moon.position(1234))).toBeCloseTo(MOONS.easy.orbitRadius, 3);
    const [x, y] = moon.position(MOONS.easy.orbitPeriod);
    expect(Math.hypot(x - MOONS.easy.orbitRadius, y)).toBeLessThan(1e-3 * MOONS.easy.orbitRadius);
  });
});

describe("env", () => {
  it("rejects stepping a finished episode and restarts on reset", () => {
    const env = makeEnv("orbital_gym/TwoStageToOrbit-v0");
    env.reset(0);
    let r = env.step([-1, 0, 0]);
    while (!r.terminated && !r.truncated) r = env.step([-1, 0, 0]); // engine off: falls back
    expect(() => env.step([0, 0, 0])).toThrow();
    env.reset();
    expect(env.step([1, 1, 0]).terminated).toBe(false);
  });
  it("rejects unknown ids", () => {
    expect(() => makeEnv("Nope-v0")).toThrow();
  });
});

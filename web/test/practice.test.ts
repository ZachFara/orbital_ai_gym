import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { PracticeEnv, TouchdownRules, conicImpact, makeEnv, parseBank, referenceRecipe } from "../src";

const bank = (name: string) => parseBank(readFileSync(new URL(`../data/${name}.bin.gz`, import.meta.url)));

describe("start-state banks", () => {
  it("parse to the shapes the converter wrote", async () => {
    const b = await bank("moon_v1");
    expect(b.header.n).toBe(9313);
    expect(b.ttls.length).toBeGreaterThan(100);
    expect(b.get("rx", 0) ** 2 + b.get("ry", 0) ** 2).toBeGreaterThan(0);
  });
});

describe("PracticeEnv", () => {
  it("is deterministic per seed and varies across seeds", async () => {
    const b = await bank("moon_v0");
    const env = new PracticeEnv("orbital_gym/MoonLandingFromOrbit-v0", { bank: b });
    const a = env.reset(3).obs;
    const same = env.reset(3).obs;
    const other = env.reset(4).obs;
    expect(Array.from(same)).toEqual(Array.from(a));
    expect(Array.from(other)).not.toEqual(Array.from(a));
    expect(a.length).toBe(31); // 30 mission channels + the window left
  });

  it("level 0 starts in the last metres and nominal at orbit entry; episodes end", async () => {
    const b = await bank("moon_v0");
    const low = new PracticeEnv("orbital_gym/MoonLandingFromOrbit-v0", { bank: b, level: 0 });
    expect(low.reset(1).info.startTtl).toBeLessThanOrEqual(15);
    const nom = new PracticeEnv("orbital_gym/MoonLandingFromOrbit-v0", { bank: b, nominal: true });
    expect(nom.reset(1).info.startTtl).toBe(b.header.maxTtl);
    let r = nom.step([0, 0, 0]);
    for (let i = 0; i < 3000 && !r.terminated && !r.truncated; i++) r = nom.step([-1, 0, 0]); // engine off: it falls
    expect(r.terminated || r.truncated).toBe(true);
    expect(r.info.success).toBe(false);
  });
});

describe("referenceRecipe", () => {
  it("adds the eight guidance channels and shapes the reward; the native one goes to info", async () => {
    const b = await bank("moon_v0");
    const native = new PracticeEnv("orbital_gym/MoonLandingFromOrbit-v0", { bank: b, nominal: true });
    const aided = referenceRecipe(new PracticeEnv("orbital_gym/MoonLandingFromOrbit-v0", { bank: b, nominal: true }));
    const o = native.reset(3).obs;
    const oa = aided.reset(3).obs;
    expect(oa.length).toBe(o.length + 8);
    expect(Array.from(oa.subarray(0, o.length))).toEqual(Array.from(o));
    const rn = native.step([0.2, 0.3, -0.4]);
    const ra = aided.step([0.2, 0.3, -0.4]);
    expect(ra.info.nativeReward).toBe(rn.reward);
    expect(ra.reward).not.toBe(rn.reward);
  });
});

describe("TouchdownRules", () => {
  const rules = new TouchdownRules();
  it("names the first limit broken", () => {
    expect(rules.violated(-4, 2, 0.1)).toBeNull();
    expect(rules.violated(-6, 2, 0.1)).toBe("vertical");
    expect(rules.violated(-4, -3.5, 0.1)).toBe("horizontal");
    expect(rules.violated(-4, 2, 0.5)).toBe("tilt");
  });
});

describe("conicImpact", () => {
  it("a radial drop hits straight down at the vis-viva speed", () => {
    const mu = 4.9e12;
    const R = 1.7e6;
    const imp = conicImpact(mu, R, 0, R + 1e5, 0, -50);
    expect(imp.reaches).toBe(true);
    expect(imp.vt).toBe(0);
    expect(imp.speed).toBeCloseTo(Math.sqrt(2500 + 2 * mu * (1 / R - 1 / (R + 1e5))), 6);
  });
});

describe("makeEnv", () => {
  it("knows the moon and Mars ids", () => {
    expect(makeEnv("orbital_gym/ToMoon-v1").mission.obsSize).toBe(32);
    expect(makeEnv("orbital_gym/ToMars-v0").mission.obsSize).toBe(43);
    expect(() => makeEnv("Nope-v0")).toThrow();
  });
});

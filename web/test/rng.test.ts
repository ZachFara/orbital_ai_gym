import { readFileSync } from "node:fs";
import { expect, it } from "vitest";
import { Generator } from "../src/rng";

const cases: any[] = JSON.parse(readFileSync(new URL("./rng.json", import.meta.url), "utf8"));

// bit-exact except normal(): the tail branch uses log1p/exp, which may differ from libm in the last bit
for (const c of cases) {
  it(`matches numpy default_rng(${c.seed})`, () => {
    const g = new Generator(c.seed);
    for (const w of c.random) expect(g.random()).toBe(w);
    for (const w of c.uniform) expect(g.uniform(1, 400.5)).toBe(w);
    for (const [n, w] of c.integers) expect(g.integers(n)).toBe(w);
    for (const w of c.normal) expect(Math.abs(g.normal(0.0, 2.5) - w)).toBeLessThanOrEqual(1e-14 * Math.max(1, Math.abs(w)));
  });
}

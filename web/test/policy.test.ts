import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { PracticeEnv, fullId, parseBank, parsePolicy, referenceRecipe } from "../src";

const file = (p: string) => readFileSync(new URL(p, import.meta.url));

describe.each([
  ["v0", "moon_v0"],
  ["v1", "moon_v1"],
])("trained lander %s", (tag, bankName) => {
  const fx = JSON.parse(file(`./policy_${tag}.json`).toString());
  const policy = parsePolicy(file(`../data/policy_moon_${tag}.bin.gz`));

  it("matches torch on recorded flight observations (1e-5)", async () => {
    const p = await policy;
    let worst = 0;
    for (const { obs, mean, action } of fx.pairs) {
      const m = p.rawMean(obs);
      const a = p.act(obs);
      for (let i = 0; i < 3; i++) worst = Math.max(worst, Math.abs(m[i] - mean[i]), Math.abs(a[i] - action[i]));
    }
    console.log(`${tag}: ${fx.pairs.length} pairs, max |TS - torch| = ${worst.toExponential(2)}`);
    expect(worst).toBeLessThan(1e-5);
  });

  it("flies the 8 nominal sites to the same outcome as Python", async () => {
    const p = await policy;
    const bank = await parseBank(file(`../data/${bankName}.bin.gz`));
    for (const want of fx.outcomes) {
      const env = referenceRecipe(new PracticeEnv(fullId(fx.envId), { bank, nominal: true }));
      let { obs } = env.reset(want.seed);
      let r;
      let n = 0;
      do {
        r = env.step(p.act(obs));
        obs = r.obs;
        n++;
      } while (!r.terminated && !r.truncated);
      console.log(`${tag} seed ${want.seed}: ${r.info.termination} in ${n} steps (python ${want.termination}, ${want.steps})`);
      expect(r.info.termination).toBe(want.termination);
      expect(r.info.success).toBe(want.success);
      expect(Math.abs(n - want.steps)).toBeLessThanOrEqual(5);
    }
  }, 120_000);
});

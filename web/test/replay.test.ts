import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { describe, expect, it } from "vitest";
import { makeEnv, shortId } from "../src";

// Full-mission replays (tests/golden/replays, MIT-979): the Python pilot's stored actions flown in TS.
const DIR = new URL("../../tests/golden/replays/", import.meta.url);
const IDS = ["orbital_gym/TwoStageToOrbit-v0", "orbital_gym/OrbitAndReturn-v0", "orbital_gym/ToMoon-v0", "orbital_gym/ToMoon-v1", "orbital_gym/ToMars-v0"];
// info keys in snake_case in the file, camelCase in TS
const KEY: Record<string, string> = { dv_used: "dvUsed" };
// Measured on Node 26 (see web/README.md); err <= abs + rel * |want| over obs, cumulative return and the state fields.
const ascent = { rel: 1e-9, abs: 1e-6 };
const descent = { rel: 1e-5, abs: 1e-4 }; // the landings: last-bit noise grows through the descent burn
const BOUND: Record<string, { rel: number; abs: number }> = {
  "orbital_gym/TwoStageToOrbit-v0": ascent,
  "orbital_gym/OrbitAndReturn-v0": ascent,
  "orbital_gym/ToMoon-v0": descent,
  "orbital_gym/ToMoon-v1": descent,
  "orbital_gym/ToMars-v0": descent,
};
const bound = (id: string) => ({
  rel: Number(process.env.REPLAY_RTOL ?? BOUND[id]?.rel ?? 1e-9),
  abs: Number(process.env.REPLAY_ATOL ?? BOUND[id]?.abs ?? 1e-9),
});

const worst: Record<string, { abs: number; rel: number; at: string }> = {};

for (const id of IDS) {
  describe(id, () => {
    it("replays the whole flight to the same outcome", () => {
      const g = JSON.parse(gunzipSync(readFileSync(new URL(`${shortId(id)}.json.gz`, DIR))).toString());
      const buf = Buffer.from(g.actions_f32_b64, "base64");
      const acts = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
      const dim: number = g.action_dim;
      const env = makeEnv(id);
      env.reset(0, g.id.startsWith("ToMo") || id === "orbital_gym/ToMars-v0" ? { siteAngle: g.site } : undefined);
      const { rel, abs } = bound(id);
      const w = (worst[id] ??= { abs: 0, rel: 0, at: "" });
      const check = (got: number, want: number, where: string) => {
        const err = Math.abs(got - want);
        if (err > w.abs) w.abs = err;
        if (Math.abs(want) > 1e-6 && err / Math.abs(want) > w.rel) {
          w.rel = err / Math.abs(want);
          w.at = where;
        }
        expect(err <= abs + rel * Math.abs(want), `${where}: got ${got}, want ${want}`).toBe(true);
      };
      let ret = 0;
      let step = 0;
      let last: ReturnType<typeof env.step> | undefined;
      const points = new Map<number, any>(g.trace.map((p: any) => [p.step, p]));
      let done = false;
      while (!done) {
        last = env.step(Array.from(acts.subarray(step * dim, (step + 1) * dim)));
        ret += last.reward;
        step++;
        done = last.terminated || last.truncated;
        const p = points.get(step);
        if (p) {
          p.obs.forEach((x: number, j: number) => check(last!.obs[j], x, `step ${step} obs[${j}]`));
          check(ret, p.ret, `step ${step} return`);
          for (const [k, x] of Object.entries(p.state)) check(Number(last.info[KEY[k] ?? k]), x as number, `step ${step} ${k}`);
        }
        if (step > g.steps + 5) break;
      }
      // the outcome is exact: same termination, same length
      expect(last!.info.termination).toBe(g.termination);
      expect(last!.info.success).toBe(g.success);
      expect(step).toBe(g.steps);
    });
  });
}

it("reports the worst errors", () => {
  for (const [id, w] of Object.entries(worst)) console.log(`${id}: max abs ${w.abs.toExponential(2)}, max rel ${w.rel.toExponential(2)} at ${w.at}`);
});

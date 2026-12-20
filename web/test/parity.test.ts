import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { makeEnv } from "../src";

const GOLDEN = new URL("../../tests/golden/", import.meta.url);
const actions: Record<string, number[][]> = JSON.parse(
  readFileSync(new URL("./actions.json", import.meta.url), "utf8"),
);

// Tolerance: see web/README.md. Starts strict (as in tests/parity.py), loosened only as measured.
const RTOL = Number(process.env.PARITY_RTOL ?? 1e-9);
const ATOL = Number(process.env.PARITY_ATOL ?? 1e-12);

let maxAbs = 0;
let maxRel = 0;
function close(got: number, want: number, where: string): void {
  const err = Math.abs(got - want);
  maxAbs = Math.max(maxAbs, err);
  if (Math.abs(want) > 1e-6) maxRel = Math.max(maxRel, err / Math.abs(want));
  expect(err <= ATOL + RTOL * Math.abs(want), `${where}: got ${got}, want ${want}`).toBe(true);
}

for (const id of ["TwoStageToOrbit-v0", "OrbitAndReturn-v0"]) {
  const golden = JSON.parse(readFileSync(new URL(`${id}.json`, GOLDEN), "utf8"));
  describe(id, () => {
    for (const kind of ["uniform", "climb"]) {
      it(`replays the ${kind} trajectory`, () => {
        const g = golden[`trajectory_${kind}`];
        const env = makeEnv(id);
        const first = env.reset(0);
        g.obs0.forEach((w: number, j: number) => close(first.obs[j], w, `obs0[${j}]`));
        for (let i = 0; i < g.obs.length; i++) {
          const r = env.step(actions[kind][i]);
          g.obs[i].forEach((w: number, j: number) => close(r.obs[j], w, `${kind} step ${i} obs[${j}]`));
          close(r.reward, g.reward[i], `${kind} step ${i} reward`);
          expect(r.terminated, `step ${i} terminated`).toBe(g.terminated[i]);
          expect(r.truncated, `step ${i} truncated`).toBe(g.truncated[i]);
        }
      });
    }
  });
}

it("reports the worst errors", () => {
  console.log(`max abs error ${maxAbs}, max rel error (|want| > 1e-6) ${maxRel}`);
});

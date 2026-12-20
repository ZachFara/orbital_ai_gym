import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { shortId, PRACTICE_TASKS, PracticeEnv, makeEnv, parseBank, type Env } from "../src";

const GOLDEN = new URL("../../tests/golden/", import.meta.url);
const actions: Record<string, number[][]> = JSON.parse(
  readFileSync(new URL("./actions.json", import.meta.url), "utf8"),
);

// Tolerance: see web/README.md. Starts strict (as in tests/parity.py); loosened per id only as far as measured.
// PARITY_RTOL / PARITY_ATOL override every id, to probe.
const STRICT = { rtol: 1e-9, atol: 1e-12 };
// The practice ids end in channels like sqrt(vimp^2 - vt^2) (cancellation: 1e-8 abs noise from last-bit libm
// differences) and, for Mars, 500 chaotic steps; measured maxima are in web/README.md.
const TOL: Record<string, { rtol: number; atol: number }> = {
  "orbital_gym/MoonLandingFromOrbit-v0": { rtol: 1e-9, atol: 1e-7 },
  "orbital_gym/MoonLandingFromOrbit-v1": { rtol: 1e-9, atol: 1e-7 },
  "orbital_gym/MarsLandingFromOrbit-v0": { rtol: 3e-8, atol: 1e-8 },
};
const tolFor = (id: string) => ({
  rtol: Number(process.env.PARITY_RTOL ?? (TOL[id] ?? STRICT).rtol),
  atol: Number(process.env.PARITY_ATOL ?? (TOL[id] ?? STRICT).atol),
});

const worst: Record<string, { abs: number; rel: number }> = {};
function close(id: string, got: number, want: number, where: string): void {
  const { rtol, atol } = tolFor(id);
  const err = Math.abs(got - want);
  const w = (worst[id] ??= { abs: 0, rel: 0 });
  w.abs = Math.max(w.abs, err);
  if (Math.abs(want) > 1e-6) w.rel = Math.max(w.rel, err / Math.abs(want));
  expect(err <= atol + rtol * Math.abs(want), `${where}: got ${got}, want ${want}`).toBe(true);
}

const BANKS: Record<string, string> = {
  "orbital_gym/MoonLandingFromOrbit-v0": "moon_v0",
  "orbital_gym/MoonLandingFromOrbit-v1": "moon_v1",
  "orbital_gym/MarsLandingFromOrbit-v0": "mars_v0",
};

async function make(id: string): Promise<Env> {
  if (!(id in PRACTICE_TASKS)) return makeEnv(id);
  const bank = await parseBank(readFileSync(new URL(`../data/${BANKS[id]}.bin.gz`, import.meta.url)));
  return new PracticeEnv(id, { bank });
}

for (const id of ["orbital_gym/TwoStageToOrbit-v0", "orbital_gym/OrbitAndReturn-v0", "orbital_gym/ToMoon-v0", "orbital_gym/ToMoon-v1", "orbital_gym/ToMars-v0", ...Object.keys(PRACTICE_TASKS)]) {
  const golden = JSON.parse(readFileSync(new URL(`${shortId(id)}.json`, GOLDEN), "utf8"));
  describe(id, () => {
    for (const kind of ["uniform", "climb"]) {
      it(`replays the ${kind} trajectory`, async () => {
        const g = golden[`trajectory_${kind}`];
        const env = await make(id);
        const first = env.reset(0);
        g.obs0.forEach((w: number, j: number) => close(id, first.obs[j], w, `obs0[${j}]`));
        for (let i = 0; i < g.obs.length; i++) {
          const r = env.step(actions[kind][i]);
          g.obs[i].forEach((w: number, j: number) => close(id, r.obs[j], w, `${kind} step ${i} obs[${j}]`));
          close(id, r.reward, g.reward[i], `${kind} step ${i} reward`);
          expect(r.terminated, `step ${i} terminated`).toBe(g.terminated[i]);
          expect(r.truncated, `step ${i} truncated`).toBe(g.truncated[i]);
        }
      });
    }
  });
}

it("reports the worst errors", () => {
  for (const [id, w] of Object.entries(worst)) console.log(`${id}: max abs ${w.abs.toExponential(2)}, max rel (|want| > 1e-6) ${w.rel.toExponential(2)}`);
});

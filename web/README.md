# orbital-gym web

TypeScript port of the environment (MIT-931, MIT-932): a library, no UI. Mirrors decision 0011:
`Simulation` (physics, `VehicleState`, `FlightState`), `Mission` (reward, observation, info), `OrbitalEnv`
(the reset/step loop), plus `presets`, `kinematics`, `bodies` and `guidance`. Every registered id runs:

| id | what |
| --- | --- |
| `orbital_gym/TwoStageToOrbit-v0`, `orbital_gym/OrbitAndReturn-v0` | the core (`missions.ts`) |
| `orbital_gym/ToMoon-v0`, `orbital_gym/ToMoon-v1` | `moonMars.ts`: moon on rails, third-body gravity via `Simulation.extra`; v1 adds `TouchdownRules` (contact limits, 5 s engine-off hold) |
| `orbital_gym/ToMars-v0` | `moonMars.ts`: star and target on rails as tidal accelerations, target atmosphere, three stages |
| `orbital_gym/MoonLandingFromOrbit-v0/-v1`, `orbital_gym/MarsLandingFromOrbit-v0` | `practice.ts`: landing from shipped start states with `Guidance` instruments |

```ts
import { makeEnv, PracticeEnv, parseBank } from "./src";
const env = makeEnv("orbital_gym/ToMoon-v1");            // options are camelCase
const { obs } = env.reset(0);
const { obs: o, reward, terminated, truncated, info, state } = env.step([1, 1, 0]);

// practice ids need their start-state bank (fetch it in a browser with loadBank(url))
const bank = await parseBank(readFileSync("data/moon_v0.bin.gz"));
const practice = new PracticeEnv("orbital_gym/MoonLandingFromOrbit-v0", { bank, level: 1 });
practice.reset(0);
```

Moon/Mars missions put their extra bodies into the physics through `Simulation.extra` (the Python
`_extra_acceleration` hook), which `hoverThrottle` sees too; landing legs act in `Mission.afterSubstep`.

The pygbag spike (MIT-908) is removed; decision 0013 keeps the record.

`npm ci && npm test` runs the type check and vitest. `npm run build` bundles the library.

## Practice start states and the RNG

- **Banks.** `data/{moon_v0,moon_v1,mars_v0}.bin.gz` are made from `packages/orbital-gym/src/orbital_gym/data/*_starts.npz` by
  `python web/scripts/build_starts.py` (numpy only; layout in the script). Only what a reset reads is kept,
  as float64 columns, constant columns stored once. Sizes (raw / gzip): moon_v0 1.10 MB / 316 KB, moon_v1
  1.34 MB / 324 KB, mars_v0 4.05 MB / 1.03 MB; the npz originals are 580 KB, 589 KB, 1.85 MB. `parseBank`
  undoes the gzip with `DecompressionStream` (browser and Node), so a host can serve the files as is.
- **RNG.** `src/rng.ts` is numpy's `default_rng`: SeedSequence, PCG64 (BigInt), and the calls reset makes:
  `random`, `uniform`, `integers(n)` (Lemire, 32-bit buffered) and `normal` (ziggurat; its 256-entry tables,
  `src/ziggurat.ts`, were read out of numpy's `_generator` binary). A seed picks the same start state, site
  and noise as in Python. `test/rng.test.ts` checks it against numpy draws (`test/gen_rng.py` makes
  `test/rng.json`): everything is bit-exact except `normal`, which agrees to 1e-14 relative (the tail branch
  uses `log1p`/`exp`).

## Parity with Python

`test/parity.test.ts` replays the `uniform` and `climb` trajectories of
`../tests/golden/<id>.json` for all nine ids and compares obs, reward, terminated and truncated per step.

- **Actions.** The goldens do not store actions (they come from `numpy.random.default_rng(0)`),
  and the test does not reimplement that call. `test/actions.json` holds them, made by
  `test/gen_actions.py` (numpy only); regenerate only if `tests/parity.py` changes its sequence.
- **float32.** Python builds obs as float32 (and clips in float32); the TS obs is a `Float32Array`
  filled from float64 values, which rounds the same way.
- **Tolerance.** Strict (`rtol 1e-9, atol 1e-12`, as `tests/parity.py`) for the six mission ids. Measured on
  Node 26 / macOS arm64 against goldens from numpy 2.5.5 (the golden platform), max error per id:

  | id | steps | max abs | max rel (abs(want) > 1e-6) | tolerance used |
  | --- | --- | --- | --- | --- |
  | orbital_gym/TwoStageToOrbit-v0, orbital_gym/OrbitAndReturn-v0 | 241 each | 3.3e-13 | 6.9e-11 | strict |
  | orbital_gym/ToMoon-v0, orbital_gym/ToMoon-v1 | 285 each | 3.3e-13 | 6.4e-11 | strict |
  | orbital_gym/ToMars-v0 | 518 | 3.3e-13 | 7.7e-11 | strict |
  | orbital_gym/MoonLandingFromOrbit-v0, -v1 | 605 each | 2.2e-8 | 8.3e-11 | rtol 1e-9, atol 1e-7 |
  | orbital_gym/MarsLandingFromOrbit-v0 | 1000 | 4.6e-10 | 6.1e-9 | rtol 3e-8, atol 1e-8 |

  The drift is `Math.hypot`/`sin`/`cos`/`exp` differing from libm in the last bits. The moon practice
  ids' absolute error is one guidance channel, `vr` at the conic impact, which is `-sqrt(vimp^2 - vt^2)`
  of two nearly equal numbers: last-bit noise in them becomes ~1e-8 (0 versus -2.2e-8 at a periapsis
  start), while every other value stays within 1e-10 relative. The Mars practice id runs 500 steps of a
  chaotic landing and amplifies the same noise to 6e-9 relative. Override with `PARITY_RTOL` /
  `PARITY_ATOL` to probe.
- **Not covered.** The goldens' `autopilot` rows need the benchmark's scripted pilots, which are not ported.
  The goldens only reach orbit in `TwoStageToOrbit`/`OrbitAndReturn`; the moon and Mars physics beyond the
  parking orbit (SOI switch, tidal terms, the descent) is covered through the practice ids, whose starts are
  already there.

- **Tolerance.** `rtol 1e-9, atol 1e-12`, the same as `tests/parity.py`; nothing was loosened.
  Measured on Node 26 / macOS arm64 against goldens from numpy 2.5.5, 4 trajectories, 928 steps:
  max abs error 3.3e-13 (a reward), max rel error 6.8e-11 (for |value| > 1e-6). The drift comes
  from `Math.hypot`/`sin`/`cos`/`exp` differing from libm in the last bits. Override with
  `PARITY_RTOL` / `PARITY_ATOL` to probe.

## Viewer (MIT-933)

`npm run dev` serves the app (`?dev` adds a mission picker to the in-run bar). The canvas
renderer lives in `src/render/` and reads a `RenderSource` (public FlightState + what the mission publishes),
never the simulation itself; `sourceFromEnv` adapts an `OrbitalEnv`.

- Keys: arrows steer (up/down also trim throttle), space throttle on/off, `S` stage, `1/2/3` warp, `R` restart,
  `D` demo, `F` (or the ◎ button) back to the rocket, `+`/`-` zoom, `T` target arrow + touchdown marker.
- Camera: Auto by default (calm discrete zoom levels, landing close-up). Wheel, drag or pinch switches to
  Manual (zoom about the cursor, ~200 m to system scale, "MANUAL" tag); F glides back and turns Auto on.
- Every mission is flyable: TwoStageToOrbit, OrbitAndReturn, orbital_gym/ToMoon-v0/v1, orbital_gym/ToMars-v0 and the three practice ids
  (fly only). "Demo" replays the recorded Python pilot from `tests/golden/replays` (MIT-979), so the dev page
  shows the whole mission; warp is 10x/40x/160x. `sourceFromEnv` fills the optional `RenderSource` fields
  (`bodies`, `planetSoi`, `systemOrbitRadii`, `siteAngle`, `target`, `legs`) from the mission.
- The predicted touchdown comes from `impactPoint` on the launch planet and from `Guidance` (conic impact) on
  any other body. Landing close-ups rotate the view so the local vertical is screen-up.

## The trained lander in the browser (MIT-910)

`scripts/export_policy.py <ckpt.zip> <out.bin.gz>` writes the SB3 PPO actor (`mlp_extractor.policy_net.*`,
`action_net.*`, float32) with a JSON header: source checkpoint and sha256, activation (tanh), action box and
the VecNormalize observation stats if the run used them (neither shipped checkpoint does: `norm_obs=False`,
only rewards were normalised). `src/policy` runs the deterministic action in float64: MLP, mean, clip to the
box (SB3 does nothing else; the moon-frame adapter is already in `PracticeEnv`).

```ts
const policy = await loadPolicy("data/policy_moon_v0.bin.gz");
const env = new PracticeEnv("orbital_gym/MoonLandingFromOrbit-v0", { bank, nominal: true });
let { obs } = env.reset(seed);
for (let r; !(r = env.step(policy.act(obs))).terminated && !r.truncated; ) obs = r.obs;
```

Files (raw / gzip): `policy_moon_v0.bin.gz` (ppo-zem-v15-polish/best_100pct) 308 KB / 286 KB,
`policy_moon_v1.bin.gz` (ppo-v1-legs-ft2/best) 310 KB / 288 KB. `test/gen_policy.py` records torch actions from
real flights and the Python outcomes of the 8 nominal seeds into `test/policy_{v0,v1}.json`;
`test/policy.test.ts` checks actions to 1e-5 (measured 3.1e-7 / 3.5e-7) and that the TS env + policy lands the
same 8 seeds with the same termination and step count as Python.

The browser app (start screen, play modes, share links, clips, build) is documented in [docs/app.md](docs/app.md).

## Full-mission replays (MIT-979)

`test/replay.test.ts` flies the Python pilots' whole flights (`tests/golden/replays/<id>.json.gz`: float32
actions, a trace every 50 steps of obs, cumulative reward and key state, and the outcome; made by
`tools/update_replays.py`, checked in Python by `tests/test_replays.py`) at the preset site (angle 0).
The outcome matches exactly for all five: same termination and step count.

| id | outcome (steps) | max abs | max rel (abs(want) > 1e-6) | bound used (rtol / atol) |
| --- | --- | --- | --- | --- |
| orbital_gym/TwoStageToOrbit-v0 | time_limit, in orbit (4000) | 1.6e-8 | 1.9e-13 | 1e-9 / 1e-6 |
| orbital_gym/OrbitAndReturn-v0 | landed_on_pad (2212) | 3.3e-8 | 4.1e-12 | 1e-9 / 1e-6 |
| orbital_gym/ToMoon-v0 | landed_moon_site (6157) | 3.7e-5 | 3.2e-6 | 1e-5 / 1e-4 |
| orbital_gym/ToMoon-v1 | landed_moon_site (6162) | 3.7e-5 | 9.2e-7 | 1e-5 / 1e-4 |
| orbital_gym/ToMars-v0 | landed_mars (15296) | 4.1e-6 | 4.8e-4 | 1e-5 / 1e-4 |

The float32 obs are bit-identical to Python until the last descent (about 6000 of ToMoon's steps, 15000 of
ToMars's), where they differ by 4e-9 relative. The larger numbers are float64 state fields on cancellation-prone
values (apoapsis, periapsis) in the final steps; the Mars 4.8e-4 relative is an apoapsis of a few metres with
4e-6 absolute error. The Mars pilot lands on Mars but not on the site at angle 0 (`landed_mars`, success false),
as in the golden autopilot rows. No port bug was found.

## The trained lander in the browser (MIT-910)

`scripts/export_policy.py <ckpt.zip> <out.bin.gz>` writes the SB3 PPO actor (`mlp_extractor.policy_net.*`,
`action_net.*`, float32) with a JSON header: source checkpoint and sha256, activation (tanh), action box and
the VecNormalize observation stats if the run used them (neither shipped checkpoint does: `norm_obs=False`,
only rewards were normalised). `src/policy` runs the deterministic action in float64: MLP, mean, clip to the
box (SB3 does nothing else; the moon-frame adapter and the guidance channels are the `referenceRecipe` wrappers of `src/recipe.ts`; `PracticeEnv` is the native task).

```ts
const policy = await loadPolicy("data/policy_moon_v0.bin.gz");
const env = referenceRecipe(new PracticeEnv("orbital_gym/MoonLandingFromOrbit-v0", { bank, nominal: true }));
let { obs } = env.reset(seed);
for (let r; !(r = env.step(policy.act(obs))).terminated && !r.truncated; ) obs = r.obs;
```

Files (raw / gzip): `policy_moon_v0.bin.gz` (ppo-zem-v15-polish/best_100pct) 308 KB / 286 KB,
`policy_moon_v1.bin.gz` (ppo-v1-legs-ft2/best) 310 KB / 288 KB. `test/gen_policy.py` records torch actions from
real flights and the Python outcomes of the 8 nominal seeds into `test/policy_{v0,v1}.json`;
`test/policy.test.ts` checks actions to 1e-5 (measured 3.1e-7 / 3.5e-7) and that the TS env + policy lands the
same 8 seeds with the same termination and step count as Python.

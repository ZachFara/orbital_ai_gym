# orbital-gym web

TypeScript port of the environment (MIT-931): a library, no UI. Mirrors decision 0011:
`Simulation` (physics, `VehicleState`, `FlightState`), `Mission` (reward, observation, info:
`TwoStageToOrbit`, `OrbitAndReturn`), `OrbitalEnv` (the reset/step loop), plus `presets`,
`kinematics` and `bodies` (ported for the moon/Mars missions, not yet used by these two).

```ts
import { makeEnv } from "./src";
const env = makeEnv("TwoStageToOrbit-v0");   // or "OrbitAndReturn-v0"; options are camelCase
const { obs } = env.reset(0);
const { obs: o, reward, terminated, truncated, info, state } = env.step([1, 1, 0]);
```

The pygbag spike (MIT-908) is removed; decision 0013 keeps the record.

`npm ci && npm test` runs the type check and vitest. `npm run build` bundles the library.

## Parity with Python

`test/parity.test.ts` replays the `uniform` and `climb` trajectories of
`../tests/golden/<id>.json` and compares obs, reward, terminated and truncated per step.

- **Actions.** The goldens do not store actions (they come from `numpy.random.default_rng(0)`),
  and PCG64 is not reimplemented here. `test/actions.json` holds them, made by
  `test/gen_actions.py` (numpy only); regenerate only if `tests/parity.py` changes its sequence.
- **RNG.** Neither mission draws random numbers in `reset` or `step`, so `seed` is accepted and ignored.
- **float32.** Python builds obs as float32 (and clips in float32); the TS obs is a `Float32Array`
  filled from float64 values, which rounds the same way.
- **Tolerance.** `rtol 1e-9, atol 1e-12`, the same as `tests/parity.py`; nothing was loosened.
  Measured on Node 26 / macOS arm64 against goldens from numpy 2.5.5, 4 trajectories, 928 steps:
  max abs error 3.3e-13 (a reward), max rel error 6.8e-11 (for |value| > 1e-6). The drift comes
  from `Math.hypot`/`sin`/`cos`/`exp` differing from libm in the last bits. Override with
  `PARITY_RTOL` / `PARITY_ATOL` to probe.

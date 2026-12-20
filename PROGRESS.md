# PROGRESS

## Status (2026-12-19)

Phase 1 merged (PR #1); repository public with branch protection. Phase 2
in progress: A, B and C done; the rest of the plan is in Cairn. Four missions
exist and are solved by scripted pilots;
a learned PPO policy lands the moon mission on the site 48/48 from the
launch pad (`EXPERIMENTS.md`). `ToMars-v0` has no RL attempt yet. The
quality gates are in place with no baseline exceptions left (decision 0002).

MIT-901 (D1 on the two-package layout, supersedes PR #15): metadata for both packages, one `VERSION`
(`1.0.0.dev0`), ids namespaced as `orbital_gym/...` with no aliases, tag-driven release workflow
(decision 0015). Publishing (PyPI registration, the tag) is the owner's.

## Task list (dependency order; one session each)

Done criteria apply in addition to the standing rules: `make check` green,
tests for new behaviour, PR merged, this file updated.

### A. Structure (the "cleanup PR" series)

- [x] **A1 Move the pilots into the package.** Create
  `orbital_gym/autopilots/` (`base.py`, `orbit.py`, `moon.py`, `mars.py`,
  plus `lambert.py`), re-export from `scripts/autopilot_demo.py` so the
  CLI is unchanged. Done: `rl/moon_landing.py` imports from the package;
  the `ignore_imports` entry in `pyproject.toml` is deleted; import-linter
  passes without it. Depends on: nothing.
- [x] **A2 Explicit `Autopilot` hierarchy.** A base class owning
  `_act_world`/`_act_elev`, the gravity-turn ascent, hold and the
  suicide-burn `_brake`/`_descend` parameterised by a body; mission pilots
  override only their transfer logic. Done: `MoonAutopilot` and
  `MarsAutopilot` share the ascent code instead of copying it; all mission
  tests pass unchanged. Depends on A1.
- [x] **A3 `CelestialBody` abstraction.** A class (position, velocity,
  radius, mu, atmosphere, SOI, impact predictor, frame elements) used by
  `ToMoonEnv`, `ToMarsEnv`, the renderer and the pilots. Done: the
  `_moon_*` alias hooks in `ToMarsEnv` are gone; `rendering.py` draws a
  list of bodies; `ToMoon-v0`/`ToMars-v0` scores are unchanged (tests
  assert the pilots' terminal outcomes). Depends on A2.
- [x] **A4 `Guidance` class.** `conic_impact`, the zero-effort miss and
  velocity and the stop-and-drop virtual miss in one class built from a
  body and a state; used by the observation and the potential. Done:
  `MoonLandingEnv._guidance_obs` and `_potential` call it; the predictor
  test still matches brute-force coasting. Depends on A3.
- [x] **A5 Retire superseded trainers.** Delete `scripts/train_her.py`
  and `scripts/train_guided.py` (their diagnoses are in `EXPERIMENTS.md`);
  keep `train_ppo.py` as the plain baseline. Done: README no longer
  mentions them; their `pyproject.toml` baseline entries are deleted.
  Depends on: nothing.
- [x] **A6 Trainer defaults and `TrainingRun`.** The trainer lives in
  `orbital_gym/rl/trainer.py` (strict-typed): `TrainConfig` whose defaults
  are the v15 recipe, `BoundedPPO`, `Curriculum`, `PeriodicEval`,
  `TrainingRun`; `scripts/train_moon_rl.py` is an argparse front generated
  from the config's fields (`--r-<field>` for the reward). `--video` is on
  `fly_moon_policy.py` (`.mp4` through moviepy, `.gif` through imageio);
  `RecordVideo` does not fit because the scripted prefix runs in the raw
  env and the policy phase bypasses `reset()`. Done: a bare
  `python scripts/train_moon_rl.py --name x --hypothesis y` is the v15
  setup (`tests/test_trainer.py`); the file left the complexity and typing
  baselines; `--eval 8` on `best_100pct.zip` still lands 8/8. Depends on A5.
- [x] **A7 HUD frame fix.** `Renderer._headline(body)` gives the HUD's
  altitude, speed, `vr` and `vt` in the frame of the body whose sphere of
  influence the rocket is in (`CelestialBody.radial_tangential`), the
  planet's otherwise. Done: `tests/test_rendering.py` flies a moon landing
  and asserts the moon-relative numbers against the env's planet-frame
  ones. Depends on A3.

### B. The practice ladder

- [x] **B1 Register `MoonLandingFromOrbit-v0`.** `MoonLandingFromOrbit`
  (`orbital_gym/rl/landing.py`) pins the reference reward, gamma,
  throttle map and guidance channels (decision 0008) and keeps `level`,
  `site_noise`, `extra_obs`, `nominal`; the bank builds on first use
  (~10 s). Every env reports `info["success"]` (`SUCCESS` per mission
  class). Done: `gym.make` works from a fresh checkout (CI builds the
  bank); README documents it; `tests/test_smoke.py` covers the id, its
  knobs and the flag. Depends on A1.
- [x] **B2 Register `MarsLandingFromOrbit-v0`.** The wrapper is now
  body-agnostic (`orbital_gym/rl/landing.py`: `LandingEnv` + a
  `LandingTask` per mission with env, orbit-first pilot, bank path,
  outcome names and body-scaled reward); `moon_landing.py` is a re-export
  shim so cached banks unpickle. `MarsAutopilot` already captures into a
  150 km parking orbit, so its from-orbit segment is the Mars bank
  (24 sites, ~60 s, horizon 20k steps because the deorbit wait can be a
  whole orbit). Done: `gym.make` works; README documents it;
  `tests/test_landing.py` + smoke cover it; the moon task is bit-identical
  (v15 `--eval 8` reproduces the same eight returns). Depends on A3, B1.
- [x] **B3 Benchmark protocol and baselines.** `orbital_gym/benchmark.py`
  (protocol, the three baselines, `run`, `table`) and `scripts/benchmark.py`
  (one command, `--ppo ENV=path`, `--record DIR` for GIFs); table and four
  GIFs in the README (decision 0009). Found and fixed on the way: the
  direct-descent moon pilot crashes at every site but the preset (the
  benchmark uses the orbit-first pilot), `TwoStageToOrbit-v0` reported no
  success when the pilot held orbit to the time limit (now success),
  `MarsLandingFromOrbit-v0` inherited the moon's 1,800-step window and
  timed out 11/16 (the window is now per task: 5,200). Done: table
  reproducible by one command; `tests/test_benchmark.py`. Depends on B1.
- [x] **B4 Camera zoom.** `Renderer.zoom` multiplies the automatic framing
  (`view_span`), so it persists across the rocket and map views;
  `handle_event` takes `+`/`-`/`0`, the mouse wheel and clicks on three
  on-screen buttons (drawn in human mode only, so recordings stay clean);
  `draw()` reads the mouse events itself, `fly_manual.py` forwards every
  event through the env's new `renderer` property. Done: a render test
  drives all three inputs and checks the zoom survives the map-view
  transition. Depends on A3.

### C. v1 landing rules

- [x] **C1 Landing legs and the touchdown hold.** `TouchdownRules`
  (`orbital_gym/touchdown.py`), a `touchdown` knob on `ToMoonEnv`
  (None = v0 exactly), `ToMoon-v1` and `MoonLandingFromOrbit-v1` registered
  (own bank), contact checked every physics substep, the pilots sit still
  on the legs. Speeds are moon-centre-relative like every other instrument
  (decision 0010). Done: `tests/test_touchdown.py` covers each limit, the
  hold, the reset on lift-off and the engine-on restart, the channels, v0
  untouched and the orbit-first pilot landing on the legs (7/8 on site in
  the benchmark). Depends on A3, B1.
- [x] **C2 Fine-tune the lander under v1.** Runs `ppo-v1-legs-ft1` (no
  success: the v0 touchdown speed sits over the 5 m/s limit) and
  `ppo-v1-legs-ft2` (rule curriculum: contact limits start 8 m/s loose and
  tighten as the probe clears 80%). Result of ft2's best checkpoint on the
  full mission from the pad, 48 sites: on-site 94%, soft 96%, mean mission
  return 3034; from the parking orbit, 32 sites: on-site 94%, crash 3%, median
  miss 2.6 km.
  Entries in `EXPERIMENTS.md`. Depends on C1, A6.

- [x] **MIT-899 Training aids become optional wrappers.** Decision 0012
  (supersedes 0008): practice ids are the native task, the shaped reward,
  guidance channels and lander action frame are `orbital_gym/rl/wrappers.py`,
  `reference_recipe(env)` reproduces v15 (same eval-8 returns), the benchmark
  scores natively, practice goldens and the TS port regenerated.

- [x] **MIT-900 Two packages in one repo.** uv workspace: `packages/orbital-gym`
  (env, missions, practice ids and their shipped start states) and
  `packages/orbital-gym-baselines` (autopilots, wrappers, trainer, benchmark, start-state
  generator). `orbital_gym` never imports the baselines (import-linter);
  CI builds both wheels and smokes the env wheel alone (`make wheels`).

- [x] **MIT-902 Strict-typing burn-down (F-series) done.** Every module passes `mypy --strict`
  and the C901 limit; all baseline exceptions in `pyproject.toml` are deleted (decision 0002).
  `OrbitalEnv` is generic over its mission, so `to_mars().mission` is a `MarsMission`.

### D onward: tracked in Cairn

The plan now lives in Cairn, project "Orbital AI Gym": milestones M1 Cleanup,
M2 Split and redesign, M3 Viewer polish, M4 Browser play, M5 Launch, M6
Research (tickets MIT-892..MIT-923, MIT-189, MIT-183). This file keeps
status only.

## Open Questions

Decided 2026-11-12 (owner): self-merge on green CI; repository made
public and protected (decision 0004 applied); typing ratchet as in
decision 0002; `uv.lock` kept; no publishing outside this repository
without the owner; landing-legs defaults 5 m/s / 3 m/s / 15 deg / 5 s
hold; background training runs allowed; tasks strictly in listed order.

Decided 2026-12-19 (owner): one repo publishing two packages (`orbital-gym`,
`orbital-gym-baselines`); environments never depend on solvers;
composition-based OOP before the PyPI release; the public benchmark goes on
Hugging Face; camera = Auto by default, with manual takeover and a key to
return to the rocket; browser play wanted.

1. The `edit` auto-commits on `master` came from a local tool; pushes of
   such commits are now rejected by branch protection. Point that tool at
   a branch or disable it for this repo.

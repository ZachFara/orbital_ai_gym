# orbital-gym design

## What this is

`orbital-gym` is a family of 2D rocket-mission environments for Gymnasium,
plus the reference pilots and the reinforcement-learning tooling that prove
they can be flown. The missions form a difficulty ladder on one physics
core: launch to orbit (`TwoStageToOrbit-v0`), orbit and return to the pad
(`OrbitAndReturn-v0`), a lunar landing with an on-rails moon (`ToMoon-v0`),
and a three-stage interplanetary flight to a Mars-like planet around a
star (`ToMars-v0`). Two things are deliverable to the outside world: the
environments as a pip package people can practice RL on, and the evidence
(scripted pilots that close every mission, learned policies with logged
experiments) that the ladder is solvable. The physics is deliberately
simple so the learning problem stays about orbital mechanics.

## Target architecture (v1.0, decision 0011)

This is where M2 (MIT-895 to MIT-902) takes the code. Until those tickets
land, the "Layers" and "Core objects" sections below describe what exists
now. Where the two differ, this section is the target.

One repository publishes two packages:

```
orbital-gym (import orbital_gym): the environments; depends on gymnasium + numpy, extra render = pygame
  presets, kinematics, touchdown   plain data and pure functions (unchanged)
  bodies, guidance                 CelestialBody on rails; zero-effort landing instruments (unchanged)
  state.py       FlightState       frozen public snapshot of one step, exposed as env.state
  simulation.py  Simulation        physics: gravity from a body list, thrust, drag, staging,
                                   debris, v1 leg contact, escape guard; VehicleState is its state
  missions/      Mission + one subclass per mission (OrbitMission, ReturnMission,
                 MoonMission, MarsMission over SiteMission): phases, reward,
                 termination, success, observation, info. LandingFromOrbit + StartStates:
                 practice start states loaded from shipped data files (data/*.npz)
  env.py         OrbitalEnv(gym.Env) composes one Simulation and one Mission
  registry.py    one factory per registered id (same kwargs as today) + register()
  rendering.py   Renderer: draws (Simulation config, FlightState, info, trail)

orbital-gym-baselines (import orbital_gym_baselines): the solvers; depends on orbital-gym
  autopilots/    scripted pilots and Lambert
  rl/            training-aid wrappers (reference_recipe), PPO trainer
  starts.py      flies the pilots to generate orbital_gym's start-state data
  benchmark.py   the decision-0009 protocol
```

Rules:

- `orbital_gym` never imports `orbital_gym_baselines`. Solvers read the env
  only through `env.state`, `info`, and public configuration (`env.sim`,
  `env.mission`).
- Composition, not hooks: missions do not subclass the physics. Mission
  subclasses share a base for genuinely shared rules (the launch panel, the
  ascent reward, the orbit-hold phase).
- Registered ids stay immutable benchmarks (decision 0006). A factory
  reproduces each id exactly, and the parity gate (`tests/test_parity.py`)
  proves it at every step of the refactor.

Decision 0011 has the class interfaces, the FlightState fields, the import
contracts and the ticket-by-ticket sequencing.

## Layers and module boundaries (current)

Dependencies point downward only. Each layer may import the layers below
it and nothing above it.

```
scripts/            command-line entry points (train, fly, evaluate, log)
orbital_gym/rl/     RL task definitions on top of missions: start-state
                    banks, curricula, action-frame adapters, shaping
orbital_gym/autopilots/   scripted reference pilots (one class per mission)
orbital_gym/rendering.py  the pygame view; reads env state, imports nothing
                          from missions (duck-typed on the env)
orbital_gym/missions/     the environments: physics, reward, termination
orbital_gym/guidance.py   Guidance: zero-effort landing instruments for a
                          body and a rocket state (conic impact, miss, stop
                          ratio), used by the RL observation and potential
orbital_gym/bodies.py     CelestialBody / CircularRails: moons, planets, stars
                          on rails (position, gravity, atmosphere, SOI,
                          elements, impact predictor)
orbital_gym/kinematics.py pure two-body functions
orbital_gym/presets.py    plain dataclasses: planets, moons, stars, rockets
```

Rules the import checker enforces:

- `orbital_gym.presets` and `orbital_gym.kinematics` import nothing else
  from the package; `orbital_gym.bodies` and `orbital_gym.guidance` import
  only those (guidance also bodies).
- `orbital_gym.missions` imports `presets`, `kinematics`, `bodies` (and
  `rendering` lazily, inside `render()`, which is the Gymnasium convention).
- `orbital_gym.rendering` imports only `presets`; it reads the env's
  `bodies` list through the `CelestialBody` interface.
- `orbital_gym.autopilots` imports `missions` and `presets`.
- `orbital_gym.rl` imports `missions`, `autopilots`, `presets`.
- Nothing inside `orbital_gym` imports `scripts` or `tests`.

All of these are enforced by import-linter contracts in `pyproject.toml`.

Surface relief (`terrain.py`, the same maths as `web/src/render/terrain.ts`) is
seeded per body and **visual only**: the physics surface stays a sphere, and
the relief is kept small (25-140 m) and flat at the pad and landing site so it
cannot mislead a landing.

## Core objects (current; see the target above)

- **Presets** (`Planet`, `Moon`, `Star`, `OrbitingBody`, `StarSystem`,
  `Stage`, `Rocket`): frozen dataclasses, SI units, no behaviour beyond
  small derived quantities. Every environment knob is a constructor
  argument, never a global.
- **`Simulation`** (`simulation.py`): the physics of one vehicle in one
  world. Point-mass rocket, inverse-square gravity from the planet plus a
  list of `CelestialBody` objects, exponential atmosphere, semi-implicit
  Euler substeps, staging, debris, landing legs and the escape guard. It
  knows nothing about rewards.
- **`Mission`** (`missions/`: `OrbitMission`, `ReturnMission`, `MoonMission`,
  `MarsMission`): the rules. Phases with irreversible switches,
  potential-based progress rewards that cannot be farmed, terminations, the
  observation and `info` (a landing-instrument panel for the site missions;
  spheres of influence switch the published elements to the body that
  matters). A mission reads the simulation and never integrates anything.
- **`OrbitalEnv`** (`env.py`): composes one of each, decodes actions,
  publishes `env.state` (a frozen `FlightState`) and renders.
  `orbital_gym.registry` holds one configuration factory per registered id.
- **Pilots**: one class per mission, a mode machine over the env's info,
  returning actions in the env's action space. They are proofs of
  solvability and generators of start states; they are never required at
  test time by a learned policy.
- **RL tasks** (`orbital_gym.rl`): a task wraps a mission env with a
  start-state distribution (a bank of expert states plus a curriculum
  level), an action-frame adapter, zero-effort guidance channels and a
  shaped training reward, while reporting the mission's native score.
- **Experiment log**: every training run is an MLflow run with
  hypothesis, outcome and diagnosis tags, mirrored into `EXPERIMENTS.md`.

## Object-oriented direction (Phase 2 targets)

The code grew mission by mission and has duplication that the next
missions would multiply. The intended shape:

- **`CelestialBody`** (done, A3): position, velocity, gravity with the
  tidal correction, atmosphere, sphere of influence, elements and impact
  predictor for moons, planets and stars on `CircularRails`. Missions hold
  a `bodies` list and a `target_body`; the renderer and the pilots read
  bodies through that interface.
- **`Pilot` base class** (done, A2): the per-step `LocalState`, the
  act-in-world helpers, the shared ascent and hold; mission pilots override
  `_departure_ready` and `_transfer`. The landing logic reads its target
  through `self.body`.
- **`Guidance`** (done, A4): `conic_impact`, the zero-effort miss (actual
  and stop-and-drop virtual, blended through the burn), stop ratio and
  braking delta-v in one class built from a body and a state; the RL task's
  observation channels and shaping potential both read it.
- **Trainer composition**: `BoundedPPO`, the curriculum callback, the
  probe evaluator and the experiment logger are already separate classes;
  the remaining `main()` logic should become a `TrainingRun` object so the
  CLI is a thin parser.
- **Simulation / Mission / OrbitalEnv / FlightState** (decision 0011,
  MIT-895 to MIT-897): physics separated from mission rules, and one public
  state snapshot for the renderer and the pilots. This replaces the
  `TwoStageToOrbitEnv` hook hierarchy (done: MIT-895 to MIT-897).
- Rules of thumb: a class per thing with state and behaviour; dataclasses
  for plain data; no abstraction before the second concrete use; no
  configuration nobody sets.

## Environment versioning

Published env ids are immutable benchmarks. A change to physics, reward or
termination that alters scores (landing legs and a touchdown hold, for
example) is a new id version (`-v1`); `-v0` keeps its numbers.

## Non-goals

Three-dimensional dynamics, torque and attitude dynamics, real planetary
ephemerides, and photorealism. Everything stays about guidance and orbital
mechanics in a plane.

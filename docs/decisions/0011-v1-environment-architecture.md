# 0011 v1.0 environment architecture: composition, public state, two packages

## Context

Every mission subclasses `TwoStageToOrbitEnv` (`orbital_gym/missions/to_orbit.py`)
and changes it through hooks: `_extra_acceleration`, `_substep` (the v1 legs),
`_is_escaping`, `_step_reward`, `_obs`, `_info`. The physics core and the
first mission are one class, so the three-stage Mars flight is technically a
"TwoStage" env. The renderer and the pilots read about 60 private env fields
(`grep -n "env\._[a-z]" orbital_gym/rendering.py orbital_gym/autopilots/*.py`;
`ruff --select SLF001` counts 295 private reads in the whole tree). The practice
ids fly the autopilots on first `gym.make`, which makes the environments depend
on the solvers.

The owner approved the direction on 2026-12-19: clean object-oriented
environments, composition over inheritance, environments never depend on
solvers, and one repository that publishes two packages. Tickets MIT-895 to
MIT-902 carry it out. This record fixes the design so that each ticket is
implementation work only.

## Decision

### 1. The objects

Four objects, each with one job:

| Object | Job | Mutable? |
|---|---|---|
| `Simulation` | Physics of one vehicle in one world: gravity, thrust, drag, staging, debris, contact, escape. It knows nothing about rewards. | yes |
| `Mission` (one subclass per mission) | Rules: phases, reward, termination, success, observation, info. It reads the Simulation and never integrates anything. | yes (phase state) |
| `OrbitalEnv(gym.Env)` | Composes one `Simulation` and one `Mission`. It decodes actions, runs reset and step, renders, and publishes `env.state`. | yes |
| `FlightState` | Frozen public snapshot of one step. The renderer and the pilots read this, never the internals. | no |

These stay as they are: `presets.py`, `bodies.py` (`CelestialBody`,
`CircularRails`), `kinematics.py`, `guidance.py` (one change:
`Guidance.from_env` becomes `Guidance.from_state`, see MIT-895), and
`touchdown.py`.

There are no other new classes. Each helper below exists because at least
two missions use it.

### 2. Module layout

#### Package `orbital-gym` (import name `orbital_gym`)

These are the module paths inside the package. MIT-895 to MIT-899 create them
under today's `orbital_gym/`. MIT-900 moves the tree as it is into the
workspace (section 8).

```
orbital_gym/
  __init__.py        re-exports (section 6); imports registry for its side effect
  presets.py         unchanged
  kinematics.py      unchanged
  bodies.py          unchanged
  touchdown.py       unchanged (TouchdownRules)
  guidance.py        Guidance.from_state replaces Guidance.from_env
  state.py           FlightState                                   NEW (MIT-895)
  simulation.py      Simulation, VehicleState, Debris, StepSummary NEW (MIT-896)
  env.py             OrbitalEnv                                    NEW (MIT-897)
  registry.py        factory functions, register() calls                      NEW (MIT-897)
  rendering.py       Renderer (reads FlightState, see 4.3)
  missions/
    __init__.py      exports the mission classes
    base.py          Mission, OrbitHold, SiteMission               NEW (MIT-897)
    to_orbit.py      OrbitMission         (was TwoStageToOrbitEnv)
    orbit_and_return.py  ReturnMission    (was OrbitAndReturnEnv)
    to_moon.py       MoonMission          (was ToMoonEnv, v0 and v1)
    to_mars.py       MarsMission          (was ToMarsEnv)
    landing.py       StartStates, LandingFromOrbit                 NEW (MIT-898)
  data/
    moon_v0_starts.npz  moon_v1_starts.npz  mars_v0_starts.npz     NEW (MIT-898)
```

These are deleted: `orbital_gym/two_stage_env.py` (MIT-897) and
`orbital_gym/rl/moon_landing.py` (MIT-898).

#### Package `orbital-gym-baselines` (import name `orbital_gym_baselines`)

```
orbital_gym_baselines/
  __init__.py
  autopilots/        __init__, base, orbit, moon, mars, lambert  (from orbital_gym/autopilots/)
  rl/
    wrappers.py      training aids and reference_recipe(env)    (MIT-899, decision 0012)
    trainer.py       (from orbital_gym/rl/trainer.py)
  starts.py          start-state generator: flies the pilots and writes data/*.npz (MIT-898)
  benchmark.py       (from orbital_gym/benchmark.py)
```

`scripts/`, `tests/` and `tools/` stay at the repository root. They are not
shipped in either wheel, and scripts may import both packages.

### 3. FlightState

`orbital_gym/state.py`. It imports nothing from the package.

```python
@dataclass(frozen=True)
class FlightState:
    # clock
    time: float               # s of simulated time since launch
    step: int                 # env steps taken (the restored count in a practice episode)
    # vehicle, in the simulation frame (launch-planet centred, non-rotating;
    # in ToMars the frame moves with the planet on its rails)
    x: float
    y: float
    vx: float
    vy: float
    theta: float              # thrust axis, world angle (rad)
    throttle: float           # throttle delivered on the last substep, 0..1
    stage: int                # index into rocket.stages
    fuel: float               # kg left in the current stage
    mass: float               # kg
    dv_used: float            # m/s, ideal, delivered so far
    dv_remaining: float       # m/s, ideal, left (Simulation.delta_v_remaining)
    a_max: float              # m/s^2, thrust acceleration at full throttle now
    hover_throttle: float     # throttle that cancels local gravity (hover_control's a[0] = 0)
    # where it is
    altitude: float           # above the launch planet's surface
    periapsis: float          # planet-centric elements: periapsis altitude,
    apoapsis: float           #   apoapsis altitude (inf when open),
    energy: float             #   specific energy,
    eccentricity: float       #   eccentricity
    soi: str                  # "planet" or the CelestialBody.name of the sphere it is in ("moon", "mars", "sun")
    # contact (v1 landing legs, decision 0010); False / 0.0 without them
    contact: bool
    hold: float               # s held on the legs
    # visual only
    debris: tuple[float, float, float] | None   # jettisoned stage (x, y, theta)
    # mission
    site_angle: float | None  # landing site on the target body (body frame, rad); None without a site
    termination: str | None   # same value as info["termination"]
```

Where the fields come from. Each one replaces a private read that exists
today:

- `x y vx vy theta stage fuel mass time step dv_used throttle debris termination`
  replace `_rx _ry _vx _vy _theta _stage _fuel _mass _time _steps _dv_used
  _throttle_actual _debris _terminal` (renderer, pilots, `rl/landing.py`).
- `dv_remaining a_max hover_throttle` replace `delta_v_remaining()`,
  `rocket.stages[env._stage].thrust / env._mass` (pilot `_accel_now`,
  `Guidance.from_env`) and `hover_throttle()` (`throttle_action`).
- `altitude periapsis apoapsis energy eccentricity` replace `_altitude()` and
  `_orbit_elements()` in the renderer's camera. They are always planet-centric.
  The elements that switch with the sphere of influence stay in `info`, where
  the pilots already read them.
- `soi` replaces the renderer's private `_soi()` lookup and Mars's `soi()`.
- `contact hold` replace `_contact` and `_hold`. MIT-183 uses them to draw the legs.
- `site_angle` replaces `_site_angle` (moon pilot, renderer).

When it is computed: eagerly, once, at the end of `OrbitalEnv.reset()` and
`OrbitalEnv.step()`, before the observation and info are built. It is also
recomputed after anything that moves the vehicle outside a step:
`Simulation.place`, and a practice start placement. It is exposed as
`env.state` (reach it through wrappers with `env.unwrapped.state`).
`Simulation.flight_state(site_angle=..., termination=...)` builds it. The
observation and info builders may read values from it only where the number
is identical to what they compute today.

These are deliberately not in it: the trail (it grows every step; it is
`OrbitalEnv.trail`), SOI-relative elements (they are in `info`), static
configuration (planet, rocket, bodies; on `env.sim`) and mission bookkeeping
(on `env.mission`).

### 4. Simulation, OrbitalEnv, Renderer

#### 4.1 `Simulation` (`orbital_gym/simulation.py`)

```python
@dataclass
class VehicleState:               # everything a start state must restore
    x: float; y: float; vx: float; vy: float
    theta: float
    stage: int; fuel: float; mass: float
    throttle: float = 0.0         # delivered, last substep
    dv_used: float = 0.0
    airborne: bool = False
    contact: bool = False         # on the legs
    contact_phi: float = 0.0      # contact bearing in the body frame
    hold: float = 0.0             # s on the legs with the engine off

@dataclass
class Debris:                     # replaces the _debris dict, same keys
    x: float; y: float; vx: float; vy: float
    theta: float; spin: float; age: float; cd_area: float; mass: float

@dataclass(frozen=True)
class StepSummary:                # what one env step did, for Mission.step
    alt_before: float
    alt_after: float
    space_time: float             # s above space_altitude during the step
    turn: float                   # turn effort 0..1 the turn penalty charges

class Simulation:
    def __init__(self, planet: Planet, rocket: Rocket, *,
                 bodies: Sequence[CelestialBody] = (),
                 frame: CircularRails | None = None,   # the launch planet's own rails (ToMars)
                 planet_soi: float = math.inf,
                 touchdown: TouchdownRules | None = None,
                 auto_stage: bool = True, step_duration: float = 1.0,
                 physics_dt: float = 0.1, crash_speed: float = 5.0) -> None
    # configuration (public attributes)
    planet, rocket, bodies: list[CelestialBody], frame, planet_soi,
    touchdown,      # writable: the rule curriculum loosens it (set_rule_slack)
    auto_stage, step_duration, physics_dt, crash_speed
    # state (public attributes, written only by Simulation methods)
    vehicle: VehicleState
    debris: Debris | None
    time: float
    steps: int
    event: str | None             # "crashed" | "landed": physics ended the step
    touchdown_limit: str | None   # which v1 limit a contact broke
    # driving it
    def reset(self) -> None                          # vehicle on the pad, clock 0, debris/event cleared
    def step(self, throttle: float, *, attitude: float | None = None,
             turn: float = 0.0, stage: bool = False) -> StepSummary
    def place(self, x: float, y: float, vx: float, vy: float,
              theta: float | None = None) -> None    # was _teleport (tests)
    def restore(self, vehicle: VehicleState, time: float, steps: int) -> None   # practice starts
    def flight_state(self, *, site_angle: float | None, termination: str | None) -> FlightState
    # derived quantities (were private env methods)
    def altitude(self) -> float
    def elements(self) -> tuple[float, float, float, float]        # planet-centric
    def local_frame(self) -> tuple[float, float, float, float]     # ux, uy, tx, ty
    def pitch(self) -> float
    def soi_body(self) -> CelestialBody | None                     # None = the launch planet
    def is_escaping(self) -> bool
    def propellant_left(self) -> float
    def hover_throttle(self) -> float
    def delta_v_remaining(self) -> float
    def total_delta_v(self) -> float
```

`step()` does one env step. It contains exactly today's `step()` from the
stage command to the end of the substep loop, plus `_substep`, `_next_stage`
and the debris integration:

- `stage=True` fires `_next_stage` first (manual staging).
- With `attitude` set, each substep slews toward that set-point at the rate
  limit. Otherwise the turn rate is `turn * rocket.max_turn_rate`, where
  `turn` is today's clipped `turn_cmd`.
- `StepSummary.turn` is `min(1, |wrap(theta - theta_before)| / max(1e-9,
  max_rate * step_duration))` in attitude mode and `abs(turn)` in rate mode.
  Section 5.1 shows how the Mission uses it.
- The substep loop breaks on `event`. Then `steps += 1`.
- With `touchdown` set and `event is None and vehicle.contact`, the hold clock
  advances by `step_duration` (or resets when the engine is on). This is
  `_legs_step` minus the landing decision, which stays in the mission.

How the hooks become Simulation behaviour:

| Today | In the Simulation |
|---|---|
| `_extra_acceleration` (moon gravity; Mars sun + target gravity + target drag) | `extra_acceleration(x, y, vx, vy)`: the sum of `body.gravity` over `bodies` in list order, then the sum of `body.drag`. An airless body returns exactly `(0.0, 0.0)`. `_gravity_mag` uses it too, as today, so Mars's hover throttle keeps the drag term. |
| `ToMoonEnv._substep` + `_legs_contact` + `_settle` | Inside `_substep` when `touchdown` is set. The legs act on the one non-star body in `bodies`; the constructor raises `ValueError` if `touchdown` is given and there is not exactly one. |
| `_is_escaping` (base, moon and Mars overrides) | `is_escaping()`: False while `soi_body()` is a non-star body; otherwise energy >= 0 relative to the star body if there is one (`star.elements(...)` is bit-identical to `_helio_elements`, because the star's position is `-frame.position`), else relative to the planet. |
| `ToMars.soi()`, the renderer's `_soi()` | `soi_body()`: the smallest-SOI non-star body the rocket is inside; else the star once `hypot(x, y) > planet_soi`; else None. |
| `_teleport` | `place()` |

#### 4.2 `OrbitalEnv` (`orbital_gym/env.py`)

```python
class OrbitalEnv(gym.Env[np.ndarray, np.ndarray]):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}
    HOVER_K: ClassVar[float] = 3.0
    def __init__(self, sim: Simulation, mission: Mission, *,
                 attitude_control: bool = True, hover_control: bool = False,
                 render_mode: str | None = None,
                 start: LandingFromOrbit | None = None) -> None   # `start` arrives in MIT-899
    sim: Simulation
    mission: Mission
    attitude_control: bool
    hover_control: bool
    state: FlightState
    trail: list[tuple[float, float]]    # was _trail; same trimming (6000 -> drop 2000)
    termination: str | None
    episode_return: float
    def reset(self, *, seed=None, options=None) -> tuple[np.ndarray, dict[str, Any]]
    def step(self, action) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]
    def render(self) -> np.ndarray | None
    def close(self) -> None
    @property
    def renderer(self) -> Renderer | None
```

- `action_space` is built from `attitude_control` and `sim.auto_stage`.
  `observation_space` is `Box(-20, 20, (mission.observation_size(sim),))`.
- `step()` runs:
  1. Decode the action as today: throttle with the hover map and the -0.98
     dead zone, using `sim.hover_throttle()`; the attitude set-point from
     `sim.local_frame()`; the stage channel.
  2. `summary = sim.step(...)`, then append to `trail`.
  3. `reward, termination = mission.step(sim, summary)`.
  4. Truncate when `sim.steps >= mission.max_episode_steps`, giving
     `"time_limit"`.
  5. Add to `episode_return`, then build `state`, `obs`, `info`, then render
     in human mode.
- `info` is `mission.info(sim)` plus three keys the env owns:
  `episode_return`, `termination` and
  `success = mission.is_success(termination, info["orbit"])`.
- `__init__` calls `reset()`, as today, so `env.state` exists from construction.

#### 4.3 Renderer

`Renderer(sim: Simulation, render_mode: str, fps: int)` and
`draw(state: FlightState, info: dict[str, Any], trail: Sequence[tuple[float, float]])`.

- It reads static configuration from `sim`: `planet`, `rocket.stages`,
  `bodies`, `planet_soi`, and `frame`. The system orbit circles are
  `frame.radius` plus `body.rails.radius` for bodies that have both `rails`
  and `frame`; this replaces the `system_orbit_radii` attribute.
- It reads everything dynamic from `state`, the HUD from `info` (no more
  `env._info()` at draw time), and the trail from `trail`.
- `rendering` imports `state`, `simulation` (for types), `bodies` and
  `presets`. It never imports `env`, `missions` or `registry`.

### 5. Missions

#### 5.1 The interface (`orbital_gym/missions/base.py`)

```python
class Mission:
    SUCCESS: ClassVar[tuple[str, ...]]          # terminations that count as info["success"]
    OBS_SIZE: ClassVar[int]
    site_angle: float | None = None             # SiteMission sets it
    def __init__(self, *, max_episode_steps: int, climb_reward: float = 100.0,
                 space_rate: float = 1.0, orbit_rate: float = 1.0,
                 orbit_ecc_scale: float = 0.25, turn_penalty: float = 0.01,
                 crash_penalty: float = 100.0) -> None
    def observation_size(self, sim: Simulation) -> int            # OBS_SIZE (+2 for the moon on legs)
    def reset(self, sim: Simulation, options: dict[str, Any] | None) -> None
    def step(self, sim: Simulation, s: StepSummary) -> tuple[float, str | None]
    def observation(self, sim: Simulation) -> np.ndarray          # the 9-value launch panel
    def info(self, sim: Simulation) -> dict[str, Any]             # base keys + SOI switch
    def is_success(self, termination: str | None, orbit: bool) -> bool
    # shared pieces for subclasses
    def climb_term(self, s: StepSummary) -> float                 # was _climb_term
    def ascent_reward(self, sim: Simulation, s: StepSummary) -> float   # was the base _step_reward
    def _progress(self, sim: Simulation, s: StepSummary,
                  termination: str | None) -> tuple[float, str | None]  # each mission implements this
```

`Mission.step` is the base `step()` tail, kept in today's floating-point
order:

```python
reward, termination = self._progress(sim, s, sim.event)
reward -= self.turn_penalty * s.turn * sim.step_duration
if termination == "crashed":
    reward -= self.crash_penalty
if (termination is None and s.alt_after > sim.planet.space_altitude
        and sim.propellant_left() <= 0.0 and sim.is_escaping()):
    termination = "escaped"
return reward, termination
```

`OrbitMission.step` calls `super().step` and then pays the
`terminate_on_orbit` bonus, which sets `"orbit"`. That is today's `elif`
branch. It cannot collide with the escape check, because escaping needs
energy >= 0 and the orbit bonus needs energy < 0.

`Mission.info` builds today's base keys (`time`, `altitude`, …, `orbit`).
When `sim.soi_body()` is not None it switches `periapsis`, `apoapsis`,
`eccentricity`, `energy`, `circularity` and `orbit` to that body, with the
formulas ToMoon and ToMars use today, and sets `info["soi"]`. The two
planet-only missions gain `info["soi"] = "planet"`. That is an addition, which
decision 0006 allows.

How today's hooks map onto the Mission:

| Today | Now |
|---|---|
| `_step_reward` | `Mission._progress` (mission shaping and mission terminations) |
| the base `step()` tail: turn penalty, crash penalty, escape, orbit bonus | `Mission.step`, plus the `OrbitMission.step` override |
| `_obs` with `super()._obs()` | `observation(sim)` with `super().observation(sim)` |
| `_info` with `super()._info()` | `info(sim)` with `super().info(sim)` |
| `SUCCESS`, `_success` | `SUCCESS`, `is_success` |
| `OBS_SIZE`, ToMoon's `+2` | `OBS_SIZE`, `observation_size(sim)` |
| `reset()` overrides (phase state, `site_angle`, `target_phase0` options) | `reset(sim, options)` |
| `set_site_angle(a)` | `mission.site_angle = a` |
| `site_distance()` | `SiteMission.site_distance(sim)` |

#### 5.2 Phases and irreversible switches

Three missions hold an orbit before their second phase. That shared code
(written three times today) becomes one helper in `missions/base.py`:

```python
class OrbitHold:
    def __init__(self, required_angle: float, reward: float, ecc_scale: float) -> None
    swept: float; done: bool; last_angle: float
    def reset(self) -> None                       # swept 0, done False, last_angle pi/2
    def sweep(self, x: float, y: float) -> float  # d_ang since last call; updates last_angle
    def pay(self, sim: Simulation, alt_after: float, d_ang: float) -> float
        # in a stable orbit: adds circularity-weighted sweep, returns the reward, sets done
    def complete(self, x: float, y: float) -> None  # swept = required, done = True, last_angle = atan2(y, x)
    @property
    def progress(self) -> float                   # min(1, swept / required)
```

The caller passes `required_angle` because the missions differ:
OrbitAndReturn uses `fraction * 2pi`, and the site missions use
`max(1e-6, fraction * 2pi)`.

The phase is the `done` flag. It is published under today's names:
`info["returning"]` (ReturnMission) and `info["transfer"]` (site missions).
No generic phase enum exists, because nothing would read it.

The work done when the switch fires lives in one method, which the practice
start reuses:

- `ReturnMission`: on switch it records the pad distance.
- `SiteMission.start_transfer(sim)`: `hold.complete(...)` and records the
  site distance.

#### 5.3 Mission classes

- **`OrbitMission(Mission)`** (`to_orbit.py`): `SUCCESS = ("orbit",)`,
  `OBS_SIZE = 9`, plus `terminate_on_orbit`. `_progress` is `ascent_reward`.
- **`ReturnMission(Mission)`** (`orbit_and_return.py`): `OrbitHold` +
  potential-based pad descent + landing bonus. It maps the Simulation's
  `"landed"` to `"landed_on_pad"`. Phase 1 pays `climb_term` only, as today.
  Its info keys are `pad_*`, `orbit_progress` and `returning`.
- **`SiteMission(Mission)`** (`base.py`): the shared part of the moon and
  Mars missions: fly to a site on `target_body` and land.
  - Knobs: `target_body`, `site_angle`, `orbit_fraction`, `hold_reward`,
    `transfer_reward`, `site_bonus`, `land_bonus`, `site_radius`,
    `landing_speed`.
  - `_progress` does, in today's order: a crash on contact with any star
    body; the target contact (v0 one-shot speed rule when `sim.touchdown` is
    None, otherwise the v1 hold decision); `hold.sweep`; phase 1 =
    `ascent_reward + hold.pay`; phase 2 = potential progress to the site.
  - Termination names come from `target_body.name`: `landed_{name}_site`
    and `landed_{name}`.
  - It provides `landing_panel(sim) -> list[float]` (the 15 lander
    instruments ToMoon and ToMars both append today, same order),
    `legs_panel(sim) -> list[float]`, `site_distance(sim)`,
    `start_transfer(sim)`, and the `{name}_*` site, impact and SOI info keys
    the two missions share.
- **`MoonMission(SiteMission)`** (`to_moon.py`): `OBS_SIZE = 30`. It
  overrides `observation` (moon bearing, distance, site bearing, progress,
  `landing_panel`, then `legs_panel` under v1) and `info`. It adds
  `moon_bearing`, `moon_site_bearing`, and the v1 keys `contact`,
  `hold_progress` and `touchdown_limit`.
- **`MarsMission(SiteMission)`** (`to_mars.py`): `OBS_SIZE = 43`. It
  overrides `observation` (the heliocentric panel, `landing_panel`, the SOI
  one-hot, dynamic pressure, clipped as today) and `info` (`mars_altitude`,
  `planet_soi`, `sun_distance`, `lead_angle`).
  - On the `target_phase0` reset option it rebuilds the star system and
    assigns `sim.bodies`. That is the only place a mission writes Simulation
    configuration.
  - `mars_system(planet, system, target_phase0) -> tuple[list[CelestialBody], CircularRails, float]`
    (bodies, frame, planet_soi) is the module-level builder. The factory and
    that reset both use it.

Every info key and its value stays as it is today; pilots and the benchmark
read them. The keys SiteMission generates from the body name (`{name}_x`,
`_y`, `_radius`, `_distance`, `_site_x`, `_site_y`, `_site_distance`,
`_rel_speed`, `_soi`, `_impact`, `_impact_miss`, plus `site_angle`,
`orbit_progress` and `transfer`) are exactly the keys ToMoon and ToMars
already share. MIT-897 adds a test that pins each id's key set, which is
today's set plus `soi` for the two planet-only missions.

#### 5.4 How ToMoon-v1's TouchdownRules plug in

There is one source of truth: the factory passes `touchdown` to
`Simulation(touchdown=...)`.

- Physics (contact limits per substep, settling on the legs, lift-off, the
  hold clock) is in the Simulation.
- Rules (paying `site_bonus` or `land_bonus` when
  `vehicle.hold >= touchdown.hold_seconds`; the two observation channels;
  the three info keys) are in `SiteMission` and `MoonMission`. They read
  `sim.touchdown`.
- The rule curriculum (`set_rule_slack`) assigns `sim.touchdown = replace(...)`.
- Mars gets v1 rules later by passing the same knob, as decision 0010
  anticipates. Its observation then needs `legs_panel`, which is a new id
  under decision 0006.

#### 5.5 LandingFromOrbit: a start-state distribution, not a Mission

> **Status (MIT-986): done, with these differences from the sketch below.** The module
> is `orbital_gym/starts.py` (not `missions/landing.py`: the missions may not import
> the registry or the env, and the practice factories need both). `StartStates` keeps
> today's npz schema (the shipped files are unchanged, so the goldens are too);
> `StartStates.load("moon_v0")` reads `moon_v0_starts.npz`. `LandingFromOrbit` has the
> constructor above and the env's hooks `begin(env, seed, options, handover)`, `tick`,
> `time_left` and `info` (the `orbital_gym.env.Start` protocol) instead of
> `place(sim, mission)`: it restores through `env` because a start state includes the
> env's episode fields. `OrbitalEnv(sim, mission, start=...)` appends the window
> channel to the observation, ends the episode as `"window_limit"` and adds the
> practice info keys; `to_moon` and `to_mars` take `start=`. The ids are the
> `moon_landing_from_orbit`, `moon_landing_from_orbit_v1` and
> `mars_landing_from_orbit` factories; `LandingEnv` and `LandingTask` are deleted.
> `reset(options={"handover": True})` keeps the flight (skips the env's own reset) and
> starts the window there. The RNG draw order is unchanged: the start owns one
> generator, seeded by the constructor's `seed` and `reset(seed=...)`, and the env's
> construction reset does not place. Verified bit-exact against master over every id,
> knob set and seed in `tests/golden`, the PPO reference rows and eval-8.

`orbital_gym/missions/landing.py`:

```python
class StartStates:                     # one shipped data file, loaded without pickle
    @classmethod
    def load(cls, name: str) -> StartStates   # "moon_v0" | "moon_v1" | "mars_v0", from orbital_gym/data
    vehicles: list[VehicleState]; time: np.ndarray; steps: np.ndarray
    site: np.ndarray; ttl: np.ndarray; mode: np.ndarray; touch: np.ndarray
    act: np.ndarray                    # expert env-frame action (baselines' BC and benchmark use it)
    orbit_entry: int                   # row of the parking-orbit entry state
    prefix_actions: np.ndarray; prefix_return: float; descent_len: int; max_ttl: int
    meta: dict[str, str]               # schema_version, env_id, generator_commit
    def by_ttl(self) -> tuple[dict[int, list[int]], np.ndarray]

class LandingFromOrbit:
    def __init__(self, starts: StartStates, *, level: float = 1.0, site_noise: float = 1.0,
                 state_noise: float = 1.0, nominal: bool = False, window: int,
                 window_slack: int = 400, cap_mult: float = 1.0,
                 site_sigma_max: float, seed: int | None = None) -> None
    def set_level(self, level: float) -> None
    def place(self, sim: Simulation, mission: SiteMission) -> None
        # sample (today's _ttl_cap/_sample_entry, same RNG call order), sim.restore(...),
        # noise (_perturb), mission.site_angle = site, mission.start_transfer(sim)
    start_ttl: int; cap: int           # this episode's window
```

The file format is `.npz`, read with `np.load(..., allow_pickle=False)`. It
holds one column per `VehicleState` field plus `time`, `steps`, `site`,
`ttl`, `mode`, `touch` and `act`, the prefix arrays and scalars, and the
metadata strings. It ships as package data. The three files together must
stay under 5 MB.

The env package only loads these files. `orbital_gym_baselines/starts.py`
generates them (it flies the pilots) and `scripts/make_start_states.py` runs
that generator. A start never needs the hidden phase fields
(`_orbit_angle`, `_last_ang`, `_last_site_d`): `start_transfer` sets them to
the values today's `_place` writes.

After MIT-899, a practice id is
`OrbitalEnv(sim, mission, start=LandingFromOrbit(...))`. `reset` calls
`start.place` after `sim.reset()` and `mission.reset()`, and `step` truncates
with `"window_limit"` after `start.cap` steps. Decision 0012 decides what the
native observation and reward of a practice id are.

### 6. Registered ids become configuration factories

`orbital_gym/registry.py` holds one plain function per id. Each one has
exactly today's constructor signature and defaults, splits the knobs into a
`Simulation` and a `Mission`, and returns an `OrbitalEnv`:

```python
def to_moon(planet: str | Planet = "easy", moon: str | Moon | None = None,
            rocket: str | Rocket | None = None, auto_stage: bool = True,
            step_duration: float = 1.0, physics_dt: float = 0.1,
            max_episode_steps: int = 7000, ...,  # every ToMoonEnv knob, same defaults
            moon_site_bonus: float = 500.0, ..., touchdown: TouchdownRules | None = None,
            attitude_control: bool = True, hover_control: bool = False,
            render_mode: str | None = None) -> OrbitalEnv:
    planet_p = PLANETS[planet] if isinstance(planet, str) else planet
    ...                                   # preset resolution exactly as ToMoonEnv.__init__
    body = CelestialBody.from_preset("moon", "moon", moon_p, planet_p.mu)
    sim = Simulation(planet_p, rocket_p, bodies=[body], touchdown=touchdown,
                     auto_stage=auto_stage, step_duration=step_duration,
                     physics_dt=physics_dt, crash_speed=crash_speed)
    mission = MoonMission(body, max_episode_steps=max_episode_steps, ...)
    return OrbitalEnv(sim, mission, attitude_control=attitude_control,
                      hover_control=hover_control, render_mode=render_mode)
```

The factories are `two_stage_to_orbit`, `orbit_and_return`, `to_moon` and
`to_mars`. The practice factories come in MIT-899: `moon_landing_from_orbit`,
`moon_landing_from_orbit_v1` and `mars_landing_from_orbit`.

Registration changes only the entry point:
`register(id="ToMoon-v0", entry_point="orbital_gym.registry:to_moon", max_episode_steps=None)`.
Gymnasium 1.4 accepts any callable entry point, and a factory function
reports no `metadata`, so `render_mode` passes through unchanged.
`ToMoon-v1` keeps `kwargs={"touchdown": TouchdownRules()}`.

So every id and every kwarg works as before. Versioning stays as in decision
0006: a new rule set is a new id whose factory, or whose registered kwargs,
reproduce it. The old id's factory path does not change. Namespaced ids
(MIT-901) change only the `register()` calls in this module.

Public exports from `orbital_gym`: `OrbitalEnv`, `Simulation`,
`VehicleState`, `FlightState`, `Mission`, `OrbitMission`, `ReturnMission`,
`MoonMission`, `MarsMission`, `LandingFromOrbit`, `TouchdownRules`, the
presets (as today). The factories are
imported from `orbital_gym.registry`.

### 7. Backward compatibility

- **No deprecated aliases (owner decision, 2026-12-20).** `TwoStageToOrbitEnv`,
  `OrbitAndReturnEnv`, `ToMoonEnv` and `ToMarsEnv` are deleted outright in
  MIT-897, not aliased: the package was never published, so nothing outside
  the repository can depend on them. Every in-repo caller moved in the same
  PR (scripts, tests, pilots, the practice envs, the benchmark, the README).
  Construction goes through the factories in `orbital_gym.registry`
  (`two_stage_to_orbit`, `orbit_and_return`, `to_moon`, `to_mars`) or
  `OrbitalEnv(Simulation(...), <Mission>(...))`. `isinstance` against the old
  names and the old helper methods (`set_site_angle`, `_moon_world`,
  `rocket_helio`, …) are gone; `orbital_gym.missions.<module>.<OldName>`
  paths are not kept.
- **Deleted:** `orbital_gym/two_stage_env.py` (MIT-897) and
  `orbital_gym/rl/moon_landing.py`, the pickle shim (MIT-898). The `cache/`
  pickles stop being read.
- **README.** The section on constructing the env directly shows the
  factories (same knobs) and a direct `OrbitalEnv(Simulation(...), OrbitMission(...))`.

### 8. The env/baselines boundary

The rule: nothing under `orbital_gym` imports `orbital_gym_baselines`, or
(before the split) `orbital_gym.autopilots`, `orbital_gym.rl` or
`orbital_gym.benchmark`. Solvers read the environment only through `env.state`,
`info`, and public configuration (`env.sim.*`, `env.mission.*`, `OrbitalEnv.HOVER_K`,
`env.attitude_control`, `env.hover_control`).

Three mechanisms enforce it:

1. **ruff `SLF001`** (private member access). It is enabled in MIT-895 and
   flags `obj._x` for any `obj` other than `self`, `cls` or `super()`.
   Today's missions already pass; the renderer, the pilots and `guidance.py`
   must pass from MIT-895 on.
   - `tests/**` is exempt permanently: unit tests may inspect the unit they
     test.
   - Temporary entries (this decision authorises them under decision 0002):
     `orbital_gym/rl/landing.py`, `orbital_gym/rl/trainer.py` and
     `scripts/fly_moon_policy.py`, removed by MIT-899;
     `scripts/autopilot_demo.py`, removed by MIT-897. These are the only
     additions to the baseline lists in this plan.
2. **import-linter contracts**, as they stand after MIT-900 (MIT-895 to
   MIT-899 keep the current contracts and add the new modules to them):
   - `presets`, `kinematics` and `touchdown` import nothing from the package.
   - `bodies` and `guidance` import only `presets`, `kinematics`, `bodies`.
   - `state` imports nothing from the package.
   - `simulation` imports only `presets`, `kinematics`, `bodies`,
     `touchdown`, `state`.
   - `missions` does not import `env`, `registry` or `rendering`.
   - `env` does not import `registry`. It imports `rendering` lazily inside
     `render()`, the Gymnasium convention.
   - `rendering` does not import `missions`, `env` or `registry`.
   - `orbital_gym` does not import `orbital_gym_baselines`, `scripts`,
     `tests` or `tools`.
   - `orbital_gym_baselines.autopilots` does not import
     `orbital_gym_baselines.rl`, `.starts` or `.benchmark`.
   - Neither package imports `scripts`, `tests` or `tools`.
3. **Runtime tests.** MIT-898 makes every practice id with
   `orbital_gym.autopilots` import-blocked. MIT-900 installs only the
   `orbital-gym` wheel in a clean virtualenv and runs every id with
   `gym.make` for 10 steps.

The workspace layout (MIT-900) is
`packages/orbital-gym/src/orbital_gym/` and
`packages/orbital-gym-baselines/src/orbital_gym_baselines/`, with a uv
workspace root `pyproject.toml`. `tools/check_layout.py` allows `packages/`.

### 9. The parity rule

`tests/test_parity.py` (MIT-893) must pass unchanged, with its tolerances
unchanged, after every commit of MIT-895, MIT-896, MIT-897, MIT-898, MIT-900,
MIT-901 and MIT-902.

- Implementers keep today's floating-point evaluation order, so in practice
  the numbers are bit-identical. Where this record says "in today's order",
  it means it.
- A parity failure is a bug in the refactor; goldens are never regenerated
  to make it pass.
- The one deliberate exception is MIT-899. It regenerates the practice-id
  goldens with `tools/update_goldens.py` and pastes the old/new diff into
  decision 0012. The mission ids' goldens stay untouched there too.
- `tests/test_pilot_fingerprints.py` follows the same rule: pilot flights
  are pinned exactly.

### 10. Sequencing

| Ticket | Its slice of this decision |
|---|---|
| MIT-893 (prerequisite) | The parity gate. |
| **MIT-895** FlightState | Adds `state.py`. The current base env builds `self.state` at the end of `reset()`, `step()` and `_teleport()` (with class defaults `bodies = []`, `planet_soi = inf`, `_site_angle = None`, `_contact = False`, `_hold = 0.0` so one builder serves every mission; `soi` uses the 4.1 rule). `LandingEnv._place` refreshes `u.state`. The renderer and every pilot read `env.state` instead of private fields; `Renderer.draw(state, info)` takes the info the env returns; `env._trail` becomes `env.trail`. `Guidance.from_env` becomes `Guidance.from_state(body, state, site_angle)`. Enables `SLF001` (section 8). Static public attributes (`env.planet`, `env.rocket`, `env.bodies`, `env.target_body`, Mars's `star`, `target`, `home_rails`, …) stay readable until MIT-897. |
| **MIT-896** Simulation | Adds `simulation.py` (Simulation, VehicleState, Debris, StepSummary) with every row of the 4.1 hook table. `TwoStageToOrbitEnv` holds a `Simulation` and keeps only its reward, observation and info. ToMoon and ToMars keep their hooks for one more ticket, delegating gravity, legs and escape to `self.sim`. `simulation.py` passes mypy strict and C901 from the start; the `to_orbit.py` baseline entries are deleted. |
| **MIT-897** Missions + OrbitalEnv | Adds `missions/base.py`, the four mission classes, `env.py` and `registry.py`. Registrations move to factories; no aliases (section 7); `two_stage_env.py` deleted. `Renderer(sim, mode, fps)` and `draw(state, info, trail)`. Pilots, benchmark and scripts move to `env.sim.*` and `env.mission.*`; the `scripts/autopilot_demo.py` SLF001 entry is removed. Tests use `sim.place` and `env.state`. Baseline entries for the four mission modules deleted. README section updated. AGENTS.md architecture paragraph, OO rule and the stale ToMars gotcha updated to this decision. `tests/test_smoke.py` builds one env through `OrbitalEnv(Simulation(...), OrbitMission(...))`. |
| **MIT-898** practice data | Adds `missions/landing.py` (`StartStates`, `LandingFromOrbit`) and `data/*.npz`. The generator goes to `orbital_gym/rl/starts.py` (it moves to baselines in MIT-900) with `scripts/make_start_states.py`. The recipe env (`LandingEnv`, `FromOrbit` and the three id classes, `RewardConfig`, `REFERENCE_*`, `LandingTask` without `make_pilot`) moves from `rl/landing.py` to `missions/landing.py` unchanged in behaviour, using `LandingFromOrbit` for placement (decision 0007 covers its baseline entry). `rl/moon_landing.py` deleted. Adds the import-blocked test. |
| **MIT-899** training aids | Decision 0012. Practice ids become `OrbitalEnv(..., start=LandingFromOrbit(...))` factories in `registry.py`. The recipe (shaped reward, guidance channels, lander action frame, `reference_recipe`) moves to `orbital_gym/rl/wrappers.py`. The trainer and `fly_moon_policy.py` use it. Remaining SLF001 entries removed. Practice goldens regenerated deliberately. |
| **MIT-900** two packages | `git mv` into the section 8 layout. `autopilots/`, `rl/`, `benchmark.py` and the generator go to `orbital_gym_baselines`. Final contracts; clean-venv smoke; `make check` covers both packages. |
| **MIT-901** PyPI rebase | Packaging metadata for both packages and namespaced ids in `registry.py`. Nothing published. |
| **MIT-902** typing | Burns down every remaining baseline entry: rendering, autopilots, scripts, tests. |

### 11. Alternatives considered

- **Keep inheritance and just rename** (`OrbitalEnv` base, missions
  override hooks). This is the smallest diff, but it keeps physics and rules
  in one object, which is the reason the renderer and pilots reach into
  privates. It also cannot express "the same mission on another world" or a
  practice start without subclassing again. Rejected.
- **Mission holds the Simulation** (`OrbitalEnv(MoonMission(Simulation(...)))`).
  It saves one constructor argument but hides the Simulation's lifetime
  inside the mission and makes the env a pass-through. Passing `sim` into
  each Mission method keeps the mission free of state about the world.
  Rejected.
- **Hook objects** (`Force`, `ContactModel` and `EscapeRule` interfaces on
  the Simulation). Each would have one or two implementations, and the
  existing `CelestialBody` list already expresses every force in use.
  Rejected (no interfaces with one implementation).
- **A lazy `env.state` property.** It saves work when nothing reads it, but
  a lazy value can go stale after a teleport or a placement and is harder to
  reason about. An eager computation costs microseconds per step next to a
  ten-substep integration. Rejected.
- **Separate repositories** for envs and baselines. The owner decided on one
  repository (2026-12-19). The parity gate and the pilots' fingerprints need
  both sides at one commit. Rejected.
- **Separate `orbital_gym/sim/` subpackage.** The package is flat today
  (`bodies.py`, `guidance.py`). Two new modules do not justify a directory.
  Rejected.
- **Shipping the start states as pickles, or generating them on install.**
  Pickles are unsafe to load and break on any class move. Generating needs
  the solvers. Rejected in favour of `.npz` without pickle.

### 12. Owner may want to weigh in (choices made as defaults; all cheap to change before MIT-897 merges)

1. **Class names:** `OrbitalEnv`, `Simulation`, `FlightState`,
   `VehicleState`, `Mission`, `OrbitMission`, `ReturnMission`, `SiteMission`,
   `MoonMission`, `MarsMission`, `LandingFromOrbit`, `StartStates`.
2. **Factory and module names:** `orbital_gym.registry.to_moon` and friends,
   named after the ids in snake case; `env.py`, `state.py`, `simulation.py`.
3. **FlightState field names:** `x, y, vx, vy, theta`, against today's
   internal `rx, ry` and the guidance code's `rx, ry` arguments.
4. **Alias lifetime:** decided: no aliases (section 7).
5. **The `target_phase0` reset option of ToMars-v0:** kept, though nothing in
   the repo uses it. Dropping it would remove the one place a mission writes
   Simulation configuration.
6. **Scripts:** kept as repository-only command-line tools. Alternatively,
   ship console entry points (`orbital-gym-benchmark`, …) in the baselines
   wheel.
7. **Layout:** a `src/` layout inside each workspace package (uv's default
   for libraries; it stops tests from importing the working tree by
   accident).

## Consequences

- Every mission is a few hundred lines of rules and no physics. Adding a
  mission or a world is a new `Mission` subclass and a factory, with no
  hooks to override.
- The renderer and the pilots depend on one documented data class. The
  camera work (MIT-189), the vehicle art (MIT-183), the snapshot tool and a
  browser port (MIT-908) all build on `FlightState`.
- `SiteMission` gives Mars the moon's landing legs for the cost of a new id.
- The practice ids stop depending on the pilots and stop reading `cache/`.
- More objects to read than one class: four classes and a helper in place
  of an inheritance chain. Section 1 is the map.

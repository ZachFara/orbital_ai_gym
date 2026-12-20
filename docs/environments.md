# Environment reference

Every id is registered under the `orbital_gym/` namespace by `import orbital_gym`.
Numbers below were read off the running envs (`gym.make(id)`, one `reset`, one `step`).

| id | obs | action | episode limit | success (`info["success"]`) |
|---|---:|---:|---:|---|
| `orbital_gym/TwoStageToOrbit-v0` | 9 | 3 | 4000 steps | in a stable orbit (periapsis above the atmosphere) at the end, or the early `orbit` termination |
| `orbital_gym/OrbitAndReturn-v0` | 12 | 3 | 5000 | `landed_on_pad`: soft touchdown within 500 m of the pad |
| `orbital_gym/ToMoon-v0` | 30 | 3 | 7000 | `landed_moon_site`: soft touchdown within 8 km of the site |
| `orbital_gym/ToMoon-v1` | 32 | 3 | 7000 | the same, on legs (below) |
| `orbital_gym/ToMars-v0` | 43 | 3 | 18000 | `landed_mars_site`: soft touchdown within 20 km of the site |
| `orbital_gym/MoonLandingFromOrbit-v0` | 31 | 3 | 1800-step window | `landed_moon_site` |
| `orbital_gym/MoonLandingFromOrbit-v1` | 33 | 3 | 1800-step window | `landed_moon_site` (legs) |
| `orbital_gym/MarsLandingFromOrbit-v0` | 44 | 3 | 5200-step window | `landed_mars_site` |

One step is one second of flight (physics at 0.1 s substeps). Staging is automatic by default
(`auto_stage=True`); with `auto_stage=False` the action gains a fourth channel.

## Action

`Box(-1, 1, (3,), float32)`:

| index | meaning |
|---|---|
| 0 | throttle, mapped to 0..1. In the practice ids and with `hover_control=True` it is hover-relative: `throttle = hover * exp(3 a[0])`, so 0 is the throttle that cancels gravity and -0.98 or below is engine off |
| 1, 2 | desired thrust direction in the planet-local frame (radial, tangential). The rocket slews toward it at up to 15 deg/s; a near-zero vector holds the attitude |
| 3 | only with `auto_stage=False`: stage when > 0 |

`attitude_control=False` restores the legacy two-channel layout (throttle, turn rate).

## Observation

`Box(-20, 20, (n,), float32)`, normalized. The first nine channels are common:
altitude / atmosphere cutoff, radial and tangential velocity (both / the orbital
velocity just above the atmosphere), sin and cos of the pitch above the local horizon,
current-stage fuel fraction, stage index, mass fraction, episode-time fraction.

| env | appended |
|---|---|
| OrbitAndReturn | sin/cos of the bearing back to the pad, hold progress (the phase flag): 12 |
| ToMoon | sin/cos of the moon bearing, moon distance, sin/cos of the site bearing, hold progress, then a 15-channel lander panel (log and linear moon altitude, moon-relative sink rate and ground speed, attitude above the moon's horizon, site angle, delta-v fraction left, hover throttle, suicide-burn margin, time to surface, impact predictor and its miss angle): 30 |
| ToMoon-v1 | the same, plus on-the-legs and hold progress: 32 |
| ToMars | the base 9, heliocentric position, velocity and elements, target and site bearings, the target's lead angle (the departure window), the same landing panel, the sphere of influence as a one-hot, dynamic pressure in the target's atmosphere: 43 |
| practice ids | the mission's observation plus the fraction of the window left: 31, 33, 44 |

## Rewards

All rewards are the mission's own ("native", decision 0012); training aids live in
`orbital_gym_baselines.rl.wrappers` and leave the id untouched.

- **TwoStageToOrbit.** Climb: potential-based, sums to 100 for reaching the atmosphere
  cutoff and refunds on the way down. Above the cutoff: +1 per second. In a stable orbit
  (periapsis above the cutoff): up to +1 more per second, scaled by `max(0, 1 - ecc / 0.25)`.
  Turning costs 0.01 per second at full command. Crash: -100. Fuel is finite, so the only
  way to keep collecting the per-second terms is horizontal velocity: the gravity turn
  falls out of the reward.
- **OrbitAndReturn.** Phase 1: climb, then 100 paid per radian of stable orbit swept, summing
  to 100 when half a revolution is done (angle-based, deliberately not per-second, so
  loitering never beats coming home). Phase 2: potential-based progress toward the pad
  (100 for closing the full distance) plus up to 300 landing bonus, `300 exp(-downrange / 10 km)`.
  A full success is worth about 600.
- **ToMoon / ToMars.** The same climb and hold, then potential-based progress toward the
  landing site (400 for closing the distance, scaled by the target's orbit radius); the
  duration terms stop. Soft touchdown (under 25 m/s relative speed) pays +500 within the site
  radius, +250 anywhere else on the target. Crash: -100 (the star counts).
- **Practice ids.** The mission's reward from the start state on, so a practice return is the
  native return of the descent (about 560 for a good moon landing).

## Terminations

`info["termination"]` is `None` while the episode runs, then one of:

| value | meaning |
|---|---|
| `crashed` | ground contact too fast (over 5 m/s, or 25 m/s on a moon or Mars), or into the star |
| `escaped` | past escape velocity with an empty tank (no reward for leaving forever) |
| `orbit` | `terminate_on_orbit=True` on TwoStageToOrbit: periapsis cleared the atmosphere |
| `landed_on_pad` | OrbitAndReturn: soft touchdown within 500 m of the pad |
| `landed` | OrbitAndReturn: soft touchdown farther away (partial bonus) |
| `landed_moon_site`, `landed_moon` | ToMoon and its practice ids: soft touchdown on the site, anywhere else on the moon |
| `landed_mars_site`, `landed_mars` | ToMars and its practice id |
| `time_limit` | the episode limit; also `truncated=True` (a stable orbit at the limit still counts as success on TwoStageToOrbit) |
| `window_limit` | practice ids: the start-state window ran out (`truncated=True`) |

## v1 landing rules

`ToMoon-v1` and `MoonLandingFromOrbit-v1` give the lander legs (decision 0010). Contact must be under
5 m/s vertical, 3 m/s along the surface and 15 deg off the vertical, or the episode ends as `crashed` and
`info["touchdown_limit"]` is `vertical`, `horizontal` or `tilt`. After a good contact the landing counts
after 5 s on the surface with the engine effectively off (thrust under 10% of local weight); lighting the
engine restarts the hold. `info["contact"]` and `info["hold_progress"]` report it. v0 is unchanged.

## Info keys

Every env, every step:

| key | meaning |
|---|---|
| `success`, `termination`, `episode_return` | outcome and running native return |
| `altitude`, `vr`, `vt`, `speed`, `pitch_deg` | state about the launch planet |
| `apoapsis`, `periapsis`, `eccentricity`, `energy`, `orbit`, `circularity` | the osculating orbit (in a sphere of influence, relative to that body); `orbit` is true when periapsis clears the atmosphere |
| `in_space`, `dynamic_pressure`, `soi` | above the cutoff, aerodynamic load, which sphere of influence you are in |
| `stage`, `fuel`, `mass`, `dv_used`, `dv_remaining`, `time` | vehicle bookkeeping |

Extras by env:

- OrbitAndReturn: `pad_bearing`, `pad_distance`, `pad_downrange`, `orbit_progress`, `returning`.
- ToMoon: `moon_x/y`, `moon_radius`, `moon_distance`, `moon_rel_speed`, `moon_soi`, `moon_bearing`,
  `moon_site_x/y`, `moon_site_distance`, `moon_site_bearing`, `moon_impact`, `moon_impact_miss`,
  `site_angle`, `orbit_progress`, `transfer`. v1 adds `contact`, `hold_progress`, `touchdown_limit`.
- ToMars: the same with a `mars_` prefix, plus `lead_angle`, `mars_altitude`, `sun_distance`, `planet_soi`.
- Practice ids: all of the mission's keys plus `native_return`, `level`, `start_ttl`, `on_site`, `soft`,
  `site_distance`, `miss_km`, `rel_speed` (body-relative, m/s) and `dv_spent`.

## Options and knobs

`env.reset(options={"site_angle": 1.57})` picks the landing site (radians around the target) on the
site missions and practice ids. The factory behind each id takes every other knob (planet, rocket,
reward scales, `max_episode_steps`, `terminate_on_orbit`, `auto_stage`, ...; see
`orbital_gym.registry`), and `gym.make` forwards keyword arguments:

```python
gym.make("orbital_gym/TwoStageToOrbit-v0", planet="earth", max_episode_steps=8000)
```

Presets, physics and the design notes are in [research-notes.md](research-notes.md).

# Benchmark protocol

Decision [0009](decisions/0009-benchmark-protocol.md), scores per decision
[0012](decisions/0012-training-aids-are-wrappers.md).

- **Fixed episodes per env.** Missions with a landing site fly an even grid of 8 sites
  (`np.linspace(-pi, pi, 8, endpoint=False)`, seeds 0-7); the others fly 8 seeds. Practice ids fly their
  evaluation distribution (`nominal=True`, parking-orbit entry) over a 16-site grid. Changing the
  protocol is a decision, not a tweak.
- **Baselines.** `random` (the action space sampled with the episode's seed), `autopilot` (the
  most capable scripted pilot for the mission; for a practice id, the mission's orbit-first expert
  started in its parking-orbit mode) and the trained policies `ppo`, `sac` and `td3` (a model path per env; each skipped when none is given).
- **Native scores.** `success` is the env's own `info["success"]`; `return` is the env's own reward
  summed over the episode, `dv` the delta-v used, `steps` the episode length, `outcomes` the
  histogram of terminations. A trained policy flies `reference_recipe(env)` and is scored on
  `info["native_reward"]`, so shaped training rewards never reach the table.

Reproduce (about ten minutes, dominated by the Mars rows):

```bash
python scripts/benchmark.py                                   # random + autopilot, every env
python scripts/benchmark.py --envs orbital_gym/ToMoon-v1 --episodes 2
python scripts/benchmark.py --ppo orbital_gym/MoonLandingFromOrbit-v0=models/<run>/best_100pct.zip
python scripts/benchmark.py --sac orbital_gym/MoonLandingFromOrbit-v0=models/<run>/final.zip --td3 orbital_gym/TwoStageToOrbit-v0=models/<run>/final.zip
python scripts/benchmark.py --record docs/media               # a GIF of the first episode per row
python scripts/benchmark.py --update README.md docs/benchmark.md   # rewrite the tables below in place
```

The `ppo`, `sac` and `td3` rows need a trained checkpoint (`pip install "orbital-gym-baselines[train]"`); the reference
one is not shipped, so a fresh checkout reproduces the random and autopilot rows. The `ppo` rows were flown from the local checkpoints
`ppo-zem-v15-polish/best_100pct.zip` (v0) and `ppo-v1-legs-ft2/best.zip` (v1) through `reference_recipe`; pass an `hf://owner/name` path to `--ppo` once MIT-914 uploads them.

## Current table

<!-- benchmark:start -->
| env | policy | episodes | success | mean return | mean dv (m/s) | mean steps | outcomes |
|---|---|---:|---:|---:|---:|---:|---|
| `orbital_gym/TwoStageToOrbit-v0` | random | 8 | 0% | -100 | 484 | 39 | crashed 8 |
| `orbital_gym/TwoStageToOrbit-v0` | autopilot | 8 | 100% | 7460 | 4266 | 4000 | time_limit 8 |
| `orbital_gym/OrbitAndReturn-v0` | random | 8 | 0% | -100 | 484 | 39 | crashed 8 |
| `orbital_gym/OrbitAndReturn-v0` | autopilot | 8 | 100% | 601 | 5217 | 2212 | landed_on_pad 8 |
| `orbital_gym/ToMoon-v0` | random | 8 | 0% | -100 | 488 | 39 | crashed 8 |
| `orbital_gym/ToMoon-v0` | autopilot | 8 | 88% | 3032 | 8444 | 5615 | landed_moon_site 7, landed_moon 1 |
| `orbital_gym/ToMars-v0` | random | 8 | 0% | -101 | 681 | 66 | crashed 8 |
| `orbital_gym/ToMars-v0` | autopilot | 8 | 88% | 2341 | 8595 | 15796 | landed_mars_site 7, landed_mars 1 |
| `orbital_gym/ToMoon-v1` | random | 8 | 0% | -100 | 488 | 39 | crashed 8 |
| `orbital_gym/ToMoon-v1` | autopilot | 8 | 88% | 3032 | 8448 | 5620 | landed_moon_site 7, landed_moon 1 |
| `orbital_gym/MoonLandingFromOrbit-v0` | random | 16 | 0% | -143 | 9552 | 711 | crashed 9, window_limit 4, escaped 3 |
| `orbital_gym/MoonLandingFromOrbit-v0` | autopilot | 16 | 81% | 493 | 8431 | 727 | landed_moon_site 13, landed_moon 3 |
| `orbital_gym/MoonLandingFromOrbit-v0` | ppo | 16 | 100% | 541 | 7993 | 639 | landed_moon_site 16 |
| `orbital_gym/MarsLandingFromOrbit-v0` | random | 16 | 0% | -158 | 11167 | 2490 | crashed 9, window_limit 6, escaped 1 |
| `orbital_gym/MarsLandingFromOrbit-v0` | autopilot | 16 | 100% | 509 | 8606 | 2761 | landed_mars_site 16 |
| `orbital_gym/MoonLandingFromOrbit-v1` | random | 16 | 0% | -143 | 9546 | 711 | crashed 9, window_limit 4, escaped 3 |
| `orbital_gym/MoonLandingFromOrbit-v1` | autopilot | 16 | 81% | 493 | 8435 | 733 | landed_moon_site 13, landed_moon 3 |
| `orbital_gym/MoonLandingFromOrbit-v1` | ppo | 16 | 100% | 541 | 9997 | 993 | landed_moon_site 16 |
<!-- benchmark:end -->

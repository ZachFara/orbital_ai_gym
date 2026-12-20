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
| `orbital_gym/TwoStageToOrbit-v0` | sac (best) | 8 | 0% | 3934 | 6888 | 4000 | time_limit 8 |
| `orbital_gym/TwoStageToOrbit-v0` | sac (final) | 8 | 0% | -105 | 6888 | 642 | crashed 8 |
| `orbital_gym/TwoStageToOrbit-v0` | td3 (best) | 8 | 100% | 3930 | 5321 | 4000 | time_limit 8 |
| `orbital_gym/TwoStageToOrbit-v0` | td3 (final) | 8 | 0% | 2399 | 6888 | 2891 | crashed 8 |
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
| `orbital_gym/MoonLandingFromOrbit-v0` | sac (best) | 16 | 0% | -47 | 7444 | 216 | crashed 14, landed_moon 2 |
| `orbital_gym/MoonLandingFromOrbit-v0` | sac (final) | 16 | 0% | -312 | 9149 | 1595 | window_limit 12, crashed 2, escaped 2 |
| `orbital_gym/MoonLandingFromOrbit-v0` | td3 (best) | 16 | 44% | 357 | 8710 | 231 | landed_moon 8, landed_moon_site 7, crashed 1 |
| `orbital_gym/MoonLandingFromOrbit-v0` | td3 (final) | 16 | 38% | 312 | 8749 | 295 | landed_moon 8, landed_moon_site 6, crashed 2 |
| `orbital_gym/MarsLandingFromOrbit-v0` | random | 16 | 0% | -158 | 11167 | 2490 | crashed 9, window_limit 6, escaped 1 |
| `orbital_gym/MarsLandingFromOrbit-v0` | autopilot | 16 | 100% | 509 | 8606 | 2761 | landed_mars_site 16 |
| `orbital_gym/MoonLandingFromOrbit-v1` | random | 16 | 0% | -143 | 9546 | 711 | crashed 9, window_limit 4, escaped 3 |
| `orbital_gym/MoonLandingFromOrbit-v1` | autopilot | 16 | 81% | 493 | 8435 | 733 | landed_moon_site 13, landed_moon 3 |
| `orbital_gym/MoonLandingFromOrbit-v1` | ppo | 16 | 100% | 541 | 9997 | 993 | landed_moon_site 16 |
<!-- benchmark:end -->

**SAC and TD3 rows (MIT-922).** One 2M-step run per env and algorithm (`scripts/train_offpolicy.py`), scored on the same
protocol as every other row (no `--phase-obs`; native score through `reference_recipe`). Unlike the reference PPO, **SAC and TD3
had no BC warm start and no BC anchor**. `best` is the checkpoint the trainer's periodic evaluation picked (moon: on-site + 0.1 x soft, 1.4M steps for both;
orbit: SAC 600k steps by return, TD3 1.6M by success), `final` the 2M-step weights. These rows were added by hand from per-checkpoint
runs (policy label `sac (best)` etc.); `--update` rewrites the whole block and drops them. Details: [EXPERIMENTS.md](../EXPERIMENTS.md).

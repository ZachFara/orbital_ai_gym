# orbital-gym

![A scripted pilot flies orbital_gym/ToMoon-v0: launch, orbit, transfer, landing](docs/media/ToMoon_autopilot.gif)

**Rocket missions as [Gymnasium](https://gymnasium.farama.org/) environments.** Where LunarLander asks
you to come down gently, orbital-gym asks you to leave: fly a two-stage rocket off the pad and into orbit,
bring it home, land on a moon, or cross a star system to a Mars-like planet. The physics is real orbital
mechanics in 2D (inverse-square gravity, atmosphere, spheres of influence, a moon and a planet on rails),
the rewards are simple and the success criteria are exact. A landing practice ladder starts a policy
where the interesting part is, scripted pilots show every mission closes, and a reference PPO policy
lands a moon site 16 times out of 16. There is a pygame viewer and a browser port.

| orbit | land on the moon | cross to Mars |
|---|---|---|
| ![the autopilot reaches orbit](docs/media/TwoStageToOrbit_autopilot.gif) | ![a PPO policy lands on the moon](docs/media/MoonLandingFromOrbit_ppo.gif) | ![the pilot crosses to Mars](docs/media/ToMars_autopilot.gif) |
| `TwoStageToOrbit-v0`, scripted pilot | `MoonLandingFromOrbit-v0`, trained PPO | `ToMars-v0`, scripted pilot |

## Install

Not on PyPI yet (the first release is pending). From source:

```bash
git clone https://github.com/ZachFara/orbital_ai_gym && cd orbital_ai_gym
python -m venv .venv && . .venv/bin/activate
pip install -e packages/orbital-gym -e packages/orbital-gym-baselines
pip install pygame          # optional: the viewer (render_mode="human"; needs a Python with pygame wheels)
```

After the first release this becomes `pip install orbital-gym` (the environments; `[render]` adds pygame) and
`pip install orbital-gym-baselines` (pilots, wrappers, benchmark; `[train]` adds stable-baselines3 and MLflow).

## Quickstart

```python
import gymnasium as gym
import orbital_gym  # registers the orbital_gym/* ids
from orbital_gym_baselines.autopilots import ReturnAutopilot

env = gym.make("orbital_gym/OrbitAndReturn-v0")
obs, info = env.reset(seed=0)
pilot = ReturnAutopilot(env.unwrapped)  # scripted: ascent, orbit, deorbit, landing burn
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(pilot(info))  # or env.action_space.sample()
    done = terminated or truncated
print(info["termination"], info["success"], round(info["episode_return"]))  # landed_on_pad True 601
```

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZachFara/orbital_ai_gym/blob/master/notebooks/quickstart.ipynb) A notebook walks through the same steps plus a short PPO run and the trained moon lander ([notebooks/quickstart.ipynb](notebooks/quickstart.ipynb); the Colab link works once this is on `master`).

Watch or fly it (needs pygame, from a checkout):

```bash
python scripts/autopilot_demo.py --mission moon --render   # or orbit, return, mars
python scripts/fly_manual.py --mission return              # arrows steer, space throttles, s stages, F recentres
```

## Environments

Eight ids, all under the `orbital_gym/` namespace. Every action is `Box(-1, 1, (3,))` (throttle, thrust direction);
every env reports `info["success"]` and `info["termination"]`; scores are each mission's native reward.

| id | goal | difficulty | obs | success |
|---|---|---|---:|---|
| `orbital_gym/TwoStageToOrbit-v0` | reach a stable orbit | easy | 9 | periapsis above the atmosphere |
| `orbital_gym/OrbitAndReturn-v0` | orbit, hold half a revolution, land back on the pad | medium | 12 | soft touchdown within 500 m of the pad |
| `orbital_gym/ToMoon-v0` | orbit, hold, transfer, land on a site on the moon | hard | 30 | soft touchdown within 8 km of the site |
| `orbital_gym/ToMoon-v1` | the same on landing legs: contact limits, 5 s hold | hard | 32 | the same, held on the legs |
| `orbital_gym/ToMars-v0` | three stages: escape, cross a star system, land on a Mars-like planet | very hard | 43 | soft touchdown within 20 km of the site |
| `orbital_gym/MoonLandingFromOrbit-v0` | practice: the moon landing from a parking orbit | learnable | 31 | on-site soft touchdown |
| `orbital_gym/MoonLandingFromOrbit-v1` | practice: the same on legs | open | 33 | on-site soft touchdown |
| `orbital_gym/MarsLandingFromOrbit-v0` | practice: the Mars landing from a 150 km orbit | open | 44 | on-site soft touchdown |

Spaces, rewards, terminations and `info` keys per id: [docs/environments.md](docs/environments.md).

## The practice ladder

The hardest leg of a mission is its own task, started from shipped expert states, so an RL course can begin at the
touchdown and work back to orbit entry (`gym.make("orbital_gym/MoonLandingFromOrbit-v0", level=0.2)`: 0 is the last
metres, 1 is anywhere in orbit). The ids are the native task; the training aids (shaped reward, guidance channels,
body-frame actions) are optional wrappers, `reference_recipe(env)`. The moon leg is solved (the reference policy
lands on the site 16/16); the legs-rules and Mars rungs are open. [docs/practice-ladder.md](docs/practice-ladder.md).

## Benchmark

A fixed protocol per env (decision 0009): an even grid of 8 landing sites or 8 seeds per mission, 16 sites for the
practice ids; three baselines (uniform random, the best scripted pilot, a trained PPO where one exists). Scores are
native, from the env's own reward and `info["success"]`.
Regenerate with `python scripts/benchmark.py --update README.md docs/benchmark.md`; protocol in [docs/benchmark.md](docs/benchmark.md).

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
runs (policy label `sac (best)` etc.); `--update` rewrites the whole block and drops them. Details: [EXPERIMENTS.md](EXPERIMENTS.md).

Read the rows as the state of the ladder, not a leaderboard. The Mars pilot lands on its 20 km
site (the MIT-988 deorbit-lead fix; it was ~100 km off). The moon pilot lands on the site 7 of 8 times from the pad; the trained moon policy lands 16 of 16 from orbit (the ppo rows).
PPO checkpoints: v0 `ppo-zem-v15-polish/best_100pct.zip`, v1 `ppo-v1-legs-ft2/best.zip`, local for now (`hf://` once MIT-914 uploads them).

## Web demo and leaderboard

- Web demo (fly it, watch the autopilot, watch the AI, share links): **coming soon**. The TypeScript port and app are in [`web/`](web/); hosting is not set up yet.
- Leaderboard: **coming soon**.

## Documentation

- [Environment reference](docs/environments.md): spaces, rewards, terminations, info keys, success per id
- [Practice ladder](docs/practice-ladder.md) and [benchmark protocol](docs/benchmark.md)
- [The baselines package](docs/baselines.md): autopilots, `reference_recipe`, the PPO trainer
- Reference lander model cards: [v0](hub/moon-lander-v0/README.md), [v1](hub/moon-lander-v1/README.md) (the Hugging Face repos are not published yet)
- [Research notes](docs/research-notes.md): why the rewards and physics are the way they are; [EXPERIMENTS.md](EXPERIMENTS.md), [PROGRESS.md](PROGRESS.md)
- [Contributing](docs/contributing.md) and the [decision records](docs/decisions/)
- Packages: [orbital-gym](packages/orbital-gym/README.md), [orbital-gym-baselines](packages/orbital-gym-baselines/README.md)

## Citation and licence

MIT licence ([LICENSE](LICENSE)). If you use orbital-gym in research, please cite:

```bibtex
@software{orbital_gym,
  title  = {orbital-gym: rocket missions as Gymnasium environments},
  author = {Farahany, Zachariah},
  year   = {2026},
  url    = {https://github.com/ZachFara/orbital_ai_gym}
}
```

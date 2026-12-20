---
license: mit
library_name: stable-baselines3
pipeline_tag: reinforcement-learning
tags:
- reinforcement-learning
- stable-baselines3
- gymnasium
- orbital-gym
- MoonLandingFromOrbit-v0
- ppo
model-index:
- name: PPO lander on MoonLandingFromOrbit-v0
  results:
  - task:
      type: reinforcement-learning
      name: reinforcement-learning
    dataset:
      name: orbital_gym/MoonLandingFromOrbit-v0
      type: orbital_gym/MoonLandingFromOrbit-v0
    metrics:
    - type: success_rate
      value: 1.0
      name: on-site landings, benchmark protocol (decision 0009, 16 fixed sites)
    - type: mean_reward
      value: 541
      name: mean native episode return, benchmark protocol
---

# PPO lander for `orbital_gym/MoonLandingFromOrbit-v0`

Trained under the v0 touchdown rule (relative speed under 25 m/s).

The reference policy for the landing leg of [orbital-gym](https://github.com/ZachFara/orbital_ai_gym)
(2D rocket missions as Gymnasium envs): from a parking orbit around the moon to a soft touchdown on a
randomly placed site. Actions are in the body-local frame; the observation carries the zero-effort guidance channels.

- **Checkpoint:** `model.zip` (SB3 PPO, `MlpPolicy`, two hidden layers of 256 for the actor and for the
  critic). `vecnorm.pkl` holds the return statistics of the `VecNormalize` used in training;
  observations are not normalised, so inference does not need it.
- **Source run:** `ppo-zem-v15-polish` (`models/ppo-zem-v15-polish/best_100pct.zip`), about 10.75M environment steps, see
  [EXPERIMENTS.md](https://github.com/ZachFara/orbital_ai_gym/blob/master/EXPERIMENTS.md).
- **Replay:** `replay.gif`, one landing from the launch pad at site 45 deg (the scripted ascent flies
  the first part, the policy takes over at parking-orbit entry).

## Task, observations, actions

`orbital_gym/MoonLandingFromOrbit-v0` starts the episode in the parking orbit (a "practice id"; `nominal=True` is the
evaluation distribution) and scores the landing with the mission's native reward (about 560 for a good
landing). The policy does not see the raw env: it flies `reference_recipe(env)`, the training aids of the
reference result (decision 0012):

| | raw env | through `reference_recipe` |
|---|---|---|
| observation | `Box` (31,) | `Box` (39,): the native values plus eight zero-effort guidance channels |
| action | `Box(-1, 1, (3,))` | `Box(-1, 1, (3,))`: throttle channel (exponential, hover-relative) and thrust direction in the body frame |
| reward | native | shaped for training; the native reward is `info["native_reward"]` |

## How to use

```bash
pip install "orbital-gym-baselines[train,hub]"   # stable-baselines3 and huggingface_hub
```

```python
import gymnasium as gym
import orbital_gym  # registers the orbital_gym/* ids
from orbital_gym_baselines.rl.hub import load_lander
from orbital_gym_baselines.rl.wrappers import reference_recipe

model = load_lander("hf://<owner>/orbital-gym-moon-lander-v0")   # or a local model.zip / folder
env = reference_recipe(gym.make("orbital_gym/MoonLandingFromOrbit-v0", nominal=True))
obs, info = env.reset(seed=1000, options={"site_angle": 0.0})
done, native = False, 0.0
while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, _, terminated, truncated, info = env.step(action)
    native += info["native_reward"]
    done = terminated or truncated
print(info["termination"], info["success"], round(native))   # landed_moon_site True ~541
```

**Trust:** loading an SB3 checkpoint unpickles code, which can run anything. Only load repos you trust.

The full mission from the launch pad (scripted ascent, then this policy) is
`python scripts/fly_moon_policy.py model.zip --site 45 --video landing.gif` in a checkout.

## Training

PPO (`orbital_gym_baselines.rl.trainer`), run `ppo-zem-v13` polished as `ppo-zem-v15` and `ppo-zem-v15-polish`: a reachable-state curriculum over the scripted pilot's states, bounded policy means with an exploration floor, a behaviour-cloning warm start and a fixed-bank BC anchor (weakened to 0.05 in the polish), potential-based shaping on the predicted miss, gamma 0.9995, learning rate 1e-4 in the polish, `log_std_init` -1. The checkpoint is the 100% / 100% 32-site from-orbit evaluation at about 10.75M steps.

## Evaluation

Benchmark protocol (decision 0009: fixed 16-site grid, `nominal=True`, native scores),
`python scripts/benchmark.py --policies ppo --envs orbital_gym/MoonLandingFromOrbit-v0 --ppo orbital_gym/MoonLandingFromOrbit-v0=model.zip`:

| policy | episodes | success | mean return | mean dv (m/s) | mean steps | outcomes |
|---|---:|---:|---:|---:|---:|---|
| this model | 16 | 100% | 541 | 7993 | 639 | landed_moon_site 16 |
| scripted autopilot | 16 | 81% | 493 | 8431 | 727 | landed_moon_site 13, landed_moon 3 |

Flown as the full mission from the launch pad behind the scripted ascent (48 sites), from EXPERIMENTS.md: 48/48 on site, 0 crashes, mean mission return 3065 (the scripted pilot alone: 3040-3090, 7/8 on site). The checkpoint was picked for 100% on the run's own 32-site evaluation, so these numbers are not independent of the choice.

## Limitations

- Trained for v0's touchdown rule (relative speed under 25 m/s). It does not satisfy the v1 landing-legs rules (5 m/s vertical) and crashes under them; use the v1 lander for those.
- Trained and evaluated on the Moon only (`MoonLandingFromOrbit-v0`, 60 km parking orbit); it is not a Mars policy and the observation scales are Moon-specific.
- It needs the `reference_recipe` wrappers (the guidance channels and the action frame); fed the raw 31-value observation it does nothing useful.
- Deterministic evaluation on a fixed set of 16 sites: the success rate says nothing outside the env's start distribution (`nominal=True`) or with `state_noise`.
- The weakest region found in training: a site just behind the vehicle at orbit entry (about -45 to -30 deg), where the policy used to fire early instead of waiting an orbit.

## Licence

MIT, as the code. The checkpoint is a research artefact with no warranty.

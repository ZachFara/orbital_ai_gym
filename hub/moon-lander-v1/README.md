---
license: mit
library_name: stable-baselines3
pipeline_tag: reinforcement-learning
tags:
- reinforcement-learning
- stable-baselines3
- gymnasium
- orbital-gym
- MoonLandingFromOrbit-v1
- ppo
model-index:
- name: PPO lander on MoonLandingFromOrbit-v1
  results:
  - task:
      type: reinforcement-learning
      name: reinforcement-learning
    dataset:
      name: orbital_gym/MoonLandingFromOrbit-v1
      type: orbital_gym/MoonLandingFromOrbit-v1
    metrics:
    - type: success_rate
      value: 1.0
      name: on-site landings, benchmark protocol (decision 0009, 16 fixed sites)
    - type: mean_reward
      value: 541
      name: mean native episode return, benchmark protocol
---

# PPO lander for `orbital_gym/MoonLandingFromOrbit-v1`

Trained under the v1 landing-legs rules: contact under 5 m/s vertical, 3 m/s horizontal and 15 deg tilt, then 5 s with the engine off.

The reference policy for the landing leg of [orbital-gym](https://github.com/ZachFara/orbital_ai_gym)
(2D rocket missions as Gymnasium envs): from a parking orbit around the moon to a soft touchdown on a
randomly placed site. The lander has legs: a hard or tilted contact is a crash.

- **Checkpoint:** `model.zip` (SB3 PPO, `MlpPolicy`, two hidden layers of 256 for the actor and for the
  critic). `vecnorm.pkl` holds the return statistics of the `VecNormalize` used in training;
  observations are not normalised, so inference does not need it.
- **Source run:** `ppo-v1-legs-ft2` (`models/ppo-v1-legs-ft2/best.zip`), about 5.25M (fine-tuned from the v0 lander) environment steps, see
  [EXPERIMENTS.md](https://github.com/ZachFara/orbital_ai_gym/blob/master/EXPERIMENTS.md).
- **Replay:** `replay.gif`, one landing from the launch pad at site 45 deg (the scripted ascent flies
  the first part, the policy takes over at parking-orbit entry).

## Task, observations, actions

`orbital_gym/MoonLandingFromOrbit-v1` starts the episode in the parking orbit (a "practice id"; `nominal=True` is the
evaluation distribution) and scores the landing with the mission's native reward (about 560 for a good
landing). The policy does not see the raw env: it flies `reference_recipe(env)`, the training aids of the
reference result (decision 0012):

| | raw env | through `reference_recipe` |
|---|---|---|
| observation | `Box` (33,) | `Box` (41,): the native values plus eight zero-effort guidance channels |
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

model = load_lander("hf://<owner>/orbital-gym-moon-lander-v1")   # or a local model.zip / folder
env = reference_recipe(gym.make("orbital_gym/MoonLandingFromOrbit-v1", nominal=True))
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
`python scripts/fly_moon_policy.py model.zip --task moon-v1 --site 45 --video landing.gif` in a checkout.

## Training

Fine-tuned from the v0 lander (second attempt, `ppo-v1-legs-ft2`): a rule curriculum starts the contact limits 8 m/s looser and tightens them by 1 m/s each time the probe clears 80% on site, before the start-state level advances, with a BC anchor of 0.1 toward the v1 scripted pilot's 1 m/s touchdowns and engine-off hold. Evaluation always used the real v1 rules. The first attempt never saw a success, because the v0 policy touches down at 5-8 m/s.

## Evaluation

Benchmark protocol (decision 0009: fixed 16-site grid, `nominal=True`, native scores),
`python scripts/benchmark.py --policies ppo --envs orbital_gym/MoonLandingFromOrbit-v1 --ppo orbital_gym/MoonLandingFromOrbit-v1=model.zip`:

| policy | episodes | success | mean return | mean dv (m/s) | mean steps | outcomes |
|---|---:|---:|---:|---:|---:|---|
| this model | 16 | 100% | 541 | 9997 | 993 | landed_moon_site 16 |
| scripted autopilot | 16 | 81% | 493 | 8435 | 733 | landed_moon_site 13, landed_moon 3 |

The run's own evaluation (EXPERIMENTS.md, `ppo-v1-legs-ft2`, 32 sites from parking-orbit entry): 94% on site, 97% soft, 3% crash, median miss 2.6 km. **Trust:** loading an SB3 checkpoint unpickles code, which can run anything. Only load repos you trust.

The full mission from the launch pad on 48 sites: 94% on site, 96% soft, mean mission return 3034 (the scripted pilot alone: about 3040-3090). The 16-site benchmark grid above reads 100%; quote the 94% as the more conservative figure.

## Limitations

- Trained for the v1 rules on the Moon only; for v0's looser touchdown rule use the v0 lander.
- It needs the `reference_recipe` wrappers (41 observation values through the recipe).
- The run's own evaluation is 94% on site, not 100%: the benchmark grid is a small fixed sample. A few percent of landings are soft but off-site or crash on the legs limits.
- The checkpoint is the run's `best.zip`, selected on the run's evaluations; the benchmark numbers are not independent of that selection.
- The benchmark's mean delta-v is about 10 km/s, close to the vehicle's budget: some landings end with the tank nearly empty.

## Licence

MIT, as the code. The checkpoint is a research artefact with no warranty.

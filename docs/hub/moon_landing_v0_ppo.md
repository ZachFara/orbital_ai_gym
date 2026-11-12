---
library_name: stable-baselines3
tags:
- orbital_gym
- MoonLandingFromOrbit-v0
- reinforcement-learning
- ppo
model-index:
- name: PPO (bounded means, BC anchor) on MoonLandingFromOrbit-v0
  results:
  - task:
      type: reinforcement-learning
      name: reinforcement-learning
    dataset:
      name: MoonLandingFromOrbit-v0
      type: orbital_gym
    metrics:
    - type: success_rate
      value: 1.00
      name: on-site landings, 16-site benchmark protocol
    - type: success_rate
      value: 1.00
      name: on-site landings, full mission from the launch pad, 48 sites
---

# PPO lander for `MoonLandingFromOrbit-v0` (orbital_gym)

The reference policy for the moon landing leg of
[orbital_gym](https://github.com/ZachFara/orbital_ai_gym): from a 60 km
lunar parking orbit to a soft touchdown on a randomly placed site, moon-frame
actions (hover-relative exponential throttle, thrust direction), the
zero-effort guidance channels in the observation.

- File: `moon_landing_v0_ppo.zip` (SB3 PPO, MlpPolicy 2x256, obs (39,), act (3,));
  `moon_landing_v0_ppo_vecnorm.pkl` holds the return statistics (observation
  normalisation is off).
- Trained with `orbital_gym.rl.trainer` (run `ppo-zem-v13`, polished as
  `ppo-zem-v15`, see `EXPERIMENTS.md`): PPO with a reachable-state curriculum
  over expert states, bounded policy means with an exploration floor, a
  behaviour-cloning warm start and a fixed-bank BC anchor, potential-based
  shaping on the predicted miss, gamma 0.9995.
- Results (`python scripts/benchmark.py --ppo MoonLandingFromOrbit-v0=...`):
  16/16 on site from parking-orbit entry; flown as the full mission from the
  launch pad behind the scripted ascent: 48/48 on site, 0 crashes, mean
  mission return 3065 (the scripted pilot alone: 3040-3090, 7/8 on site).

```python
import gymnasium as gym, orbital_gym
from stable_baselines3 import PPO

env = gym.make("MoonLandingFromOrbit-v0", nominal=True)
model = PPO.load("moon_landing_v0_ppo.zip", device="cpu")
obs, info = env.reset(options={"site_angle": 1.57})
done = False
while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
print(info["termination"], info["success"], info["miss_km"])
```

Licence: MIT. Trained under v0's touchdown rule (speed under 25 m/s); it does
not satisfy the v1 landing-legs rules (5 m/s vertical) without fine-tuning.

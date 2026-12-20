# orbital-gym

2D rocket missions as [Gymnasium](https://gymnasium.farama.org/) environments: reach orbit, come home, land on a Moon, cross a star system to Mars, plus a landing practice ladder. Scripted pilots and RL baselines live in the companion package `orbital-gym-baselines`.

```bash
pip install orbital-gym            # add [render] for pygame rendering
```

```python
import gymnasium as gym
import orbital_gym  # registers the ids

env = gym.make("orbital_gym/ToMoon-v1")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

Ids: `orbital_gym/TwoStageToOrbit-v0`, `OrbitAndReturn-v0`, `ToMoon-v0`, `ToMoon-v1`, `ToMars-v0`, `MoonLandingFromOrbit-v0`, `MoonLandingFromOrbit-v1`, `MarsLandingFromOrbit-v0` (all under the `orbital_gym/` namespace). Source, docs and the browser version: <https://github.com/ZachFara/orbital_ai_gym>. MIT licence.

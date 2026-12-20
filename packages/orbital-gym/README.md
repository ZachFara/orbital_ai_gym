# orbital-gym

2D rocket missions as [Gymnasium](https://gymnasium.farama.org/) environments: fly a two-stage
rocket to orbit, bring it home, land on a moon, cross a star system to a Mars-like planet, or practise
the landing alone. Point-mass physics with real orbital mechanics (inverse-square gravity, atmosphere,
spheres of influence), native Gymnasium API, an optional pygame viewer.

Scripted pilots, the RL training aids and the benchmark live in the companion package
[`orbital-gym-baselines`](https://github.com/ZachFara/orbital_ai_gym/tree/master/packages/orbital-gym-baselines).

## Install

```bash
pip install orbital-gym            # the environments (numpy, gymnasium)
pip install "orbital-gym[render]"  # + pygame, for render_mode="human" / "rgb_array"
```

Needs Python 3.10 or newer.

## Use

```python
import gymnasium as gym
import orbital_gym  # registers the orbital_gym/* ids

env = gym.make("orbital_gym/OrbitAndReturn-v0")
obs, info = env.reset(seed=0)
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    done = terminated or truncated
print(info["termination"], info["success"])
```

| id | goal | obs | success |
|---|---|---:|---|
| `orbital_gym/TwoStageToOrbit-v0` | reach a stable orbit | 9 | orbit |
| `orbital_gym/OrbitAndReturn-v0` | orbit, hold half a revolution, land on the pad | 12 | `landed_on_pad` |
| `orbital_gym/ToMoon-v0`, `-v1` | orbit, transfer, land on the moon's site (v1: on legs) | 30, 32 | `landed_moon_site` |
| `orbital_gym/ToMars-v0` | three stages: escape, cross a star system, land on Mars | 43 | `landed_mars_site` |
| `orbital_gym/MoonLandingFromOrbit-v0`, `-v1` | practice: the moon's last leg from a parking orbit | 31, 33 | `landed_moon_site` |
| `orbital_gym/MarsLandingFromOrbit-v0` | practice: the Mars landing leg | 44 | `landed_mars_site` |

Actions are `Box(-1, 1, (3,))` everywhere: throttle and a thrust direction. Every env reports
`info["success"]` and `info["termination"]`; scores are the mission's native reward. Full reference:
<https://github.com/ZachFara/orbital_ai_gym/blob/master/docs/environments.md>.

Source, docs and the browser version: <https://github.com/ZachFara/orbital_ai_gym>. MIT licence.

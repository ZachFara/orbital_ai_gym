# orbital-gym-baselines

Baselines for [orbital-gym](https://github.com/ZachFara/orbital_ai_gym): scripted autopilots for every
mission, the training aids (Gymnasium wrappers) of the reference RL recipe, a PPO trainer and the
benchmark protocol that produces the repository's results table.

```bash
pip install orbital-gym-baselines          # pilots, wrappers, benchmark (pulls in orbital-gym)
pip install "orbital-gym-baselines[train]" # + stable-baselines3, MLflow, imageio for the trainer; [hub] adds huggingface_hub to load checkpoints by repo id
```

## Fly a scripted pilot

```python
import gymnasium as gym
import orbital_gym
from orbital_gym_baselines.autopilots import Autopilot

env = gym.make("orbital_gym/TwoStageToOrbit-v0")
obs, info = env.reset(seed=0)
pilot = Autopilot(env.unwrapped)
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(pilot(info))
    done = terminated or truncated
print(info["termination"], info["success"])  # time_limit True: a stable orbit
```

Pilots: `Autopilot` (orbit), `ReturnAutopilot`, `MoonAutopilot`, `MarsAutopilot`.

## Train with the reference recipe

```python
from orbital_gym_baselines.rl.wrappers import reference_recipe

env = reference_recipe(gym.make("orbital_gym/MoonLandingFromOrbit-v0"))
```

Shaped reward, guidance channels and body-frame actions, as wrappers (the env keeps its native task and score).
`orbital_gym_baselines.rl.trainer` holds the PPO trainer behind the reference result.

## Benchmark

```python
from orbital_gym_baselines.benchmark import run, table

print(table([run("orbital_gym/OrbitAndReturn-v0", "autopilot", episodes=2)]))
```

Fixed episodes, native scores, random / autopilot / PPO rows: see the repository's
[benchmark docs](https://github.com/ZachFara/orbital_ai_gym/blob/master/docs/benchmark.md) and
[baselines guide](https://github.com/ZachFara/orbital_ai_gym/blob/master/docs/baselines.md).

Needs the matching `orbital-gym` (installed automatically). MIT licence.

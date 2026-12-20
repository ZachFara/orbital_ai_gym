# orbital-gym-baselines

Baselines for [orbital-gym](https://pypi.org/project/orbital-gym/): scripted autopilots, the RL wrappers and trainer, and the benchmark protocol.

```bash
pip install orbital-gym-baselines          # add [train] for stable-baselines3 and MLflow
```

```python
import orbital_gym  # registers the ids
from orbital_gym_baselines.benchmark import run, table

print(table([run("orbital_gym/OrbitAndReturn-v0", "autopilot", episodes=2)]))
```

Needs the matching `orbital-gym` (installed automatically). Source and docs: <https://github.com/ZachFara/orbital_ai_gym>. MIT licence.

# The baselines package

`orbital-gym-baselines` (import `orbital_gym_baselines`) holds everything that is not the environment:
scripted pilots, training aids, a trainer and the benchmark. The environments never import it
(an import-linter contract pins that).

```bash
pip install orbital-gym-baselines          # pilots, wrappers, benchmark
pip install "orbital-gym-baselines[train]" # + stable-baselines3, MLflow, imageio
```

## Autopilots

`orbital_gym_baselines.autopilots`: one scripted pilot per mission. They prove each mission closes,
generate the practice ids' start states, and are the benchmark's `autopilot` rows. A pilot is called with the
env's `info` dict and returns an action:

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
print(info["termination"], info["success"])
```

| pilot | mission | what it flies |
|---|---|---|
| `Autopilot` | TwoStageToOrbit | gravity turn to a 75 x 90 km orbit |
| `ReturnAutopilot` | OrbitAndReturn | orbit, deorbit burn, drag-braked reentry, landing burn onto the pad |
| `MoonAutopilot(env, orbit=True)` | ToMoon | westward ascent, hold, trans-lunar injection, capture into a parking orbit, a deorbit and powered descent to the site (`orbit=False` is the older direct descent, a frozen baseline for the preset site only) |
| `MarsAutopilot` | ToMars | ascent, a simulate-ahead departure, Lambert midcourse corrections, capture, a timed deorbit and the moon pilot's descent |

`python scripts/autopilot_demo.py --mission orbit|return|moon|mars [--render] [--planet earth]` flies them.
The Mars pilot closes the mission and lands on the site (47 of 48 sites from orbit).

## Training aids: `reference_recipe`

`orbital_gym_baselines.rl.wrappers`, decision 0012. `reference_recipe(env)` wraps a practice id with
`ShapedLandingReward` (potential-based shaping on site distance, relative speed and predicted miss; the native
reward moves to `info["native_reward"]`), `GuidanceChannels` (eight zero-effort guidance instruments appended to
the observation) and `LanderActionFrame` (actions in the body-local frame). Knobs:
`reference_recipe(env, reward=..., throttle_map="exp", extra_obs=True)`.

## PPO trainer

```bash
pip install "orbital-gym-baselines[train]"
python scripts/train_moon_rl.py --name my-run --hypothesis "what this tries"   # reference defaults
python scripts/train_moon_rl.py --eval 32 --model models/my-run/best.zip
python scripts/fly_moon_policy.py models/my-run/best.zip --sites 48            # whole mission, from the pad
python scripts/fly_moon_policy.py models/my-run/best.zip --site 90 --video landing.mp4
python scripts/train_ppo.py --mission orbit                                    # plain PPO on a mission
```

Every flag of `train_moon_rl.py` is a field of `orbital_gym_baselines.rl.trainer.TrainConfig` (reward knobs as
`--r-<field>`); the defaults are the recipe behind the reference result. Runs are logged to MLflow with a hypothesis, outcome
and diagnosis (`python scripts/explog.py` prints the table); [EXPERIMENTS.md](../EXPERIMENTS.md) mirrors it.

## SAC and TD3

```bash
python scripts/train_offpolicy.py --algo sac --env moon  --name sac-moon  --hypothesis "what this tries"
python scripts/train_offpolicy.py --algo td3 --env orbit --name td3-orbit --hypothesis "what this tries"
```

`--env moon` trains `MoonLandingFromOrbit-v0` under the PPO trainer's recipe wrappers, curriculum and periodic
evaluation (so the task is the same; there is no BC warm start or anchor); `--env orbit` trains `TwoStageToOrbit-v0`
as it is, like `train_ppo.py`. Off-policy knobs: `--utd` (gradient steps per env step, default 0.25), `--buffer`,
`--noise` (TD3). A run ends by flying the benchmark protocol and logging `final/success`; feed the checkpoint to
`scripts/benchmark.py --sac ENV=PATH` / `--td3 ENV=PATH` for the table row. Runs: MIT-922 in [EXPERIMENTS.md](../EXPERIMENTS.md).

## Reference landers on the Hugging Face Hub

Model cards for the two reference landers (v0 `ppo-zem-v15-polish`, v1 `ppo-v1-legs-ft2`) are in
[`hub/`](../hub/). `load_lander(path_or_hf_id)` (`orbital_gym_baselines.rl.hub`) returns the SB3 model from a
local `.zip`, a staged folder or a Hub repo written `hf://owner/name[@revision]` (anything without `hf://` is a local path and never touches the network; loading unpickles the checkpoint, so only load repos you trust; `pip install "orbital-gym-baselines[train,hub]"`); fly it through
`reference_recipe(env)`. `python tools/hub_upload.py` stages a lander's files and prints what it would upload;
only `--push` (with a real `--repo-id`) uploads, and only the owner runs that.

## Benchmark and start states

`orbital_gym_baselines.benchmark` is the protocol ([benchmark.md](benchmark.md)):
`run(env_id, "autopilot", episodes=2)` returns a row, `table(rows)` renders Markdown.
`scripts/build_start_states.py` flies the pilots and rewrites the practice ids' start-state files; re-run it only
when a pilot, a mission or the schema changes, and review the parity diff.

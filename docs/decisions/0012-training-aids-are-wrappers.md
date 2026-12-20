# 0012 Training aids are wrappers; practice ids are the native task

Supersedes decision 0008.

## Context

Decision 0008 froze the v15 reference recipe into the practice ids: the shaped
landing reward, its gamma, the exponential hover throttle and the zero-effort
guidance channels were not knobs of `MoonLandingFromOrbit-v0` and its
siblings. For a public benchmark the env should define the task and its native
score; the aids are one recipe for solving it (decision 0011, MIT-899 slice).

## Decision

- A practice id exposes the native task:
  - observation: the mission's own observation plus one channel, the fraction
    of the episode window left (30 + 1 for the moon, 32 + 1 under v1, 43 + 1 for
    Mars);
  - action: the mission's own `Box(-1, 1, (3,))` (hover-relative exponential
    throttle, direction in the planet-local frame);
  - reward: the mission's own reward from the start state on, so the return of
    a practice episode is the native return of the descent.
  Termination and `info` are as before (`window_limit`, `success`, `on_site`,
  `soft`, `miss_km`, `rel_speed`, `dv_spent`, `native_return`).
- The training aids are Gymnasium wrappers in `orbital_gym/rl/wrappers.py`, on
  the baselines side of the boundary of decision 0011 (nothing in the env
  imports them; an import-linter contract pins it):
  - `ShapedLandingReward(env, reward=None)`: the potential-based shaped reward
    (`RewardConfig`, `REFERENCE_REWARD`, scales following the body). The native
    reward moves to `info["native_reward"]`.
  - `GuidanceChannels(env)`: appends the eight `Guidance.channels()`.
  - `LanderActionFrame(env, throttle_map="exp")`: the policy's action in the
    body-local frame; also `expert_action(entry)` for behavior cloning.
  - `reference_recipe(env, *, reward=None, throttle_map="exp", extra_obs=True)`
    composes them (reward, then channels, then action frame). Its defaults
    reproduce v15's observations, actions and rewards bit for bit.
  - `REFERENCE_GAMMA` stays with the recipe; gamma is a PPO setting, the env
    never used it.
- The trainer, `scripts/train_moon_rl.py` and `scripts/fly_moon_policy.py` build
  their envs through `reference_recipe`. The benchmark reports native scores:
  a trained policy flies `reference_recipe(env)` and is scored on
  `info["native_reward"]`, the scripted pilots and `random` fly the native id.
- `extra_obs` and the other recipe knobs are no longer arguments of the ids
  (`gym.make("MoonLandingFromOrbit-v0", extra_obs=False)` is now just the id;
  `reference_recipe(env, extra_obs=False)` drops the channels).
- The browser port follows: `PracticeEnv` is native, `web/src/recipe.ts` has
  the same three wrappers and `referenceRecipe`, which the trained-policy
  tests and the viewer use.
- Decision 0006 applies: nothing was published against these ids yet, so this
  changes them in place (their observation, action semantics and reward). The
  checkpoints keep working because the wrappers rebuild their inputs.
- Small API moves that follow: `OrbitalEnv.observation()` and `.info()` are
  public (they were `_obs`/`_info`); `LandingEnv.reset(options={"handover":
  True})` starts the window where the vehicle is (fly_moon_policy's prefix),
  `LandingEnv.load_entry(entry)` puts the env at a bank state (behavior
  cloning); `RewardConfig` and the `REFERENCE_*` constants moved from
  `rl/landing.py` to `rl/wrappers.py`.

## Golden diff (regenerated with `tools/update_goldens.py`)

Only the three practice ids moved. Mission goldens and `tests/golden/replays`
are unchanged; `ppo_reference.json` is unchanged (the same eight returns).

| id | what moved |
|---|---|
| `MoonLandingFromOrbit-v0` | obs 39 -> 31 values (no guidance channels); autopilot-row `return` 3 to 15 (shaped) -> 255 to 562 (native), 16 rows, `termination`, `steps`, `dv_spent` unchanged; trajectories: rewards and observations replaced (the same action sequence now means the native action frame, so the uniform run lasts 500 steps instead of 105 and the climb run 398 instead of 500) |
| `MoonLandingFromOrbit-v1` | the same: obs 41 -> 33, returns 3 to 15 -> 255 to 562 |
| `MarsLandingFromOrbit-v0` | obs 52 -> 44, returns 2 to 6 -> 251 to 262 |

Example rows (moon v0 autopilot, old shaped -> new native): site 0 `14.04 ->
557.57`, site 1 `7.85 -> 301.62`, site 15 `14.40 -> 560.83`.

## Done check

`scripts/train_moon_rl.py --eval 8` with `ppo-zem-v15-polish/best_100pct.zip`
prints the same eight native returns before (master) and after (this change):
558, 545, 526, 509, 525, 543, 558, 563; on-site 100%. `ppo-v1-legs-ft2/best.zip`
(`--task moon-v1`) is identical before and after too. `make parity` is green.

## Consequences

- Benchmark rows for the practice ids are now native returns (the README table
  changes from about 14 to about 560 for the pilot on the moon).
- Reward-shaping research composes its own wrappers instead of editing an env.
- The browser's Watch AI mode builds `referenceRecipe(new PracticeEnv(...))`
  and feeds the policy the same 39 observations as before.

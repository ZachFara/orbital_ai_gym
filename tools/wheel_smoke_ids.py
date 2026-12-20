"""Run by tools/wheel_smoke.sh inside a clean venv holding only the orbital-gym
wheel (no baselines, no pygame, no stable-baselines3): every registered id
makes, resets and takes 10 steps."""

from __future__ import annotations

import sys

import gymnasium as gym
import numpy as np
import orbital_gym  # noqa: F401  (registers the ids)

for mod in ("orbital_gym_baselines", "pygame", "stable_baselines3"):
    assert mod not in sys.modules, f"{mod} must not be needed"

ids = sorted(i for i in gym.registry if i.startswith("orbital_gym/"))
assert len(ids) == 8, ids
# the un-namespaced ids are gone (no aliases)
assert "ToMoon-v1" not in gym.registry
for env_id in ids:
    env = gym.make(env_id)
    env.reset(seed=0)
    for _ in range(10):
        env.step(np.zeros(env.action_space.shape, np.float32))
    env.close()
    print("ok", env_id)
assert "orbital_gym_baselines" not in sys.modules

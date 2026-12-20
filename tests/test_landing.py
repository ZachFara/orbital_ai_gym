"""The landing task spec: the moon task is the published configuration,
the Mars task is the same recipe scaled to its body."""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
from orbital_gym.practice import MARS_TASK, MOON_TASK, MarsLandingFromOrbit, MoonLandingFromOrbit
from orbital_gym_baselines.rl.wrappers import (
    REFERENCE_REWARD,
    RewardConfig,
    default_reward,
    practice_env,
    reference_recipe,
    reference_reward,
)


def test_moon_task_is_the_reference_and_mars_is_scaled() -> None:
    assert default_reward(MOON_TASK) == RewardConfig()
    assert reference_reward(MOON_TASK) == REFERENCE_REWARD
    mars = reference_reward(MARS_TASK)
    assert (mars.w_miss, mars.fuel, mars.hover_cost) == (2.0, 0.0005, 0.02)  # the recipe
    assert mars.d_scale > REFERENCE_REWARD.d_scale and mars.v_scale < REFERENCE_REWARD.v_scale
    assert MARS_TASK.soft == ("landed_mars", "landed_mars_site")
    assert MoonLandingFromOrbit.TASK is MOON_TASK and MarsLandingFromOrbit.TASK is MARS_TASK


def test_practice_envs_run_without_the_autopilots() -> None:
    code = """
import sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name == "orbital_gym_baselines.autopilots" or name.startswith("orbital_gym_baselines.autopilots."):
            raise ImportError("blocked: " + name)
sys.meta_path.insert(0, Block())
import gymnasium as gym, numpy as np, orbital_gym
for env_id in ("orbital_gym/MoonLandingFromOrbit-v0", "orbital_gym/MoonLandingFromOrbit-v1", "orbital_gym/MarsLandingFromOrbit-v0"):
    env = gym.make(env_id)
    env.reset(seed=0)
    for _ in range(5):
        env.step(np.zeros(3, np.float32))
assert "orbital_gym_baselines.autopilots" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize(
    "env_id", ["orbital_gym/MoonLandingFromOrbit-v0", "orbital_gym/MarsLandingFromOrbit-v0"]
)
def test_nominal_episodes_start_at_parking_orbit_entry(env_id: str) -> None:
    env = gym.make(env_id, nominal=True)
    u: Any = env.unwrapped
    _, info = env.reset(seed=3, options={"site_angle": 1.0})
    assert info["start_ttl"] == u.bank.max_ttl and info["success"] is False
    assert info["periapsis"] > 0.0 and info["orbit"]  # bound and clear of the surface
    # body-relative numbers are the ones the wrapper reports
    assert info["rel_speed"] == pytest.approx(
        u.body.relative_speed(
            u.env.sim.vehicle.x,
            u.env.sim.vehicle.y,
            u.env.sim.vehicle.vx,
            u.env.sim.vehicle.vy,
            u.env.sim.time,
        )
    )
    assert info["site_distance"] > 0.0
    _, reward, terminated, truncated, _ = env.step(np.zeros(3, np.float32))
    assert isinstance(reward, float) and not terminated and not truncated
    env.close()


def test_practice_id_is_native_and_the_recipe_adds_the_aids() -> None:
    native = gym.make("orbital_gym/MoonLandingFromOrbit-v0", nominal=True)
    aided = reference_recipe(gym.make("orbital_gym/MoonLandingFromOrbit-v0", nominal=True))
    o_n, _ = native.reset(seed=3, options={"site_angle": 1.0})
    o_a, _ = aided.reset(seed=3, options={"site_angle": 1.0})
    assert o_n.shape == (31,) and o_a.shape == (39,)  # 30 mission + time left; + 8 guidance
    assert np.array_equal(o_n, o_a[:31])
    a = np.array([0.2, 0.3, -0.4], np.float32)
    _, r_n, *_ = native.step(a)
    _, r_a, _, _, info = aided.step(a)
    assert r_a != r_n and info["native_reward"] == r_n  # shaped vs the mission's own
    assert practice_env(aided).env.episode_return == pytest.approx(r_n)
    native.close()
    aided.close()

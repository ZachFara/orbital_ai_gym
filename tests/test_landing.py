"""The landing task spec: the moon task is the published configuration,
the Mars task is the same recipe scaled to its body."""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
from orbital_gym.env import OrbitalEnv
from orbital_gym.starts import LandingFromOrbit
from orbital_gym_baselines.rl.wrappers import (
    REFERENCE_REWARD,
    RewardConfig,
    default_reward,
    practice_env,
    reference_recipe,
    reference_reward,
)


def test_moon_task_is_the_reference_and_mars_is_scaled() -> None:
    assert default_reward("moon") == RewardConfig()
    assert reference_reward("moon") == REFERENCE_REWARD
    mars = reference_reward("mars")
    assert (mars.w_miss, mars.fuel, mars.hover_cost) == (2.0, 0.0005, 0.02)  # the recipe
    assert mars.d_scale > REFERENCE_REWARD.d_scale and mars.v_scale < REFERENCE_REWARD.v_scale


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
    assert info["start_ttl"] == u.start.starts.max_ttl and info["success"] is False
    assert info["periapsis"] > 0.0 and info["orbit"]  # bound and clear of the surface
    # body-relative numbers are the ones the wrapper reports
    assert info["rel_speed"] == pytest.approx(
        u.mission.target_body.relative_speed(
            u.sim.vehicle.x, u.sim.vehicle.y, u.sim.vehicle.vx, u.sim.vehicle.vy, u.sim.time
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
    assert practice_env(aided).episode_return == pytest.approx(r_n)
    native.close()
    aided.close()


def test_practice_id_is_a_plain_orbital_env_with_a_window() -> None:
    env = gym.make("orbital_gym/MoonLandingFromOrbit-v0", nominal=True, window=3, state_noise=0.0)
    u: Any = env.unwrapped
    assert type(u) is OrbitalEnv and isinstance(u.start, LandingFromOrbit)
    env.reset(seed=0)
    steps = 0
    while True:
        obs, _, terminated, truncated, info = env.step(np.zeros(3, np.float32))
        steps += 1
        if terminated or truncated:
            break
    assert steps == 3 and truncated and info["termination"] == "window_limit"
    assert obs[-1] == 0.0  # no window left
    # handover keeps the flight where it is and restarts the window there
    pos = (u.sim.vehicle.x, u.sim.vehicle.y)
    obs, _ = env.reset(options={"handover": True})
    assert (u.sim.vehicle.x, u.sim.vehicle.y) == pos and obs[-1] == pytest.approx(1.0)
    env.close()


def test_coast_starts_keep_the_expert_site_below_coast_random_from() -> None:
    """MIT-993: coast-phase starts below `coast_random_from` keep their own site (a
    known time to the burn, a bounded window); above the ramp they get the whole window."""
    from orbital_gym.starts import StartStates

    bank = StartStates.load("mars_v0")

    def coast_share(level: float, **kw: Any) -> tuple[float, float]:
        s = LandingFromOrbit(bank, level=level, window=5200, site_sigma_max=0.047, seed=3, **kw)
        entries = [s._sample_entry() for _ in range(2000)]
        flags = []
        for e in entries:
            # `_place` needs an env; the decision is `_random_coast_site` alone
            flags.append(e.mode == "moon_orbit" and s._random_coast_site())
        coast = sum(e.mode == "moon_orbit" for e in entries) / len(entries)
        return coast, sum(flags) / len(entries)

    coast, rand = coast_share(0.75)  # default: every coast start re-randomised
    assert coast > 0.5 and rand == coast
    kw = dict(coast_random_from=0.7, coast_random_ramp=0.25)
    assert coast_share(0.7, **kw)[1] == 0.0
    coast, rand = coast_share(0.825, **kw)  # halfway up the ramp
    assert 0.4 * coast < rand < 0.6 * coast
    coast, rand = coast_share(0.95, **kw)
    assert rand == coast

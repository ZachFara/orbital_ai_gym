"""SAC and TD3 train through scripts/train_offpolicy.py's builder and load as benchmark policies."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
from orbital_gym_baselines.benchmark import make_policy
from stable_baselines3.common.vec_env import DummyVecEnv

from scripts.train_offpolicy import ENVS, build_model, parse


@pytest.mark.parametrize("algo", ["sac", "td3"])
def test_offpolicy_trains_saves_and_loads_as_a_benchmark_policy(algo: str, tmp_path) -> None:  # type: ignore[no-untyped-def]
    args = parse(["--algo", algo, "--env", "orbit", "--envs", "1", "--learning-starts", "50"])
    vec = DummyVecEnv([lambda: gym.make("Pendulum-v1")])
    model = build_model(args, vec, 0.99)
    model.learn(total_timesteps=200)
    path = str(tmp_path / "m.zip")
    model.save(path)
    env_id = ENVS["orbit"]
    policy = make_policy(algo, vec.envs[0], env_id, 0, {f"{algo}:{env_id}": path})
    assert policy is not None
    assert np.asarray(policy(np.zeros(3, dtype=np.float32), {})).shape == (1,)
    assert (
        make_policy(algo, vec.envs[0], env_id, 0, {env_id: path}) is None
    )  # ppo's key is not ours

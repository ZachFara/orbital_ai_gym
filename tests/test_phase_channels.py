"""MIT-996: the phase-to-site channels (a training aid, decision 0012) read the
expert's own deorbit trigger, so their zero crossing is when it burns."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from orbital_gym.guidance import Guidance
from orbital_gym.registry import LANDING_TASKS
from orbital_gym_baselines.autopilots import MarsAutopilot
from orbital_gym_baselines.rl.trainer import TrainConfig, make_env
from orbital_gym_baselines.rl.wrappers import GuidanceChannels, reference_recipe


def _channels(env: GuidanceChannels) -> np.ndarray[Any, Any]:
    u: Any = env.unwrapped
    g = Guidance.from_state(u.mission.target_body, u.state, u.mission.site_angle)
    return env.phase_channels(g)


def test_the_channel_crosses_zero_when_the_expert_burns() -> None:
    env = GuidanceChannels(LANDING_TASKS["mars"](level=1.0, seed=7, window=5200), MarsAutopilot)
    u: Any = env.unwrapped
    burns, seed = 0, 0
    while burns < 6:
        seed += 1
        _, info = env.reset(seed=seed)
        if not u.start.start_in_orbit:
            continue
        pilot = MarsAutopilot(u)
        pilot.mode = "moon_orbit"
        c0 = _channels(env)
        assert c0[3] == 1.0 and c0[2] == float(c0[0] * math.pi <= -MarsAutopilot.DEORBIT_WINDOW)
        for _ in range(5200):
            c = _channels(env)
            action = pilot(info)
            if pilot.mode == "deorbit":
                err = c[0] * math.pi  # the pilot's trigger: -WINDOW < err <= 0
                assert -MarsAutopilot.DEORBIT_WINDOW < err <= 0.0
                if c0[0] > 0.0:  # waited for the window: it opens at 0
                    assert err > -0.01
                burns += 1
                break
            _, _, term, trunc, info = u.step(np.asarray(action, np.float32))
            assert not (term or trunc)


def test_the_channels_are_off_in_a_descent_and_opt_in() -> None:
    cfg = TrainConfig(task="mars", phase_obs=True)
    env = make_env(cfg, seed=0, level=0.2)()  # a descent start: periapsis below the surface
    obs, _ = env.reset(seed=0)
    plain, _ = make_env(TrainConfig(task="mars"), seed=0, level=0.2)().reset(seed=0)
    assert obs.shape[0] == plain.shape[0] + GuidanceChannels.N_PHASE
    assert np.all(obs[-GuidanceChannels.N_PHASE :] == 0.0)
    assert not TrainConfig().phase_obs
    assert reference_recipe(LANDING_TASKS["mars"](seed=0)).observation_space.shape == plain.shape

import math
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
from orbital_gym.env import OrbitalEnv
from orbital_gym.registry import to_mars

from tests.helpers import teleport

IDLE = np.array([-1.0, 0.0, 0.0], dtype=np.float32)  # throttle 0, hold attitude


def _empty_tank(env: OrbitalEnv[Any]) -> None:
    env.sim.vehicle.stage = len(env.sim.rocket.stages) - 1
    env.sim.vehicle.fuel = 0.0
    env.sim.vehicle.mass = env.sim.rocket.stages[-1].dry_mass


def test_registered_id_and_obs_size() -> None:
    env = gym.make("ToMars-v0")
    obs, info = env.reset()
    assert obs.shape == (43,)
    assert info["soi"] == "planet"
    env.close()
    assert len(to_mars().sim.rocket.stages) == 3


def test_rails_are_keplerian_about_the_star() -> None:
    env = to_mars()
    mu = env.mission.star.mu
    assert env.mission.system.home_orbit_period == pytest.approx(
        2.0 * math.pi * math.sqrt(env.mission.home_r**3 / mu), rel=1e-9
    )
    assert env.mission.target.orbit_period == pytest.approx(
        2.0 * math.pi * math.sqrt(env.mission.target.orbit_radius**3 / mu), rel=1e-9
    )


def test_tidal_acceleration_vanishes_at_the_planet() -> None:
    """The star and the target enter as the pull on the rocket minus the pull
    on the planet, so a rocket at the planet's centre feels nothing extra:
    the planet frame is a free-falling frame, not a wrong one."""
    env = to_mars()
    env.reset()
    ax, ay = env.sim.extra_acceleration(0.0, 0.0, 0.0, 0.0)
    assert ax == 0.0 and ay == 0.0
    # and at the pad the tide is small next to gravity (percent level)
    ax, ay = env.sim.extra_acceleration(0.0, env.sim.planet.radius, 0.0, 0.0)
    assert math.hypot(ax, ay) < 0.03 * env.sim.planet.surface_gravity


def test_heliocentric_coast_conserves_energy_far_from_the_planets() -> None:
    env = to_mars()
    env.reset()
    R = 1.25 * env.mission.target.orbit_radius
    ang = env.mission.home_rails.angle(env.sim.time) + math.pi  # opposite side of the star
    hx, hy = env.mission.home_rails.position(env.sim.time)
    hvx, hvy = env.mission.home_rails.velocity(env.sim.time)
    s = math.sqrt(env.mission.star.mu / R)
    teleport(
        env,
        R * math.cos(ang) - hx,
        R * math.sin(ang) - hy,
        -s * math.sin(ang) - hvx,
        s * math.cos(ang) - hvy,
    )
    _empty_tank(env)
    e0 = env.mission.helio_elements(env.sim)[2]
    for _ in range(3000):
        _, _, term, _trunc, info = env.step(IDLE)
        assert not term
    assert info["soi"] == "sun"
    e1 = env.mission.helio_elements(env.sim)[2]
    assert abs(e1 - e0) / abs(e0) < 0.01


def test_target_frame_switch_and_thin_atmosphere() -> None:
    """Inside the target's SOI the published elements are target-relative,
    the impact predictor sees the surface, and a free fall from 5 km is
    braked a little by the thin atmosphere."""
    env = to_mars()
    env.reset()
    mx, my = env.mission.target_body.position(env.sim.time)
    mn = math.hypot(mx, my)
    d = env.mission.target.radius + 5_000.0
    teleport(
        env, mx + mx / mn * d, my + my / mn * d, *env.mission.target_body.velocity(env.sim.time)
    )
    _empty_tank(env)
    _, _, terminated, _, info = env.step(IDLE)
    assert info["soi"] == "mars"
    assert 0.0 < info["apoapsis"] < 20_000.0
    assert info["mars_impact"] is True
    n = 1
    while not terminated:
        _, _, terminated, truncated, info = env.step(IDLE)
        assert not truncated
        n += 1
    assert info["termination"] == "crashed"
    g = env.mission.target.mu / env.mission.target.radius**2
    airless = math.sqrt(2.0 * g * 5_000.0)
    assert 0.85 * airless < info["mars_rel_speed"] < airless


def test_escape_guard_is_heliocentric() -> None:
    """Being hyperbolic relative to the planet is the point of the transfer;
    only a star-hyperbolic coast with an empty tank counts as escaped."""
    env = to_mars()
    env.reset()
    # planet-hyperbolic but star-bound: 2 planet-SOI out, moving with the planet
    teleport(env, 2.0 * env.sim.planet_soi, 0.0, 300.0, 0.0)
    _empty_tank(env)
    _, _, terminated, _, info = env.step(IDLE)
    assert not terminated
    assert info["soi"] == "sun"
    # star-hyperbolic: give it twice the star's escape speed
    x, y, *_ = env.mission.rocket_helio(env.sim)
    v_esc = math.sqrt(2.0 * env.mission.star.mu / math.hypot(x, y))
    hvx, hvy = env.mission.home_rails.velocity(env.sim.time)
    teleport(env, env.sim.vehicle.x, env.sim.vehicle.y, 2.0 * v_esc - hvx, -hvy)
    _, _, terminated, _, info = env.step(IDLE)
    assert terminated and info["termination"] == "escaped"


def test_mars_autopilot_lands_softly_on_the_target() -> None:
    """The scripted pilot flies the whole profile: ascent, hold, simulate-
    ahead departure through the star's tide, Lambert midcourse corrections,
    capture into a parking orbit, deorbit and powered descent, and lands soft
    on the site (MIT-988: the deorbit lead used to ignore the site's motion
    during the fall and touched down ~100 km short)."""
    from orbital_gym_baselines.autopilots import MarsAutopilot

    env = to_mars()
    _obs, info = env.reset()
    pilot = MarsAutopilot(env)
    while True:
        _obs, _, terminated, truncated, info = env.step(pilot(info))
        if terminated or truncated:
            break
    assert info["transfer"] is True
    assert info["termination"] == "landed_mars_site"
    assert info["mars_rel_speed"] <= env.mission.landing_speed
    assert info["dv_remaining"] > 0.0


@pytest.mark.parametrize("site", [-2.2, -0.5, 1.0, 2.8])
def test_mars_autopilot_from_orbit_lands_on_any_site(site: float) -> None:
    from orbital_gym.practice import LANDING_ENVS
    from orbital_gym_baselines.benchmark import autopilot_policy

    env = LANDING_ENVS["mars"](None, nominal=True, window=None, state_noise=0.0, seed=12345)
    obs, info = env.reset(options={"site_angle": site})
    pol = autopilot_policy(env, "MarsLandingFromOrbit-v0")
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(pol(obs, info))
        done = term or trunc
    assert info["termination"] == "landed_mars_site", info["miss_km"]

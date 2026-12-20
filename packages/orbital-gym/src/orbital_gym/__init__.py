"""orbital_gym: 2D rocket mission environments for Gymnasium.

import gymnasium as gym
import orbital_gym

env = gym.make("orbital_gym/TwoStageToOrbit-v0")           # launch to a stable orbit
env = gym.make("orbital_gym/OrbitAndReturn-v0")            # ...then come home to the pad
env = gym.make("orbital_gym/ToMoon-v0")                    # orbit, hold, land on the moon
env = gym.make("orbital_gym/ToMars-v0")                    # three stages, a star, a Mars
env = gym.make("orbital_gym/ToMoon-v1")                    # ...on legs: contact limits, 5 s hold
env = gym.make("orbital_gym/TwoStageToOrbit-v0", planet="earth", max_episode_steps=8000)

The practice ladder: a mission's hardest leg on its own, from shipped
expert state, with difficulty knobs and `info["success"]`:

env = gym.make("orbital_gym/MoonLandingFromOrbit-v0")             # parking orbit -> site
env = gym.make("orbital_gym/MoonLandingFromOrbit-v0", level=0.3)  # start closer to touchdown
env = gym.make("orbital_gym/MarsLandingFromOrbit-v0")             # the same leg at Mars
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version

from . import registry as _registry  # noqa: F401  (registers the ids)
from .env import OrbitalEnv
from .missions import MarsMission, Mission, MoonMission, OrbitMission, ReturnMission
from .presets import (
    MOONS,
    PLANETS,
    ROCKETS,
    STARS,
    SYSTEMS,
    Moon,
    OrbitingBody,
    Planet,
    Rocket,
    Stage,
    Star,
    StarSystem,
    describe,
    total_delta_v,
)
from .simulation import Simulation, VehicleState
from .state import FlightState
from .touchdown import TouchdownRules

try:
    __version__ = _version("orbital-gym")
except PackageNotFoundError:  # run from a bare source tree
    __version__ = "0+unknown"
__all__ = [
    "MOONS",
    "PLANETS",
    "ROCKETS",
    "STARS",
    "SYSTEMS",
    "FlightState",
    "MarsMission",
    "Mission",
    "Moon",
    "MoonMission",
    "OrbitMission",
    "OrbitalEnv",
    "OrbitingBody",
    "Planet",
    "ReturnMission",
    "Rocket",
    "Simulation",
    "Stage",
    "Star",
    "StarSystem",
    "TouchdownRules",
    "VehicleState",
    "describe",
    "total_delta_v",
]

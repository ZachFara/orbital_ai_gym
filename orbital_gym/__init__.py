"""orbital_gym: 2D rocket mission environments for Gymnasium.

import gymnasium as gym
import orbital_gym

env = gym.make("TwoStageToOrbit-v0")           # launch to a stable orbit
env = gym.make("OrbitAndReturn-v0")            # ...then come home to the pad
env = gym.make("ToMoon-v0")                    # orbit, hold, land on the moon
env = gym.make("ToMars-v0")                    # three stages, a star, a Mars
env = gym.make("ToMoon-v1")                    # ...on legs: contact limits, 5 s hold
env = gym.make("TwoStageToOrbit-v0", planet="earth", max_episode_steps=8000)

The practice ladder: a mission's hardest leg on its own, from shipped
expert state, with difficulty knobs and `info["success"]`:

env = gym.make("MoonLandingFromOrbit-v0")             # parking orbit -> site
env = gym.make("MoonLandingFromOrbit-v0", level=0.3)  # start closer to touchdown
env = gym.make("MarsLandingFromOrbit-v0")             # the same leg at Mars
"""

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

__version__ = "0.1.0"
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

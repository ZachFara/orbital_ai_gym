"""Mission environments, one module per registered env ID.

base.py              Mission, OrbitHold, SiteMission
to_orbit.py          OrbitMission    TwoStageToOrbit-v0  launch into a stable orbit
orbit_and_return.py  ReturnMission   OrbitAndReturn-v0   orbit half a revolution, then
                                                         come home to the launch pad
to_moon.py           MoonMission     ToMoon-v0/v1        orbit, hold, then land at a moon site
to_mars.py           MarsMission     ToMars-v0           three stages: escape the planet, cross
                                                         the star system, land on a Mars-like target
"""

from .base import Mission, OrbitHold, SiteMission
from .orbit_and_return import ReturnMission
from .to_mars import MarsMission
from .to_moon import MoonMission
from .to_orbit import OrbitMission

__all__ = [
    "MarsMission",
    "Mission",
    "MoonMission",
    "OrbitHold",
    "OrbitMission",
    "ReturnMission",
    "SiteMission",
]

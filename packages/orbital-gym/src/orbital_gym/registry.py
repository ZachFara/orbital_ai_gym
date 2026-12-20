"""Registered ids as configuration factories (decision 0011, section 6).

Each function has the constructor signature its environment class used to have,
splits the knobs into a `Simulation` and a `Mission`, and returns an
`OrbitalEnv`. `register()` calls here point the ids at them.
"""

from __future__ import annotations

from gymnasium.envs.registration import register

from .bodies import CelestialBody
from .env import OrbitalEnv
from .missions.orbit_and_return import ReturnMission
from .missions.to_mars import MarsMission, mars_system
from .missions.to_moon import MoonMission
from .missions.to_orbit import OrbitMission
from .presets import MOONS, PLANETS, ROCKETS, SYSTEMS, Moon, Planet, Rocket, StarSystem
from .simulation import Simulation
from .touchdown import TouchdownRules


def _planet_and_rocket(planet: str | Planet, rocket: str | Rocket | None) -> tuple[Planet, Rocket]:
    planet_p = PLANETS[planet] if isinstance(planet, str) else planet
    if rocket is None:
        rocket = ROCKETS.get(planet_p.name, ROCKETS["easy"])
    return planet_p, ROCKETS[rocket] if isinstance(rocket, str) else rocket


def two_stage_to_orbit(
    planet: str | Planet = "easy",
    rocket: str | Rocket | None = None,
    auto_stage: bool = True,
    step_duration: float = 1.0,
    physics_dt: float = 0.1,
    max_episode_steps: int = 4000,
    climb_reward: float = 100.0,
    space_rate: float = 1.0,
    orbit_rate: float = 1.0,
    orbit_ecc_scale: float = 0.25,
    turn_penalty: float = 0.01,
    crash_penalty: float = 100.0,
    crash_speed: float = 5.0,
    terminate_on_orbit: bool = False,
    attitude_control: bool = True,
    hover_control: bool = False,
    render_mode: str | None = None,
) -> OrbitalEnv[OrbitMission]:
    planet_p, rocket_p = _planet_and_rocket(planet, rocket)
    sim = Simulation(
        planet_p,
        rocket_p,
        auto_stage=auto_stage,
        step_duration=step_duration,
        physics_dt=physics_dt,
        crash_speed=crash_speed,
    )
    mission = OrbitMission(
        terminate_on_orbit=terminate_on_orbit,
        max_episode_steps=max_episode_steps,
        climb_reward=climb_reward,
        space_rate=space_rate,
        orbit_rate=orbit_rate,
        orbit_ecc_scale=orbit_ecc_scale,
        turn_penalty=turn_penalty,
        crash_penalty=crash_penalty,
    )
    return OrbitalEnv(
        sim,
        mission,
        attitude_control=attitude_control,
        hover_control=hover_control,
        render_mode=render_mode,
    )


def orbit_and_return(
    planet: str | Planet = "easy",
    rocket: str | Rocket | None = None,
    auto_stage: bool = True,
    step_duration: float = 1.0,
    physics_dt: float = 0.1,
    max_episode_steps: int = 5000,
    climb_reward: float = 100.0,
    crash_penalty: float = 100.0,
    crash_speed: float = 5.0,
    orbit_fraction: float = 0.5,
    orbit_reward: float = 100.0,
    orbit_ecc_scale: float = 0.25,
    turn_penalty: float = 0.01,
    descent_reward: float = 100.0,
    land_bonus: float = 300.0,
    land_decay: float = 10_000.0,
    pad_radius: float = 500.0,
    attitude_control: bool = True,
    hover_control: bool = False,
    render_mode: str | None = None,
) -> OrbitalEnv[ReturnMission]:
    planet_p, rocket_p = _planet_and_rocket(planet, rocket)
    sim = Simulation(
        planet_p,
        rocket_p,
        auto_stage=auto_stage,
        step_duration=step_duration,
        physics_dt=physics_dt,
        crash_speed=crash_speed,
    )
    mission = ReturnMission(
        orbit_fraction=orbit_fraction,
        orbit_reward=orbit_reward,
        descent_reward=descent_reward,
        land_bonus=land_bonus,
        land_decay=land_decay,
        pad_radius=pad_radius,
        max_episode_steps=max_episode_steps,
        climb_reward=climb_reward,
        orbit_ecc_scale=orbit_ecc_scale,
        turn_penalty=turn_penalty,
        crash_penalty=crash_penalty,
    )
    return OrbitalEnv(
        sim,
        mission,
        attitude_control=attitude_control,
        hover_control=hover_control,
        render_mode=render_mode,
    )


def to_moon(
    planet: str | Planet = "easy",
    moon: str | Moon | None = None,
    rocket: str | Rocket | None = None,
    auto_stage: bool = True,
    step_duration: float = 1.0,
    physics_dt: float = 0.1,
    max_episode_steps: int = 7000,
    climb_reward: float = 100.0,
    space_rate: float = 1.0,
    orbit_rate: float = 1.0,
    orbit_ecc_scale: float = 0.25,
    turn_penalty: float = 0.01,
    crash_penalty: float = 100.0,
    crash_speed: float = 5.0,
    orbit_fraction: float = 0.5,
    hold_reward: float = 100.0,
    transfer_reward: float = 400.0,
    moon_site_bonus: float = 500.0,
    moon_land_bonus: float = 250.0,
    moon_site_radius: float = 8_000.0,
    moon_landing_speed: float = 25.0,
    attitude_control: bool = True,
    hover_control: bool = False,
    render_mode: str | None = None,
    touchdown: TouchdownRules | None = None,
) -> OrbitalEnv[MoonMission]:
    planet_p = PLANETS[planet] if isinstance(planet, str) else planet
    if moon is None:
        moon = MOONS.get(planet_p.name, MOONS["easy"])
    moon_p = MOONS[moon] if isinstance(moon, str) else moon
    if rocket is None and planet_p.name == "easy":
        rocket = "moon"  # the ~10 km/s preset: the mission's real budget
    planet_p, rocket_p = _planet_and_rocket(planet_p, rocket)
    # The moon is a body on rails about the planet at the origin. Its KSP-style
    # sphere of influence (Laplace radius) is where the elements in info, the
    # escape logic and the renderer switch to the moon's frame.
    body = CelestialBody.from_preset("moon", "moon", moon_p, planet_p.mu)
    sim = Simulation(
        planet_p,
        rocket_p,
        bodies=[body],
        touchdown=touchdown,
        auto_stage=auto_stage,
        step_duration=step_duration,
        physics_dt=physics_dt,
        crash_speed=crash_speed,
    )
    mission = MoonMission(
        body,
        default_site_angle=moon_p.site_angle,
        orbit_fraction=orbit_fraction,
        hold_reward=hold_reward,
        transfer_reward=transfer_reward,
        moon_site_bonus=moon_site_bonus,
        moon_land_bonus=moon_land_bonus,
        moon_site_radius=moon_site_radius,
        moon_landing_speed=moon_landing_speed,
        max_episode_steps=max_episode_steps,
        climb_reward=climb_reward,
        space_rate=space_rate,
        orbit_rate=orbit_rate,
        orbit_ecc_scale=orbit_ecc_scale,
        turn_penalty=turn_penalty,
        crash_penalty=crash_penalty,
    )
    return OrbitalEnv(
        sim,
        mission,
        attitude_control=attitude_control,
        hover_control=hover_control,
        render_mode=render_mode,
    )


def to_mars(
    planet: str | Planet = "easy",
    system: str | StarSystem = "easy",
    rocket: str | Rocket | None = "mars",
    auto_stage: bool = True,
    step_duration: float = 1.0,
    physics_dt: float = 0.1,
    max_episode_steps: int = 18_000,
    climb_reward: float = 100.0,
    space_rate: float = 1.0,
    orbit_rate: float = 1.0,
    orbit_ecc_scale: float = 0.25,
    turn_penalty: float = 0.01,
    crash_penalty: float = 100.0,
    crash_speed: float = 5.0,
    orbit_fraction: float = 0.25,
    hold_reward: float = 100.0,
    transfer_reward: float = 400.0,
    mars_site_bonus: float = 500.0,
    mars_land_bonus: float = 250.0,
    mars_site_radius: float = 20_000.0,
    mars_landing_speed: float = 25.0,
    target_phase0: float | None = None,
    attitude_control: bool = True,
    hover_control: bool = False,
    render_mode: str | None = None,
) -> OrbitalEnv[MarsMission]:
    planet_p, rocket_p = _planet_and_rocket(planet, rocket)
    system_p = SYSTEMS[system] if isinstance(system, str) else system
    bodies, frame, planet_soi = mars_system(planet_p, system_p, target_phase0)
    sim = Simulation(
        planet_p,
        rocket_p,
        bodies=bodies,
        frame=frame,
        planet_soi=planet_soi,
        auto_stage=auto_stage,
        step_duration=step_duration,
        physics_dt=physics_dt,
        crash_speed=crash_speed,
    )
    mission = MarsMission(
        system_p,
        bodies,
        frame,
        planet_soi,
        target_phase0=target_phase0,
        orbit_fraction=orbit_fraction,
        hold_reward=hold_reward,
        transfer_reward=transfer_reward,
        mars_site_bonus=mars_site_bonus,
        mars_land_bonus=mars_land_bonus,
        mars_site_radius=mars_site_radius,
        mars_landing_speed=mars_landing_speed,
        max_episode_steps=max_episode_steps,
        climb_reward=climb_reward,
        space_rate=space_rate,
        orbit_rate=orbit_rate,
        orbit_ecc_scale=orbit_ecc_scale,
        turn_penalty=turn_penalty,
        crash_penalty=crash_penalty,
    )
    return OrbitalEnv(
        sim,
        mission,
        attitude_control=attitude_control,
        hover_control=hover_control,
        render_mode=render_mode,
    )


# The envs enforce their own max_episode_steps (needed for internal reward
# bookkeeping), so no TimeLimit wrapper here.
register(
    id="orbital_gym/TwoStageToOrbit-v0",
    entry_point="orbital_gym.registry:two_stage_to_orbit",
    max_episode_steps=None,
)
register(
    id="orbital_gym/OrbitAndReturn-v0",
    entry_point="orbital_gym.registry:orbit_and_return",
    max_episode_steps=None,
)
register(
    id="orbital_gym/ToMoon-v0", entry_point="orbital_gym.registry:to_moon", max_episode_steps=None
)
register(
    id="orbital_gym/ToMars-v0", entry_point="orbital_gym.registry:to_mars", max_episode_steps=None
)
# v1 landing rules (decision 0010): legs with contact limits and a hold
register(
    id="orbital_gym/ToMoon-v1",
    entry_point="orbital_gym.registry:to_moon",
    max_episode_steps=None,
    kwargs={"touchdown": TouchdownRules()},
)
# The practice ladder (decision 0008): one leg of a mission, from shipped
# expert state. The wrapper enforces its own step window.
register(
    id="orbital_gym/MoonLandingFromOrbit-v0",
    entry_point="orbital_gym.practice:MoonLandingFromOrbit",
    max_episode_steps=None,
)
register(
    id="orbital_gym/MarsLandingFromOrbit-v0",
    entry_point="orbital_gym.practice:MarsLandingFromOrbit",
    max_episode_steps=None,
)
register(
    id="orbital_gym/MoonLandingFromOrbit-v1",
    entry_point="orbital_gym.practice:MoonLandingFromOrbitV1",
    max_episode_steps=None,
)

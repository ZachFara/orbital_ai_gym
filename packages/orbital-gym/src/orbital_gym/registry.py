"""Registered ids as configuration factories (decision 0011, section 6).

Each function has the constructor signature its environment class used to have,
splits the knobs into a `Simulation` and a `Mission`, and returns an
`OrbitalEnv`. `register()` calls here point the ids at them.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from gymnasium.envs.registration import register

from .bodies import CelestialBody
from .env import OrbitalEnv, Start
from .missions.base import SiteMission
from .missions.orbit_and_return import ReturnMission
from .missions.to_mars import MarsMission, mars_system
from .missions.to_moon import MoonMission
from .missions.to_orbit import OrbitMission
from .presets import MOONS, PLANETS, ROCKETS, SYSTEMS, Moon, Planet, Rocket, StarSystem
from .simulation import Simulation
from .starts import LandingFromOrbit, StartStates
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
    start: Start | None = None,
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
        start=start,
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
    start: Start | None = None,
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
        start=start,
    )


# the shipped start-state files of the landing tasks (orbital_gym/data)
LANDING_STARTS = {"moon": "moon_v0", "moon-v1": "moon_v1", "mars": "mars_v0"}


def _landing(
    make: Callable[..., OrbitalEnv[Any]],
    starts_name: str,
    max_steps: int,
    window_default: int,
    sigma_default: float,
    *,
    level: float = 1.0,
    site_noise: float = 1.0,
    state_noise: float = 1.0,
    nominal: bool = False,
    window: int | None = None,
    window_slack: int = 400,
    cap_mult: float = 1.0,
    site_sigma_max: float | None = None,
    coast_random_from: float = 0.0,
    coast_random_ramp: float = 0.0,
    seed: int | None = None,
    render_mode: str | None = None,
    starts: StartStates | str | None = None,
) -> OrbitalEnv[SiteMission]:
    """A mission's landing leg (decision 0008) as the mission's env flown from a
    shipped start. `starts`: a loaded `StartStates` or a file name/path."""
    if starts is None or isinstance(starts, str):
        starts = StartStates.load(starts or starts_name)
    start = LandingFromOrbit(
        starts,
        level=level,
        site_noise=site_noise,
        state_noise=state_noise,
        nominal=nominal,
        window=window_default if window is None else window,
        window_slack=window_slack,
        cap_mult=cap_mult,
        site_sigma_max=sigma_default if site_sigma_max is None else site_sigma_max,
        coast_random_from=coast_random_from,
        coast_random_ramp=coast_random_ramp,
        seed=seed,
    )
    env: OrbitalEnv[SiteMission] = make(
        max_episode_steps=max_steps, hover_control=True, render_mode=render_mode, start=start
    )
    return env


def moon_landing_from_orbit(**knobs: Any) -> OrbitalEnv[SiteMission]:
    """`orbital_gym/MoonLandingFromOrbit-v0`: the moon mission's landing leg (60 km parking
    orbit). The knobs are `_landing`'s."""
    # window: max ttl ~1,300 (one 60 km orbit + the descent) plus slack. sigma 0.04 rad = 6.4 km
    # = 0.8 site radii: the expert touches down 13-48 km upstream of the ballistic impact point
    # of its post-deorbit states; a site at or beyond it needs a stay-aloft manoeuvre the real
    # from-orbit task never requires (measured, v5: 0-9% on-site vs 81-94% upstream)
    return _landing(to_moon, LANDING_STARTS["moon"], 12_000, 1_800, 0.04, **knobs)


def moon_landing_from_orbit_v1(**knobs: Any) -> OrbitalEnv[SiteMission]:
    """`orbital_gym/MoonLandingFromOrbit-v1`: the same under the landing-legs rules (its own
    start states: the expert's flights end with the 5 s hold)."""

    def make(**kw: Any) -> OrbitalEnv[Any]:
        return to_moon(touchdown=TouchdownRules(), **kw)

    return _landing(make, LANDING_STARTS["moon-v1"], 12_000, 1_800, 0.04, **knobs)


def mars_landing_from_orbit(**knobs: Any) -> OrbitalEnv[SiteMission]:
    """`orbital_gym/MarsLandingFromOrbit-v0`: the Mars mission's landing leg (150 km parking
    orbit, a thin atmosphere on the way down). Window: max ttl 4,744 (one 230 km orbit + the
    descent) plus slack; the deorbit wait can be a whole orbit after a step-13.4k capture.
    Sigma: 0.8 site radii (the Mars site is 20 km)."""
    return _landing(to_mars, LANDING_STARTS["mars"], 20_000, 5_200, 0.047, **knobs)


# the trainable landing tasks by name (TrainConfig.task, fly_moon_policy --task)
LANDING_TASKS: dict[str, Callable[..., OrbitalEnv[SiteMission]]] = {
    "moon": moon_landing_from_orbit,
    "moon-v1": moon_landing_from_orbit_v1,
    "mars": mars_landing_from_orbit,
}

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
# expert state. The start enforces its own step window.
register(
    id="orbital_gym/MoonLandingFromOrbit-v0",
    entry_point="orbital_gym.registry:moon_landing_from_orbit",
    max_episode_steps=None,
)
register(
    id="orbital_gym/MarsLandingFromOrbit-v0",
    entry_point="orbital_gym.registry:mars_landing_from_orbit",
    max_episode_steps=None,
)
register(
    id="orbital_gym/MoonLandingFromOrbit-v1",
    entry_point="orbital_gym.registry:moon_landing_from_orbit_v1",
    max_episode_steps=None,
)

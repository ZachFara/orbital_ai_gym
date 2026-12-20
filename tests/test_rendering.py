"""The headless renderer draws every mission, including the body-relative
views (moon sphere of influence, star-system view, landed on Mars), and its
HUD reads the numbers in the frame of the body the rocket is bound to."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from orbital_gym.autopilots import MarsAutopilot, MoonAutopilot
from orbital_gym.missions.to_mars import ToMarsEnv
from orbital_gym.missions.to_moon import ToMoonEnv

W, H = 960, 720


def _frame(env: Any, settle: int = 1) -> np.ndarray:
    """Render `settle` frames (the camera eases between framings) and return
    the last one, checked for shape and for not being blank."""
    frame = None
    for _ in range(settle):
        frame = env.render()
    assert frame is not None
    assert frame.shape == (H, W, 3)
    assert frame.mean() > 2.0  # not a blank surface
    return np.asarray(frame)


def _fly_to(env: Any, pilot: Any, stop: Any) -> dict[str, Any]:
    """Keep flying the already-running mission until `stop(info)` holds."""
    info = env.unwrapped._info()
    while not stop(info):
        _, _, terminated, truncated, info = env.step(pilot(info))
        if terminated or truncated:
            break
    return dict(info)


@pytest.mark.parametrize("site", [0.0, math.pi])
def test_moon_mission_renders_in_every_frame_of_reference(site: float) -> None:
    env = ToMoonEnv(render_mode="rgb_array")
    env.reset(options={"site_angle": site})
    pilot = MoonAutopilot(env)
    _frame(env)  # on the pad
    info = _fly_to(env, pilot, lambda i: i["orbit_progress"] >= 1.0)
    _frame(env, settle=30)  # parking orbit: map view around the planet
    info = _fly_to(env, pilot, lambda i: i["soi"] == "moon")
    assert info["soi"] == "moon"
    _frame(env, settle=30)  # inside the moon's sphere: re-centred on the moon


def test_mars_mission_renders_the_system_view_and_the_target() -> None:
    env = ToMarsEnv(render_mode="rgb_array")
    env.reset()
    pilot = MarsAutopilot(env)
    _frame(env)
    info = _fly_to(env, pilot, lambda i: i["soi"] == "sun")
    assert info["soi"] == "sun"
    frame = _frame(env, settle=120)  # star-system view: the star sits at the centre
    assert frame[H // 2 - 40 : H // 2 + 40, W // 2 - 40 : W // 2 + 40].mean() > 20.0
    info = _fly_to(env, pilot, lambda i: i["soi"] == "mars")
    assert info["soi"] == "mars"
    _frame(env, settle=30)  # Mars-centred


def test_hud_reads_moon_relative_numbers_after_a_moon_landing() -> None:
    env = ToMoonEnv(render_mode="rgb_array")
    env.reset(options={"site_angle": 0.0})
    info = _fly_to(env, MoonAutopilot(env), lambda i: False)  # until the episode ends
    assert info["termination"].startswith("landed_moon")
    _frame(env)
    u: Any = env.unwrapped
    head = u._renderer._headline(u.target_body)
    # touched down on the moon: the moon-frame numbers are the (soft) impact
    # velocity, the planet-frame ones (the env's own info) still carry the
    # moon's orbital speed
    assert abs(head["vr"]) < 20.0 and abs(head["vt"]) < 20.0 and head["speed"] < 20.0
    assert abs(head["alt_km"]) < 0.05
    assert info["speed"] > 500.0 and math.hypot(info["vr"], info["vt"]) > 500.0
    # the headline frame is the one the renderer's SOI lookup picked
    assert u._renderer._soi()[0] == "moon"


def test_zoom_persists_across_the_rocket_and_map_views() -> None:
    import pygame

    env = ToMoonEnv(render_mode="rgb_array")
    env.reset()
    pilot = MoonAutopilot(env)
    base = _frame(env)
    r: Any = env.renderer
    assert r.zoom == 1.0
    # a key, a wheel notch and a click on the "+" button, one step each
    assert r.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_EQUALS))
    assert r.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=1))
    plus = next(rect for label, rect, _ in r._zoom_buttons() if label == "+")
    assert r.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=plus.center))
    assert r.zoom == pytest.approx(1.25**3)
    assert not r.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_a))
    assert not np.array_equal(_frame(env), base)  # the framing changed
    _fly_to(env, pilot, lambda i: i["orbit_progress"] >= 1.0)
    _frame(env, settle=30)  # the map view now
    assert r.zoom == pytest.approx(1.25**3)  # survived the view change
    ppm_zoomed = r._camera()[2]
    r.set_zoom(1.0)
    assert r._camera()[2] == pytest.approx(ppm_zoomed / 1.25**3, rel=0.05)
    r.set_zoom(1e9)
    assert r.zoom == 50.0  # clamped
    assert r.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_0)) and r.zoom == 1.0


def test_number_formatting_never_shows_a_negative_zero() -> None:
    from orbital_gym.rendering import _fmt, _km

    assert _fmt(-0.04, 1) == "0.0"
    assert _fmt(-0.3) == "0"
    assert _fmt(-0.3, 0, sign=True) == "0"
    assert _fmt(12.0, 0, sign=True) == "+12"
    assert _fmt(-12.0, 0, sign=True) == "-12"
    assert _km(-20.0) == "0.0 km"
    assert _km(287_400.0) == "287 km"
    assert _km(4_250.0) == "4.2 km"


def test_labels_are_nudged_clear_of_each_other_or_skipped() -> None:
    import pygame

    from orbital_gym.rendering import _free_spot

    taken = [pygame.Rect(0, 0, 100, 20)]
    assert _free_spot(pygame.Rect(200, 0, 50, 20), taken) == pygame.Rect(200, 0, 50, 20)
    moved = _free_spot(pygame.Rect(10, 0, 50, 20), taken)
    assert moved is not None and not moved.colliderect(taken[0])
    assert _free_spot(pygame.Rect(10, 0, 50, 20), [pygame.Rect(0, -100, 100, 300)]) is None


def test_hud_states_the_objective_and_labels_every_stage() -> None:
    env = ToMarsEnv(render_mode="rgb_array")
    env.reset(seed=0)
    u: Any = env.unwrapped
    u.render()
    r = u._renderer
    _, _, _, _, _, body = r._soi()
    phase, goal, _ = r._status(u._info(), "planet", body)
    assert (phase, goal) == ("ON THE PAD", "Reach orbit")
    assert len(u.rocket.stages) == 3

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


def _human(env_cls: Any = ToMoonEnv) -> Any:
    """A human-mode env on SDL's dummy driver, with the frame clock disabled."""
    env = env_cls(render_mode="human")
    env.reset()
    env.render()
    r = env.renderer
    r.clock = type("NoClock", (), {"tick": staticmethod(lambda fps: 0)})()
    return env, r


def test_camera_auto_manual_focus_and_marker() -> None:
    import pygame

    ev = pygame.event.Event
    env, r = _human()
    pilot = MoonAutopilot(env)
    assert r.auto
    # wheel zoom about the cursor keeps the world point under it fixed
    cx, cy, span0 = r._auto_cam
    pos = (W - 100, H // 2)
    ppm = (W / 2) / span0
    before = (cx + (pos[0] - W / 2) / ppm, cy - (pos[1] - H / 2) / ppm)
    assert r.handle_event(ev(pygame.MOUSEWHEEL, x=0, y=-1, pos=pos))
    assert not r.auto
    cx, cy, span = r._view
    ppm = (W / 2) / span
    after = (cx + (pos[0] - W / 2) / ppm, cy - (pos[1] - H / 2) / ppm)
    assert span == pytest.approx(span0 * 1.25) and after == pytest.approx(before)
    # a drag pans, and auto stays off while the rocket flies on
    r._view = r._auto_cam
    r.auto = True
    assert r.handle_event(ev(pygame.MOUSEBUTTONDOWN, button=1, pos=(400, 300)))
    assert r.handle_event(ev(pygame.MOUSEMOTION, pos=(300, 300), rel=(-100, 0), buttons=(1, 0, 0)))
    assert r.handle_event(ev(pygame.MOUSEBUTTONUP, button=1, pos=(300, 300)))
    assert not r.auto and r._view[0] > r._auto_cam[0]
    assert not r.handle_event(ev(pygame.MOUSEMOTION, pos=(1, 1), rel=(5, 5), buttons=(0, 0, 0)))
    # fly far enough that the rocket leaves a zoomed-in manual view: edge marker
    r._zoom_at(40.0, (W / 2, H / 2))
    _fly_to(env, pilot, lambda i: i["time"] >= 20)
    env.render()
    assert r.marker is not None
    mx, my = r.marker
    assert 0 <= mx <= W and 0 <= my <= H
    # F glides back and turns Auto back on
    assert r.handle_event(ev(pygame.KEYDOWN, key=pygame.K_f))
    for _ in range(200):
        env.render()
        if r.auto:
            break
    assert r.auto and r.marker is None
    assert r._view == pytest.approx(r._auto_cam, rel=0.05)


def test_rgb_array_ignores_manual_camera() -> None:
    import pygame

    env = ToMoonEnv(render_mode="rgb_array")
    env.reset()
    base = _frame(env)
    r: Any = env.renderer
    r.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=1, pos=(100, 100)))
    assert np.array_equal(_frame(env), base)


def test_minimum_span_on_the_pad_still_draws_ground_and_rocket() -> None:
    from orbital_gym.rendering import SPAN_MIN

    env, r = _human()
    for _ in range(40):
        r._zoom_at(1.25, (W / 2, H / 2))
    assert r._view[2] == SPAN_MIN
    env.render()
    frame = pygame_frame(r)
    assert frame[H - 20, W // 2].tolist() != frame[20, W // 2].tolist()  # ground below, sky above
    assert frame[H - 20, W // 2].tolist() == [56, 80, 58]  # ground colour
    assert frame[: H // 2].mean() > 40.0  # sky, not blank space


def pygame_frame(r: Any) -> np.ndarray:
    import pygame

    return np.transpose(pygame.surfarray.array3d(r.surf), (1, 0, 2))


def test_auto_close_up_is_a_few_hundred_metres_wide_on_the_pad_and_at_touchdown() -> None:
    env = ToMoonEnv(render_mode="rgb_array")
    env.reset(options={"site_angle": 0.0})
    _frame(env)
    assert env.renderer.view_span <= 250.0  # on the pad
    _fly_to(env, MoonAutopilot(env), lambda i: False)
    _frame(env, settle=60)
    assert env.renderer.view_span <= 250.0  # on the moon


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

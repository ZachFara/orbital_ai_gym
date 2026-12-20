"""The headless renderer draws every mission, including the body-relative
views (moon sphere of influence, star-system view, landed on Mars), and its
HUD reads the numbers in the frame of the body the rocket is bound to."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from orbital_gym.registry import orbit_and_return, to_mars, to_moon
from orbital_gym_baselines.autopilots import MarsAutopilot, MoonAutopilot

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
    info = env.unwrapped.info()
    while not stop(info):
        _, _, terminated, truncated, info = env.step(pilot(info))
        if terminated or truncated:
            break
    return dict(info)


@pytest.mark.parametrize("site", [0.0, math.pi])
def test_moon_mission_renders_in_every_frame_of_reference(site: float) -> None:
    env = to_moon(render_mode="rgb_array")
    env.reset(options={"site_angle": site})
    pilot = MoonAutopilot(env)
    _frame(env)  # on the pad
    info = _fly_to(env, pilot, lambda i: i["orbit_progress"] >= 1.0)
    _frame(env, settle=30)  # parking orbit: map view around the planet
    info = _fly_to(env, pilot, lambda i: i["soi"] == "moon")
    assert info["soi"] == "moon"
    _frame(env, settle=30)  # inside the moon's sphere: re-centred on the moon


def test_mars_mission_renders_the_system_view_and_the_target() -> None:
    env = to_mars(render_mode="rgb_array")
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
    env = to_moon(render_mode="rgb_array")
    env.reset(options={"site_angle": 0.0})
    info = _fly_to(env, MoonAutopilot(env), lambda i: False)  # until the episode ends
    assert info["termination"].startswith("landed_moon")
    _frame(env)
    u: Any = env.unwrapped
    head = u._renderer._headline(u.mission.target_body)
    # touched down on the moon: the moon-frame numbers are the (soft) impact
    # velocity, the planet-frame ones (the env's own info) still carry the
    # moon's orbital speed
    assert abs(head["vr"]) < 20.0 and abs(head["vt"]) < 20.0 and head["speed"] < 20.0
    assert abs(head["alt_km"]) < 0.05
    assert info["speed"] > 500.0 and math.hypot(info["vr"], info["vt"]) > 500.0
    # the headline frame is the one the renderer's SOI lookup picked
    assert u._renderer._soi()[0] == "moon"


def _human(env_cls: Any = to_moon) -> Any:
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
    cx, cy, span0, _ = r._auto_cam
    pos = (W - 100, H // 2)
    ppm = (W / 2) / span0
    before = (cx + (pos[0] - W / 2) / ppm, cy - (pos[1] - H / 2) / ppm)
    assert r.handle_event(ev(pygame.MOUSEWHEEL, x=0, y=-1, pos=pos))
    assert not r.auto
    cx, cy, span, _ = r._view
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

    env = to_moon(render_mode="rgb_array")
    env.reset()
    base = _frame(env)
    r: Any = env.renderer
    r.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=1, pos=(100, 100)))
    assert np.array_equal(_frame(env), base)


def test_minimum_span_on_the_pad_still_draws_ground_and_rocket() -> None:
    from orbital_gym.rendering import SPAN_MIN

    env, r = _human()
    fs = r.state
    pos = r._to_screen(fs.x, fs.y, r._camera())  # zoom about the rocket on the pad
    for _ in range(40):
        r._zoom_at(1.25, pos)
    assert r._view[2] == SPAN_MIN
    env.render()
    frame = pygame_frame(r)
    assert frame[H - 20, W // 4].tolist() != frame[20, W // 4].tolist()  # ground below, sky above
    assert frame[H - 20, W // 4].tolist() == [56, 80, 58]  # ground colour
    assert frame[: H // 2].mean() > 40.0  # sky, not blank space


def pygame_frame(r: Any) -> np.ndarray:
    import pygame

    return np.transpose(pygame.surfarray.array3d(r.surf), (1, 0, 2))


def test_auto_close_up_frames_the_vehicle_big_with_local_up_screen_up() -> None:
    env = to_moon(render_mode="rgb_array")
    env.reset(options={"site_angle": 0.0})
    _frame(env)
    r: Any = env.renderer
    length = r._art.length_from(0)
    assert r.view_span <= 8.0 * length  # on the pad: the stack reads 60+ px tall
    _fly_to(env, MoonAutopilot(env), lambda i: False)
    _frame(env, settle=60)
    lander = r._art.length_from(len(r._art.stages) - 1)
    assert 480.0 / r.view_span * lander >= 60.0  # at touchdown the lander is 60+ px tall
    # the view is turned so the moon's local vertical points up the screen
    fs = r.state
    _, cx, cy, _, _, _ = r._soi()
    ux, uy = fs.x - cx, fs.y - cy
    n = math.hypot(ux, uy)
    cam = r._camera()
    x0, y0 = r._to_screen(fs.x, fs.y, cam)
    x1, y1 = r._to_screen(fs.x + ux / n * 100.0, fs.y + uy / n * 100.0, cam)
    assert abs(x1 - x0) < 0.02 * abs(y1 - y0) and y1 < y0


def test_terrain_is_deterministic_flat_at_the_site_and_matches_the_browser() -> None:
    from orbital_gym.terrain import relief_amplitude, ridge_height, seed_of

    s = seed_of("moon")
    assert s == 4052004416  # the same seed the TypeScript viewer derives
    assert ridge_height(s, 1234.5, 50.0) == pytest.approx(23.77764293062422)  # ... and height
    assert ridge_height(s, 10.0, 80.0, 0, (0.0,)) == 0.0  # kept clear at the site
    assert 25.0 <= relief_amplitude(1.7e6) <= 140.0
    assert all(ridge_height(s, a * 37.0, 60.0, k) >= 0.0 for a in range(-50, 50) for k in (0, 1))


def test_wayfinding_points_at_the_site_and_marks_the_predicted_touchdown() -> None:
    from orbital_gym.guidance import Guidance

    env = to_moon(render_mode="rgb_array")
    env.reset(options={"site_angle": 0.0})
    pilot = MoonAutopilot(env)
    _frame(env)
    r: Any = env.renderer
    _, _, label = r._target()
    assert label == "moon" and r.target_screen is not None  # far away: an edge arrow
    u: Any = env.unwrapped
    body = u.mission.target_body
    _fly_to(env, pilot, lambda i: i["soi"] == "moon")
    _frame(env, settle=5)
    x, y, label = r._target()
    assert label == "site"
    assert (x, y) == pytest.approx(body.site_world(env.state.time, env.state.site_angle or 0.0))
    # powered descent: the conic's touchdown point is on the surface, `miss` from the site
    _fly_to(env, pilot, lambda i: body.altitude(env.state.x, env.state.y, env.state.time) < 20_000)
    _frame(env, settle=3)
    hit = r._impact_point()
    assert hit is not None and r.impact_screen is not None
    fs = env.state
    bx, by = body.position(fs.time)
    assert math.hypot(hit[0] - bx, hit[1] - by) == pytest.approx(body.radius)
    g = Guidance.from_state(body, fs, fs.site_angle or 0.0)
    assert hit[2] == pytest.approx(abs(g.actual_miss))
    # T hides both overlays
    import pygame

    r.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_t))
    _frame(env)
    assert r.target_screen is None and r.impact_screen is None


def test_return_flight_points_at_the_pad_dims_the_old_trail_and_glows_on_reentry() -> None:
    from orbital_gym_baselines.autopilots import ReturnAutopilot

    env: Any = orbit_and_return(render_mode="rgb_array")
    env.reset(seed=0)
    pilot = ReturnAutopilot(env)
    env.render()
    r: Any = env.renderer
    info, n, glow, pad_label, cut = env.info(), 0, 0.0, None, None
    while True:
        n += 1
        if n % 10 == 0:
            env.render()
            glow = max(glow, r._glow)
            if info.get("returning") and r._target() is not None:
                pad_label = r._target()[2]
            cut = cut if cut is not None else r._cut
        _, _, term, trunc, info = env.step(pilot(info))
        if term or trunc:
            break
    for _ in range(40):
        env.render()
    assert glow > 0.5 and r._glow < 0.05  # hot on the way down, cool on the pad
    assert pad_label == "pad"
    assert cut is not None and cut > 0  # the trail before "returning" is dimmed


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
    env = to_mars(render_mode="rgb_array")
    env.reset(seed=0)
    u: Any = env.unwrapped
    u.render()
    r = u._renderer
    _, _, _, _, _, body = r._soi()
    phase, goal, _ = r._status(u.info(), "planet", body)
    assert (phase, goal) == ("ON THE PAD", "Reach orbit")
    assert len(u.sim.rocket.stages) == 3

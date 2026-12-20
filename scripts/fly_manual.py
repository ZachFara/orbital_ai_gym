"""Fly the rocket yourself with the keyboard.

    python scripts/fly_manual.py [--mission orbit|return|moon] [--planet easy|earth] [--auto-stage]

Controls:
    left/right   rotate
    up/down      throttle +/- 10%
    space        toggle full throttle / cutoff
    s            fire next stage (manual staging is the default here)
    1 / 2 / 3    time warp x1 / x5 / x20
    + / -        zoom (also the wheel and buttons), drag pans; F glides back to the rocket; T hides the target arrow and touchdown marker
    r            reset    esc quits

Each sim step is 1 s, rendered at 30 fps, so x1 warp is ~30x real time.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pygame
from orbital_gym.env import OrbitalEnv
from orbital_gym.registry import orbit_and_return, to_moon, two_stage_to_orbit


@dataclass
class Controls:
    throttle: float = 0.0
    warp: int = 1
    done: bool = False
    stage_cmd: bool = False  # `s` was pressed since the last step


def on_key(env: OrbitalEnv[Any], c: Controls, key: int) -> bool:
    """Apply one key press; True when the pilot asked to quit."""
    if key == pygame.K_ESCAPE:
        env.close()
        return True
    if key == pygame.K_r:
        env.reset()
        c.throttle, c.done = 0.0, False
    if key == pygame.K_SPACE:
        c.throttle = 0.0 if c.throttle > 0.0 else 1.0
    if key == pygame.K_s:
        c.stage_cmd = True
    if key == pygame.K_1:
        c.warp = 1
    if key == pygame.K_2:
        c.warp = 5
    if key == pygame.K_3:
        c.warp = 20
    return False


def poll_events(env: OrbitalEnv[Any], c: Controls) -> bool:
    """Drain the event queue into `c`; True when the pilot asked to quit."""
    c.stage_cmd = False
    for event in pygame.event.get():
        if env.renderer is not None and env.renderer.handle_event(event):
            continue
        if event.type == pygame.QUIT:
            env.close()
            return True
        if event.type == pygame.KEYDOWN and on_key(env, c, event.key):
            return True
    return False


def step_warped(env: OrbitalEnv[Any], c: Controls, turn: float) -> None:
    """Advance `c.warp` sim steps under the current controls."""
    action = [2.0 * c.throttle - 1.0, turn]
    if not env.sim.auto_stage:
        action.append(1.0 if c.stage_cmd else -1.0)
    for _ in range(c.warp):
        # render only on the last warp substep (env renders in step())
        env.render_mode = "human" if _ == c.warp - 1 else None
        _obs, _r, terminated, truncated, info = env.step(np.array(action, dtype=np.float32))
        env.render_mode = "human"
        action = [2.0 * c.throttle - 1.0, turn] + ([-1.0] if not env.sim.auto_stage else [])
        if terminated or truncated:
            c.done = True
            print(f"episode over: {info['termination']} (press R to reset)")
            break


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mission", default="orbit", choices=["orbit", "return", "moon"])
    ap.add_argument("--planet", default="easy", choices=["easy", "earth"])
    ap.add_argument("--auto-stage", action="store_true")
    args = ap.parse_args()

    missions: dict[str, Callable[..., OrbitalEnv[Any]]] = {
        "orbit": two_stage_to_orbit,
        "return": orbit_and_return,
        "moon": to_moon,
    }
    env = missions[args.mission](
        planet=args.planet,
        auto_stage=args.auto_stage,
        render_mode="human",
        max_episode_steps=100_000,
    )
    env.reset()
    env.render()

    c = Controls()
    while True:
        if poll_events(env, c):
            return

        keys = pygame.key.get_pressed()
        turn = float(keys[pygame.K_LEFT]) - float(keys[pygame.K_RIGHT])
        if keys[pygame.K_UP]:
            c.throttle = min(1.0, c.throttle + 0.1)
        if keys[pygame.K_DOWN]:
            c.throttle = max(0.0, c.throttle - 0.1)

        if not c.done:
            step_warped(env, c, turn)
        else:
            env.render()


if __name__ == "__main__":
    main()

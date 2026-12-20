# /// script
# dependencies = [
#  "numpy",
#  "pygame-ce",
# ]
# ///
"""MIT-908 spike: fly orbital-gym in the browser via pygbag.

Keys: left/right rotate, up/down throttle, space full/cut, s stage,
1/2/3 warp x1/x5/x20, m switch mission (TwoStageToOrbit-v0 / ToMoon-v1), r reset.
Logs fps to the console once a second. Build: see web/README.md.
"""

import asyncio
import sys
import time
import traceback


def log(*a):  # console.log in the browser; print on desktop
    msg = " ".join(str(x) for x in a)
    print(msg)
    try:
        import platform

        platform.window.console.log(msg)
    except Exception:
        pass


log("SPIKE main.py start")

sys.path.insert(0, "libs.zip")  # orbital_gym + gymnasium, zipped to dodge pygbag's import scanner

# gymnasium.vector pulls in _multiprocessing and multiprocessing.{sharedctypes,synchronize} (need _ctypes and
# SemLock, absent in the wasm runtime): the import stalls while pygbag hunts PyPI. We never
# use vector envs, so stub them.
import types


class _Stub(types.ModuleType):
    def __getattr__(self, name):
        return object


for _m in ("_multiprocessing", "multiprocessing.sharedctypes", "multiprocessing.synchronize"):
    sys.modules[_m] = _Stub(_m)

import numpy as np

log("SPIKE numpy ok", np.__version__)
import pygame

log("SPIKE pygame ok", pygame.version.ver)

import gymnasium as gym
log("SPIKE gymnasium ok", gym.__version__)
import orbital_gym  # noqa: F401  (registers the env ids)

log("SPIKE orbital_gym ok")

MISSIONS = ["TwoStageToOrbit-v0", "ToMoon-v1"]


def make(i):
    env = gym.make(MISSIONS[i], render_mode="human", auto_stage=False, max_episode_steps=100_000).unwrapped
    env.reset()
    env.render()
    return env


async def main():
    t0 = time.time()
    mi = 0
    env = make(mi)
    log(f"SPIKE ready in {time.time() - t0:.2f}s (import+make+first frame)")
    throttle, warp, done = 0.0, 1, False
    frames, tl = 0, time.time()
    while True:
        stage_cmd = False
        for event in pygame.event.get():
            if env.renderer is not None and env.renderer.handle_event(event):
                continue
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_r, pygame.K_m):
                    if event.key == pygame.K_m:
                        mi = 1 - mi
                    env = make(mi) if event.key == pygame.K_m else env
                    env.reset()
                    throttle, done = 0.0, False
                if event.key == pygame.K_SPACE:
                    throttle = 0.0 if throttle > 0.0 else 1.0
                if event.key == pygame.K_s:
                    stage_cmd = True
                warp = {pygame.K_1: 1, pygame.K_2: 5, pygame.K_3: 20}.get(event.key, warp)
        keys = pygame.key.get_pressed()
        turn = float(keys[pygame.K_LEFT]) - float(keys[pygame.K_RIGHT])
        if keys[pygame.K_UP]:
            throttle = min(1.0, throttle + 0.1)
        if keys[pygame.K_DOWN]:
            throttle = max(0.0, throttle - 0.1)
        if not done:
            for k in range(warp):
                action = [2.0 * throttle - 1.0, turn]
                if not env.auto_stage:
                    action.append(1.0 if (stage_cmd and k == 0) else -1.0)
                env.render_mode = "human" if k == warp - 1 else None
                _o, _r, term, trunc, info = env.step(np.array(action, dtype=np.float32))
                env.render_mode = "human"
                if term or trunc:
                    done = True
                    log("episode over:", info.get("termination"))
                    break
        else:
            env.render()
        frames += 1
        if time.time() - tl >= 1.0:
            log(f"SPIKE fps={frames / (time.time() - tl):.1f} mission={MISSIONS[mi]} warp={warp}")
            frames, tl = 0, time.time()
        await asyncio.sleep(0)


async def guarded():
    try:
        await main()
    except BaseException:
        log("SPIKE CRASH", traceback.format_exc())


asyncio.run(guarded())

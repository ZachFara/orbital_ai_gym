"""Fly the full ToMoon mission with a trained landing policy.

The scripted autopilot flies launch -> orbit -> injection -> capture into the
lunar parking orbit (site-independent, cached in the state bank); the policy
takes over at parking-orbit entry and flies deorbit, descent and touchdown.
Reports the env's own termination and return, i.e. the mission as the
environment scores it, not the training reward.

    python scripts/fly_moon_policy.py models/<run>/best.zip                  # 16 sites
    python scripts/fly_moon_policy.py models/<run>/best.zip --site 45 --render
    python scripts/fly_moon_policy.py models/<run>/best.zip --site 45 --video landing.mp4
    python scripts/fly_moon_policy.py models/<run>/best.zip --site 45 --video landing.gif
    python scripts/fly_moon_policy.py models/<run>/best.zip --task moon-v1     # the v1 rules
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orbital_gym.registry import LANDING_TASKS
from orbital_gym_baselines.rl.wrappers import landing_start, reference_recipe
from stable_baselines3 import PPO


def fly(
    model: PPO,
    site_deg: float,
    extra_obs: bool = True,
    throttle_map: str = "exp",
    render: bool = False,
    video: str | None = None,
    every: int = 4,
    task: str = "moon",
) -> dict[str, Any]:
    practice = LANDING_TASKS[task](
        nominal=True,
        state_noise=0.0,
        render_mode="human" if render else ("rgb_array" if video else None),
    )
    env = reference_recipe(practice, throttle_map=throttle_map, extra_obs=extra_obs)
    u = practice
    frames: list[Any] = []
    # 1. the scripted prefix, from the pad, in the raw env (no start)
    start = landing_start(practice)
    u.start = None
    u.reset(options={"site_angle": math.radians(site_deg)})
    for i, a in enumerate(start.starts.prefix_actions):
        _, _, term, trunc, info = u.step(a)
        if video and i % (every * 8) == 0:
            frames.append(u.render())
        assert not (term or trunc), "prefix ended early"
    prefix_return = u.episode_return
    u.start = start
    # 2. hand over: the policy flies the practice env (through the recipe) from here
    obs, _ = env.reset(options={"handover": True})
    done, n = False, 0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(action)
        done = term or trunc
        n += 1
        if render:
            u.render()
        if video and n % every == 0:
            frames.append(u.render())
    if video and frames:
        save_video(video, [f for f in frames if f is not None])
    env.close()
    return dict(
        site=site_deg,
        termination=info["termination"],
        success=info["success"],
        soft=info["soft"],
        rel=info["rel_speed"],
        miss_km=info["miss_km"],
        policy_steps=n,
        native_total=u.episode_return,
        prefix_return=prefix_return,
        dv_used=info["dv_used"],
        dv_left=info["dv_remaining"],
    )


def save_video(path: str, frames: list[Any], fps: int = 20) -> None:
    """Write the frames as a GIF (imageio) or a video file such as .mp4
    (moviepy, the encoder behind gymnasium's RecordVideo), by extension."""
    if path.lower().endswith(".gif"):
        import imageio

        imageio.mimsave(path, frames, duration=1 / fps, loop=0)
    else:
        from moviepy import ImageSequenceClip

        ImageSequenceClip(frames, fps=fps).write_videofile(path, logger=None)
    print(f"wrote {path} ({len(frames)} frames)")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("model")
    ap.add_argument(
        "--site", type=float, default=None, help="site angle, deg (default: 16-site grid)"
    )
    ap.add_argument("--sites", type=int, default=16)
    ap.add_argument("--no-extra-obs", action="store_true")
    ap.add_argument("--throttle-map", default="exp")
    ap.add_argument("--render", action="store_true")
    ap.add_argument(
        "--task", default="moon", choices=sorted(LANDING_TASKS), help="the landing task"
    )
    ap.add_argument(
        "--video", "--gif", default=None, help="record a single-site flight (.mp4, .gif, ...)"
    )
    args = ap.parse_args()
    model = PPO.load(args.model, device="cpu")
    sites = (
        [args.site]
        if args.site is not None
        else list(np.degrees(np.linspace(-math.pi, math.pi, args.sites, endpoint=False)))
    )
    rows = []
    for s in sites:
        r = fly(
            model,
            s,
            not args.no_extra_obs,
            args.throttle_map,
            args.render,
            args.video if len(sites) == 1 else None,
            task=args.task,
        )
        rows.append(r)
        print(
            f"site {r['site']:+7.1f} deg: {r['termination']:<16} rel {r['rel']:6.1f} m/s  "
            f"miss {r['miss_km']:6.1f} km  policy steps {r['policy_steps']:4d}  "
            f"mission return {r['native_total']:7.1f}  dv left {r['dv_left']:5.0f} m/s"
        )
    on = np.mean([r["success"] for r in rows])
    soft = np.mean([r["soft"] for r in rows])
    print("-" * 72)
    print(
        f"on-site {on:.0%}  soft {soft:.0%}  mean mission return {np.mean([r['native_total'] for r in rows]):.0f}  "
        f"(autopilot alone: landed_moon_site, ~3040-3090)"
    )


if __name__ == "__main__":
    main()

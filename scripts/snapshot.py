"""Fly one mission headless and save what the camera saw: PNG keyframes, a
contact sheet and a camera log, so a UI change can be judged without a display.

    python scripts/snapshot.py --env ToMoon-v1 --out /tmp/snap
    python scripts/snapshot.py --env MoonLandingFromOrbit-v0 --pilot ppo models/<run>/best.zip --site 45 --out /tmp/snap

Frames are saved at every pilot mode change, every `--every` steps and (every
few frames) over the last `--tail` steps, where landings happen. Outputs in
`--out`: `frame_<step>.png`, `sheet.png` (3 x 4 grid of evenly spaced keyframes,
labelled with step, time and pilot mode) and `camera.json` (per step: t,
view_span, blend, focus, altitude, mode). The 10 biggest frame-to-frame span
jumps are printed, to spot camera zoom glitches.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import deque
from pathlib import Path
from typing import Any

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # headless; must precede pygame's import
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image, ImageDraw

import orbital_gym  # noqa: F401  (registers the ids)
from orbital_gym.benchmark import ENV_IDS, make_env, make_policy

TAIL_STRIDE = 4  # keep every 4th frame of the tail
THUMB_W = 400
COLS, ROWS = 4, 3  # at most; fewer frames give fewer rows


def contact_sheet(frames: list[tuple[str, Path]]) -> Image.Image:
    """Grid of (label, png path) thumbnails, row-major."""
    thumbs = []
    for label, path in frames:
        im = Image.open(path).convert("RGB")
        im = im.resize((THUMB_W, round(im.height * THUMB_W / im.width)))
        d = ImageDraw.Draw(im)  # label on a bar at the bottom: the HUD owns the top corners
        d.rectangle((0, im.height - 14, im.width, im.height), fill=(0, 0, 0))
        d.text((6, im.height - 13), label, fill=(255, 255, 0))
        thumbs.append(im)
    h = max(t.height for t in thumbs)
    sheet = Image.new("RGB", (COLS * THUMB_W, -(-len(thumbs) // COLS) * h))
    for i, t in enumerate(thumbs):
        sheet.paste(t, ((i % COLS) * THUMB_W, (i // COLS) * h))
    return sheet


def span_jumps(log: list[dict[str, Any]], n: int = 10) -> list[tuple[float, dict[str, Any]]]:
    """The n largest frame-to-frame relative changes of view_span, as (ratio, entry)."""
    jumps = [(log[i]["view_span"] / log[i - 1]["view_span"], log[i]) for i in range(1, len(log))]
    return sorted(jumps, key=lambda j: -abs(math.log(j[0])))[:n]


def snapshot(
    env_id: str,
    out: Path,
    pilot: str = "autopilot",
    model: str | None = None,
    site: float | None = None,
    seed: int = 0,
    every: int = 150,
    tail: int = 200,
    max_steps: int | None = None,
) -> list[dict[str, Any]]:
    """Fly one episode, write frames, `sheet.png` and `camera.json` into `out`,
    return the camera log. `site` is in degrees."""
    out.mkdir(parents=True, exist_ok=True)
    env = make_env(env_id, render_mode="rgb_array")
    policy = make_policy(pilot, env, env_id, seed, {env_id: model} if model else {})
    if policy is None:
        raise SystemExit("--pilot ppo needs a model path")
    base: Any = env.unwrapped
    mission = getattr(base, "env", base)  # practice ids wrap the mission env
    pilot_obj = getattr(policy, "pilot", None)
    options = {"site_angle": math.radians(site)} if site is not None else None
    obs, info = env.reset(seed=seed, options=options)

    saved: dict[int, tuple[str, Path]] = {}
    recent: deque[tuple[int, str, float, np.ndarray]] = deque(maxlen=max(1, tail // TAIL_STRIDE))
    log: list[dict[str, Any]] = []
    last_mode: str | None = None
    step, done = 0, False

    def save(i: int, mode: str, t: float, frame: np.ndarray) -> None:
        path = out / f"frame_{i:05d}.png"
        Image.fromarray(frame).save(path)
        saved[i] = (f"step {i}  t={t:.0f}s  {mode}", path)

    while True:
        frame = np.asarray(env.render())
        rd = mission.renderer  # reads private renderer state until MIT-895's public FlightState
        mode = str(getattr(pilot_obj, "mode", pilot))
        log.append(
            dict(
                step=step,
                t=float(mission._time),
                view_span=float(rd.view_span),
                blend=float(rd._blend),
                focus=str(getattr(rd, "_focus_name", "planet")),
                altitude=float(info.get("altitude", math.nan)),
                mode=mode,
            )
        )
        last = done or (max_steps is not None and step >= max_steps)
        if mode != last_mode or step % every == 0 or last:
            save(step, mode, log[-1]["t"], frame)
        elif step % TAIL_STRIDE == 0:
            recent.append((step, mode, log[-1]["t"], frame.copy()))
        last_mode = mode
        if last:
            break
        obs, _, term, trunc, info = env.step(policy(obs, info))
        done = term or trunc
        step += 1
    for i, m, t, f in recent:
        if i > step - tail and i not in saved:
            save(i, m, t, f)
    env.close()

    # sheet: the saved frame nearest each evenly spaced step (first and last included)
    steps = sorted(saved)
    targets = np.linspace(0, step, COLS * ROWS).round()
    picks = sorted({min(steps, key=lambda s: abs(s - t)) for t in targets})
    contact_sheet([saved[s] for s in picks]).save(out / "sheet.png")
    (out / "camera.json").write_text(json.dumps(log))
    return log


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--env", required=True, choices=list(ENV_IDS))
    ap.add_argument("--pilot", nargs="+", default=["autopilot"], metavar="PILOT [PATH]")
    ap.add_argument("--site", type=float, default=None, help="landing site angle, degrees")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--every", type=int, default=150, help="a keyframe every N steps")
    ap.add_argument("--tail", type=int, default=200, help="steps at the end saved densely")
    ap.add_argument("--steps", type=int, default=None, help="stop after N steps")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.pilot[0] not in ("autopilot", "random", "ppo") or len(args.pilot) > 2:
        ap.error("--pilot autopilot | random | ppo PATH")
    log = snapshot(
        args.env,
        Path(args.out),
        args.pilot[0],
        args.pilot[1] if len(args.pilot) > 1 else None,
        args.site,
        args.seed,
        args.every,
        args.tail,
        args.steps,
    )
    print(f"{len(log)} steps -> {args.out}/sheet.png, camera.json")
    print("largest view_span jumps (ratio new/old):")
    for ratio, e in span_jumps(log):
        print(
            f"  step {e['step']:6d} t={e['t']:8.0f}s  x{ratio:5.2f}  span {e['view_span']:10.0f} m"
            f"  focus {e['focus']}  {e['mode']}"
        )


if __name__ == "__main__":
    main()

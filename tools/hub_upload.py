"""Stage a reference lander for the Hugging Face Hub, and upload it only with --push.

    python tools/hub_upload.py                      # dry run, both landers: stage + print the plan
    python tools/hub_upload.py --lander v0 --checkpoint models/ppo-zem-v15-polish/best_100pct.zip
    python tools/hub_upload.py --lander v0 --repo-id <owner>/<name> --push   # the owner, once approved

The staged folder (model.zip, vecnorm.pkl, README.md = the card from hub/<lander>/, replay.gif)
is what `orbital_gym_baselines.rl.hub.load_lander` reads. Nothing leaves the machine without
--push; --push needs `pip install "orbital-gym-baselines[hub]"` and a Hub login or HF_TOKEN
set by the owner, and refuses a placeholder repo id.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# lander -> (card folder, default checkpoint, fly_moon_policy.py --task)
LANDERS = {
    "v0": ("moon-lander-v0", "models/ppo-zem-v15-polish/best_100pct.zip", "moon"),
    "v1": ("moon-lander-v1", "models/ppo-v1-legs-ft2/best.zip", "moon-v1"),
}
PLACEHOLDER = "<owner>/orbital-gym-{card}"


def make_gif(checkpoint: str, task: str, out: str) -> None:
    """Fly one landing (site 45 deg) with scripts/fly_moon_policy.py and shrink the GIF
    (every third frame, 480 px wide) to about 2 MB."""
    from PIL import Image, ImageSequence

    with tempfile.TemporaryDirectory() as tmp:
        full = os.path.join(tmp, "full.gif")
        cmd = [sys.executable, os.path.join(ROOT, "scripts/fly_moon_policy.py"), checkpoint]
        subprocess.run(
            [*cmd, "--site", "45", "--task", task, "--video", full],
            check=True,
            capture_output=True,
            env={**os.environ, "SDL_VIDEODRIVER": "dummy"},
        )
        with Image.open(full) as im:
            frames = [f.convert("RGB") for f in ImageSequence.Iterator(im)][::3]
    w = 480
    frames = [f.resize((w, round(f.height * w / f.width))) for f in frames]
    frames[0].save(
        out, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=True
    )


def stage(name: str, checkpoint: str, stage_dir: str, gif: bool = True) -> list[str]:
    card, _, task = LANDERS[name]
    ckpt = os.path.abspath(checkpoint)
    vecnorm = ckpt.removesuffix(".zip") + "_vecnorm.pkl"
    out = os.path.join(stage_dir, card)
    os.makedirs(out, exist_ok=True)
    shutil.copy(ckpt, os.path.join(out, "model.zip"))
    shutil.copy(vecnorm, os.path.join(out, "vecnorm.pkl"))
    shutil.copy(os.path.join(ROOT, "hub", card, "README.md"), os.path.join(out, "README.md"))
    if gif:
        make_gif(ckpt, task, os.path.join(out, "replay.gif"))
    return sorted(os.listdir(out))


def push(folder: str, repo_id: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=folder, repo_id=repo_id, repo_type="model")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--lander", choices=[*LANDERS, "all"], default="all")
    ap.add_argument("--checkpoint", help="the .zip (default: the lander's reference checkpoint)")
    ap.add_argument("--repo-id", help="Hub repo id (default: a placeholder; --push refuses it)")
    ap.add_argument("--stage-dir", default=os.path.join(ROOT, ".scratch", "hub"))
    ap.add_argument("--no-gif", action="store_true", help="skip the replay GIF")
    ap.add_argument("--push", action="store_true", help="really upload (default: dry run)")
    args = ap.parse_args()
    names = list(LANDERS) if args.lander == "all" else [args.lander]
    if args.checkpoint and len(names) != 1:
        ap.error("--checkpoint and --repo-id need a single --lander")
    for name in names:
        card, default_ckpt, _ = LANDERS[name]
        ckpt = args.checkpoint or os.path.join(ROOT, default_ckpt)
        repo = args.repo_id or PLACEHOLDER.format(card=card)
        files = stage(name, ckpt, args.stage_dir, gif=not args.no_gif)
        folder = os.path.join(args.stage_dir, card)
        print(f"[{name}] staged {folder}: {', '.join(files)}")
        if not args.push:
            print(f"[{name}] DRY RUN: would create/upload model repo {repo} from {folder}")
            continue
        if "<" in repo:
            sys.exit(f"refusing to push to the placeholder repo id {repo!r}: pass --repo-id")
        push(folder, repo)
        print(f"[{name}] uploaded to https://huggingface.co/{repo}")
    if not args.push:
        print("nothing was uploaded (pass --push to upload).")


if __name__ == "__main__":
    main()

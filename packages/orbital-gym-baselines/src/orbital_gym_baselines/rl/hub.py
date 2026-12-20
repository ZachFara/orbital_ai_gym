"""Load a reference lander from a local checkpoint or a Hugging Face Hub repo.

    model = load_lander("models/ppo-zem-v15-polish/best_100pct.zip")   # a file
    model = load_lander("path/to/staged/folder")                       # a folder with model.zip
    model = load_lander("<owner>/orbital-gym-moon-lander-v0")          # the Hub (needs the `hub` extra)

The Hub repos hold `model.zip` (SB3 PPO), `vecnorm.pkl` (return statistics; observations are
not normalised, so inference does not need it), `README.md` (the model card) and `replay.gif`.
Fly the model through `reference_recipe(env)` (see the card).
"""

from __future__ import annotations

import os
from typing import Any

MODEL_FILE = "model.zip"


def resolve_lander(repo_or_path: str, revision: str | None = None) -> str:
    """The local path of the checkpoint zip: the path itself, `<folder>/model.zip`, or the
    file downloaded (and cached) from the Hub repo id."""
    if os.path.isfile(repo_or_path):
        return repo_or_path
    if os.path.isdir(repo_or_path):
        path = os.path.join(repo_or_path, MODEL_FILE)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{repo_or_path} has no {MODEL_FILE}")
        return path
    if repo_or_path.count("/") != 1 or repo_or_path.startswith((".", "/", "~")):
        raise FileNotFoundError(f"no checkpoint at {repo_or_path!r} (and it is not a Hub repo id)")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise ImportError(
            f"{repo_or_path!r} is not a local path; to load it from the Hub: "
            'pip install "orbital-gym-baselines[hub]"'
        ) from e
    downloaded: str = hf_hub_download(repo_or_path, MODEL_FILE, revision=revision)
    return downloaded


def load_lander(repo_or_path: str, revision: str | None = None) -> Any:
    """The SB3 PPO model of a reference lander (CPU). Needs `orbital-gym-baselines[train]`."""
    from stable_baselines3 import PPO

    return PPO.load(resolve_lander(repo_or_path, revision), device="cpu")

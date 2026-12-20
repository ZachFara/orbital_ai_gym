"""Load a reference lander from a local checkpoint or a Hugging Face Hub repo.

    model = load_lander("models/ppo-zem-v15-polish/best_100pct.zip")   # a file
    model = load_lander("path/to/staged/folder")                       # a folder with model.zip
    model = load_lander("hf://<owner>/orbital-gym-moon-lander-v0")     # the Hub (needs the `hub` extra)

The Hub repos hold `model.zip` (SB3 PPO), `vecnorm.pkl` (return statistics; observations are
not normalised, so inference does not need it), `README.md` (the model card) and `replay.gif`.
Fly the model through `reference_recipe(env)` (see the card).

A Hub id must carry the explicit `hf://` prefix (optionally `@revision`); anything else is a local
path and a missing one is an error, never a download. Loading unpickles the checkpoint (SB3), which
can run code: only load repos you trust.
"""

from __future__ import annotations

import os
from typing import Any

MODEL_FILE = "model.zip"
HF_PREFIX = "hf://"


def resolve_lander(repo_or_path: str, revision: str | None = None) -> str:
    """The local path of the checkpoint zip: the path itself, `<folder>/model.zip`, or the
    file downloaded (and cached) from the Hub repo id."""
    if repo_or_path.startswith(HF_PREFIX):
        repo_id, _, rev = repo_or_path[len(HF_PREFIX) :].partition("@")
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ImportError(
                'loading from the Hub needs: pip install "orbital-gym-baselines[hub]"'
            ) from e
        downloaded: str = hf_hub_download(repo_id, MODEL_FILE, revision=revision or rev or None)
        return downloaded
    # a local path, never a Hub id: a typo must not fetch (and unpickle) someone else's repo
    if os.path.isfile(repo_or_path):
        return repo_or_path
    if os.path.isdir(repo_or_path):
        path = os.path.join(repo_or_path, MODEL_FILE)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{repo_or_path} has no {MODEL_FILE}")
        return path
    raise FileNotFoundError(
        f"no checkpoint at {repo_or_path!r}; for a Hub repo write {HF_PREFIX}owner/name[@revision]"
    )


def load_lander(repo_or_path: str, revision: str | None = None) -> Any:
    """The SB3 PPO model of a reference lander (CPU). Needs `orbital-gym-baselines[train]`."""
    from stable_baselines3 import PPO

    return PPO.load(resolve_lander(repo_or_path, revision), device="cpu")

"""The lander loader: local files and folders now, a Hub repo id when huggingface_hub is there."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from orbital_gym_baselines.rl.hub import MODEL_FILE, resolve_lander

CKPT = Path(__file__).resolve().parents[1] / "models/ppo-zem-v15-polish/best_100pct.zip"
# the owner's checkpoints are gitignored: CI skips the real-model test
CKPT = Path(os.environ.get("ORBITAL_GYM_LANDER", CKPT))


def test_resolve_file_folder_and_errors(tmp_path: Path) -> None:
    (tmp_path / MODEL_FILE).write_bytes(b"x")
    assert resolve_lander(str(tmp_path)) == str(tmp_path / MODEL_FILE)
    assert resolve_lander(str(tmp_path / MODEL_FILE)) == str(tmp_path / MODEL_FILE)
    with pytest.raises(FileNotFoundError):
        resolve_lander(str(tmp_path / "missing" / "x.zip"))
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        resolve_lander(str(empty))


@pytest.mark.skipif(not CKPT.exists(), reason="reference checkpoint not available")
def test_load_lander_flies_the_recipe() -> None:
    import gymnasium as gym
    import orbital_gym  # noqa: F401
    from orbital_gym_baselines.rl.hub import load_lander
    from orbital_gym_baselines.rl.wrappers import reference_recipe

    model = load_lander(str(CKPT))
    env = reference_recipe(gym.make("orbital_gym/MoonLandingFromOrbit-v0", nominal=True))
    obs, _ = env.reset(seed=1000, options={"site_angle": 0.0})
    action, _ = model.predict(obs, deterministic=True)
    assert action.shape == env.action_space.shape


def test_stage_collects_the_files_without_uploading(tmp_path: Path) -> None:
    from tools.hub_upload import stage

    ckpt = tmp_path / "best.zip"
    ckpt.write_bytes(b"zip")
    (tmp_path / "best_vecnorm.pkl").write_bytes(b"pkl")
    files = stage("v0", str(ckpt), str(tmp_path / "out"), gif=False)
    assert files == ["README.md", "model.zip", "vecnorm.pkl"]
    card = (tmp_path / "out/moon-lander-v0/README.md").read_text()
    assert card.startswith("---\n") and "library_name: stable-baselines3" in card

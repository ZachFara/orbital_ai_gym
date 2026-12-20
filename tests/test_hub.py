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


def _no_network(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    import huggingface_hub

    calls: list[str] = []

    def fake(repo_id: str, filename: str, **kw: object) -> str:
        calls.append(repo_id)
        return "/fake/model.zip"

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake)
    return calls


def test_missing_local_path_never_touches_the_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("huggingface_hub")
    calls = _no_network(monkeypatch)
    for typo in ("models/foo", "someone/their-repo", "./x", "/abs/none.zip"):
        with pytest.raises(FileNotFoundError, match="hf://"):
            resolve_lander(typo)
    assert calls == []


def test_hf_prefix_is_the_only_way_to_the_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("huggingface_hub")
    calls = _no_network(monkeypatch)
    assert resolve_lander("hf://owner/name") == "/fake/model.zip"
    assert resolve_lander("hf://owner/name@v1") == "/fake/model.zip"
    assert calls == ["owner/name", "owner/name"]

"""Submission validation rejects bad input, the evaluator runs on a tiny budget,
the queue takes a submission from validate to the leaderboard."""

from __future__ import annotations

import copy
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import orbital_gym  # noqa: F401
import pytest
from orbital_gym_baselines import leaderboard as lb
from orbital_gym_baselines.leaderboard_queue import Queue

PRACTICE = "orbital_gym/MoonLandingFromOrbit-v0"
SEED = os.path.join(os.path.dirname(__file__), "..", "space", "seed", "submissions", "ppo-moon-v0")


def manifest(**over: Any) -> dict[str, Any]:
    m: dict[str, Any] = {
        "schema_version": 1,
        "name": "t",
        "author": "a",
        "licence": "mit",
        "envs": {PRACTICE: {"kind": "mlp", "weights": "weights.npz"}},
    }
    m.update(over)
    return m


def write_sub(root: Path, m: dict[str, Any], hidden: int = 4, obs: int = 31) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / lb.MANIFEST).write_text(json.dumps(m))
    rng = np.random.default_rng(0)
    np.savez(
        root / "weights.npz",
        w0=rng.normal(size=(hidden, obs)).astype("f4"),
        b0=np.zeros(hidden, "f4"),
        w1=rng.normal(size=(3, hidden)).astype("f4"),
        b1=np.zeros(3, "f4"),
    )
    return root


def test_good_submission_validates(tmp_path: Path) -> None:
    sub = lb.validate_submission(str(write_sub(tmp_path / "s", manifest())))
    assert sub.manifest.name == "t" and not sub.manifest.needs_review


@pytest.mark.parametrize(
    "bad",
    [
        {"schema_version": 2},
        {"name": "../evil"},
        {"licence": ""},
        {"extra": 1},
        {"envs": {}},
        {"envs": {"orbital_gym/Nope-v0": {"kind": "mlp", "weights": "weights.npz"}}},
        {"envs": {PRACTICE: {"kind": "mlp", "weights": "../weights.npz"}}},
        {"envs": {PRACTICE: {"kind": "mlp", "weights": "weights.npz", "activation": "gelu"}}},
        {"envs": {PRACTICE: {"kind": "pickle", "weights": "weights.npz"}}},
        {"envs": {PRACTICE: {"kind": "code", "entry_point": "os:system; rm"}}},
        {"envs": {"orbital_gym/ToMoon-v0": {"kind": "mlp", "weights": "weights.npz",
                                            "wrappers": {"kind": "reference_recipe"}}}},
    ],
)  # fmt: skip
def test_bad_manifests_rejected(tmp_path: Path, bad: dict[str, Any]) -> None:
    with pytest.raises(lb.SubmissionError):
        lb.validate_submission(str(write_sub(tmp_path / "s", manifest(**bad))))


def test_bad_files_rejected(tmp_path: Path) -> None:
    with pytest.raises(lb.SubmissionError, match="missing"):
        lb.validate_submission(str(tmp_path))
    (tmp_path / lb.MANIFEST).write_bytes(b"x" * (lb.MAX_MANIFEST_BYTES + 1))
    with pytest.raises(lb.SubmissionError, match="over"):
        lb.validate_submission(str(tmp_path))
    with pytest.raises(lb.SubmissionError, match="JSON"):
        lb.parse_manifest(b"{nope")
    wrong_dim = write_sub(tmp_path / "w", manifest(), obs=7)  # input width not the env's
    with pytest.raises(lb.SubmissionError, match="input width"):
        lb.validate_submission(str(wrong_dim))
    link = write_sub(tmp_path / "l", manifest())
    (link / "x.npz").symlink_to(link / "weights.npz")
    with pytest.raises(lb.SubmissionError, match="regular"):
        lb.validate_submission(str(link))
    pickled = write_sub(tmp_path / "p", manifest())
    np.savez(pickled / "weights.npz", w0=np.array([object()], dtype=object))
    with pytest.raises(lb.SubmissionError, match="weights"):
        lb.validate_submission(str(pickled))
    nan = write_sub(tmp_path / "n", manifest())
    with np.load(nan / "weights.npz") as z:
        arrs = {k: z[k] for k in z.files}
    arrs["b0"][0] = np.nan
    np.savez(nan / "weights.npz", **arrs)
    with pytest.raises(lb.SubmissionError, match="non-finite"):
        lb.validate_submission(str(nan))


def test_mlp_matches_the_sb3_actor(tmp_path: Path) -> None:
    """A fresh PPO converted to a submission acts like PPO.predict."""
    from stable_baselines3 import PPO

    env = lb.make_env_for(lb.EnvSpec(PRACTICE, "mlp", lb.WrapperSpec("reference_recipe")))
    model = PPO("MlpPolicy", env, policy_kwargs={"net_arch": [8, 8]}, device="cpu")
    model.save(str(tmp_path / "m.zip"))
    out = lb.convert_sb3(str(tmp_path / "m.zip"), str(tmp_path / "out"), PRACTICE, "c", "a", "mit")
    sub = lb.validate_submission(out)
    spec = sub.manifest.envs[PRACTICE]
    pol = lb.mlp_policy(spec, lb._load_weights(os.path.join(out, spec.weights)), env)
    obs, info = env.reset(seed=3)
    for _ in range(5):
        want, _ = model.predict(obs, deterministic=True)
        assert np.allclose(pol(obs, info), want, atol=1e-5)
        obs = env.step(want)[0]


def test_evaluator_tiny_budget_and_over_budget(tmp_path: Path) -> None:
    sub = lb.validate_submission(str(write_sub(tmp_path / "s", manifest())))
    (res,) = lb.evaluate_submission(sub, episodes=1)
    assert res.status == "ok" and res.episodes == 1 and res.terminations
    again = lb.evaluate_submission(sub, episodes=1)[0]
    assert (res.ret, res.steps) == (again.ret, again.steps)  # deterministic seeds
    spec = sub.manifest.envs[PRACTICE]
    over = lb.evaluate_env(
        PRACTICE, lambda: lb.make_env_for(spec), lambda e, ep: lambda o, i: np.zeros(3), 1, 0.0
    )
    assert over.status == "over_budget"
    rnd = lb.evaluate_baseline("random", "orbital_gym/OrbitAndReturn-v0", 1)
    assert rnd.status == "ok" and rnd.success == 0.0


def test_code_submission_waits_for_review(tmp_path: Path) -> None:
    root = tmp_path / "c"
    root.mkdir()
    m = manifest(
        envs={"orbital_gym/OrbitAndReturn-v0": {"kind": "code", "entry_point": "pol:make"}}
    )
    (root / lb.MANIFEST).write_text(json.dumps(m))
    (root / "pol.py").write_text(
        "import numpy as np\ndef make(env):\n    return lambda obs, info: np.zeros(3, 'f4')\n"
    )
    q = Queue(str(tmp_path / "data"))
    job = q.submit(str(root), local=True)
    assert job["status"] == "needs_review"
    assert q.work_once(1) is None  # not run
    q.approve(job["id"])
    done = q.work_once(1)
    assert done is not None and done["status"] == "done"


def test_queue_end_to_end(tmp_path: Path) -> None:
    """validate -> queue -> evaluate -> on the leaderboard (the v0 PPO lander, declarative)."""
    q = Queue(str(tmp_path / "data"))
    with pytest.raises(lb.SubmissionError):
        q.submit("not a repo or a path")
    with pytest.raises(lb.SubmissionError):
        q.submit(str(tmp_path))  # a local path from the web form is refused
    assert q.jobs() == []
    bad = write_sub(tmp_path / "bad", manifest(name="<"))
    with pytest.raises(lb.SubmissionError):
        q.submit(str(bad), local=True)
    assert not os.listdir(q.submissions)  # nothing left behind
    src = tmp_path / "ppo"
    shutil.copytree(SEED, src)
    job = q.submit(str(src), local=True)
    assert job["status"] == "queued"
    with pytest.raises(lb.SubmissionError):
        q.submit(str(src), local=True)  # already queued
    done = q.work_once(episodes=2)
    assert done is not None and done["status"] == "done", done
    assert q.work_once() is None  # idle
    rows = lb.leaderboard(lb.load_records(q.results), PRACTICE)
    assert [r["id"] for r in rows] == [job["id"]]
    assert rows[0]["status"] == "ok" and rows[0]["episodes"] == 2
    assert rows[0]["versions"]["protocol_version"] == lb.PROTOCOL_VERSION
    # the queue survives a restart: a crashed "running" job is re-queued
    jobs = json.loads(Path(q.path).read_text())
    jobs2 = copy.deepcopy(jobs)
    jobs2[0]["status"] = "running"
    Path(q.path).write_text(json.dumps(jobs2))
    assert Queue(q.dir).work_once(1) is not None

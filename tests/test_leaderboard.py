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
    with pytest.raises(lb.SubmissionError, match="reviewed"):
        q.approve(job["id"], "0" * 64)  # not the digest the reviewer saw
    (Path(q.submissions) / job["id"] / "pol.py").write_text("raise SystemExit  # swapped\n")
    with pytest.raises(lb.SubmissionError, match="reviewed"):
        q.approve(job["id"], job["digest"])  # the snapshot changed after review
    (Path(q.submissions) / job["id"] / "pol.py").write_text((root / "pol.py").read_text())
    q.approve(job["id"], job["digest"])
    (Path(q.submissions) / job["id"] / "pol.py").write_text("raise SystemExit  # after approval\n")
    failed = q.work_once(1)
    assert failed is not None and failed["status"] == "failed" and "changed" in failed["error"]
    (Path(q.submissions) / job["id"] / "pol.py").write_text((root / "pol.py").read_text())
    again = Queue(str(tmp_path / "data2"))
    j2 = again.submit(str(root), local=True)
    again.approve(j2["id"], j2["digest"])
    done = again.work_once(1)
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
    assert rows[0]["status"] == "partial" and rows[0]["episodes"] == 2  # not the full protocol
    assert rows[0]["versions"]["protocol_version"] == lb.PROTOCOL_VERSION
    # the queue survives a restart: a crashed "running" job is re-queued
    jobs = json.loads(Path(q.path).read_text())
    jobs2 = copy.deepcopy(jobs)
    jobs2[0]["status"] = "running"
    Path(q.path).write_text(json.dumps(jobs2))
    assert Queue(q.dir).work_once(1) is not None


def _hub_fetch(src: Path, sha: str = "a" * 40) -> Any:
    def fetch(repo: str, dest: str) -> str:
        shutil.copytree(src, dest, dirs_exist_ok=True)
        return sha

    return fetch


def _code_sub(root: Path, body: str = "x = 1") -> Path:
    root.mkdir(exist_ok=True)
    m = manifest(
        envs={"orbital_gym/OrbitAndReturn-v0": {"kind": "code", "entry_point": "pol:make"}}
    )
    (root / lb.MANIFEST).write_text(json.dumps(m))
    (root / "pol.py").write_text(f"{body}\ndef make(env):\n    return lambda o, i: o[:3] * 0\n")
    return root


def test_review_jobs_have_their_own_cap_namespace_limit_ttl_and_owner_commands(
    tmp_path: Path,
) -> None:
    from orbital_gym_baselines import leaderboard_queue as lq

    q = Queue(str(tmp_path / "data"))
    # code submissions cannot starve the queue: they hit their own cap, not MAX_OPEN_JOBS
    for i in range(lq.MAX_REVIEW_JOBS):
        src = _code_sub(tmp_path / f"c{i}", f"x = {i}")
        q.submit(f"ns{i}/m", fetch=_hub_fetch(src))
    with pytest.raises(lb.SubmissionError, match="review"):
        q.submit("other/m", fetch=_hub_fetch(_code_sub(tmp_path / "cx", "x = 99")))
    ok = write_sub(tmp_path / "ok", manifest())
    assert q.submit("free/m", fetch=_hub_fetch(ok))["status"] == "queued"
    # per-namespace limit (open jobs of any kind)
    for i in range(lq.MAX_PER_NAMESPACE - 1):
        q.submit(f"free/m{i}", fetch=_hub_fetch(ok))
    with pytest.raises(lb.SubmissionError, match="open submissions"):
        q.submit("free/last", fetch=_hub_fetch(ok))
    # the recorded commit and hashes are shown to the reviewer
    job = next(j for j in q.jobs() if j["status"] == "needs_review")
    assert job["revision"] == "a" * 40 and set(job["hashes"]) == {lb.MANIFEST, "pol.py"}
    # owner: reject one, expire the rest after the TTL; snapshots are deleted
    q.reject(job["id"])
    assert not os.path.exists(os.path.join(q.submissions, job["id"]))
    later = max(j["submitted_at"] for j in q.jobs()) + lq.REVIEW_TTL_S + 1
    expired = q.expire(now=later)
    assert len(expired) == lq.MAX_REVIEW_JOBS - 1
    assert {j["status"] for j in q.jobs() if j["id"] in expired} == {"expired"}
    with pytest.raises(KeyError):
        q.approve(expired[0], "x")


def test_fetch_hub_pins_the_commit_and_checks_sizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types

    from orbital_gym_baselines import leaderboard_queue as lq

    calls: dict[str, Any] = {}
    info = types.SimpleNamespace(sha="b" * 40, siblings=[types.SimpleNamespace(size=10)])
    state = {"write": 10}

    class Api:
        def model_info(self, repo: str, files_metadata: bool) -> Any:
            return info

    def snapshot_download(repo: str, **kw: Any) -> None:
        calls.update(kw)
        Path(kw["local_dir"], "f.npz").write_bytes(b"x" * state["write"])

    fake = types.SimpleNamespace(HfApi=Api, snapshot_download=snapshot_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    assert lq.fetch_hub("u/m", str(tmp_path)) == "b" * 40
    assert calls["revision"] == "b" * 40  # the checked commit, not the moving branch
    info.siblings = [types.SimpleNamespace(size=None)]  # unknown size is not zero
    with pytest.raises(lb.SubmissionError, match="unknown size"):
        lq.fetch_hub("u/m", str(tmp_path))
    info.siblings = [types.SimpleNamespace(size=10)]
    state["write"] = lq.MAX_HUB_BYTES + 1  # the Hub metadata lied
    with pytest.raises(lb.SubmissionError, match="download"):
        lq.fetch_hub("u/m", str(tmp_path))
    info.sha = None
    with pytest.raises(lb.SubmissionError, match="commit"):
        lq.fetch_hub("u/m", str(tmp_path))


def test_only_full_protocol_runs_are_ranked(tmp_path: Path) -> None:
    sub = lb.validate_submission(str(write_sub(tmp_path / "s", manifest())))
    quick = lb.evaluate_submission(sub, episodes=1)
    full = lb.evaluate_baseline("random", PRACTICE)
    recs = [
        lb.result_record("quick", "submission", "quick", "a", "mit", quick),
        lb.result_record("full", "baseline", "full", "a", "mit", [full]),
    ]
    rows = lb.leaderboard(recs, PRACTICE)
    assert [(r["id"], r["status"]) for r in rows] == [("full", "ok"), ("quick", "partial")]
    # a forged episode count is not enough: the episode-set hash must be the protocol's
    recs[0]["results"][0]["episodes"] = full.episodes
    assert [r["status"] for r in lb.leaderboard(recs, PRACTICE)] == ["ok", "partial"]

"""A persistent, one-at-a-time evaluation queue for the leaderboard.

State is one JSON file (`queue.json`) under a file lock; `work_once` holds a
second lock for the whole evaluation, so two workers never evaluate at once.
Statuses: queued -> running -> done | failed; `needs_review` (a code
submission) waits for `approve(job_id, reviewed_hash)`, where the hash is the
digest of the manifest and every `.py` of the local snapshot the reviewer read
(`python -m orbital_gym_baselines.leaderboard_queue --data DIR show JOB`);
`rejected` and `expired` never run. Nothing is downloaded after submit.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from .leaderboard import (
    MANIFEST,
    SubmissionError,
    evaluate_submission,
    result_record,
    validate_submission,
    write_record,
)

MAX_OPEN_JOBS = 20  # queued + running
MAX_REVIEW_JOBS = 5  # needs_review has its own cap, so it cannot starve the queue
MAX_PER_NAMESPACE = 3  # open jobs (any status) per Hub user or org
REVIEW_TTL_S = 7 * 24 * 3600  # an unreviewed code submission expires
REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,95}/[A-Za-z0-9][A-Za-z0-9._\-]{0,95}$")
MAX_HUB_BYTES = 20 * 1024 * 1024
HUB_PATTERNS = ["orbital_gym_submission.json", "*.npz", "*.py", "LICENSE*", "README.md"]


class Queue:
    def __init__(self, data_dir: str) -> None:
        self.dir = data_dir
        self.path = os.path.join(data_dir, "queue.json")
        self.results = os.path.join(data_dir, "results")
        self.submissions = os.path.join(data_dir, "submissions")
        os.makedirs(self.submissions, exist_ok=True)
        os.makedirs(self.results, exist_ok=True)

    @contextmanager
    def _lock(self, name: str, wait: bool = True) -> Iterator[bool]:
        with open(os.path.join(self.dir, name), "w") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
            except BlockingIOError:
                yield False
                return
            yield True

    @contextmanager
    def _jobs(self) -> Iterator[list[dict[str, Any]]]:
        with self._lock("queue.lock"):
            jobs: list[dict[str, Any]] = []
            if os.path.exists(self.path):
                with open(self.path) as f:
                    jobs = json.load(f)
            yield jobs
            with open(self.path + ".tmp", "w") as f:
                json.dump(jobs, f, indent=1)
            os.replace(self.path + ".tmp", self.path)

    def jobs(self) -> list[dict[str, Any]]:
        with self._jobs() as jobs:
            return [dict(j) for j in jobs]

    def submit(
        self, source: str, fetch: Callable[[str, str], str] | None = None, local: bool = False
    ) -> dict[str, Any]:
        """Validate `source` (a Hub repo id; a directory only when `local`, for
        tests and the owner's CLI, never from the web form) and queue it.
        `fetch(repo_id, dest)` downloads and returns the resolved commit sha.
        Raises SubmissionError, leaving nothing behind, when it is not valid."""
        self.expire()
        job_id = uuid.uuid4().hex[:10]
        dest = os.path.join(self.submissions, job_id)
        revision = ""
        try:
            if local and os.path.isdir(source):
                shutil.copytree(source, dest, symlinks=True)
            elif REPO_ID.match(source):
                os.makedirs(dest)
                revision = (fetch or fetch_hub)(source, dest)
            else:
                raise SubmissionError("expected a Hub repo id 'user/name' or a directory")
            sub = validate_submission(dest)
            hashes = reviewed_files(dest)
        except Exception:
            shutil.rmtree(dest, ignore_errors=True)
            raise
        review = sub.manifest.needs_review
        namespace = source.split("/")[0].lower() if revision else "local"
        with self._jobs() as jobs:
            live = [j for j in jobs if j["status"] in ("queued", "running", "needs_review")]
            n_review = sum(j["status"] == "needs_review" for j in live)
            problem = ""
            if any(j["source"] == source for j in live):
                problem = "this source is already queued"
            elif sum(j["namespace"] == namespace for j in live) >= MAX_PER_NAMESPACE:
                problem = f"{namespace} already has {MAX_PER_NAMESPACE} open submissions"
            elif review and n_review >= MAX_REVIEW_JOBS:
                problem = "too many submissions waiting for review"
            elif not review and len(live) - n_review >= MAX_OPEN_JOBS:
                problem = "the queue is full"
            if problem:
                shutil.rmtree(dest, ignore_errors=True)
                raise SubmissionError(problem)
            job = {
                "id": job_id,
                "source": source,
                "namespace": namespace,
                "revision": revision,
                "hashes": hashes,
                "digest": digest(hashes),
                "name": sub.manifest.name,
                "status": "needs_review" if review else "queued",
                "submitted_at": time.time(),
                "started_at": None,
                "finished_at": None,
                "error": "",
            }
            jobs.append(job)
        return job

    def approve(self, job_id: str, reviewed_hash: str) -> None:
        """The manual review of a code submission passed. `reviewed_hash` is the
        digest the reviewer saw for the local snapshot; refused when the files
        on disk no longer hash to it (or to what was recorded at submit)."""
        with self._jobs() as jobs:
            for j in jobs:
                if j["id"] == job_id and j["status"] == "needs_review":
                    now = digest(reviewed_files(os.path.join(self.submissions, job_id)))
                    if not (reviewed_hash == now == j["digest"]):
                        raise SubmissionError("the snapshot is not the one that was reviewed")
                    j["status"] = "queued"
                    return
        raise KeyError(job_id)

    def reject(self, job_id: str, reason: str = "rejected by the owner") -> None:
        """Owner: drop a job that has not run (queued or waiting for review)."""
        with self._jobs() as jobs:
            for j in jobs:
                if j["id"] == job_id and j["status"] in ("queued", "needs_review"):
                    j.update(status="rejected", error=reason, finished_at=time.time())
                    shutil.rmtree(os.path.join(self.submissions, job_id), ignore_errors=True)
                    return
        raise KeyError(job_id)

    def expire(self, now: float | None = None) -> list[str]:
        """Owner/housekeeping: unreviewed jobs older than the TTL expire."""
        t = time.time() if now is None else now
        gone = []
        with self._jobs() as jobs:
            for j in jobs:
                if j["status"] == "needs_review" and t - j["submitted_at"] > REVIEW_TTL_S:
                    j.update(status="expired", error="not reviewed in time", finished_at=t)
                    shutil.rmtree(os.path.join(self.submissions, j["id"]), ignore_errors=True)
                    gone.append(j["id"])
        return gone

    def work_once(self, episodes: int | None = None) -> dict[str, Any] | None:
        """Evaluate the oldest queued job; None when idle or another worker is busy."""
        self.expire()
        with self._lock("worker.lock", wait=False) as got:
            if not got:
                return None
            with self._jobs() as jobs:
                for j in jobs:  # a crashed worker leaves "running" behind
                    if j["status"] == "running":
                        j["status"] = "queued"
                job = next((j for j in jobs if j["status"] == "queued"), None)
                if job is None:
                    return None
                job["status"], job["started_at"] = "running", time.time()
                job = dict(job)
            status, error = "done", ""
            try:
                root = os.path.join(self.submissions, job["id"])
                if digest(reviewed_files(root)) != job["digest"]:
                    raise SubmissionError("the snapshot changed since it was submitted")
                sub = validate_submission(root)
                res = evaluate_submission(sub, episodes)
                m = sub.manifest
                write_record(
                    self.results,
                    result_record(job["id"], "submission", m.name, m.author, m.licence, res,
                                  job["source"], m),
                )  # fmt: skip
            except Exception as e:
                status, error = "failed", f"{type(e).__name__}: {e}"
            with self._jobs() as jobs:
                for j in jobs:
                    if j["id"] == job["id"]:
                        j.update(status=status, error=error, finished_at=time.time())
                        return dict(j)
        return None


def reviewed_files(root: str) -> dict[str, str]:
    """SHA-256 of the manifest and of every .py in the snapshot: what a reviewer reads."""
    out = {}
    for name in sorted(os.listdir(root)):
        if name == MANIFEST or name.endswith(".py"):
            with open(os.path.join(root, name), "rb") as f:
                out[name] = hashlib.sha256(f.read()).hexdigest()
    return out


def digest(hashes: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(sorted(hashes.items())).encode()).hexdigest()


def _disk_bytes(root: str) -> int:
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(root) for f in fs)


def fetch_hub(repo_id: str, dest: str) -> str:
    """Download only the manifest, weights and code files of a Hub model repo at
    one resolved commit (returned), after a size check from the Hub's metadata
    and another on what actually landed on disk. Needs `huggingface_hub`."""
    from huggingface_hub import HfApi, snapshot_download

    info = HfApi().model_info(repo_id, files_metadata=True)
    sha = info.sha
    if not sha:
        raise SubmissionError("the Hub gave no commit for this repo")
    siblings = info.siblings or []
    if len(siblings) > 200 or any(s.size is None for s in siblings):
        raise SubmissionError("the repo has too many files or files of unknown size")
    if sum(s.size or 0 for s in siblings) > MAX_HUB_BYTES:
        raise SubmissionError("the repo is over the size limit (20 MB, 200 files)")
    snapshot_download(repo_id, revision=sha, local_dir=dest, allow_patterns=HUB_PATTERNS)
    shutil.rmtree(os.path.join(dest, ".cache"), ignore_errors=True)  # the Hub client's bookkeeping
    if _disk_bytes(dest) > MAX_HUB_BYTES:
        raise SubmissionError("the download is over the size limit")
    return str(sha)


def main(argv: list[str] | None = None) -> None:
    """Owner commands: list, show (what to review), approve, reject, expire."""
    import argparse

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("cmd", choices=["list", "show", "approve", "reject", "expire"])
    ap.add_argument("job", nargs="?")
    ap.add_argument("reviewed_hash", nargs="?", help="approve: the digest shown by `show`")
    a = ap.parse_args(argv)
    q = Queue(a.data)
    if a.cmd == "list":
        for j in q.jobs():
            print(j["id"], j["status"], j["namespace"], j["name"], j["source"])
    elif a.cmd == "expire":
        print(q.expire())
    elif a.cmd == "reject":
        q.reject(a.job)
    elif a.cmd == "show":
        j = next(j for j in q.jobs() if j["id"] == a.job)
        root = os.path.join(q.submissions, a.job)
        print(
            f"source {j['source']}  commit {j['revision'] or '(local)'}\nread the files in {root}"
        )
        for name, h in j["hashes"].items():
            print(f"  {h}  {name}")
        print(f"digest (pass to approve): {j['digest']}")
    else:
        q.approve(a.job, a.reviewed_hash)


if __name__ == "__main__":
    main()

"""A persistent, one-at-a-time evaluation queue for the leaderboard.

State is one JSON file (`queue.json`) under a file lock; `work_once` holds a
second lock for the whole evaluation, so two workers never evaluate at once.
Statuses: queued -> running -> done | failed; `needs_review` (a code
submission) waits for `approve`; `rejected` never runs.
"""

from __future__ import annotations

import fcntl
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
    SubmissionError,
    evaluate_submission,
    result_record,
    validate_submission,
    write_record,
)

MAX_OPEN_JOBS = 20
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
        self, source: str, fetch: Callable[[str, str], None] | None = None, local: bool = False
    ) -> dict[str, Any]:
        """Validate `source` (a Hub repo id; a directory only when `local`, for
        tests and the owner's CLI, never from the web form) and queue it.
        Raises SubmissionError, leaving nothing behind, when it is not valid."""
        job_id = uuid.uuid4().hex[:10]
        dest = os.path.join(self.submissions, job_id)
        try:
            if local and os.path.isdir(source):
                shutil.copytree(source, dest, symlinks=True)
            elif REPO_ID.match(source):
                os.makedirs(dest)
                (fetch or fetch_hub)(source, dest)
            else:
                raise SubmissionError("expected a Hub repo id 'user/name' or a directory")
            sub = validate_submission(dest)
        except Exception:
            shutil.rmtree(dest, ignore_errors=True)
            raise
        with self._jobs() as jobs:
            open_ = [j for j in jobs if j["status"] in ("queued", "running", "needs_review")]
            if len(open_) >= MAX_OPEN_JOBS or any(j["source"] == source for j in open_):
                shutil.rmtree(dest, ignore_errors=True)
                raise SubmissionError("queue full, or this source is already queued")
            job = {
                "id": job_id,
                "source": source,
                "name": sub.manifest.name,
                "status": "needs_review" if sub.manifest.needs_review else "queued",
                "submitted_at": time.time(),
                "started_at": None,
                "finished_at": None,
                "error": "",
            }
            jobs.append(job)
        return job

    def approve(self, job_id: str) -> None:
        """The manual review of a code submission passed (CLI/owner only)."""
        with self._jobs() as jobs:
            for j in jobs:
                if j["id"] == job_id and j["status"] == "needs_review":
                    j["status"] = "queued"
                    return
        raise KeyError(job_id)

    def work_once(self, episodes: int | None = None) -> dict[str, Any] | None:
        """Evaluate the oldest queued job; None when idle or another worker is busy."""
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
                sub = validate_submission(os.path.join(self.submissions, job["id"]))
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


def fetch_hub(repo_id: str, dest: str) -> None:
    """Download only the manifest, weights and code files of a Hub model repo,
    after a size check. Needs `huggingface_hub`; never used for local paths."""
    from huggingface_hub import HfApi, snapshot_download

    info = HfApi().model_info(repo_id, files_metadata=True)
    sizes = [s.size or 0 for s in info.siblings or []]
    if sum(sizes) > MAX_HUB_BYTES or len(sizes) > 200:
        raise SubmissionError("the repo is over the size limit (20 MB, 200 files)")
    snapshot_download(repo_id, local_dir=dest, allow_patterns=HUB_PATTERNS)
    shutil.rmtree(os.path.join(dest, ".cache"), ignore_errors=True)  # the Hub client's bookkeeping

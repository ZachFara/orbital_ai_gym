"""Replaying a pilot's stored actions reproduces its whole flight (MIT-979): catches drift over full missions."""

from __future__ import annotations

import pytest

from tests import replays
from tests.parity import diff, report


@pytest.mark.parametrize(
    "env_id",
    [
        pytest.param(i, marks=pytest.mark.slow) if i == "orbital_gym/ToMars-v0" else i
        for i in replays.IDS
    ],
)
def test_replay_matches_golden(env_id: str) -> None:
    gold = replays.load(env_id)
    run = replays.fly(env_id, gold["actions"])
    for k in ("termination", "success", "steps"):
        assert run[k] == gold[k], k
    changes = diff(
        {"return": gold["return"], "trace": gold["trace"]},
        {"return": run["return"], "trace": run["trace"]},
        "",
        replays.tolerance(env_id),
    )
    assert not changes, (
        f"{env_id} drifted from its replay ({len(changes)} differences):\n{report(changes)}\n"
        "If intended: python tools/update_replays.py, and say why in the PR."
    )

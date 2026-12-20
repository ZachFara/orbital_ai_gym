"""Score parity: trajectories and benchmark rows must not move by accident
(MIT-893). A deliberate change regenerates the goldens in the same PR:
`python tools/update_goldens.py` prints exactly what moved.

Fast cases run in `make check`; `make parity` adds the slow ones (Mars, the
practice envs whose state banks build on first use)."""

from __future__ import annotations

from typing import Any

import pytest
from orbital_gym_baselines.benchmark import ENV_IDS

from tests import parity
from tests.parity import diff, report

SLOW = {
    "orbital_gym/ToMars-v0",
    "orbital_gym/MoonLandingFromOrbit-v0",
    "orbital_gym/MarsLandingFromOrbit-v0",
    "orbital_gym/MoonLandingFromOrbit-v1",
}


def _params() -> list[Any]:
    return [pytest.param(i, marks=pytest.mark.slow) if i in SLOW else i for i in ENV_IDS]


def _check(env_id: str, section: str, new: object) -> None:
    __tracebackhide__ = True
    golden = parity.load(env_id)
    changes = diff(golden[section], new, section, parity.OBS_TOL)
    assert not changes, (
        f"{env_id} drifted from tests/golden/{parity.stem(env_id)}.json ({len(changes)} differences):\n"
        f"{report(changes)}\nIf intended: python tools/update_goldens.py, and say why in the PR."
    )


@pytest.mark.parametrize("env_id", _params())
@pytest.mark.parametrize("kind", ["uniform", "climb"])
def test_trajectory_fingerprint(env_id: str, kind: str) -> None:
    _check(env_id, f"trajectory_{kind}", parity.trajectory(env_id, kind))


@pytest.mark.parametrize("env_id", _params())
def test_autopilot_rows(env_id: str) -> None:
    _check(env_id, "autopilot", parity.autopilot_rows(env_id))


@pytest.mark.slow
def test_reference_ppo_returns() -> None:
    if not (parity.models_dir() / parity.PPO_MODEL).exists():
        pytest.skip(
            f"no checkpoint {parity.PPO_MODEL} under {parity.models_dir()} (ORBITAL_MODELS_DIR)"
        )
    golden = parity.load("ppo_reference")
    changes = diff(golden, parity.ppo_reference(), "ppo")
    assert not changes, f"reference PPO drifted:\n{report(changes)}"

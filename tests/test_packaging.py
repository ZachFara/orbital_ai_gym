"""Both packages share one version (VERSION), the baselines pin the env package, the licences match."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAMES = ("orbital-gym", "orbital-gym-baselines")


def _pyproject(name: str) -> str:
    return (ROOT / "packages" / name / "pyproject.toml").read_text()


def test_both_packages_carry_the_VERSION_file() -> None:
    version = (ROOT / "VERSION").read_text().strip()
    for name in NAMES:
        found = re.search(r'(?m)^version = "(.*)"$', _pyproject(name))
        assert found and found.group(1) == version, name


def test_baselines_pin_the_env_package_compatibly() -> None:
    version = (ROOT / "VERSION").read_text().strip()
    major = int(version.split(".")[0])
    assert f'"orbital-gym>={version},<{major + 1}"' in _pyproject("orbital-gym-baselines")


def test_licence_is_the_same_file_everywhere() -> None:
    root = (ROOT / "LICENSE").read_bytes()
    assert all((ROOT / "packages" / n / "LICENSE").read_bytes() == root for n in NAMES)

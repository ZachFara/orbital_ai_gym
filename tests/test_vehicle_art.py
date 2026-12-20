"""The vehicle geometry is derived from the Rocket preset: each mission's stack differs."""

from __future__ import annotations

import math

import pytest

from orbital_gym.presets import ROCKETS
from orbital_gym.vehicle_art import build_vehicle, plume


@pytest.mark.parametrize("name", ["easy", "moon", "mars", "earth"])
def test_stages_follow_the_preset(name: str) -> None:
    rocket = ROCKETS[name]
    art = build_vehicle(rocket)
    assert len(art.stages) == len(rocket.stages)
    x = 0.0
    for s, st in zip(art.stages, rocket.stages, strict=True):
        assert s.x0 == pytest.approx(x)
        d = 2.0 * math.sqrt(st.cd_area / math.pi)
        assert s.diameter == pytest.approx(d) or (
            name == "moon" and s.diameter > d
        )  # the lander is wide
        x += s.length
    assert art.length_from(0) > x  # plus the nose
    assert art.length_from(1) < art.length_from(0)


def test_missions_look_distinct() -> None:
    arts = {n: build_vehicle(ROCKETS[n]) for n in ("easy", "moon", "mars")}
    assert len(arts["mars"].stages) == 3
    assert len({round(a.length_from(0), 1) for a in arts.values()}) == 3
    assert arts["moon"].stages[-1].taper < 1.0 and arts["easy"].stages[-1].taper == 1.0
    assert arts["moon"].palette != arts["mars"].palette


def test_plume_grows_with_throttle_and_widens_in_vacuum() -> None:
    art = build_vehicle(ROCKETS["easy"])
    assert plume(art, 0, 1.0, 0.0)[0] > plume(art, 0, 0.2, 0.0)[0]
    assert plume(art, 0, 1.0, 1.0)[1] > plume(art, 0, 1.0, 0.0)[1]

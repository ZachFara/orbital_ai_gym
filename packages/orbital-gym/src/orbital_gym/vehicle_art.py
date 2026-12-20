"""Vehicle art: an original rocket per mission, generated from the Rocket preset.

Stage lengths and diameters come from the stage data (propellant mass sets the
tank length, the drag area sets the diameter), so the two-stage easy/earth
vehicle, the moon vehicle (big stage plus a lander) and the Mars three-stage
stack look different. Everything is in metres in the rocket frame (+x = nose,
base of the stack at 0). Imports presets only, so the rendering layer stays a view.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .presets import Rocket

TANK_DENSITY = 150.0  # kg of propellant per m^3 of tank, incl. structure and ullage
BAY = 1.6  # m of engine bay under each tank, per metre of stage diameter / 2
NOSE_RATIO = {"moon": 0.7, "mars": 0.9}  # nose length / top-stage diameter (default 1.8)
BLUNT_TIP = {"moon": 0.45, "mars": 0.35}  # capsule-style flat nose: tip width / base width
LANDER_WIDTH = 1.4  # the moon lander is a wide, tapering stage

# livery per rocket name: (body, accent stripe, interstage); original colours
PALETTES: dict[str, tuple[tuple[int, int, int], ...]] = {
    "easy": ((232, 234, 240), (214, 84, 70), (60, 64, 78)),
    "earth": ((232, 234, 240), (70, 130, 214), (60, 64, 78)),
    "moon": ((214, 218, 226), (240, 190, 70), (70, 72, 84)),
    "mars": ((226, 214, 204), (214, 120, 70), (74, 62, 60)),
}


@dataclass(frozen=True)
class StageArt:
    x0: float  # m, base of this stage above the base of the full stack
    length: float  # m
    diameter: float  # m
    taper: float  # top width / base width (<1: a lander tapers to its roof)


@dataclass(frozen=True)
class VehicleArt:
    stages: tuple[StageArt, ...]
    nose: float  # m, cone on top of the last stage
    tip: float  # nose tip width / nose base width (0 = pointed)
    leg_span: float  # m, half-width of the deployed legs on the last stage
    palette: tuple[tuple[int, int, int], ...]

    def length_from(self, stage: int) -> float:
        """Length (m) of the stack that is left once stages below `stage` are gone."""
        return self.stages[-1].x0 + self.stages[-1].length + self.nose - self.stages[stage].x0


def build_vehicle(rocket: Rocket) -> VehicleArt:
    stages, x = [], 0.0
    n = len(rocket.stages)
    for i, s in enumerate(rocket.stages):
        d = 2.0 * math.sqrt(s.cd_area / math.pi)  # cd_area read as a frontal area
        length = s.prop_mass / (TANK_DENSITY * s.cd_area) + BAY * d / 2.0
        lander = i == n - 1 and n > 1 and rocket.name == "moon"
        stages.append(
            StageArt(x, length, d * (LANDER_WIDTH if lander else 1.0), 0.6 if lander else 1.0)
        )
        x += length
    top = stages[-1]
    return VehicleArt(
        tuple(stages),
        NOSE_RATIO.get(rocket.name, 1.8) * top.diameter * top.taper,
        BLUNT_TIP.get(rocket.name, 0.0),
        0.9 * top.diameter,
        PALETTES.get(rocket.name, PALETTES["easy"]),
    )


def _stage_polys(art: VehicleArt, i: int) -> list[tuple[str, list[tuple[float, float]]]]:
    """(colour role, polygon in rocket-frame metres) for stage `i`, back to front."""
    s = art.stages[i]
    r0, r1 = s.diameter / 2.0, s.diameter / 2.0 * s.taper
    x0, x1 = s.x0, s.x0 + s.length
    polys: list[tuple[str, list[tuple[float, float]]]] = []
    if i < len(art.stages) - 1 or i == 0:  # booster fins
        f = 0.5 * s.diameter
        for sg in (1, -1):
            polys.append(
                (
                    "interstage",
                    [
                        (x0, sg * r0),
                        (x0 + 0.3 * s.length, sg * r0),
                        (x0 - 0.12 * s.length, sg * (r0 + f)),
                    ],
                )
            )
    polys.append(("body", [(x0, r0), (x1, r1), (x1, -r1), (x0, -r0)]))
    polys.append(
        (
            "stripe",
            [
                (x0 + 0.1 * s.length, r0),
                (x0 + 0.2 * s.length, r0),
                (x0 + 0.2 * s.length, -r0),
                (x0 + 0.1 * s.length, -r0),
            ],
        )
    )
    if i < len(art.stages) - 1:  # interstage ring where the next stage sits
        polys.append(
            (
                "interstage",
                [(x1 - 0.06 * s.length, r1), (x1, r1), (x1, -r1), (x1 - 0.06 * s.length, -r1)],
            )
        )
    else:
        polys.append(
            (
                "body",
                [
                    (x1 - 0.01, r1),
                    (x1 + art.nose, r1 * art.tip),
                    (x1 + art.nose, -r1 * art.tip),
                    (x1 - 0.01, -r1),
                ],
            )
        )
    return polys


def draw_stage(pg: Any, surf: Any, at: Any, art: VehicleArt, i: int, legs: bool = False) -> None:
    """Draw stage `i` with `at(fx, fy)` mapping rocket metres to screen."""
    body, stripe, inter = art.palette
    colour = {"body": body, "stripe": stripe, "interstage": inter}
    for role, poly in _stage_polys(art, i):
        pg.draw.polygon(surf, colour[role], [at(*p) for p in poly])
    if legs and i == len(art.stages) - 1:
        s = art.stages[i]
        r0, span = s.diameter / 2.0, art.leg_span
        for sg in (1, -1):
            pg.draw.line(
                surf,
                inter,
                at(s.x0 + 0.45 * s.length, sg * r0),
                at(s.x0 - 0.4, sg * (r0 + span)),
                3,
            )
            pg.draw.line(
                surf,
                inter,
                at(s.x0 - 0.4, sg * (r0 + span) - sg * 0.6),
                at(s.x0 - 0.4, sg * (r0 + span) + sg * 0.6),
                3,
            )


def plume(art: VehicleArt, stage: int, throttle: float, vacuum: float) -> tuple[float, float]:
    """(length, half-width) in metres of the exhaust plume: it grows with the
    throttle and fans out as the air thins (`vacuum` 0 = sea level, 1 = space)."""
    d = art.stages[stage].diameter
    return d * (1.0 + 3.0 * throttle), 0.5 * d * (0.55 + 0.9 * vacuum)

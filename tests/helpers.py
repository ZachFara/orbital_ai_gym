"""Small shared test helpers."""

from __future__ import annotations

from typing import Any


def teleport(
    env: Any, x: float, y: float, vx: float, vy: float, theta: float | None = None
) -> None:
    """Put the vehicle anywhere with a given velocity and refresh `env.state`."""
    env.sim.place(x, y, vx, vy, theta)
    env.refresh_state()

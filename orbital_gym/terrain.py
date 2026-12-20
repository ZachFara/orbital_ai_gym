"""Seeded, deterministic surface relief (MIT-905), the same maths as
web/src/render/terrain.ts so the Python and browser viewers draw the same
hills. Visual only: the physics surface stays a sphere."""

from __future__ import annotations

import math

_M = 0xFFFFFFFF


def _hash(seed: int, i: int) -> float:
    h = ((i * 0x27D4EB2D) ^ (seed * 0x165667B1)) & _M
    h = ((h ^ (h >> 15)) * 0x85EBCA6B) & _M
    h = ((h ^ (h >> 13)) * 0xC2B2AE35) & _M
    return ((h ^ (h >> 16)) & _M) / 4294967296.0


def seed_of(name: str) -> int:
    h = 2166136261
    for ch in name:
        h = ((h ^ ord(ch)) * 16777619) & _M
    return h


def _noise(seed: int, x: float) -> float:
    i = math.floor(x)
    f = x - i
    u = f * f * (3 - 2 * f)
    return _hash(seed, i) * (1 - u) + _hash(seed, i + 1) * u


def relief_amplitude(radius: float) -> float:
    """Relief amplitude (m): small enough not to mislead, scaled gently with size."""
    return max(25.0, min(140.0, radius * 2.5e-4))


def ridge_height(
    seed: int, arc: float, amp: float, layer: int = 0, flat_at: tuple[float, ...] = ()
) -> float:
    """Height (m, >= 0) of the ridge line at `arc` metres along the surface;
    `flat_at` arc positions (pad, landing site) are kept clear."""
    s = seed + layer * 7919
    n = (
        0.5 * _noise(s, arc / 1900)
        + 0.28 * _noise(s + 1, arc / 620)
        + 0.14 * _noise(s + 2, arc / 170)
        + 0.08 * _noise(s + 3, arc / 45)
    )
    flat = 1.0
    for f in flat_at:
        flat = min(flat, min(1.0, max(0.0, (abs(arc - f) - 120) / 500)))
    return amp * n * (1 - 0.35 * layer) * flat

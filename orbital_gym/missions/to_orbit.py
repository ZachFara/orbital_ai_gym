"""TwoStageToOrbit: a 2D two-stage-rocket-to-orbit Gymnasium environment.

The world is a planet-centered 2D plane. You launch from the surface at
position (0, R) with the rocket pointing straight up. Below the atmosphere
cutoff the reward is altitude gained; above it the reward is time spent up
there. Since fuel is finite, the only way to keep collecting the duration
reward is to be moving sideways fast enough to orbit -- the reward function
teaches the gravity turn by itself.

Action space (Box, [-1, 1]), with attitude_control=True (the default):
    a[0]     throttle command, mapped to [0, 1] -- OR, with hover_control=True,
             a hover-relative command: throttle = hover * exp(a[0] * HOVER_K),
             so a[0]=0 is exactly the throttle that cancels local gravity (a
             free hover) and a[0] is symmetric decelerate/descend about it.

             This matters on the high-thrust upper stage: hover throttle is
             ~0.11 there (thrust-to-weight ~9), so with raw throttle the entire
             soft landing lives in a razor-thin band and any action noise is a
             crash. Centering the action on hover puts the safe touchdown at a
             fixed, learnable a[0]=0 regardless of thrust-to-weight, which is
             what makes the knife-edge landing learnable at all.
    a[1:3]   desired thrust DIRECTION in the local frame (radial, tangential);
             the env slews the attitude toward it at up to max_turn_rate. A
             near-zero vector holds the current attitude.
    a[3]     (only when auto_stage=False) fire staging when > 0

Commanding a direction rather than a turn rate matters more than it looks.
With a rate command the attitude is an open-loop integrator: a small, steady
error accumulates until the thrust vector is badly misaligned, which turns a
retro burn into an escape burn. A cloned or half-trained policy could hold a
0.010-MSE fit to the expert and still fly the rocket away from the moon. As a
direction, attitude is a set-point the env closes the loop on, so the same
action error stays a small pointing error instead of compounding.

Legacy rate control (attitude_control=False) keeps the old two-channel layout:
    a[1]  attitude turn-rate command, mapped to [-max_turn_rate, +max_turn_rate]

Observation (Box(9,), float32), all normalized:
    0  altitude / space_altitude
    1  radial (vertical) velocity / v_ref
    2  tangential (horizontal) velocity / v_ref, positive = "east" (+x at pad)
    3  sin(pitch)   pitch = attitude angle above the local horizon
    4  cos(pitch)
    5  propellant fraction remaining in the current stage
    6  current stage index / (num_stages - 1)
    7  current mass / launch mass
    8  fraction of the episode time limit elapsed

where v_ref is the circular orbital velocity just above the atmosphere.

Reward:
    climb  potential-based: climb_reward * d(min(alt, cutoff)) / cutoff.
           Sums to exactly `climb_reward` for reaching the cutoff, refunds on
           the way back down, so it cannot be farmed by hopping.
    space  space_rate per second while altitude > cutoff.
    orbit  orbit_rate per second while in a stable orbit (periapsis above the
           cutoff), scaled by circularity: max(0, 1 - ecc / orbit_ecc_scale).
           Without this term a barely-bound ellipse flung out to a huge
           apoapsis collects the space reward exactly as well as a tidy
           circular orbit; with it, circularizing roughly doubles the pay.
    turn   -turn_penalty per second, scaled by |turn command|. A whisper of
           control cost, applied in step() for every mission, so policies
           don't tumble end over end whenever attitude doesn't matter.
    crash  -crash_penalty on impact above crash_speed.

Termination: crash, gentle landing after flight, guaranteed escape
(hyperbolic trajectory above the atmosphere with no propellant left -- this
closes the "burn straight up and cruise to infinity" exploit), and optionally
stable orbit (periapsis above the atmosphere) with a bonus equal to the
duration-plus-orbit reward the agent would have collected by coasting to the
time limit at its current circularity.
Truncation at max_episode_steps (handled internally).
"""

from __future__ import annotations

from typing import Any

from ..simulation import Simulation, StepSummary
from .base import Mission


class OrbitMission(Mission):
    """Launch into a stable orbit (TwoStageToOrbit)."""

    def __init__(self, *, terminate_on_orbit: bool = False, **base: Any) -> None:
        super().__init__(**base)
        self.terminate_on_orbit = terminate_on_orbit

    def _progress(
        self, sim: Simulation, s: StepSummary, termination: str | None
    ) -> tuple[float, str | None]:
        return self.ascent_reward(sim, s), termination

    def step(self, sim: Simulation, s: StepSummary) -> tuple[float, str | None]:
        reward, termination = super().step(sim, s)
        if termination is None and self.terminate_on_orbit and s.alt_after > self.cutoff:
            peri, _apo, energy, ecc = sim.elements()
            if energy < 0.0 and peri > self.cutoff:
                remaining = max(0, self.max_episode_steps - sim.steps)
                circ = max(0.0, 1.0 - ecc / self.orbit_ecc_scale)
                reward += (self.space_rate + self.orbit_rate * circ) * sim.step_duration * remaining
                termination = "orbit"
        return reward, termination

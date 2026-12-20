"""The pilots live in the package; the demo script only re-exports them."""

from orbital_gym.registry import two_stage_to_orbit
from orbital_gym_baselines import autopilots


def test_package_exports_every_pilot() -> None:
    for name in autopilots.__all__:
        assert hasattr(autopilots, name)
    env = two_stage_to_orbit()
    env.reset()
    assert autopilots.Autopilot(env).mode == "ascend"


def test_demo_script_reexports_the_pilots() -> None:
    from scripts import autopilot_demo

    assert autopilot_demo.MoonAutopilot is autopilots.MoonAutopilot
    assert autopilot_demo.MarsAutopilot is autopilots.MarsAutopilot

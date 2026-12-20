"""The benchmark protocol is fixed, the baselines run on every kind of env,
and the autopilot rows are what the pilots are known to do."""

from __future__ import annotations

import orbital_gym  # noqa: F401
from orbital_gym_baselines.benchmark import ENV_IDS, protocol, run, table


def test_protocol_is_fixed_and_distinct_per_env() -> None:
    for env_id in ENV_IDS:
        eps = protocol(env_id)
        assert eps == protocol(env_id)  # deterministic
        assert len({(e.seed, e.site) for e in eps}) == len(eps)
    assert all(e.site is not None for e in protocol("orbital_gym/ToMoon-v0"))
    assert all(e.site is None for e in protocol("orbital_gym/OrbitAndReturn-v0"))
    assert len(protocol("orbital_gym/MoonLandingFromOrbit-v0", 4)) == 4


def test_autopilot_rows_land_and_random_rows_do_not() -> None:
    pad = run("orbital_gym/OrbitAndReturn-v0", "autopilot", episodes=1)
    assert pad is not None and pad.success == 1.0 and pad.terminations == {"landed_on_pad": 1}
    moon = run("orbital_gym/MoonLandingFromOrbit-v0", "autopilot", episodes=2)
    assert moon is not None and moon.episodes == 2
    assert all(t.startswith("landed_moon") for t in moon.terminations)
    rnd = run("orbital_gym/TwoStageToOrbit-v0", "random", episodes=2)
    assert rnd is not None and rnd.success == 0.0
    assert run("orbital_gym/ToMoon-v0", "ppo") is None  # no model given: no row
    md = table([pad, moon, rnd])
    assert md.count("\n") == 4 and "`orbital_gym/OrbitAndReturn-v0` | autopilot | 1 | 100%" in md


def test_replace_table_swaps_only_the_marked_block() -> None:
    from orbital_gym_baselines.benchmark import TABLE_END, TABLE_START, replace_table

    text = f"before\n{TABLE_START}\nold\n{TABLE_END}\nafter\n"
    assert replace_table(text, "new") == f"before\n{TABLE_START}\nnew\n{TABLE_END}\nafter\n"


def test_phase_obs_flies_a_policy_trained_with_the_phase_channels() -> None:
    """MIT-999: `make_env(..., phase_obs=True)` adds the 4 deorbit-phase channels (v4 policies)."""
    from orbital_gym_baselines.benchmark import make_env

    mars = "orbital_gym/MarsLandingFromOrbit-v0"
    plain = make_env(mars, aids=True).observation_space.shape
    phase = make_env(mars, aids=True, phase_obs=True).observation_space.shape
    assert plain == (52,) and phase == (56,)


def test_replace_table_keeps_hand_added_rows() -> None:
    from orbital_gym_baselines.benchmark import TABLE_END, TABLE_START, replace_table

    hdr = "| env | policy |\n|---|---|\n"
    a, b = "orbital_gym/TwoStageToOrbit-v0", "orbital_gym/ToMoon-v0"
    old = f"{TABLE_START}\n{hdr}| `{a}` | random | old |\n| `{a}` | sac (best) | hand |\n| `{b}` | random | old |\n{TABLE_END}"
    new = f"{hdr}| `{a}` | random | new |\n| `{a}` | ppo | new |\n| `{b}` | random | new |"
    rows = replace_table(old, new).splitlines()[3:-1]
    assert rows == [
        f"| `{a}` | random | new |",
        f"| `{a}` | ppo | new |",
        f"| `{a}` | sac (best) | hand |",
        f"| `{b}` | random | new |",
    ]

# Contributing

## Setup

```bash
git clone https://github.com/ZachFara/orbital_ai_gym && cd orbital_ai_gym
make setup        # uv venv + both packages editable, with the render, train and dev extras
make hooks        # pre-commit: runs `make check`, and the commit-message rule
```

## One check

`make check` is the only gate; pre-commit and CI run exactly it: `ruff format --check`, `ruff check`,
`mypy`, `vulture`, `import-linter` (the env never imports the baselines), `tools/check_layout.py`
(every tracked file lives in an allowed place) and the fast tests. Keep it green; rules are tightened,
never loosened, without a decision record (0002, 0003).

```bash
make check     # the gate
make fmt       # apply the formatter and safe fixes
make parity    # the slow cases: Mars, practice envs, reference PPO
make wheels    # build both wheels, smoke them in a clean venv
```

## The parity gate

`tests/test_parity.py` pins every env's trajectory and every autopilot's rows against `tests/golden/`;
`tests/test_replays.py` does the same for recorded flights, and the TypeScript port in `web/` is held to
the same goldens. A change that moves a number is deliberate: run `python tools/update_goldens.py` (or
`tools/update_replays.py`) and explain the diff in the PR. A pilot or env change that moves a benchmark row
is also a README diff: `python scripts/benchmark.py --update README.md docs/benchmark.md`.

## Commits and branches

Conventional Commits (decision 0004): `type(scope): subject`, type one of `feat fix chore docs style refactor perf
test build ci`, subject at most 72 characters, checked by the `commit-msg` hook and CI. One task per branch
(`feat/...`, `fix/...`, `chore/...`, `docs/...`), merged through a pull request; `master` is protected and needs
the `check` and `commits` jobs.

## Decisions

Anything that changes an interface, the protocol or a standing rule gets a short record in
[`decisions/`](decisions/) (context, decision, consequences) in the same PR. Read the existing ones first:
ids and versioning (0006, 0011, 0015), benchmark (0009), training aids (0012), landing rules (0010).

## Developer tools

`scripts/snapshot.py` flies any registered env headless and saves PNG keyframes, a 3 x 4 contact sheet and a
per-step camera log, to judge UI and camera changes without a display (`--pilot random` or `--pilot ppo PATH`
pick another pilot):

```bash
python scripts/snapshot.py --env orbital_gym/ToMoon-v1 --site 45 --out /tmp/snap   # then open /tmp/snap/sheet.png
```

`scripts/fly_manual.py` flies by hand (arrows steer, space toggles throttle, `s` stages, 1/2/3 time warp). The
camera is Auto by default (close-ups at the pad and at every touchdown); the mouse wheel, a drag or `+`/`-`
switch to Manual and `F` returns to the rocket; `T` toggles the target arrow and the predicted-touchdown marker.

The browser port lives in `web/` (see its README); hosting is not set up yet (decision 0014).

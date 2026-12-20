# 0015 Releases: one version, two packages, a tag publishes both

## Context

Two packages ship from this repository (decision 0011): `orbital-gym`
(the environments) and `orbital-gym-baselines` (pilots, RL aids, benchmark).
They are listed among Gymnasium's third-party environments and installed with
`pip install orbital-gym` / `pip install orbital-gym-baselines`. The owner
publishes; agents prepare (no external publishing without the owner).
This supersedes PR #15, which predates the split.

## Decision

- **One version.** `VERSION` at the repository root is the source of truth;
  `tools/set_version.py` writes it into both `pyproject.toml` files and into
  the baselines' dependency `orbital-gym>=X,<MAJOR+1`; `tests/test_packaging.py`
  (in `make check`) fails on drift. Both packages are at `1.0.0.dev0` until
  the first release. `orbital_gym.__version__` is read from the installed
  metadata.
- **A release is a tag `vX.Y.Z` on `master`** (the tag must equal `VERSION`).
  `.github/workflows/release.yml` runs only on version tags: it reuses the
  `check` workflow (check, parity, wheels, web, commits) as a gate, builds the
  sdist and wheel of both packages, smokes the orbital-gym wheel alone in a
  clean venv and then with the baselines wheel (`tools/wheel_smoke.sh`),
  uploads all four files to PyPI by trusted publishing (environment `pypi`,
  no token in the repository), then attaches them to a GitHub release.
  Nothing is uploaded from a laptop and there is no TestPyPI step.
- **Ids are namespaced.** Every id is registered as `orbital_gym/<Name>-vN`,
  Gymnasium's convention for third-party packages. The un-namespaced ids were
  dropped, with no deprecated aliases (pre-launch, owner's decision); the
  version suffix rules of decision 0006 are unchanged. Golden and replay
  files keep their names (`tests/golden/ToMoon-v1.json`): files are named by
  the id without its namespace. The web app's links use the short form
  (`#env=ToMoon-v1`) and also accept the namespaced one.
- Licence: MIT, as in `LICENSE` (copied into each package directory so the
  sdists carry it; a test keeps the copies identical).

## Consequences

- The owner registers `orbital-gym` and `orbital-gym-baselines` on PyPI, each
  with this repository, `release.yml` and the environment `pypi` as trusted
  publisher, confirms the licence, then pushes the tag.
- `orbital-gym-baselines` can only be released with a matching `orbital-gym`:
  the major version moves for both together.
- The reference checkpoint, the Colab quickstart and the Hub model card are
  release assets handled by the listing tickets, not by this workflow.

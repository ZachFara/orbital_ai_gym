PY ?= .venv/bin/python
RUFF ?= .venv/bin/ruff
MYPY ?= .venv/bin/mypy
VULTURE ?= .venv/bin/vulture
LINT_IMPORTS ?= .venv/bin/lint-imports
PYTEST ?= .venv/bin/pytest

SRC = packages scripts tests tools space

.PHONY: check parity wheels fmt setup hooks

# The one check. Pre-commit and CI run exactly this target.
check:
	$(RUFF) format --check $(SRC)
	$(RUFF) check $(SRC)
	$(MYPY) $(SRC)
	$(VULTURE) packages scripts tools --min-confidence 80
	$(LINT_IMPORTS)
	$(PY) tools/check_layout.py
	SDL_VIDEODRIVER=dummy $(PYTEST) -q

# Everything `check` skips: the slow parity cases (Mars, practice envs, reference PPO).
# CI runs this after `check`.
parity:
	SDL_VIDEODRIVER=dummy $(PYTEST) -q -m slow tests/test_parity.py tests/test_replays.py

# Build both wheels and sdists; smoke the orbital-gym wheel alone in a clean venv, then with the baselines.
wheels:
	tools/wheel_smoke.sh

# Apply the formatter and ruff's safe fixes.
fmt:
	$(RUFF) format $(SRC)
	$(RUFF) check --fix $(SRC)

# Create the virtualenv with every extra (uses uv).
setup:
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) -e ".[dev,train,render]"

# Install the git hooks (pre-commit runs `make check`, commit-msg checks the message).
hooks:
	.venv/bin/pre-commit install --hook-type pre-commit --hook-type commit-msg

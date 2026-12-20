"""Run by tools/wheel_smoke.sh inside a clean venv holding only the orbital-gym
wheel (no baselines, no pygame, no stable-baselines3): every registered id
makes, resets and takes 10 steps."""

from __future__ import annotations

import ast
import re
import sys
from importlib.metadata import files, requires
from pathlib import Path

import gymnasium as gym
import numpy as np
import orbital_gym  # noqa: F401  (registers the ids)

for mod in ("orbital_gym_baselines", "pygame", "stable_baselines3"):
    assert mod not in sys.modules, f"{mod} must not be needed"

ids = sorted(i for i in gym.registry if i.startswith("orbital_gym/"))
assert len(ids) == 8, ids
# the un-namespaced ids are gone (no aliases)
assert "ToMoon-v1" not in gym.registry
for env_id in ids:
    env = gym.make(env_id)
    env.reset(seed=0)
    for _ in range(10):
        env.step(np.zeros(env.action_space.shape, np.float32))
    env.close()
    print("ok", env_id)
assert "orbital_gym_baselines" not in sys.modules

# every third-party module the installed package imports is declared in its metadata (gymnasium
# happens to pull in typing_extensions, which would hide a missing declaration from a plain import)
declared = {
    re.split(r"[ ;<>=!~\[(]", r)[0].lower().replace("_", "-") for r in requires("orbital-gym") or []
}
used = set()
for f in files("orbital-gym") or []:
    if f.suffix == ".py":
        for node in ast.walk(ast.parse(Path(str(f.locate())).read_text())):
            if isinstance(node, ast.Import):
                used |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                used.add(node.module.split(".")[0])
third = {m.lower().replace("_", "-") for m in used if m not in sys.stdlib_module_names} - {
    "orbital-gym"
}
assert third <= declared, f"imported but not declared: {sorted(third - declared)}"

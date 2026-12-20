"""Regenerate test/actions.json: the action sequences tests/parity.py feeds the Python envs.

Both missions have a 3-component Box(-1, 1, float32) action space. The goldens store
obs/reward but not the actions, and numpy's PCG64 is not reimplemented in TS, so the
actions are dumped here once. Run: python test/gen_actions.py (needs numpy only).
"""

import json
from pathlib import Path

import numpy as np

STEPS = 500
low, high = np.full(3, -1.0, np.float32), np.full(3, 1.0, np.float32)
out = {}
for kind in ("uniform", "climb"):
    rng = np.random.default_rng(0)
    acts = []
    for _ in range(STEPS):
        a = rng.uniform(low, high).astype(np.float32)
        if kind == "climb":
            a[0] = 1.0
        acts.append(a.tolist())
    out[kind] = acts
(Path(__file__).parent / "actions.json").write_text(json.dumps(out))

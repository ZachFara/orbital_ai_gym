"""Regenerate test/rng.json: numpy draws that test/rng.test.ts reproduces. Run: python test/gen_rng.py (numpy only)."""

import json
from pathlib import Path

import numpy as np

out = []
for seed in (0, 1, 7, 123456, 2**32 - 1):
    g = np.random.default_rng(seed)
    out.append(
        {
            "seed": seed,
            "random": [g.random() for _ in range(5)],
            "uniform": [g.uniform(1, 400.5) for _ in range(5)],
            "integers": [[n, int(g.integers(n))] for n in (1, 2, 3, 17, 1000, 31655, 2**31 + 5, 3) for _ in range(3)],
            "normal": [g.normal(0.0, 2.5) for _ in range(3000)],  # long enough to hit the wedge and tail branches
        }
    )
(Path(__file__).parent / "rng.json").write_text(json.dumps(out))

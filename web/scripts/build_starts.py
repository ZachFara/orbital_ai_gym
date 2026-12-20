"""Convert the practice start-state banks (packages/orbital-gym/src/orbital_gym/data/*_starts.npz) into the compact files the web port loads.

Run: python web/scripts/build_starts.py (reads orbital_gym/data, or $ORBITAL_STARTS_DIR) (needs numpy only). Output: web/data/<name>.bin.gz.

Layout (little endian): u32 header length, header JSON (utf8), zero padding to a multiple of 8, then one
float64 column of n values per non-constant column, in header order. Columns that hold one value for the whole
bank (the v0 landing-leg fields, say) are stored once in header.const. Only what a reset reads is kept: the
state fields the wrapper overwrites after restoring (site, last_ang, last_site_d, episode_return) and the
constants the env rebuilds (required_angle, ...) are dropped. Float64 throughout: the parity tolerance is 1e-9.
"""

import gzip
import json
import os
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(os.environ.get("ORBITAL_STARTS_DIR", ROOT / "packages" / "orbital-gym" / "src" / "orbital_gym" / "data"))
OUT = Path(__file__).resolve().parents[1] / "data"
BANKS = ["moon_v0", "moon_v1", "mars_v0"]
# python snapshot key -> column name in the web port
COLS = {
    "_contact": "contact", "_hold": "hold", "_contact_phi": "contactPhi", "_orbit_angle": "orbitAngle",
    "_transfer": "transfer", "_rx": "rx", "_ry": "ry", "_vx": "vx", "_vy": "vy", "_theta": "theta",
    "_target_theta": "targetTheta", "_stage": "stage", "_fuel": "fuel", "_mass": "mass", "_dv_used": "dvUsed",
    "_steps": "steps", "_time": "time", "_throttle_actual": "throttleActual", "_airborne": "airborne",
}


def convert(name: str) -> None:
    z = np.load(SRC / f"{name}_starts.npz", allow_pickle=False)
    keys = {str(k) for k in z["snap_keys"]}
    cols: dict[str, np.ndarray] = {
        "ttl": z["ttl"].astype(np.float64),
        "touch": z["touch"].astype(np.float64),
        "isOrbit": (z["mode"] == "moon_orbit").astype(np.float64),
    }
    for py, web in COLS.items():
        if py in keys:
            cols[web] = z["s" + py].astype(np.float64)
    const = {k: float(v[0]) for k, v in cols.items() if (v == v[0]).all()}
    var = [k for k in cols if k not in const]
    header = {
        "version": 1,
        "bank": name,
        "n": len(z["ttl"]),
        "orbitEntry": int(z["orbit_entry"]),
        "descentLen": int(z["descent_len"]),
        "maxTtl": int(z["max_ttl"]),
        "const": const,
        "columns": var,
    }
    h = json.dumps(header, separators=(",", ":")).encode()
    pad = (-(4 + len(h))) % 8
    blob = struct.pack("<I", len(h)) + h + b"\0" * pad + b"".join(cols[k].astype("<f8").tobytes() for k in var)
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.bin.gz").write_bytes(gzip.compress(blob, 9, mtime=0))
    print(f"{name}: n={header['n']} raw {len(blob)} B, gz {len((OUT / f'{name}.bin.gz').read_bytes())} B, const {sorted(const)}")


for b in BANKS:
    convert(b)

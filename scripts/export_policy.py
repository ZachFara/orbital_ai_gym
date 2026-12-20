"""Export a trained SB3 PPO actor for the browser (web/src/policy).

    python scripts/export_policy.py models/<run>/best.zip web/data/policy_moon_v0.bin.gz

Layout (little endian): u32 header length, JSON header, zero pad to 4 bytes, float32 payload,
all gzipped. The header names the source checkpoint and its sha256, the observation
normalisation (VecNormalize, if the run used it), the activation, the action box, and the
offset/shape of each tensor in the payload. Only the actor is kept: mlp_extractor.policy_net.*
and action_net.* (the deterministic action is the Gaussian mean; log_std and the critic are
not needed).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pickle
import struct
from typing import Any

import numpy as np
from stable_baselines3 import PPO


def sha256(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def export(ckpt: str, out: str) -> dict[str, Any]:
    model = PPO.load(ckpt, device="cpu")
    obs_space: Any = model.observation_space
    act_space: Any = model.action_space
    pol = model.policy
    act = (
        type(pol.mlp_extractor.policy_net[1]).__name__
        if len(pol.mlp_extractor.policy_net) > 1
        else ""
    )
    activation = {"Tanh": "tanh", "ReLU": "relu"}[act]
    assert not pol.squash_output, "squashed outputs are not supported"
    sd = {k: v.numpy() for k, v in pol.state_dict().items()}
    names = [k for k in sd if k.startswith(("mlp_extractor.policy_net.", "action_net."))]
    names.sort(
        key=lambda k: (k.startswith("action_net"), k)
    )  # hidden layers in order, then the head
    tensors, chunks, off = [], [], 0
    for k in names:
        a = sd[k].astype("<f4")
        tensors.append({"name": k, "shape": list(a.shape), "offset": off})
        chunks.append(a.tobytes())
        off += a.size
    header: dict[str, Any] = {
        "version": 1,
        "source": os.path.basename(ckpt),
        "sourceSha256": sha256(ckpt),
        "obsDim": int(obs_space.shape[0]),
        "actDim": int(act_space.shape[0]),
        "activation": activation,
        "actionLow": act_space.low.astype(float).tolist(),
        "actionHigh": act_space.high.astype(float).tolist(),
        "normObs": False,
        "tensors": tensors,
    }
    stats = ckpt[:-4] + "_vecnorm.pkl"
    if os.path.exists(stats):
        with open(stats, "rb") as f:
            d = object.__getattribute__(pickle.load(f), "__dict__")  # no VecNormalize env needed
        header["vecnormSha256"] = sha256(stats)
        if d["norm_obs"]:
            rms = d["obs_rms"]
            header.update(normObs=True, clipObs=float(d["clip_obs"]), epsilon=float(d["epsilon"]))
            for k, a in (("obsMean", rms.mean), ("obsVar", rms.var)):
                a = np.asarray(a, "<f4")
                header["tensors"].append({"name": k, "shape": list(a.shape), "offset": off})
                chunks.append(a.tobytes())
                off += a.size
    h = json.dumps(header).encode()
    pad = b"\0" * ((4 - (4 + len(h)) % 4) % 4)
    raw = struct.pack("<I", len(h)) + h + pad + b"".join(chunks)
    with open(out, "wb") as f:
        f.write(gzip.compress(raw, 9, mtime=0))
    print(
        f"{out}: {len(raw)} B raw, {os.path.getsize(out)} B gz, normObs={header['normObs']}, {activation}"
    )
    return header


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    a = ap.parse_args()
    export(a.checkpoint, a.out)

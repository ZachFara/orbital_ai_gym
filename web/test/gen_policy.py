"""Regenerate test/policy_<v0|v1>.json: torch actions on real practice-env flights, and the
per-seed outcomes of flying the nominal evaluation distribution.

    python web/test/gen_policy.py v0 <ckpt.zip>     # needs the repo installed with [train]
"""

import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch as th
from stable_baselines3 import PPO

import orbital_gym  # noqa: F401  (registers the ids)
from orbital_gym_baselines.rl.wrappers import reference_recipe

tag, ckpt = sys.argv[1], sys.argv[2]
env_id = f"orbital_gym/MoonLandingFromOrbit-{tag}"
model = PPO.load(ckpt, device="cpu")


def predict(obs):
    with th.no_grad():
        mean = model.policy.get_distribution(th.as_tensor(obs[None])).distribution.mean[0].numpy()
    act, _ = model.predict(obs, deterministic=True)
    return mean, act


def fly(env, seed, keep_every=0):
    obs, _ = env.reset(seed=seed)
    pairs, n, done = [], 0, False
    while not done:
        mean, act = predict(obs)
        if keep_every and n % keep_every == 0:
            pairs.append({"obs": obs.tolist(), "mean": mean.tolist(), "action": act.tolist()})
        obs, r, term, trunc, info = env.step(act)
        done, n = term or trunc, n + 1
    return pairs, {"seed": seed, "termination": info["termination"], "success": bool(info["success"]), "steps": n,
                   "relSpeed": float(info["rel_speed"]), "missKm": float(info["miss_km"])}


nominal = reference_recipe(gym.make(env_id, nominal=True))
outcomes = [fly(nominal, s)[1] for s in range(8)]
# varied states for the parity pairs: nominal plus noisy mid-descent starts
pairs = []
for env, seeds, k in ((nominal, [100, 101], 6), (reference_recipe(gym.make(env_id, level=0.6)), [200, 201, 202, 203], 3)):
    for s in seeds:
        pairs += fly(env, s, k)[0]
pairs = pairs[:: -(-len(pairs) // 450)]  # keep the fixture small
print(len(pairs), "pairs;", [(o["termination"], o["steps"]) for o in outcomes])
out = {"envId": env_id.split("/")[-1],  # fixture keeps the short id "pairs": pairs, "outcomes": outcomes}
(Path(__file__).parent / f"policy_{tag}.json").write_text(json.dumps(out))

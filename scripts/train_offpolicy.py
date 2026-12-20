"""Train SAC or TD3 (stable-baselines3) on the practice ladder, for the benchmark rows.

    python scripts/train_offpolicy.py --algo sac --env moon --name sac-moon --hypothesis "..."
    python scripts/train_offpolicy.py --algo td3 --env orbit --steps 2000000 --name td3-orbit ...

`--env moon` is `MoonLandingFromOrbit-v0` under the PPO trainer's recipe, curriculum and
periodic evaluation (`orbital_gym_baselines.rl.trainer`), so the comparison with PPO is the
same task, wrappers and gate; what differs is the learner (no BC warm start or anchor).
`--env orbit` is `TwoStageToOrbit-v0` as-is, like `scripts/train_ppo.py`. Runs are logged
to MLflow through `scripts/explog.py`; the end of a run flies the benchmark protocol.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import explog
import mlflow
import numpy as np
import stable_baselines3 as sb3
import torch as th
from orbital_gym_baselines import benchmark
from orbital_gym_baselines.rl import trainer
from orbital_gym_baselines.rl.trainer import TrainConfig
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import SubprocVecEnv, VecEnv, VecMonitor

ENVS = {"moon": "orbital_gym/MoonLandingFromOrbit-v0", "orbit": "orbital_gym/TwoStageToOrbit-v0"}
ORBIT_GAMMA = 0.999  # as scripts/train_ppo.py: the duration reward arrives late


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--algo", choices=("sac", "td3"), required=True)
    ap.add_argument("--env", choices=sorted(ENVS), required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--hypothesis", default="")
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--utd", type=float, default=0.25, help="gradient steps per env step")
    ap.add_argument("--train-freq", type=int, default=64, help="vec-env steps between updates")
    ap.add_argument("--buffer", type=int, default=1_000_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--learning-starts", type=int, default=20_000)
    ap.add_argument("--noise", type=float, default=0.1, help="TD3 action-noise sigma")
    ap.add_argument("--eval-every", type=int, default=250_000)
    ap.add_argument("--threads", type=int, default=2, help="torch CPU threads")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def build_model(args: argparse.Namespace, vec: VecEnv, gamma: float) -> Any:
    n = args.envs
    kw: dict[str, Any] = dict(
        learning_rate=args.lr,
        buffer_size=args.buffer,
        batch_size=args.batch,
        learning_starts=args.learning_starts,
        train_freq=(args.train_freq, "step"),
        gradient_steps=max(1, round(args.utd * args.train_freq * n)),
        gamma=gamma,
        policy_kwargs=dict(net_arch=[256, 256]),
        seed=args.seed,
        device="cpu",
        verbose=0,
    )
    if args.algo == "td3":
        dim = vec.action_space.shape[0]  # type: ignore[index]  # a Box
        kw["action_noise"] = NormalActionNoise(np.zeros(dim), args.noise * np.ones(dim))
    return getattr(sb3, args.algo.upper())("MlpPolicy", vec, **kw)


class OrbitEval(BaseCallback):
    """The orbit env's periodic evaluation: the benchmark protocol, deterministic."""

    def __init__(self, every: int, out_dir: str):
        super().__init__()
        self.every, self._next, self.out_dir, self.best = every, every, out_dir, -1.0
        self.env = benchmark.make_env(ENVS["orbit"])

    def _on_step(self) -> bool:
        if self.num_timesteps < self._next:
            return True
        self._next += self.every
        outs = [
            benchmark.run_episode(
                self.env, lambda o, i: self.model.predict(o, deterministic=True)[0], ep
            )
            for ep in benchmark.protocol(ENVS["orbit"])
        ]
        row = benchmark.summarise(ENVS["orbit"], "eval", outs, 0.0)
        mlflow.log_metrics(
            {"eval/success": row.success, "eval/native": row.ret, "eval/dv": row.dv_used},
            step=self.num_timesteps,
        )
        print(
            f"  [eval @ {self.num_timesteps:>11,}] success {row.success:.0%} return {row.ret:.0f}"
        )
        self.model.save(os.path.join(self.out_dir, "last"))
        if row.success + 1e-6 * row.ret > self.best:
            self.best = row.success + 1e-6 * row.ret
            self.model.save(os.path.join(self.out_dir, "best"))
        return True


def main() -> None:
    args = parse()
    th.set_num_threads(args.threads)
    env_id = ENVS[args.env]
    name = args.name or time.strftime(f"{args.algo}_{args.env}_%Y%m%d_%H%M%S")
    out_dir = os.path.join("models", name)
    os.makedirs(out_dir, exist_ok=True)
    callbacks: list[BaseCallback]
    if args.env == "moon":
        cfg = TrainConfig(
            name=name, hypothesis=args.hypothesis, envs=args.envs, steps=args.steps,
            eval_every=args.eval_every, seed=args.seed, lr=args.lr,
        )  # fmt: skip
        vec: VecEnv = VecMonitor(
            SubprocVecEnv(
                [trainer.make_env(cfg, seed=args.seed * 1000 + i) for i in range(args.envs)]
            )
        )
        gamma = cfg.gamma
        curriculum = trainer.Curriculum(cfg, trainer.make_env(cfg, seed=777)())
        periodic = trainer.PeriodicEval(cfg, out_dir)
        callbacks = [curriculum, periodic]
        params: dict[str, Any] = {**cfg.flat(), **vars(args)}
    else:
        vec = VecMonitor(SubprocVecEnv([lambda: benchmark.make_env(env_id)] * args.envs))
        gamma = ORBIT_GAMMA
        callbacks = [OrbitEval(args.eval_every, out_dir)]
        params = {**vars(args), "gamma": gamma}
    explog.start(name, params, args.hypothesis, tags={"algo": args.algo.upper(), "task": args.env})
    model = build_model(args, vec, gamma)
    print(f"training {args.algo} on {env_id}: {args.steps:,} steps -> {out_dir}", flush=True)
    t0, status, outcome = time.time(), "FINISHED", ""
    try:
        model.learn(total_timesteps=args.steps, callback=callbacks)
    except KeyboardInterrupt:
        status, outcome = "KILLED", "interrupted"
    model.save(os.path.join(out_dir, "final"))
    row = benchmark.run(
        env_id, args.algo, {f"{args.algo}:{env_id}": os.path.join(out_dir, "final.zip")}
    )
    assert row is not None
    metrics = {"final/success": row.success, "final/native": row.ret, "final/dv": row.dv_used}
    mlflow.log_metrics(metrics, step=model.num_timesteps)
    mlflow.log_artifacts(out_dir)
    outcome = outcome or (
        f"benchmark protocol ({row.episodes} episodes): success {row.success:.0%}, "
        f"return {row.ret:.0f}, dv {row.dv_used:.0f} m/s, outcomes {row.terminations}; "
        f"{model.num_timesteps:,} steps in {(time.time() - t0) / 60:.0f} min"
    )
    explog.finish(
        outcome, "(fill in with `python scripts/explog.py diagnosis <run> ...`)", status, metrics
    )
    print(outcome)


if __name__ == "__main__":
    main()

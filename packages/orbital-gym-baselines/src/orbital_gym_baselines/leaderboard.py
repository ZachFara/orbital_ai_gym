"""The public leaderboard: submission format, strict validation, the evaluator.

A submission is a directory (a Hub model repo, downloaded) holding
`orbital_gym_submission.json` and, for the declarative kind, one `.npz` of
MLP weights. The declarative kind is evaluated in plain numpy: no pickle, no
submitter code. The `code` kind (`module:attr`, a factory `env -> Policy`)
executes the submitter's Python and is only ever run after a manual approval.
Format and threat model: docs/leaderboard.md. Protocol: decision 0009
(`benchmark.protocol`), unchanged; this module only adds who flies it.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from functools import partial
from importlib import metadata
from typing import Any

import gymnasium as gym
import numpy as np

from .benchmark import (
    ENV_IDS,
    PRACTICE_IDS,
    Episode,
    Outcome,
    Policy,
    Row,
    autopilot_policy,
    protocol,
    random_policy,
    run_episode,
    summarise,
)
from .rl.wrappers import reference_recipe

PROTOCOL_VERSION = 1
MANIFEST = "orbital_gym_submission.json"
SCHEMA_VERSION = 1
MAX_MANIFEST_BYTES = 16 * 1024
MAX_WEIGHTS_BYTES = 8 * 1024 * 1024
MAX_UNPACKED_BYTES = 32 * 1024 * 1024
MAX_CODE_BYTES = 256 * 1024
MAX_PARAMS = 2_000_000
MAX_LAYERS = 8
ACTIVATIONS = ("tanh", "relu")
# Thread-CPU seconds per env and per submission. Measured on the seeded runs
# (random/autopilot, 8-16 episodes): the heaviest rows are ToMars-v0 (8 x 16.1k
# steps, 20 s CPU) and MarsLandingFromOrbit-v0 (16 x 2.5k steps, 9 s), about
# 150 us per step. A numpy MLP adds ~20 us per step. Budgets are ~6x the
# measured time, for a slower shared Space CPU; a runaway policy hits them.
CPU_BUDGET_S: dict[str, float] = {
    "orbital_gym/TwoStageToOrbit-v0": 30.0,
    "orbital_gym/OrbitAndReturn-v0": 30.0,
    "orbital_gym/ToMoon-v0": 40.0,
    "orbital_gym/ToMars-v0": 150.0,
    "orbital_gym/ToMoon-v1": 40.0,
    "orbital_gym/MoonLandingFromOrbit-v0": 30.0,
    "orbital_gym/MarsLandingFromOrbit-v0": 80.0,
    "orbital_gym/MoonLandingFromOrbit-v1": 30.0,
}
TOTAL_CPU_BUDGET_S = 450.0


class SubmissionError(ValueError):
    """The submission is malformed or breaks a limit; the message says which."""


class BudgetExceededError(RuntimeError):
    pass


# --- manifest ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WrapperSpec:
    kind: str = "none"  # "none" | "reference_recipe"
    throttle_map: str = "exp"
    extra_obs: bool = True


@dataclass(frozen=True)
class EnvSpec:
    env_id: str
    kind: str  # "mlp" | "code"
    wrappers: WrapperSpec
    weights: str = ""
    activation: str = "tanh"
    obs_clip: float = 10.0
    obs_eps: float = 1e-8
    entry_point: str = ""


@dataclass(frozen=True)
class Manifest:
    name: str
    author: str
    licence: str
    description: str
    envs: dict[str, EnvSpec]

    @property
    def needs_review(self) -> bool:
        return any(s.kind == "code" for s in self.envs.values())


_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._()\-]{0,63}$")
_AUTHOR = re.compile(r"^[^\x00-\x1f<>]{1,80}$")
_LICENCE = re.compile(r"^[A-Za-z0-9.+\-]{1,40}$")  # an SPDX id, e.g. "mit", "apache-2.0"
_FILE = re.compile(r"^[A-Za-z0-9_\-]{1,60}\.(npz|py)$")
_ENTRY = re.compile(r"^([A-Za-z_][A-Za-z0-9_]{0,60}):([A-Za-z_][A-Za-z0-9_]{0,60})$")
_LAYER_KEY = re.compile(r"^([wb])(\d+)$")


def _keys(d: dict[str, Any], required: set[str], optional: set[str], where: str) -> None:
    extra = set(d) - required - optional
    missing = required - set(d)
    if extra or missing:
        raise SubmissionError(
            f"{where}: unknown keys {sorted(extra)}, missing keys {sorted(missing)}"
        )


def _typed(d: dict[str, Any], key: str, typ: type, where: str) -> Any:
    v = d[key]
    if type(v) is not typ:  # bool is not an int here, and ints are not floats
        raise SubmissionError(f"{where}.{key}: expected {typ.__name__}, got {type(v).__name__}")
    return v


def _wrappers(d: Any, env_id: str, where: str) -> WrapperSpec:
    if not isinstance(d, dict):
        raise SubmissionError(f"{where}: expected an object")
    kind = d.get("kind")
    if kind == "none":
        _keys(d, {"kind"}, set(), where)
        return WrapperSpec()
    if kind == "reference_recipe":
        _keys(d, {"kind"}, {"throttle_map", "extra_obs"}, where)
        if env_id not in PRACTICE_IDS:
            raise SubmissionError(f"{where}: reference_recipe only applies to the practice ids")
        tm = _typed(d, "throttle_map", str, where) if "throttle_map" in d else "exp"
        if tm not in ("exp", "lin"):
            raise SubmissionError(f"{where}.throttle_map: must be 'exp' or 'lin'")
        eo = _typed(d, "extra_obs", bool, where) if "extra_obs" in d else True
        return WrapperSpec("reference_recipe", tm, eo)
    raise SubmissionError(f"{where}.kind: must be 'none' or 'reference_recipe'")


def _env_spec(env_id: str, d: Any) -> EnvSpec:
    where = f"envs[{env_id}]"
    if env_id not in ENV_IDS:
        raise SubmissionError(f"envs: unknown env id {env_id!r}")
    if not isinstance(d, dict):
        raise SubmissionError(f"{where}: expected an object")
    wr = _wrappers(d.get("wrappers", {"kind": "none"}), env_id, f"{where}.wrappers")
    kind = d.get("kind")
    if kind == "mlp":
        _keys(d, {"kind", "weights"}, {"wrappers", "activation", "obs_clip", "obs_eps"}, where)
        weights = _typed(d, "weights", str, where)
        if not weights.endswith(".npz") or not _FILE.match(weights):
            raise SubmissionError(f"{where}.weights: a plain .npz file name in the repo root")
        act = _typed(d, "activation", str, where) if "activation" in d else "tanh"
        if act not in ACTIVATIONS:
            raise SubmissionError(f"{where}.activation: one of {ACTIVATIONS}")
        clip = float(d["obs_clip"]) if "obs_clip" in d else 10.0
        eps = float(d["obs_eps"]) if "obs_eps" in d else 1e-8
        if not (0 < clip <= 1e6 and 0 < eps <= 1.0):
            raise SubmissionError(f"{where}: obs_clip or obs_eps out of range")
        return EnvSpec(env_id, "mlp", wr, weights, act, clip, eps)
    if kind == "code":
        _keys(d, {"kind", "entry_point"}, {"wrappers"}, where)
        ep = _typed(d, "entry_point", str, where)
        if not _ENTRY.match(ep):
            raise SubmissionError(f"{where}.entry_point: expected 'module:attr'")
        return EnvSpec(env_id, "code", wr, entry_point=ep)
    raise SubmissionError(f"{where}.kind: must be 'mlp' or 'code'")


def parse_manifest(raw: bytes) -> Manifest:
    if len(raw) > MAX_MANIFEST_BYTES:
        raise SubmissionError(f"{MANIFEST} is over {MAX_MANIFEST_BYTES} bytes")
    try:
        d = json.loads(raw)
    except (ValueError, RecursionError) as e:
        raise SubmissionError(f"{MANIFEST} is not valid JSON: {e}") from None
    if not isinstance(d, dict):
        raise SubmissionError(f"{MANIFEST} must be a JSON object")
    _keys(d, {"schema_version", "name", "author", "licence", "envs"}, {"description"}, MANIFEST)
    if _typed(d, "schema_version", int, MANIFEST) != SCHEMA_VERSION:
        raise SubmissionError(f"schema_version must be {SCHEMA_VERSION}")
    name = _typed(d, "name", str, MANIFEST)
    author = _typed(d, "author", str, MANIFEST)
    licence = _typed(d, "licence", str, MANIFEST)
    desc = _typed(d, "description", str, MANIFEST) if "description" in d else ""
    if not _NAME.match(name):
        raise SubmissionError("name: 1-64 characters of letters, digits, space, . _ - ( )")
    if not _AUTHOR.match(author):
        raise SubmissionError("author: 1-80 printable characters, no < or >")
    if not _LICENCE.match(licence):
        raise SubmissionError("licence: an SPDX identifier such as mit or apache-2.0")
    if len(desc) > 500 or any(ord(c) < 32 and c != "\n" for c in desc):
        raise SubmissionError("description: at most 500 printable characters")
    envs = d["envs"]
    if not isinstance(envs, dict) or not 1 <= len(envs) <= len(ENV_IDS):
        raise SubmissionError("envs: an object with one entry per env id flown")
    return Manifest(name, author, licence, desc, {e: _env_spec(e, s) for e, s in envs.items()})


def _check_files(root: str) -> dict[str, int]:
    """Sizes of the regular files in the submission root; anything else is refused."""
    if not os.path.isdir(root):
        raise SubmissionError("the submission is not a directory")
    sizes: dict[str, int] = {}
    for entry in os.scandir(root):
        if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
            raise SubmissionError(f"{entry.name}: only regular files, no links or directories")
        sizes[entry.name] = entry.stat(follow_symlinks=False).st_size
    if len(sizes) > 32:
        raise SubmissionError("too many files")
    return sizes


def _load_weights(path: str) -> dict[str, np.ndarray[Any, Any]]:
    """The arrays of an .npz, after a look at the zip directory (no unpacking of
    anything oversized) and without pickle."""
    if os.path.getsize(path) > MAX_WEIGHTS_BYTES:
        raise SubmissionError(f"{os.path.basename(path)} is over {MAX_WEIGHTS_BYTES} bytes")
    try:
        with zipfile.ZipFile(path) as z:
            infos = z.infolist()
            if sum(i.file_size for i in infos) > MAX_UNPACKED_BYTES or len(infos) > 32:
                raise SubmissionError("weights archive unpacks too large")
            for i in infos:
                stem = i.filename.removesuffix(".npy")
                if i.filename == stem or not (
                    _LAYER_KEY.match(stem) or stem in ("obs_mean", "obs_var")
                ):
                    raise SubmissionError(f"weights: unexpected array {i.filename!r}")
        with np.load(path, allow_pickle=False) as npz:
            return {k: np.asarray(npz[k]) for k in npz.files}
    except (zipfile.BadZipFile, ValueError, OSError) as e:
        raise SubmissionError(f"weights: cannot read {os.path.basename(path)}: {e}") from None


def _mlp_layers(
    arrays: dict[str, np.ndarray[Any, Any]], obs_dim: int, act_dim: int
) -> list[tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]]:
    n = len([k for k in arrays if k.startswith("w")])
    if not 1 <= n <= MAX_LAYERS:
        raise SubmissionError(f"weights: 1 to {MAX_LAYERS} layers w0,b0,...")
    layers = []
    width, params = obs_dim, 0
    for i in range(n):
        if f"w{i}" not in arrays or f"b{i}" not in arrays:
            raise SubmissionError(f"weights: layer {i} needs both w{i} and b{i}")
        w, b = arrays[f"w{i}"], arrays[f"b{i}"]
        if w.ndim != 2 or w.shape[1] != width or b.shape != (w.shape[0],):
            raise SubmissionError(
                f"weights: layer {i} has shape {w.shape}/{b.shape}, input width is {width}"
            )
        width, params = w.shape[0], params + w.size + b.size
        layers.append((w.astype(np.float32), b.astype(np.float32)))
    if width != act_dim:
        raise SubmissionError(f"weights: output width {width}, the env's action has {act_dim}")
    if params > MAX_PARAMS:
        raise SubmissionError(f"weights: over {MAX_PARAMS} parameters")
    for k in ("obs_mean", "obs_var"):
        if k in arrays and arrays[k].shape != (obs_dim,):
            raise SubmissionError(f"weights: {k} must have shape ({obs_dim},)")
    if ("obs_mean" in arrays) != ("obs_var" in arrays):
        raise SubmissionError("weights: obs_mean and obs_var come together")
    if not all(np.isfinite(a).all() for a in arrays.values() if a.dtype.kind == "f"):
        raise SubmissionError("weights: non-finite values")
    if any(a.dtype.kind != "f" for a in arrays.values()):
        raise SubmissionError("weights: float arrays only")
    return layers


def mlp_policy(
    spec: EnvSpec, arrays: dict[str, np.ndarray[Any, Any]], env: gym.Env[Any, Any]
) -> Policy:
    """The deterministic SB3 actor in numpy: normalise, hidden layers, linear head, clip."""
    obs_shape, act_space = env.observation_space.shape, env.action_space
    assert obs_shape is not None and act_space.shape is not None
    layers = _mlp_layers(arrays, int(obs_shape[0]), int(act_space.shape[0]))
    low, high = act_space.low, act_space.high  # type: ignore[attr-defined]
    mean = arrays["obs_mean"].astype(np.float32) if "obs_mean" in arrays else None
    var = arrays["obs_var"].astype(np.float32) if "obs_var" in arrays else None
    act = np.tanh if spec.activation == "tanh" else lambda x: np.maximum(x, 0)

    def policy(obs: np.ndarray[Any, Any], info: dict[str, Any]) -> np.ndarray[Any, Any]:
        x = np.asarray(obs, np.float32)
        if mean is not None and var is not None:
            x = np.clip((x - mean) / np.sqrt(var + spec.obs_eps), -spec.obs_clip, spec.obs_clip)
        for i, (w, b) in enumerate(layers):
            x = w @ x + b
            if i < len(layers) - 1:
                x = act(x)
        return np.clip(x, low, high).astype(np.float32)

    return policy


@dataclass(frozen=True)
class Submission:
    root: str
    manifest: Manifest


def validate_submission(root: str) -> Submission:
    """Everything that can be checked without flying: raises SubmissionError."""
    sizes = _check_files(root)
    if MANIFEST not in sizes:
        raise SubmissionError(f"{MANIFEST} is missing")
    with open(os.path.join(root, MANIFEST), "rb") as f:
        manifest = parse_manifest(f.read(MAX_MANIFEST_BYTES + 1))
    for spec in manifest.envs.values():
        if spec.kind == "mlp":
            if spec.weights not in sizes:
                raise SubmissionError(f"{spec.weights} is missing")
            env = make_env_for(spec)
            _mlp_layers_check(os.path.join(root, spec.weights), env)
            env.close()
        else:
            path = _code_path(root, spec)
            if sizes.get(os.path.basename(path), MAX_CODE_BYTES + 1) > MAX_CODE_BYTES:
                raise SubmissionError(f"{spec.entry_point}: module missing or over size limit")
    return Submission(root, manifest)


def _mlp_layers_check(path: str, env: gym.Env[Any, Any]) -> None:
    shape, act = env.observation_space.shape, env.action_space.shape
    assert shape is not None and act is not None
    _mlp_layers(_load_weights(path), int(shape[0]), int(act[0]))


def _code_path(root: str, spec: EnvSpec) -> str:
    return os.path.join(root, spec.entry_point.split(":")[0] + ".py")


def make_env_for(spec: EnvSpec) -> gym.Env[Any, Any]:
    """The env a submission flies: native, or inside its declared reference recipe."""
    if spec.env_id in PRACTICE_IDS:
        env = gym.make(spec.env_id, nominal=True)
        if spec.wrappers.kind == "reference_recipe":
            return reference_recipe(
                env, throttle_map=spec.wrappers.throttle_map, extra_obs=spec.wrappers.extra_obs
            )
        return env
    return gym.make(spec.env_id)


def _code_factory(root: str, spec: EnvSpec) -> Callable[[gym.Env[Any, Any]], Policy]:
    module, attr = spec.entry_point.split(":")
    mod_spec = importlib.util.spec_from_file_location(
        f"_submission_{hashlib.sha1(root.encode()).hexdigest()[:8]}_{module}",
        _code_path(root, spec),
    )
    if mod_spec is None or mod_spec.loader is None:
        raise SubmissionError(f"cannot load {spec.entry_point}")
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)  # submitter code runs here: approved submissions only
    factory: Callable[[gym.Env[Any, Any]], Policy] = getattr(mod, attr)
    return factory


# --- converting an SB3 checkpoint (run by the submitter, on their machine) --------------


def convert_sb3(ckpt: str, out_dir: str, env_id: str, name: str, author: str, licence: str) -> str:
    """Write a declarative submission from an SB3 PPO checkpoint and its
    `_vecnorm.pkl` (loads the checkpoint with SB3, i.e. unpickles: only for
    files you trust). A practice id gets the reference recipe."""
    from stable_baselines3 import PPO

    model = PPO.load(ckpt, device="cpu")
    pol: Any = model.policy
    net = pol.mlp_extractor.policy_net
    act = type(net[1]).__name__.lower() if len(net) > 1 else "tanh"
    sd = {k: v.numpy() for k, v in pol.state_dict().items()}
    hidden = sorted(
        k for k in sd if k.startswith("mlp_extractor.policy_net.") and k.endswith("weight")
    )
    arrays: dict[str, np.ndarray[Any, Any]] = {}
    pairs = [(k, k[:-6] + "bias") for k in hidden] + [("action_net.weight", "action_net.bias")]
    for i, (wk, bk) in enumerate(pairs):
        arrays[f"w{i}"], arrays[f"b{i}"] = sd[wk], sd[bk]
    clip, eps = 10.0, 1e-8
    stats = ckpt[:-4] + "_vecnorm.pkl"
    if os.path.exists(stats):
        import pickle

        with open(stats, "rb") as f:
            vn = pickle.load(f)
        if vn.norm_obs:
            arrays["obs_mean"], arrays["obs_var"] = vn.obs_rms.mean, vn.obs_rms.var
            clip, eps = float(vn.clip_obs), float(vn.epsilon)
    os.makedirs(out_dir, exist_ok=True)
    f32: dict[str, Any] = {k: a.astype(np.float32) for k, a in arrays.items()}
    np.savez(os.path.join(out_dir, "weights.npz"), **f32)
    wrappers: dict[str, Any] = (
        {"kind": "reference_recipe"} if env_id in PRACTICE_IDS else {"kind": "none"}
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "name": name,
        "author": author,
        "licence": licence,
        "envs": {
            env_id: {
                "kind": "mlp",
                "weights": "weights.npz",
                "activation": act,
                "obs_clip": clip,
                "obs_eps": eps,
                "wrappers": wrappers,
            }
        },
    }
    with open(os.path.join(out_dir, MANIFEST), "w") as f:
        json.dump(manifest, f, indent=2)
    validate_submission(out_dir)
    return out_dir


# --- evaluation -------------------------------------------------------------------------


@dataclass
class EnvResult:
    env_id: str
    status: str  # "ok" | "over_budget" | "error"
    episodes: int = 0
    success: float = 0.0
    ret: float = 0.0
    dv_used: float = 0.0
    steps: float = 0.0
    cpu_seconds: float = 0.0
    terminations: dict[str, int] = field(default_factory=dict)
    error: str = ""
    protocol_sha256: str = (
        ""  # hash of the episodes flown; ranked only if it is the full protocol's
    )


class _CpuBudget(gym.Wrapper[Any, Any, Any, Any]):
    """Raises once the evaluating thread has used its CPU budget."""

    def __init__(self, env: gym.Env[Any, Any], used: Callable[[], float], limit: float) -> None:
        super().__init__(env)
        self._used, self._limit, self._n = used, limit, 0

    def step(self, action: Any) -> Any:
        self._n += 1
        if self._n % 64 == 0 and self._used() > self._limit:
            raise BudgetExceededError(f"over the {self._limit:.0f} s CPU budget")
        return self.env.step(action)


def versions() -> dict[str, Any]:
    def ver(dist: str) -> str:
        try:
            return metadata.version(dist)
        except metadata.PackageNotFoundError:
            return "unknown"

    sha = os.environ.get("ORBITAL_GYM_GIT_SHA", "")
    if not sha:
        try:
            here = os.path.dirname(os.path.abspath(__file__))
            sha = subprocess.run(
                ["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            sha = ""
    if not sha:  # pip-installed from a git URL: pip records the commit
        try:
            direct = metadata.distribution("orbital-gym").read_text("direct_url.json")
            sha = json.loads(direct or "{}").get("vcs_info", {}).get("commit_id", "")
        except (metadata.PackageNotFoundError, ValueError):
            sha = ""
    return {
        "orbital_gym": ver("orbital-gym"),
        "orbital_gym_baselines": ver("orbital-gym-baselines"),
        "git_sha": sha or "unknown",
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": protocol_hash(),
        "python": sys.version.split()[0],
    }


def env_protocol_hash(env_id: str, episodes: int | None = None) -> str:
    eps = [[e.seed, e.site] for e in protocol(env_id, episodes)]
    return hashlib.sha256(json.dumps([env_id, eps]).encode()).hexdigest()[:16]


def protocol_hash() -> str:
    eps = [[e.env_id, e.seed, e.site] for env_id in ENV_IDS for e in protocol(env_id)]
    return hashlib.sha256(json.dumps(eps).encode()).hexdigest()[:16]


EnvPolicyFactory = Callable[[gym.Env[Any, Any], Episode], Policy]


def evaluate_env(
    env_id: str,
    make_env: Callable[[], gym.Env[Any, Any]],
    make_policy: EnvPolicyFactory,
    episodes: int | None = None,
    cpu_budget: float | None = None,
) -> EnvResult:
    """Every protocol episode of `env_id`; native scores (`run_episode`)."""
    limit = CPU_BUDGET_S[env_id] if cpu_budget is None else cpu_budget
    t0 = time.thread_time()

    def used() -> float:
        return time.thread_time() - t0

    outs: list[Outcome] = []
    try:
        for ep in protocol(env_id, episodes):
            env = _CpuBudget(make_env(), used, limit)
            try:
                outs.append(run_episode(env, make_policy(env, ep), ep))
            finally:
                env.close()
    except BudgetExceededError as e:
        return EnvResult(env_id, "over_budget", len(outs), cpu_seconds=used(), error=str(e))
    except Exception as e:  # a submitter's policy may raise anything
        return EnvResult(
            env_id, "error", len(outs), cpu_seconds=used(), error=f"{type(e).__name__}: {e}"
        )
    row: Row = summarise(env_id, "", outs, used())
    return EnvResult(
        env_id, "ok", row.episodes, row.success, row.ret, row.dv_used, row.steps,
        row.seconds, row.terminations, "", env_protocol_hash(env_id, episodes),
    )  # fmt: skip


def _policy_factory(root: str, spec: EnvSpec) -> EnvPolicyFactory:
    if spec.kind == "mlp":
        probe = make_env_for(spec)
        policy = mlp_policy(spec, _load_weights(os.path.join(root, spec.weights)), probe)
        probe.close()
        return lambda env, ep: policy
    factory = _code_factory(root, spec)
    return lambda env, ep: factory(env)


def evaluate_submission(sub: Submission, episodes: int | None = None) -> list[EnvResult]:
    """Fly a validated submission over each env it declares (total CPU capped)."""
    results: list[EnvResult] = []
    spent = 0.0
    for env_id, spec in sub.manifest.envs.items():
        left = TOTAL_CPU_BUDGET_S - spent
        if left <= 0:
            results.append(EnvResult(env_id, "over_budget", error="submission CPU budget used up"))
            continue
        r = evaluate_env(
            env_id,
            partial(make_env_for, spec),
            _policy_factory(sub.root, spec),
            episodes,
            min(left, CPU_BUDGET_S[env_id]),
        )
        spent += r.cpu_seconds
        results.append(r)
    return results


def evaluate_baseline(name: str, env_id: str, episodes: int | None = None) -> EnvResult:
    """`random` or `autopilot`, as in the README table."""

    def make() -> gym.Env[Any, Any]:
        return gym.make(env_id, nominal=True) if env_id in PRACTICE_IDS else gym.make(env_id)

    def pf(env: gym.Env[Any, Any], ep: Episode) -> Policy:
        return random_policy(env, ep.seed) if name == "random" else autopilot_policy(env, env_id)

    return evaluate_env(env_id, make, pf, episodes, cpu_budget=CPU_BUDGET_S[env_id] * 4)


def result_record(
    entry_id: str,
    kind: str,
    name: str,
    author: str,
    licence: str,
    results: list[EnvResult],
    source: str = "",
    manifest: Manifest | None = None,
) -> dict[str, Any]:
    """The JSON the leaderboard reads (one file per entry)."""
    return {
        "id": entry_id,
        "kind": kind,  # "baseline" | "submission"
        "name": name,
        "author": author,
        "licence": licence,
        "source": source,
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "versions": versions(),
        "wrappers": {e: asdict(s.wrappers) for e, s in manifest.envs.items()} if manifest else {},
        "results": [asdict(r) for r in results],
    }


def write_record(results_dir: str, record: dict[str, Any]) -> str:
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"{record['id']}.json")
    with open(path + ".tmp", "w") as f:
        json.dump(record, f, indent=1)
    os.replace(path + ".tmp", path)
    return path


def load_records(results_dir: str) -> list[dict[str, Any]]:
    out = []
    if os.path.isdir(results_dir):
        for fn in sorted(os.listdir(results_dir)):
            if fn.endswith(".json"):
                with open(os.path.join(results_dir, fn)) as f:
                    out.append(json.load(f))
    return out


def leaderboard(records: list[dict[str, Any]], env_id: str) -> list[dict[str, Any]]:
    """Rows of one env, best first: success, then mean return. Only runs of the
    full protocol (episode set hash equal to `protocol(env_id)`'s) are ranked;
    a shorter or different run is "partial", and with over-budget and errored
    entries it is listed last, unranked."""
    full = env_protocol_hash(env_id)
    rows = []
    for rec in records:
        for r in rec["results"]:
            if r["env_id"] == env_id:
                if r["status"] == "ok" and r.get("protocol_sha256") != full:
                    r = {**r, "status": "partial"}
                rows.append({**r, "name": rec["name"], "author": rec["author"], "kind": rec["kind"],
                             "id": rec["id"], "versions": rec["versions"]})  # fmt: skip
    rows.sort(key=lambda r: (r["status"] != "ok", -r["success"], -r["ret"], r["dv_used"]))
    return rows


if __name__ == "__main__":  # python -m orbital_gym_baselines.leaderboard convert ...
    import argparse

    ap = argparse.ArgumentParser(description="Convert an SB3 PPO checkpoint to a submission")
    ap.add_argument("ckpt")
    ap.add_argument("out_dir")
    ap.add_argument("--env", required=True, choices=list(ENV_IDS))
    ap.add_argument("--name", required=True)
    ap.add_argument("--author", required=True)
    ap.add_argument("--licence", default="mit")
    a = ap.parse_args()
    print(convert_sb3(a.ckpt, a.out_dir, a.env, a.name, a.author, a.licence))

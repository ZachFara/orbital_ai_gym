# Leaderboard: submission format and safety

The public benchmark is a Hugging Face Space (`space/`, Gradio) that flies submissions over the
decision-0009 protocol ([benchmark.md](benchmark.md)) and ranks them per env id on native scores
(success, then mean return; also delta-v, steps, outcome histogram). Random, autopilot and the two
reference PPO landers are pre-seeded (`space/seed/`). Nothing here is deployed; see "Deploying".

## A submission

A Hub model repo (locally: a directory) with `orbital_gym_submission.json` plus, for the declarative
kind, an `.npz` of weights. Strict limits: manifest 16 KB, weights 8 MB (32 MB unpacked, 2M
parameters, at most 8 layers), regular files only (no links or subdirectories), at most 32 files.

```json
{
  "schema_version": 1,
  "name": "My lander",
  "author": "me",
  "licence": "mit",
  "description": "optional, 500 characters",
  "envs": {
    "orbital_gym/MoonLandingFromOrbit-v0": {
      "kind": "mlp",
      "weights": "weights.npz",
      "activation": "tanh",
      "obs_clip": 10.0,
      "obs_eps": 1e-8,
      "wrappers": {"kind": "reference_recipe", "throttle_map": "exp", "extra_obs": true}
    }
  }
}
```

- `envs`: one entry per env id flown; unlisted envs are simply not on your row. Unknown keys are
  rejected everywhere.
- `wrappers`: `{"kind": "none"}` (the default: the env's native observation and action) or
  `reference_recipe` with `throttle_map` (`exp`/`lin`) and `extra_obs`, practice ids only
  (decision 0012). The evaluator builds the env, the policy never builds its own; the score is the
  native reward either way.
- `kind: "mlp"` (declarative): `weights.npz` holds `w0,b0,...,wN,bN` (PyTorch layout: `w` is
  out x in; hidden layers get `activation`, the last layer is linear), and optionally `obs_mean`,
  `obs_var` (VecNormalize statistics, clipped at `obs_clip`). The action is clipped to the env's box.
  This is the deterministic SB3 PPO actor; shapes are checked against the env.
- `kind: "code"`: `"entry_point": "module:attr"`, where `module.py` is in the repo root and `attr(env)`
  returns a `Policy` (`(obs, info) -> action`, the baselines protocol).

Convert an SB3 checkpoint on your own machine (this loads the checkpoint with SB3, so only for files
you trust; it reads `<ckpt>_vecnorm.pkl` next to it):

```bash
python -m orbital_gym_baselines.leaderboard best.zip my_submission/ \
    --env orbital_gym/MoonLandingFromOrbit-v0 --name "My lander" --author me
```

Then upload `my_submission/` to a Hub model repo and submit its id on the Space. The seeded PPO
submissions in `space/seed/submissions/` were made this way and match `PPO.predict` to 2e-7.

## Safety

- **The declarative path runs none of your code.** The `.npz` is opened with `allow_pickle=False`
  after its zip directory is checked (entry names, unpacked size), and evaluated as a numpy MLP.
  SB3 `.zip` checkpoints are *not* accepted on the Space: SB3 loading unpickles (and a `VecNormalize`
  pickle is a pickle), which executes arbitrary code. `torch.load(weights_only=True)` would narrow
  that but ties the Space to torch and still reads attacker-sized files; converting on the submitter's
  side to plain arrays is the smaller attack surface. `convert_sb3` is the only pickle reader and
  is for your own files.
- **Code submissions are never run automatically.** They are queued as `needs_review`; the owner reads
  `module.py`, then approves it. Approved code still runs in the
  Space's process with the worker's privileges, under a CPU budget but no sandbox: approve only code
  you would run on your machine, or run those on a separate worker.
- **Review binds to what is run.** At submit the Hub repo is downloaded once, pinned to the commit the
  size check saw (`revision=<sha>`; a file of unknown size is a rejection and the bytes on disk are
  summed after the download). The job records that commit and a SHA-256 of the manifest and of every
  `.py`, plus one digest over them. Reviewers read the **local snapshot** under
  `<data>/submissions/<job>/`, never the live repo, and approve with the digest they saw:

  ```bash
  python -m orbital_gym_baselines.leaderboard_queue --data DATA show JOB       # commit, hashes, path
  python -m orbital_gym_baselines.leaderboard_queue --data DATA approve JOB DIGEST
  python -m orbital_gym_baselines.leaderboard_queue --data DATA reject JOB     # also: list, expire
  ```

  `approve` refuses when the files on disk no longer hash to that digest, and the worker re-checks it
  before evaluating. Nothing is downloaded after approval.
- **Queue limits.** Code submissions waiting for review have their own cap (5) and do not count toward
  the 20 queued/running jobs; each Hub user or org may have 3 open jobs; an unreviewed job expires
  after 7 days (the snapshot is deleted); the owner can reject or expire jobs.
- The web form accepts Hub repo ids only (a local path from the form is refused). The Hub download
  takes only the manifest, `*.npz`, `*.py`, license and README files after a 20 MB / 200 file check.
- Hub repo ids are validated by pattern; the Space holds no tokens (public repos only).

## Evaluation

`orbital_gym_baselines.leaderboard.evaluate_submission` flies `benchmark.protocol(env_id)` for every
declared env (fixed seeds and sites; practice ids `nominal=True`). A result file per entry
(`results/<id>.json`) records the orbital-gym and baselines versions, the git sha, the protocol version
and a hash of the whole episode set, the wrappers declared, and per env: status (`ok`, `over_budget`,
`error`), episodes, success, mean return, mean dv, mean steps, CPU seconds and outcomes.

**CPU budget** (thread CPU, `CPU_BUDGET_S`): measured on the seeded runs, the heaviest rows are
ToMars-v0 (8 episodes x ~16.1k steps = 129k steps, 20 s CPU) and MarsLandingFromOrbit-v0 (16 x 2.5k
steps, 9 s): about 150 us per step, a numpy MLP adds about 20 us. Per-env caps are about 6x that
(150 s for ToMars-v0, 80 s Mars landing, 30-40 s the rest) and 450 s per submission. An entry that
exceeds a cap is listed as `over_budget` and unranked.

**Queue** (`leaderboard_queue.Queue`): one JSON file under a file lock; `work_once` holds a worker
lock for the whole evaluation, so evaluations run one at a time even across processes. A crashed
`running` job returns to `queued`. Limits above; duplicates of an open source are refused.

## Run it

```bash
pip install -e ".[dev,render,train]" gradio huggingface_hub
python space/app.py                                  # http://127.0.0.1:7860, data in space/data
nice -n 10 python scripts/seed_leaderboard.py --out space/seed   # re-seed the baselines
```

## Deploying (owner)

1. Create a Gradio Space and push the contents of `space/` as its repo root (the layout check allows
   `space/`); pin the git sha in `requirements.txt` first.
2. Enable persistent storage (the app reads `ORBITAL_LB_DATA`, e.g. `/data`), or accept that the queue
   and submitted results reset on restart; seed results are copied in on first start.
3. Hardware: the free CPU tier is enough (one evaluation at a time, a few minutes at most).
4. Re-seed when an env, pilot or the protocol changes (the protocol hash in each result says which
   episode set it was flown on).

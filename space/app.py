"""The orbital-gym leaderboard Space: tables per env, a submission form, the queue.

    python space/app.py          # local; data in $ORBITAL_LB_DATA (default space/data)

Seeded baselines come from space/seed (copied into the data dir on first start).
A background thread evaluates queued submissions one at a time.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from typing import Any

import gradio as gr
import orbital_gym  # noqa: F401  (registers the ids)
import pandas as pd
from orbital_gym_baselines.benchmark import ENV_IDS
from orbital_gym_baselines.leaderboard import (
    PROTOCOL_VERSION,
    SubmissionError,
    leaderboard,
    load_records,
)
from orbital_gym_baselines.leaderboard_queue import Queue

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("ORBITAL_LB_DATA", os.path.join(HERE, "data"))
queue = Queue(DATA)
PROTOCOL_MD = """\
**Protocol (decision 0009, version {v}).** Each env flies a fixed episode set: missions with a landing
site fly an even grid of 8 sites (seeds 0-7), the others 8 seeds; practice ids fly `nominal=True`
(parking-orbit entry) over 16 sites. Scores are the env's own: `success` is `info["success"]`, `return`
the native reward summed (a recipe-wrapped policy is scored on `info["native_reward"]`), `dv` the
delta-v used, `steps` the episode length. Practice-id returns are not comparable with the missions'.
Ranking: success, then mean return. Each env has a CPU budget; an entry over it is listed last and
unranked. Format and rules: `docs/leaderboard.md`.
""".replace("{v}", str(PROTOCOL_VERSION))


def seed_data() -> None:
    src, dst = os.path.join(HERE, "seed", "results"), queue.results
    if os.path.isdir(src):
        for fn in os.listdir(src):
            if not os.path.exists(os.path.join(dst, fn)):
                shutil.copy(os.path.join(src, fn), dst)


def table(env_id: str) -> pd.DataFrame:
    rows = leaderboard(load_records(queue.results), env_id)
    return pd.DataFrame(
        [
            {
                "rank": i + 1 if r["status"] == "ok" else "-",
                "entry": ("[baseline] " if r["kind"] == "baseline" else "") + r["name"],
                "author": r["author"],
                "status": r["status"],
                "episodes": r["episodes"],
                "success %": round(100 * r["success"]),
                "mean return": round(r["ret"]),
                "mean dv (m/s)": round(r["dv_used"]),
                "mean steps": round(r["steps"]),
                "outcomes": ", ".join(f"{k} {v}" for k, v in r["terminations"].items()),
                "orbital-gym": r["versions"]["orbital_gym"],
                "commit": r["versions"]["git_sha"][:8],
            }
            for i, r in enumerate(rows)
        ],
        columns=["rank", "entry", "author", "status", "episodes", "success %", "mean return",
                 "mean dv (m/s)", "mean steps", "outcomes", "orbital-gym", "commit"],
    )  # fmt: skip


def status_table() -> pd.DataFrame:
    def fmt(t: float | None) -> str:
        return time.strftime("%Y-%m-%d %H:%M", time.gmtime(t)) if t else ""

    return pd.DataFrame(
        [
            {"job": j["id"], "source": j["source"], "name": j["name"], "status": j["status"],
             "submitted (UTC)": fmt(j["submitted_at"]), "finished (UTC)": fmt(j["finished_at"]),
             "error": j["error"]}
            for j in reversed(queue.jobs())
        ],
        columns=["job", "source", "name", "status", "submitted (UTC)", "finished (UTC)", "error"],
    )  # fmt: skip


def submit(repo_id: str) -> str:
    try:
        job = queue.submit(repo_id.strip())
    except SubmissionError as e:
        return f"Rejected: {e}"
    except Exception as e:
        return f"Could not fetch it: {type(e).__name__}: {e}"
    if job["status"] == "needs_review":
        return f"Queued as {job['id']}: it contains code, so it waits for a manual review."
    return f"Queued as {job['id']}."


def worker() -> None:
    while True:
        try:
            if queue.work_once() is None:
                time.sleep(5)
        except Exception:
            time.sleep(30)


def build() -> Any:
    with gr.Blocks(title="orbital-gym leaderboard") as demo:
        gr.Markdown("# orbital-gym leaderboard\nNative scores on the fixed benchmark protocol.")
        with gr.Tab("Leaderboard"):
            env = gr.Dropdown(list(ENV_IDS), value=ENV_IDS[5], label="Env")
            grid = gr.Dataframe(
                table(ENV_IDS[5]), interactive=False, label="Click a header to sort"
            )
            env.change(table, env, grid)
            gr.Button("Refresh").click(table, env, grid)
        with gr.Tab("Submit"):
            gr.Markdown(
                "A Hub model repo with `orbital_gym_submission.json` and an `.npz` of MLP weights "
                "(see `docs/leaderboard.md`). Declarative submissions run no submitter code."
            )
            repo = gr.Textbox(label="Hub repo id", placeholder="user/model")
            msg = gr.Markdown()
            gr.Button("Submit", variant="primary").click(submit, repo, msg)
        with gr.Tab("Queue"):
            jobs = gr.Dataframe(status_table(), interactive=False)
            gr.Button("Refresh").click(status_table, None, jobs)
        with gr.Tab("Protocol"):
            gr.Markdown(PROTOCOL_MD)
    return demo


if __name__ == "__main__":
    seed_data()
    threading.Thread(target=worker, daemon=True).start()
    build().launch(server_name=os.environ.get("HOST", "127.0.0.1"), server_port=7860)

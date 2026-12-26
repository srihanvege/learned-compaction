"""Run N episodes from a config and write their logs.

    uv run python scripts/run_episodes.py configs/synthetic_oracle.yaml --episodes 50
    uv run python scripts/run_episodes.py configs/synthetic_full.yaml --episodes 50 --repeats 3

Writes runs/<YYYY-MM-DD>-<name>/{config.yaml, logs/episodes.jsonl}, or the same files
under --out (labeling and training configs name fixed run directories), and prints a
one-line summary. Every hyperparameter comes from the config (CLAUDE.md rule 7).
"""

from __future__ import annotations

import argparse
import datetime as dt
import shutil
from pathlib import Path

from lcomp.core.config import load_config
from lcomp.core.logio import write_episode_logs
from lcomp.runner.build import build_runtime, run_configured_episode


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("config", type=Path)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument(
        "--repeats", type=int, default=1, help="runs per task, each with fresh actor samples"
    )
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, help="run directory; default <runs-dir>/<date>-<name>")
    args = p.parse_args()

    cfg = load_config(args.config)
    run_dir = args.out or args.runs_dir / f"{dt.date.today().isoformat()}-{cfg.name}"

    runtime = build_runtime(cfg)  # load models once
    logs = [
        run_configured_episode(cfg, i, runtime, run=r)
        for i in range(args.episodes)
        for r in range(args.repeats)
    ]
    write_episode_logs(run_dir / "logs" / "episodes.jsonl", logs)
    shutil.copyfile(args.config, run_dir / "config.yaml")

    n = len(logs)
    success = sum(bool(log.outcome and log.outcome.success) for log in logs) / n
    violated = sum(bool(log.outcome and log.outcome.constraint_violations) for log in logs) / n
    forced = sum(len(ev.forced) for log in logs for ev in log.compaction_events)
    print(
        f"{cfg.name}: {n} episodes, success={success:.2f}, "
        f"violation_rate={violated:.2f}, forced_drops={forced} -> {run_dir}"
    )


if __name__ == "__main__":
    main()

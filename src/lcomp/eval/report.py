"""Results tables for a sweep directory (ROADMAP T2.4 M2 table), from logs only.

Reads ``cells/<kind>-b<budget>/`` under a sweep run directory (layout in
``lcomp.runner.sweep``) and renders one markdown table: a row per compactor and
budget with success, violation rate, context, compute, fallback, and wall time.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from pathlib import Path

from lcomp.core.config import load_config
from lcomp.core.logio import read_episode_logs
from lcomp.eval.metrics import RunMetrics, run_metrics
from lcomp.runner.sweep import read_timings


@dataclass(frozen=True)
class CellResult:
    compactor: str
    budget: int
    metrics: RunMetrics
    seconds_per_episode: float | None  # None when timings.jsonl is missing


def load_cell(cell_dir: Path) -> CellResult:
    cfg = load_config(cell_dir / "config.yaml")
    logs = read_episode_logs(cell_dir / "logs" / "episodes.jsonl")
    seconds = None
    if (cell_dir / "logs" / "timings.jsonl").exists():
        timings = read_timings(cell_dir)
        seconds = statistics.fmean(t.seconds for t in timings) if timings else None
    return CellResult(cfg.compactor.kind, cfg.budget, run_metrics(logs), seconds)


def load_sweep_results(sweep_dir: Path) -> list[CellResult]:
    """Every cell with logs, ordered by compactor name then budget."""
    cells = [
        load_cell(d)
        for d in sorted((sweep_dir / "cells").iterdir())
        if (d / "logs" / "episodes.jsonl").exists()
    ]
    return sorted(cells, key=lambda c: (c.compactor, c.budget))


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def _num(x: float | None, digits: int = 0) -> str:
    return "-" if x is None else f"{x:,.{digits}f}"


COLUMNS = (
    "compactor",
    "budget",
    "n",
    "success",
    "violations/ep",
    "mean ctx",
    "peak ctx",
    "total tok/ep",
    "summ tok/ep",
    "comp tok/ep",
    "fallback",
    "recall/ep",
    "s/ep",
)


def results_table(cells: list[CellResult]) -> str:
    rows = []
    for c in cells:
        m = c.metrics
        rows.append(
            (
                c.compactor,
                str(c.budget),
                str(m.n_episodes),
                _pct(m.success_rate),
                _num(m.violation_rate, 2),
                _num(m.mean_context_tokens),
                _num(m.peak_context_tokens),
                _num(m.mean_total_tokens),
                _num(m.mean_summarizer_tokens),
                _num(m.mean_compactor_tokens),
                _pct(m.fallback_rate),
                _num(m.recall_per_episode, 2),
                _num(c.seconds_per_episode, 2),
            )
        )
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + "\n"

"""Results tables for a sweep directory (ROADMAP T2.4 M2 table), from logs only.

Reads ``cells/<name>-b<budget>/`` under a sweep run directory (layout in
``lcomp.runner.sweep``) and renders one markdown table: a row per compactor and
budget with success, clean success, reward, violation rate, context, compute,
fallback, and wall time.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from pathlib import Path

from lcomp.core.config import EvalConfig, LabelingConfig, load_config
from lcomp.core.logio import read_episode_logs
from lcomp.core.seeding import derive_seed
from lcomp.eval.bootstrap import Interval, bootstrap_mean, group_by_task
from lcomp.eval.cost import estimate_labeling
from lcomp.eval.metrics import EpisodeMetrics, RunMetrics, aggregate, episode_metrics
from lcomp.runner.sweep import read_timings


@dataclass(frozen=True)
class CellResult:
    compactor: str
    budget: int
    metrics: RunMetrics
    seconds_per_episode: float | None  # None when timings.jsonl is missing
    episodes: tuple[EpisodeMetrics, ...] = ()
    success_ci: Interval | None = None  # task-level bootstrap (eval.bootstrap)
    total_tokens_ci: Interval | None = None
    clean_success_ci: Interval | None = None
    reward_ci: Interval | None = None


def load_cell(cell_dir: Path, eval_cfg: EvalConfig | None = None) -> CellResult:
    """``eval_cfg`` adds bootstrap CIs, seeded from the cell's master seed."""
    cfg = load_config(cell_dir / "config.yaml")
    logs = read_episode_logs(cell_dir / "logs" / "episodes.jsonl")
    episodes = tuple(episode_metrics(log) for log in logs)
    seconds = None
    if (cell_dir / "logs" / "timings.jsonl").exists():
        timings = read_timings(cell_dir)
        seconds = statistics.fmean(t.seconds for t in timings) if timings else None
    success_ci = tokens_ci = clean_ci = reward_ci = None
    if eval_cfg is not None:
        tasks = [(e.env_id, e.seed) for e in episodes]
        name, budget = cfg.compactor.display_name, cfg.budget

        def ci(values: list[float], what: str) -> Interval:
            seed = derive_seed(cfg.master_seed, eval_cfg.seed_tag, name, budget, what)
            groups = group_by_task(values, tasks)
            return bootstrap_mean(groups, eval_cfg.n_bootstrap, eval_cfg.confidence, seed)

        success_ci = ci([float(e.success) for e in episodes], "success")
        tokens_ci = ci([float(e.total_tokens) for e in episodes], "total_tokens")
        clean_ci = ci([float(e.clean_success) for e in episodes], "clean_success")
        reward_ci = ci([e.reward for e in episodes], "reward")
    return CellResult(
        cfg.compactor.display_name,
        cfg.budget,
        aggregate(episodes),
        seconds,
        episodes,
        success_ci,
        tokens_ci,
        clean_ci,
        reward_ci,
    )


def load_sweep_results(sweep_dir: Path, eval_cfg: EvalConfig | None = None) -> list[CellResult]:
    """Every cell with logs, ordered by compactor name then budget."""
    cells = [
        load_cell(d, eval_cfg)
        for d in sorted((sweep_dir / "cells").iterdir())
        if (d / "logs" / "episodes.jsonl").exists()
    ]
    return sorted(cells, key=lambda c: (c.compactor, c.budget))


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def _ci_pct(iv: Interval | None) -> str:
    return "" if iv is None else f" [{100 * iv.low:.1f}, {100 * iv.high:.1f}]"


def _num(x: float | None, digits: int = 0) -> str:
    return "-" if x is None else f"{x:,.{digits}f}"


def _ci_num(iv: Interval | None, digits: int = 2) -> str:
    return "" if iv is None else f" [{iv.low:.{digits}f}, {iv.high:.{digits}f}]"


COLUMNS = (
    "compactor",
    "budget",
    "n",
    "success",
    "clean success",
    "reward",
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
                _pct(m.success_rate) + _ci_pct(c.success_ci),
                _pct(m.clean_success_rate) + _ci_pct(c.clean_success_ci),
                _num(m.mean_reward, 2) + _ci_num(c.reward_ci),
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


# --------------------------------------------------------------------------- cost


def cost_table(sweep_dir: Path, labeling: LabelingConfig) -> str:
    """Per-cell cost of one episode and of counterfactually labeling ``n_episodes``
    episodes collected under that cell's compactor (``eval.cost``)."""
    header = (
        "compactor",
        "budget",
        "s/ep",
        "tok/ep",
        "events/ep",
        "branches/ep",
        "label tok/ep",
        "label s/ep",
        f"label GPU-h ({labeling.n_episodes} ep)",
    )
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for d in sorted((sweep_dir / "cells").iterdir()):
        if not (d / "logs" / "episodes.jsonl").exists():
            continue
        cfg = load_config(d / "config.yaml")
        logs = read_episode_logs(d / "logs" / "episodes.jsonl")
        timings = read_timings(d) if (d / "logs" / "timings.jsonl").exists() else None
        seconds = {t.episode_id: t.seconds for t in timings} if timings else None
        est = estimate_labeling(logs, labeling, seconds)
        sec_ep = statistics.fmean(seconds.values()) if seconds else None
        row = (
            cfg.compactor.display_name,
            str(cfg.budget),
            _num(sec_ep, 2),
            _num(statistics.fmean(log.ledger.total_tokens for log in logs)),
            _num(est.labeled_events_per_episode, 1),
            _num(est.continuations_per_episode),
            _num(est.tokens_per_episode),
            _num(est.seconds_per_episode, 1),
            _num(est.total_gpu_hours, 1),
        )
        lines.append("| " + " | ".join(row) + " |")
    plan = (
        f"Plan: K={labeling.k_continuations}, {labeling.n_alternatives} alternatives, "
        f"<={labeling.max_items_per_event} items/event, events/episode="
        f"{labeling.events_per_episode or 'all'}, {labeling.n_episodes} episodes. "
        "Seconds are sequential (no batching of continuations)."
    )
    if labeling.gpu_hours_budget is not None:
        plan += f" Budget: {labeling.gpu_hours_budget:g} GPU-hours."
    return plan + "\n\n" + "\n".join(lines) + "\n"

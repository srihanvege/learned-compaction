"""Pareto figures (ARCHITECTURE.md §10): success vs total compute per episode.

One line per compactor through its budgets, 95% CI error bars on both axes, the
frontier dashed. Needs the ``plots`` extra (matplotlib); rendered headless with
the Agg backend. Colors are fixed per compactor so figures stay comparable.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from lcomp.eval.pareto import ParetoPoint, curves, frontier

COLORS = {
    "full": "#4d4d4d",
    "fifo": "#d62728",
    "recursive_summary": "#1f77b4",
    "memgpt_paging": "#ff7f0e",
    "prompted": "#9467bd",
    "features": "#8c564b",
    "learned": "#2ca02c",
    "oracle": "#bcbd22",
}
_FALLBACK = "#7f7f7f"


def budget_label(budget: int) -> str:
    """``2048`` -> ``2k``, ``1536`` -> ``1.5k``, ``768`` -> ``768``."""
    return f"{budget / 1024:.3g}k" if budget >= 1024 else str(budget)


def _err(p: ParetoPoint, attr: str) -> tuple[float, float]:
    iv = p.compute_ci if attr == "compute" else p.success_ci
    value = getattr(p, attr)
    if iv is None:
        return (0.0, 0.0)
    return (max(value - iv.low, 0.0), max(iv.high - value, 0.0))


def plot_pareto(points: Sequence[ParetoPoint], path: Path, title: str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, pts in curves(points).items():
        xs = [p.compute for p in pts]
        ys = [p.success for p in pts]
        xerr = list(zip(*(_err(p, "compute") for p in pts), strict=True))
        yerr = list(zip(*(_err(p, "success") for p in pts), strict=True))
        ax.errorbar(
            xs, ys, xerr=xerr, yerr=yerr, marker="o", capsize=3, label=name,
            color=COLORS.get(name, _FALLBACK),
        )  # fmt: skip
        for p in pts:
            ax.annotate(budget_label(p.budget),
                        (p.compute, p.success), textcoords="offset points", xytext=(4, 4),
                        fontsize=7)  # fmt: skip
    front = frontier(points)
    ax.plot([p.compute for p in front], [p.success for p in front], "k--", lw=1, label="frontier")
    ax.set_xscale("log")
    ax.set_xlabel("total compute per episode (tokens: actor + summarizer + compactor)")
    ax.set_ylabel("success rate")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, metadata={"Software": None})
    plt.close(fig)
    return path

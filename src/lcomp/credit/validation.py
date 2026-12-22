"""Agreement of credit labels with the oracle (ARCHITECTURE.md §8.2; ROADMAP T4.3).

Reported before any label is used for training:

- **counterfactual AUROC:** score ``-value(i, DROP)`` (how much dropping the item
  hurts) against ``oracle.needed_later``;
- **hindsight AUROC:** the binary hindsight label against the same truth, over all
  hindsight decisions and over just the (event, item) pairs that also have a
  counterfactual DROP label, so the two numbers compare like with like.

A second, time-aware truth counts an item as needed only if its
``needed_at_step`` is at or after the labeled event (or unknown): an item
already used before the fork cannot be needed by the continuation.

Items without an oracle label (actor turns, tool results) are left out. Summaries
and stubs take the label of their source item. This module reads oracle fields by
design; it is evaluation, not a compactor.

``label_breakdown`` groups DROP labels by what the item is (its source fact's kind
and oracle state at the event), to see where the signal lands: on the facts the
task needs, or on noise (docs/t5_1_features_results.md).
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from lcomp.core.types import Action, ContextItem, EpisodeLog
from lcomp.credit.counterfactual import CounterfactualLabel, ReturnWeights
from lcomp.credit.hindsight import hindsight_labels
from lcomp.eval.metrics import episode_items, item_oracles
from lcomp.memory.context_manager import source_id


def auroc(scores: Sequence[float], labels: Sequence[bool]) -> float:
    """Probability a random positive outscores a random negative (ties count half).

    NaN unless both classes are present. Rank-based, O(n log n).
    """
    if len(scores) != len(labels):
        raise ValueError("scores and labels must align")
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return math.nan
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        mid = (i + j) / 2 + 1  # average 1-based rank of the tie group
        for t in range(i, j + 1):
            ranks[order[t]] = mid
        i = j + 1
    pos_rank_sum = sum(r for r, y in zip(ranks, labels, strict=True) if y)
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


Key = tuple[str, int, str]  # (episode_id, event_index, item_id)


@dataclass(frozen=True)
class AgreementReport:
    counterfactual_auroc: float
    counterfactual_auroc_timed: float  # truth: still needed at or after the event step
    hindsight_auroc: float
    hindsight_auroc_same_items: float
    n_counterfactual: int  # DROP labels with an oracle truth
    n_hindsight: int  # hindsight labels with an oracle truth
    n_positive: int  # oracle-needed among the counterfactual DROP labels
    mean_value_std: float  # mean standard error of value(i, DROP); NaN if K < 2

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _truth(log: EpisodeLog) -> dict[str, tuple[bool, int | None]]:
    """(needed_later, needed_at_step) per item that has an oracle label."""
    return {
        item_id: (oracle.needed_later, oracle.needed_at_step)
        for item_id, oracle in item_oracles(log).items()
        if oracle is not None
    }


def oracle_agreement(
    logs: Sequence[EpisodeLog],
    labels: Sequence[CounterfactualLabel],
    weights: ReturnWeights,
) -> AgreementReport:
    truth = {log.episode_id: _truth(log) for log in logs}

    def needed(episode_id: str, item_id: str) -> bool | None:
        t = truth[episode_id].get(source_id(item_id))
        return None if t is None else t[0]

    def needed_from(episode_id: str, item_id: str, step: int) -> bool:
        """Still needed at or after ``step`` (labeled items only)."""
        flag, at = truth[episode_id][source_id(item_id)]
        return flag and (at is None or at >= step)

    cf_scores, cf_truth, cf_timed, stderrs = [], [], [], []
    cf_keys: set[Key] = set()
    for lab in labels:
        if lab.action is not Action.DROP:
            continue
        y = needed(lab.episode_id, lab.item_id)
        if y is None:
            continue
        cf_scores.append(-lab.value(weights))
        cf_truth.append(y)
        cf_timed.append(needed_from(lab.episode_id, lab.item_id, lab.step))
        stderrs.append(lab.value_stderr(weights))
        cf_keys.add((lab.episode_id, lab.event_index, lab.item_id))

    hs_all: list[tuple[float, bool]] = []
    hs_same: list[tuple[float, bool]] = []
    for log in logs:
        for h in hindsight_labels(log):
            y = needed(log.episode_id, h.item_id)
            if y is None:
                continue
            pair = (float(h.positive), y)
            hs_all.append(pair)
            if (h.episode_id, h.event_index, h.item_id) in cf_keys:
                hs_same.append(pair)

    def au(pairs: list[tuple[float, bool]]) -> float:
        return auroc([p[0] for p in pairs], [p[1] for p in pairs])

    finite = [s for s in stderrs if not math.isnan(s)]
    return AgreementReport(
        counterfactual_auroc=auroc(cf_scores, cf_truth),
        counterfactual_auroc_timed=auroc(cf_scores, cf_timed),
        hindsight_auroc=au(hs_all),
        hindsight_auroc_same_items=au(hs_same),
        n_counterfactual=len(cf_scores),
        n_hindsight=len(hs_all),
        n_positive=sum(cf_truth),
        mean_value_std=statistics.fmean(finite) if finite else math.nan,
    )


# --------------------------------------------------------------------------- breakdown


def label_category(item: ContextItem, step: int) -> str:
    """``<fact kind>:<state>`` for an oracle-labeled item, else the item kind.

    Fact kind is the prefix of the first fact id (``rule``, ``loc``, ``move``, ...),
    or the item kind if there is none. State at ``step``: ``needed`` (needed at or
    after it, or when unknown), ``used`` (needed only before it), ``stale``
    (superseded by a later fact), ``unneeded``.
    """
    o = item.oracle
    if o is None:
        return item.kind.value
    kind = o.fact_ids[0].split(":", 1)[0] if o.fact_ids else item.kind.value
    if o.needed_later:
        live = o.needed_at_step is None or o.needed_at_step >= step
        state = "needed" if live else "used"
    else:
        state = "stale" if o.superseded else "unneeded"
    return f"{kind}:{state}"


@dataclass(frozen=True)
class CategoryStats:
    category: str
    n: int  # DROP labels
    n_needed: int  # labeled needed: value(i, DROP) < -margin
    mean_value: float
    min_value: float


def label_breakdown(
    logs: Sequence[EpisodeLog],
    labels: Sequence[CounterfactualLabel],
    weights: ReturnWeights,
    margin: float,
) -> list[CategoryStats]:
    """DROP labels grouped by ``label_category`` of their source item, by name."""
    items = {log.episode_id: {i.item_id: i for i in episode_items(log)} for log in logs}
    values: dict[str, list[float]] = {}
    for lab in labels:
        if lab.action is not Action.DROP:
            continue
        item = items[lab.episode_id][source_id(lab.item_id)]
        values.setdefault(label_category(item, lab.step), []).append(lab.value(weights))
    return [
        CategoryStats(cat, len(vs), sum(v < -margin for v in vs), statistics.fmean(vs), min(vs))
        for cat, vs in sorted(values.items())
    ]


def breakdown_table(stats: Sequence[CategoryStats]) -> str:
    total = sum(s.n for s in stats)
    needed = sum(s.n_needed for s in stats)
    lines = [
        "| category | labels | share | labeled needed | share of needed | mean value | min |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in stats:
        lines.append(
            f"| {s.category} | {s.n} | {100 * s.n / total:.1f}% | {s.n_needed} "
            f"| {100 * s.n_needed / needed if needed else 0.0:.1f}% "
            f"| {s.mean_value:+.3f} | {s.min_value:+.2f} |"
        )
    return "\n".join(lines) + "\n"

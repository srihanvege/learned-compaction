"""Agreement of credit labels with the oracle (ARCHITECTURE.md §8.2; ROADMAP T4.3).

Reported before any label is used for training:

- **counterfactual AUROC:** score ``-value(i, DROP)`` (how much dropping the item
  hurts) against ``oracle.needed_later``;
- **hindsight AUROC:** the binary hindsight label against the same truth, over all
  hindsight decisions and over just the (event, item) pairs that also have a
  counterfactual DROP label, so the two numbers compare like with like.

Items without an oracle label (actor turns, tool results) are left out. Summaries
and stubs take the label of their source item. This module reads oracle fields by
design; it is evaluation, not a compactor.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from lcomp.core.types import Action, EpisodeLog
from lcomp.credit.counterfactual import CounterfactualLabel, ReturnWeights
from lcomp.credit.hindsight import hindsight_labels
from lcomp.eval.metrics import item_oracles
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
    hindsight_auroc: float
    hindsight_auroc_same_items: float
    n_counterfactual: int  # DROP labels with an oracle truth
    n_hindsight: int  # hindsight labels with an oracle truth
    n_positive: int  # oracle-needed among the counterfactual DROP labels
    mean_value_std: float  # mean standard error of value(i, DROP); NaN if K < 2

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _truth(log: EpisodeLog) -> dict[str, bool]:
    return {
        item_id: oracle.needed_later
        for item_id, oracle in item_oracles(log).items()
        if oracle is not None
    }


def oracle_agreement(
    logs: Sequence[EpisodeLog],
    labels: Sequence[CounterfactualLabel],
    weights: ReturnWeights,
) -> AgreementReport:
    truth: dict[str, dict[str, bool]] = {log.episode_id: _truth(log) for log in logs}

    def needed(episode_id: str, item_id: str) -> bool | None:
        return truth[episode_id].get(source_id(item_id))

    cf_scores, cf_truth, stderrs = [], [], []
    cf_keys: set[Key] = set()
    for lab in labels:
        if lab.action is not Action.DROP:
            continue
        y = needed(lab.episode_id, lab.item_id)
        if y is None:
            continue
        cf_scores.append(-lab.value(weights))
        cf_truth.append(y)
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
        hindsight_auroc=au(hs_all),
        hindsight_auroc_same_items=au(hs_same),
        n_counterfactual=len(cf_scores),
        n_hindsight=len(hs_all),
        n_positive=sum(cf_truth),
        mean_value_std=statistics.fmean(finite) if finite else math.nan,
    )

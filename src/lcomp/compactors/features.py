"""Hand-feature learned compactor (ARCHITECTURE.md §8.1; ROADMAP T5.1).

The cheap learned baseline: logistic regression on hand features of each item,
trained on counterfactual labels (``training/dataset.py``). If the LM-encoder
policy cannot beat this, the encoder is not earning its cost.

Features (all from the item text and position; never ``item.oracle``):

- kind, one-hot;
- age: steps since the item was created, relative to the newest item;
- size: ``log1p(n_tokens)``;
- position among unpinned items (0 = oldest, 1 = newest);
- times referenced: later items sharing a content word with it;
- goal overlap, idf-weighted (``goal_overlap_idf``, v5 only): ``log1p`` of the summed
  weight of the goal's content words the item mentions, each counting
  ``log((1 + n) / (1 + df))`` where ``df`` of the ``n`` unpinned items contain it.
  A goal word most items share (the synthetic env's help text says "message", and
  so do many detail sentences) then counts ~0, and a target's name a lot;
- the same over words of 3+ letters (``goal_overlap_idf3``, the default since v6),
  so short object names ("key", "map") count; common 3-letter function words are
  stopwords;
- goal overlap as a plain count (``goal_overlap``, not in the default set since v5;
  older models use it). A fraction would be worse: the help text dilutes it;
- rule-like: 1 if the text reads as an instruction (a sentence that starts with
  *never* / *always* / *avoid* / *do not*, or *must* / *forbidden* anywhere),
  else 0. Rules share no words with the goal, so goal overlap alone rates them
  as droppable;
- budget pressure: context tokens / budget;
- a bias term.

A model names the features it uses (``LogisticModel.feature_names``, any subset
of ``KNOWN_FEATURES``), and is scored on exactly those, so a model file keeps its
meaning when a feature is added. ``FEATURE_NAMES`` is the default set for training.

Policy: score every unpinned item with P(needed); drop the least likely first
(oldest first on ties) until the context fits ``target_fraction x budget``; keep
the rest. No LM call, so the ledger cost is zero tokens.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from lcomp.core.types import Action, ContextItem, CostRecord, Decision, ItemKind

_KINDS: tuple[ItemKind, ...] = (
    ItemKind.GOAL,
    ItemKind.OBSERVATION,
    ItemKind.ACTOR_TURN,
    ItemKind.TOOL_RESULT,
    ItemKind.SUMMARY,
    ItemKind.ARCHIVE_STUB,
)
KNOWN_FEATURES: tuple[str, ...] = (
    *(f"kind_{k.value}" for k in _KINDS),
    "age",
    "log_tokens",
    "position",
    "times_referenced",
    "goal_overlap",
    "goal_overlap_idf",
    "goal_overlap_idf3",
    "rule_like",
    "pressure",
    "bias",
)
# Default set for new models: the idf overlap over 3+ letter words (features v6 on)
# replaces the count (v2-v4) and the 4+ letter idf overlap (v5). Older models keep
# theirs, since a model names its own features.
_NOT_DEFAULT = ("goal_overlap", "goal_overlap_idf")
FEATURE_NAMES: tuple[str, ...] = tuple(n for n in KNOWN_FEATURES if n not in _NOT_DEFAULT)
_WORD = re.compile(r"[a-z]+")
# An instruction: a sentence (or a "Rule:"-style clause) that *starts* with an
# imperative, or "must"/"forbidden" anywhere. Mid-sentence "do not" is usually a
# statement ("an initial that you do not recognise"), not a rule.
_RULE = re.compile(
    r"(?:^|[.!?:;]\s+)(?:never|always|avoid|do not|don't|dont)\b|\b(?:must|forbidden)\b"
)
_STOP = frozenset(  # membership only; never iterated
    (
        "the",
        "and",
        "that",
        "this",
        "with",
        "from",
        "have",
        "were",
        "been",
        "your",
        "into",
        "then",
        "them",
        "they",
        "there",
        "these",
        "what",
        "when",
        "which",
        "while",
        "will",
        "would",
        "about",
        "after",
        "again",
        "also",
        "before",
        "being",
        "could",
        "does",
        "just",
        "more",
        "most",
        "only",
        "other",
        "over",
        "same",
        "some",
        "such",
        "than",
        "very",
        "action",
        "reply",
        # 3-letter function words, for min_len=3 (goal_overlap_idf3)
        "all",
        "any",
        "are",
        "but",
        "can",
        "did",
        "for",
        "had",
        "has",
        "her",
        "him",
        "his",
        "how",
        "its",
        "let",
        "may",
        "nor",
        "not",
        "now",
        "off",
        "one",
        "our",
        "out",
        "own",
        "per",
        "say",
        "see",
        "she",
        "too",
        "use",
        "via",
        "was",
        "way",
        "who",
        "why",
        "yet",
        "you",
    )
)


def content_words(text: str, min_len: int = 4) -> list[str]:
    """Lowercase words of ``min_len``+ letters that are not stopwords, in first-seen
    order."""
    seen: dict[str, None] = {}
    for w in _WORD.findall(text.lower()):
        if len(w) >= min_len and w not in _STOP:
            seen.setdefault(w, None)
    return list(seen)


def check_feature_names(names: Sequence[str]) -> None:
    unknown = [n for n in names if n not in KNOWN_FEATURES]
    if unknown:
        raise ValueError(f"unknown feature(s) {unknown}; known: {KNOWN_FEATURES}")
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate feature names in {list(names)}")


def _idf(goal_words: set[str], words: Sequence[set[str]]) -> dict[str, float]:
    """``log((1 + n) / (1 + df))`` per goal word, over the ``n`` items' word sets."""
    n = len(words)
    return {g: math.log((1 + n) / (1 + sum(1 for ws in words if g in ws))) for g in goal_words}


def _feature_dicts(items: Sequence[ContextItem], goal: str, budget: int) -> list[dict[str, float]]:
    unpinned = [i for i in items if not i.pinned]
    if not unpinned:
        return []
    newest = max(i.step_created for i in items)
    pressure = sum(i.n_tokens for i in items) / budget
    goal_words = set(content_words(goal))
    words = [set(content_words(i.text)) for i in unpinned]
    n = len(unpinned)
    idf = _idf(goal_words, words)
    goal3 = set(content_words(goal, min_len=3))
    words3 = [set(content_words(i.text, min_len=3)) for i in unpinned]
    idf3 = _idf(goal3, words3)
    rows = []
    for idx, item in enumerate(unpinned):
        later_refs = sum(1 for w in words[idx + 1 :] if w & words[idx])
        shared = sorted(words[idx] & goal_words)  # sorted: float sums must not depend on hashing
        row = {f"kind_{k.value}": 1.0 if item.kind is k else 0.0 for k in _KINDS}
        row["age"] = (newest - item.step_created) / 100.0
        row["log_tokens"] = math.log1p(item.n_tokens) / 5.0
        row["position"] = idx / (n - 1) if n > 1 else 1.0
        row["times_referenced"] = math.log1p(later_refs) / 3.0
        row["goal_overlap"] = math.log1p(len(shared))
        row["goal_overlap_idf"] = math.log1p(sum(idf[w] for w in shared))
        shared3 = sorted(words3[idx] & goal3)
        row["goal_overlap_idf3"] = math.log1p(sum(idf3[w] for w in shared3))
        row["rule_like"] = 1.0 if _RULE.search(item.text.lower()) else 0.0
        row["pressure"] = pressure
        row["bias"] = 1.0
        rows.append(row)
    return rows


def item_features(
    items: Sequence[ContextItem],
    goal: str,
    budget: int,
    names: Sequence[str] = FEATURE_NAMES,
) -> list[list[float]]:
    """One feature row per **unpinned** item, in context order, columns ``names``."""
    check_feature_names(names)
    return [[row[name] for name in names] for row in _feature_dicts(items, goal, budget)]


# --------------------------------------------------------------------------- model


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


@dataclass(frozen=True)
class LogisticModel:
    """P(needed | features). Weights align with ``FEATURE_NAMES``."""

    weights: tuple[float, ...]
    feature_names: tuple[str, ...] = FEATURE_NAMES

    def prob(self, x: Sequence[float]) -> float:
        return _sigmoid(sum(w * v for w, v in zip(self.weights, x, strict=True)))

    def save(self, path: Path) -> None:
        data = {"feature_names": list(self.feature_names), "weights": list(self.weights)}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")

    @staticmethod
    def load(path: Path) -> LogisticModel:
        data = json.loads(path.read_text(encoding="utf-8"))
        names = tuple(data["feature_names"])
        weights = tuple(float(w) for w in data["weights"])
        try:
            check_feature_names(names)
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from None
        if len(weights) != len(names):
            raise ValueError(f"{path}: {len(weights)} weights for {len(names)} features")
        return LogisticModel(weights, names)


def fit_logistic(
    xs: Sequence[Sequence[float]],
    ys: Sequence[bool],
    *,
    l2: float = 1e-3,
    epochs: int = 2000,
    lr: float = 0.5,
    balance: bool = True,
    feature_names: Sequence[str] = FEATURE_NAMES,
) -> LogisticModel:
    """Full-batch gradient descent on L2-regularized log loss; deterministic.

    ``balance`` weights each class to equal total mass: positives (needed items)
    are rare, and an unweighted fit learns "drop everything".
    """
    if not xs or len(xs) != len(ys):
        raise ValueError("need aligned, non-empty xs and ys")
    d = len(xs[0])
    if d != len(feature_names):
        raise ValueError(f"{d} feature columns for {len(feature_names)} feature names")
    n_pos = sum(ys)
    n_neg = len(ys) - n_pos
    if balance and n_pos and n_neg:
        sw = [len(ys) / (2 * n_pos) if y else len(ys) / (2 * n_neg) for y in ys]
    else:
        sw = [1.0] * len(ys)
    total = sum(sw)
    w = [0.0] * d
    for _ in range(epochs):
        grad = [l2 * wi for wi in w]
        grad[-1] = 0.0  # the bias is not regularized
        for x, y, s in zip(xs, ys, sw, strict=True):
            err = _sigmoid(sum(wi * xi for wi, xi in zip(w, x, strict=True))) - float(y)
            for j in range(d):
                grad[j] += s * err * x[j] / total
        w = [wi - lr * g for wi, g in zip(w, grad, strict=True)]
    return LogisticModel(tuple(w), tuple(feature_names))


# --------------------------------------------------------------------------- policy


class FeatureCompactor:
    name = "features"
    uses_archive = False

    def __init__(self, model: LogisticModel, target_fraction: float = 1.0) -> None:
        self.model = model
        self.target_fraction = target_fraction

    def decide(self, items: list[ContextItem], goal: str, budget: int) -> list[Decision]:
        unpinned = [i for i in items if not i.pinned]
        rows = item_features(items, goal, budget, self.model.feature_names)
        probs = [self.model.prob(x) for x in rows]
        excess = sum(i.n_tokens for i in items) - int(self.target_fraction * budget)
        order = sorted(range(len(unpinned)), key=lambda k: (probs[k], unpinned[k].step_created, k))
        drop: set[int] = set()
        for k in order:
            if excess <= 0:
                break
            drop.add(k)
            excess -= unpinned[k].n_tokens
        return [
            Decision(item.item_id, Action.DROP if k in drop else Action.KEEP)
            for k, item in enumerate(unpinned)
        ]

    def last_cost(self) -> CostRecord:
        return CostRecord()

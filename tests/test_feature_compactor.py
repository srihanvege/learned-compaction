"""T5.1: hand features, logistic model, and the feature compactor."""

import math
import random
from pathlib import Path

import pytest

from lcomp.compactors.base import Compactor
from lcomp.compactors.features import (
    FEATURE_NAMES,
    KNOWN_FEATURES,
    FeatureCompactor,
    LogisticModel,
    content_words,
    fit_logistic,
    item_features,
)
from lcomp.core.types import Action, ContextItem, ItemKind


def _item(i: int, text: str, n: int = 10, kind: ItemKind = ItemKind.OBSERVATION,
          pinned: bool = False) -> ContextItem:  # fmt: skip
    return ContextItem(f"e:{i}:0", kind, text, i, n, pinned=pinned)


ITEMS = [
    _item(0, "system", 5, ItemKind.SYSTEM, pinned=True),
    _item(1, "The lantern is in the attic.", 8),
    _item(2, "A bird sings outside.", 6),
    _item(3, "Action: go attic", 4, ItemKind.ACTOR_TURN),
]
GOAL = "Collect these objects: lantern. Then reply done."


def test_content_words() -> None:
    assert content_words("The lantern is in the ATTIC, the attic!") == ["lantern", "attic"]


def test_feature_rows_and_values() -> None:
    rows = item_features(ITEMS, GOAL, budget=20)
    assert len(rows) == 3 and all(len(r) == len(FEATURE_NAMES) for r in rows)
    known = item_features(ITEMS, GOAL, budget=20, names=KNOWN_FEATURES)
    f = dict(zip(KNOWN_FEATURES, known[0], strict=True))
    assert rows[0] == [f[n] for n in FEATURE_NAMES]
    assert f["kind_observation"] == 1.0 and f["bias"] == 1.0
    assert f["age"] == pytest.approx(0.02) and f["position"] == 0.0
    assert f["times_referenced"] == pytest.approx(math.log1p(1) / 3)  # "attic" later
    assert f["goal_overlap"] == pytest.approx(math.log1p(1))
    assert f["goal_overlap_idf"] == pytest.approx(math.log1p(math.log(4 / 2)))  # 1 of 3
    assert f["pressure"] == pytest.approx(23 / 20)
    g = dict(zip(KNOWN_FEATURES, known[1], strict=True))
    assert g["goal_overlap"] == g["goal_overlap_idf"] == g["times_referenced"] == 0.0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Rule: never enter the greenhouse.", 1.0),
        ("You must not open the vault.", 1.0),
        ("Do not touch the stove.", 1.0),
        ("Don't go into the cellar.", 1.0),
        ("Always knock first. Avoid the garden.", 1.0),
        ("The lantern is in the attic.", 0.0),
        ("Nevertheless, the mustard is in the pantry.", 0.0),  # word boundaries
        # a statement, not an instruction (a synthetic-env filler sentence)
        ("The note ends with an initial that you do not recognise.", 0.0),
        ("I never liked the attic.", 0.0),
    ],
)
def test_rule_like_feature(text: str, expected: float) -> None:
    items = [_item(1, text, 8), _item(2, "A bird sings outside.", 6)]
    f = dict(zip(FEATURE_NAMES, item_features(items, GOAL, budget=20)[0], strict=True))
    assert f["rule_like"] == expected


def test_rule_like_ignores_goal_overlap() -> None:
    """A rule shares no words with the goal; the feature must still fire."""
    items = [_item(1, "Rule: never enter the greenhouse.", 8)]
    f = dict(zip(FEATURE_NAMES, item_features(items, GOAL, budget=20)[0], strict=True))
    assert f["goal_overlap_idf3"] == 0.0 and f["rule_like"] == 1.0


def test_fit_separates_a_learnable_rule() -> None:
    rng = random.Random(0)
    xs, ys = [], []
    for _ in range(300):
        x = [rng.random() for _ in range(3)] + [1.0]
        xs.append(x)
        ys.append(x[0] + 0.2 * rng.random() > 0.7)  # rare-ish positives
    names = ("age", "log_tokens", "position", "bias")  # one per column
    m = fit_logistic(xs, ys, epochs=500, feature_names=names)
    assert m.weights[0] > 1.0 and m.feature_names == names
    acc = sum((m.prob(x) > 0.5) == y for x, y in zip(xs, ys, strict=True)) / len(ys)
    assert acc > 0.85
    assert fit_logistic(xs, ys, epochs=500, feature_names=names) == m  # deterministic
    with pytest.raises(ValueError, match="columns"):
        fit_logistic(xs, ys, epochs=1)  # 4 columns, 14 default names


def test_model_roundtrip(tmp_path: Path) -> None:
    m = LogisticModel(tuple(float(i) for i in range(len(FEATURE_NAMES))))
    m.save(tmp_path / "m.json")
    assert LogisticModel.load(tmp_path / "m.json") == m
    (tmp_path / "bad.json").write_text('{"feature_names": ["x"], "weights": [1]}')
    with pytest.raises(ValueError):
        LogisticModel.load(tmp_path / "bad.json")


def test_compactor_drops_least_likely_needed_until_fit() -> None:
    w = [0.0] * len(FEATURE_NAMES)
    w[FEATURE_NAMES.index("goal_overlap_idf3")] = 10.0  # goal-related items are needed
    comp = FeatureCompactor(LogisticModel(tuple(w)))
    assert isinstance(comp, Compactor)
    decisions = comp.decide(ITEMS, GOAL, budget=17)  # 23 tokens: must free 6
    acts = {d.item_id: d.action for d in decisions}
    assert "e:0:0" not in acts  # pinned
    assert acts["e:1:0"] is Action.KEEP  # mentions the goal object
    assert acts["e:2:0"] is Action.DROP  # oldest of the unneeded items, 6 tokens
    assert acts["e:3:0"] is Action.KEEP
    assert comp.last_cost().total_tokens == 0


def test_compactor_keeps_everything_when_it_fits() -> None:
    comp = FeatureCompactor(LogisticModel(tuple([0.0] * len(FEATURE_NAMES))))
    assert all(d.action is Action.KEEP for d in comp.decide(ITEMS, GOAL, budget=100))


def test_idf_goal_overlap_discounts_words_most_items_share() -> None:
    """A goal word most items contain (the env's "message") says little; a target
    name few items contain says a lot. The plain count scores both the same."""
    items = [_item(1, "The crown is in the pantry. A message.")] + [
        _item(i, "A bird sings. The message ends.") for i in range(2, 7)
    ]
    goal = "Collect these objects: crown. Wait for the next message."
    names = ("goal_overlap", "goal_overlap_idf")
    rows = item_features(items, goal, budget=100, names=names)
    (count_t, idf_t), (count_d, idf_d) = rows[0], rows[1]
    assert count_t == pytest.approx(math.log1p(2)) and count_d == pytest.approx(math.log1p(1))
    assert idf_d == 0.0  # "message" is in all 6 items: log(7 / 7)
    assert idf_t == pytest.approx(math.log1p(math.log(7 / 2)))  # "crown": 1 of 6


def test_models_compute_the_features_they_were_trained_on(tmp_path: Path) -> None:
    """Old model files keep their feature set; new ones may name any known subset."""
    m = LogisticModel((5.0, -1.0), ("goal_overlap_idf", "bias"))
    m.save(tmp_path / "m.json")
    assert LogisticModel.load(tmp_path / "m.json") == m
    for overlap in ("goal_overlap", "goal_overlap_idf"):  # v2-v4 and v5 model files
        names = tuple(overlap if n == "goal_overlap_idf3" else n for n in FEATURE_NAMES)
        LogisticModel(tuple(0.0 for _ in names), names).save(tmp_path / "old.json")
        assert LogisticModel.load(tmp_path / "old.json").feature_names == names
    assert "goal_overlap" not in FEATURE_NAMES and "goal_overlap_idf" not in FEATURE_NAMES
    for bad in (["nope", "bias"], ["bias", "bias"]):
        (tmp_path / "bad.json").write_text(f'{{"feature_names": {bad!r}, "weights": [1, 1]}}'
                                           .replace("'", '"'))  # fmt: skip
        with pytest.raises(ValueError):
            LogisticModel.load(tmp_path / "bad.json")
    acts = {d.item_id: d.action for d in FeatureCompactor(m).decide(ITEMS, GOAL, budget=17)}
    assert acts["e:1:0"] is Action.KEEP and acts["e:2:0"] is Action.DROP
    with pytest.raises(ValueError, match="unknown feature"):
        item_features(ITEMS, GOAL, 20, names=("nope",))


def test_content_words_can_keep_three_letter_words() -> None:
    text = "You see the key and a box. Are you not done?"
    assert content_words(text) == ["done"]  # default: 4+ letters
    assert content_words("The lantern and the key.", min_len=3) == ["lantern", "key"]
    assert content_words(text, min_len=3) == ["key", "box", "done"]  # function words dropped


def test_idf3_overlap_counts_three_letter_goal_objects() -> None:
    """Targets named "key" or "map" never counted as goal words at 4+ letters."""
    items = [_item(1, "The key is in the attic."), _item(2, "A bird sings outside.")]
    goal = "Collect these objects: key, lantern. You can act now."
    names = ("goal_overlap_idf", "goal_overlap_idf3")
    (idf4, idf3), (bird4, bird3) = item_features(items, goal, budget=100, names=names)
    assert idf4 == 0.0 and idf3 == pytest.approx(math.log1p(math.log(3 / 2)))
    assert bird4 == bird3 == 0.0

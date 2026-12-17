"""T3.2: task-level bootstrap CIs."""

import random

import pytest

from lcomp.eval.bootstrap import bootstrap_mean, group_by_task


def test_constant_data_has_zero_width() -> None:
    iv = bootstrap_mean([[1.0, 1.0], [1.0]], 200, 0.95, seed=0)
    assert (iv.mean, iv.low, iv.high) == (1.0, 1.0, 1.0)


def test_interval_contains_mean_and_is_seeded() -> None:
    rng = random.Random(1)
    groups = [[float(rng.random() < 0.6) for _ in range(3)] for _ in range(100)]
    a = bootstrap_mean(groups, 500, 0.95, seed=7)
    assert a == bootstrap_mean(groups, 500, 0.95, seed=7)
    assert a.low <= a.mean <= a.high
    assert 0.0 < a.high - a.low < 0.3


def test_wider_confidence_wider_interval() -> None:
    rng = random.Random(2)
    groups = [[rng.random()] for _ in range(50)]
    narrow = bootstrap_mean(groups, 1000, 0.5, seed=0)
    wide = bootstrap_mean(groups, 1000, 0.99, seed=0)
    assert wide.low <= narrow.low and wide.high >= narrow.high


def test_correlated_repeats_widen_the_interval() -> None:
    """Three identical runs per task carry one task's worth of information."""
    rng = random.Random(3)
    per_task = [float(rng.random() < 0.5) for _ in range(60)]
    clustered = bootstrap_mean([[v, v, v] for v in per_task], 2000, 0.95, seed=0)
    naive = bootstrap_mean([[v] for v in per_task for _ in range(3)], 2000, 0.95, seed=0)
    assert clustered.mean == pytest.approx(naive.mean)
    assert clustered.high - clustered.low > 1.3 * (naive.high - naive.low)


def test_coverage_roughly_nominal() -> None:
    rng = random.Random(4)
    hits = 0
    for trial in range(200):
        groups = [[float(rng.random() < 0.3)] for _ in range(80)]
        iv = bootstrap_mean(groups, 300, 0.9, seed=trial)
        hits += iv.low <= 0.3 <= iv.high
    assert 0.8 <= hits / 200 <= 0.97


def test_group_by_task_keeps_order() -> None:
    assert group_by_task([1, 2, 3, 4], ["a", "b", "a", "c"]) == [[1, 3], [2], [4]]
    with pytest.raises(ValueError):
        group_by_task([1.0], [])


def test_empty_rejected() -> None:
    with pytest.raises(ValueError):
        bootstrap_mean([], 10, 0.95, 0)

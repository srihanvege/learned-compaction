"""Seed derivation is stable, path-sensitive, and in range."""

from lcomp.core.seeding import actor_seed, derive_seed


def test_stable_across_calls() -> None:
    assert derive_seed(7, "env", 3) == derive_seed(7, "env", 3)


def test_golden_value() -> None:
    # Pinned so an accidental change to the derivation shows up as a test failure.
    assert derive_seed(0, "actor", 0) == actor_seed(0, 0)
    assert derive_seed(0) == 6912158355717386040


def test_path_and_master_sensitive() -> None:
    seeds = {derive_seed(m, p, i) for m in range(3) for p in ("env", "actor") for i in range(50)}
    assert len(seeds) == 3 * 2 * 50


def test_non_negative_63_bit() -> None:
    for i in range(1000):
        s = derive_seed(i, "x")
        assert 0 <= s < 2**63


def test_run_zero_keeps_original_actor_seeds() -> None:
    assert actor_seed(9, 4, run=0) == actor_seed(9, 4) == derive_seed(9, "actor", 4)


def test_repeat_runs_get_distinct_actor_seeds() -> None:
    seeds = {actor_seed(9, t, run) for t in range(30) for run in range(3)}
    assert len(seeds) == 90


def test_negative_run_rejected() -> None:
    import pytest

    with pytest.raises(ValueError):
        actor_seed(1, 1, run=-1)

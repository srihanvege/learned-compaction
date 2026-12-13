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

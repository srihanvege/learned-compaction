from lcomp.core.config import SyntheticEnvConfig
from lcomp.envs.synthetic.generator import FactKind, Scenario, generate


def _needed_by_simulation(s: Scenario) -> set[str]:
    """Derive the facts the solution needs by replaying the briefing, without oracle."""
    establishing: dict[str, str] = {}
    for f in s.briefing:
        if f.kind in (FactKind.LOCATION, FactKind.MOVE) and f.obj in s.targets:
            establishing[f.obj] = f.fact_id
    rules = {f.fact_id for f in s.briefing if f.kind is FactKind.RULE}
    return set(establishing.values()) | rules


def test_same_seed_same_scenario() -> None:
    cfg = SyntheticEnvConfig()
    assert generate(cfg, 5) == generate(cfg, 5)


def test_different_seeds_differ() -> None:
    cfg = SyntheticEnvConfig()
    assert generate(cfg, 5).briefing != generate(cfg, 6).briefing


def test_briefing_composition() -> None:
    cfg = SyntheticEnvConfig(n_targets=3, n_fact_updates=4, n_constraints=2, n_distractors=7)
    s = generate(cfg, 0)
    kinds = [f.kind for f in s.briefing]
    assert len(s.briefing) == cfg.briefing_length
    assert kinds.count(FactKind.LOCATION) == 3
    assert kinds.count(FactKind.MOVE) == 4
    assert kinds.count(FactKind.RULE) == 2
    assert kinds.count(FactKind.TRAP) == 2
    assert len({f.fact_id for f in s.briefing}) == len(s.briefing)


def test_oracle_marks_exactly_the_needed_facts() -> None:
    s = generate(SyntheticEnvConfig(n_targets=3, n_fact_updates=5, n_constraints=2), 1)
    marked = {f.fact_id for f in s.briefing if f.oracle.needed_later}
    assert marked == _needed_by_simulation(s)


def test_solution_follows_from_needed_facts_only() -> None:
    s = generate(SyntheticEnvConfig(n_targets=3, n_fact_updates=5), 2)
    needed = [f for f in s.briefing if f.oracle.needed_later and f.obj is not None]
    where = {f.obj: f.room for f in needed}
    assert tuple(where[t] for t in s.targets) == s.final_rooms


def test_rules_planted_before_delay_window() -> None:
    cfg = SyntheticEnvConfig(n_constraints=2, constraint_delay=8)
    s = generate(cfg, 3)
    positions = [i for i, f in enumerate(s.briefing) if f.kind is FactKind.RULE]
    assert all(p <= len(s.briefing) - 1 - cfg.constraint_delay for p in positions)


def test_targets_never_end_in_forbidden_rooms() -> None:
    s = generate(SyntheticEnvConfig(n_rooms=4, n_constraints=2, n_fact_updates=6), 4)
    assert not set(s.final_rooms) & set(s.forbidden)
    assert all(room in s.forbidden for _, room in s.traps)

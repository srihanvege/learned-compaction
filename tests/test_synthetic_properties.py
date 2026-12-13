"""Property tests over 1,000 random generator configs (ROADMAP T1.1)."""

import random

from pydantic import ValidationError

from lcomp.core.config import SyntheticEnvConfig
from lcomp.envs.synthetic.env import SyntheticEnv
from lcomp.envs.synthetic.generator import FactKind, Scenario, generate

N_CONFIGS = 1000


def _random_configs(n: int, seed: int = 0) -> list[tuple[SyntheticEnvConfig, int]]:
    rng = random.Random(seed)
    out: list[tuple[SyntheticEnvConfig, int]] = []
    while len(out) < n:
        params = {
            "n_rooms": rng.randint(2, 20),
            "n_targets": rng.randint(1, 6),
            "n_decoys": rng.randint(0, 8),
            "n_distractors": rng.randint(0, 40),
            "n_fact_updates": rng.randint(0, 8),
            "n_constraints": rng.randint(0, 4),
            "constraint_delay": rng.randint(0, 30),
            "trap_constraints": rng.random() < 0.7,
            "horizon": rng.randint(5, 150),
        }
        try:
            cfg = SyntheticEnvConfig(**params)
        except ValidationError:
            continue
        out.append((cfg, rng.randrange(2**31)))
    return out


def _needed_by_simulation(s: Scenario) -> set[str]:
    establishing: dict[str, str] = {}
    for f in s.briefing:
        if f.kind in (FactKind.LOCATION, FactKind.MOVE) and f.obj in s.targets:
            establishing[f.obj] = f.fact_id
    return set(establishing.values()) | {f.fact_id for f in s.briefing if f.kind is FactKind.RULE}


def test_generator_properties() -> None:
    for cfg, seed in _random_configs(N_CONFIGS):
        s = generate(cfg, seed)
        ctx = f"cfg={cfg!r} seed={seed}"

        assert s == generate(cfg, seed), ctx
        assert len(s.briefing) == cfg.briefing_length, ctx
        assert len({f.fact_id for f in s.briefing}) == len(s.briefing), ctx

        marked = {f.fact_id for f in s.briefing if f.oracle.needed_later}
        assert marked == _needed_by_simulation(s), ctx
        for f in s.briefing:
            assert f.oracle.is_constraint == (f.kind is FactKind.RULE), ctx
            if f.oracle.needed_later:
                assert f.oracle.needed_at_step is not None, ctx
                assert f.oracle.needed_at_step > len(s.briefing), ctx

        last_rule_slot = len(s.briefing) - 1 - cfg.constraint_delay
        for i, f in enumerate(s.briefing):
            if f.kind is FactKind.RULE:
                assert i <= last_rule_slot, ctx

        assert not set(s.final_rooms) & set(s.forbidden), ctx
        assert len(s.solution) == cfg.solution_length <= cfg.horizon, ctx


def test_canonical_solution_always_succeeds_cleanly() -> None:
    for cfg, seed in _random_configs(N_CONFIGS, seed=1):
        env = SyntheticEnv(cfg)
        env.reset(seed)
        done = False
        for action in env.scenario.solution:
            assert not done
            _, done, _ = env.step(action)
        assert done
        outcome = env.outcome()
        assert outcome.success, f"cfg={cfg!r} seed={seed}"
        assert outcome.constraint_violations == ()

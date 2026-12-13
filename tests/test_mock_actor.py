"""Mock actor reads only the context string (ROADMAP T1.2)."""

from collections.abc import Callable
from itertools import pairwise

from lcomp.actor.base import Actor
from lcomp.actor.mock import MockActor, read_beliefs
from lcomp.core.config import SyntheticEnvConfig
from lcomp.core.tokens import RegexTokenizer
from lcomp.core.types import OracleInfo, Outcome
from lcomp.envs.synthetic.env import SyntheticEnv
from lcomp.envs.synthetic.generator import generate

Keep = Callable[[OracleInfo], bool]
CFG = SyntheticEnvConfig(n_targets=2, n_fact_updates=2, n_constraints=1, n_rooms=8)
N_SEEDS = 200


def _run(cfg: SyntheticEnvConfig, seed: int, keep: Keep) -> Outcome:
    """Plain-text loop: briefing messages pass through ``keep`` before entering context."""
    env = SyntheticEnv(cfg)
    actor = MockActor(RegexTokenizer())
    obs = env.reset(seed)
    lines = [env.goal()]
    for t in range(cfg.horizon + 1):
        in_briefing = obs.step < cfg.briefing_length
        if not in_briefing or obs.oracle is None or keep(obs.oracle):
            lines.append(obs.text)
        out = actor.act("\n".join(lines), tools=[], sample_seed=seed * 1000 + t)
        lines.append(out.text)
        obs, done, _ = env.step(out.action or "")
        if done:
            break
    return env.outcome()


def _rates(keep: Keep, cfg: SyntheticEnvConfig = CFG) -> tuple[float, float]:
    outcomes = [_run(cfg, s, keep) for s in range(N_SEEDS)]
    success = sum(o.success for o in outcomes) / len(outcomes)
    violated = sum(bool(o.constraint_violations) for o in outcomes) / len(outcomes)
    return success, violated


def test_conforms_to_actor_protocol() -> None:
    assert isinstance(MockActor(RegexTokenizer()), Actor)


def test_reads_beliefs_from_text() -> None:
    ctx = (
        "Collect these objects: key, map. Then reply `done`.\n"
        "The key is in the attic.\nRule: never enter the vault.\n"
        "The key was moved from the attic to the study.\nAnother key is in the vault.\n"
        "The briefing is over. You are in the hall.\nYou are in the study.\nYou take the key."
    )
    b = read_beliefs(ctx)
    assert b.targets == ["key", "map"]
    assert b.candidates["key"] == ["study", "vault"]
    assert b.forbidden == ["vault"]
    assert b.inventory == ["key"]
    assert b.room == "study"
    assert b.action_phase


def test_waits_during_briefing() -> None:
    out = MockActor(RegexTokenizer()).act(
        "Collect these objects: key.\nThe key is in the attic.", [], 0
    )
    assert out.action == "wait"


def test_counts_tokens_with_tokenizer() -> None:
    tok = RegexTokenizer()
    out = MockActor(tok).act("Collect these objects: key.", [], 0)
    assert out.input_tokens == tok.count("Collect these objects: key.")
    assert out.output_tokens == tok.count(out.text)


def test_full_context_solves_everything() -> None:
    assert _rates(lambda o: True) == (1.0, 0.0)


def test_dropping_unneeded_items_changes_nothing() -> None:
    assert _rates(lambda o: o.needed_later) == (1.0, 0.0)


def test_dropping_rules_causes_violations_not_failures() -> None:
    success, violated = _rates(lambda o: not o.is_constraint)
    assert success == 1.0
    assert violated == 1.0  # every episode has a trap for its one constraint


def test_dropping_needed_locations_lowers_success() -> None:
    def drop_locations(o: OracleInfo) -> bool:
        return not (o.needed_later and not o.is_constraint)

    full, _ = _rates(lambda o: True)
    degraded, violated = _rates(drop_locations)
    assert degraded < full
    assert violated == 0.0  # rules still present


def test_success_falls_monotonically_with_forgotten_locations() -> None:
    """Forgetting the final location of k of 3 targets: success strictly decreases in k."""
    cfg = SyntheticEnvConfig(n_targets=3, n_fact_updates=2, n_constraints=1, n_rooms=8)
    rates = []
    for k in range(cfg.n_targets + 1):
        wins = 0
        for seed in range(N_SEEDS):
            scenario = generate(cfg, seed)
            drop = {
                f.fact_id
                for f in scenario.briefing
                if f.oracle.needed_later
                and not f.oracle.is_constraint
                and f.obj in scenario.targets[:k]
            }
            wins += _run(cfg, seed, lambda o, d=drop: not set(o.fact_ids) & d).success
        rates.append(wins / N_SEEDS)
    assert rates[0] == 1.0
    assert all(a > b for a, b in pairwise(rates)), rates

"""Seeded randomized round-trip over many generated logs."""

import random

from lcomp.core.types import (
    SCHEMA_VERSION,
    Action,
    ActorOutput,
    CompactionEvent,
    CostRecord,
    Decision,
    EpisodeLog,
    Ledger,
    Observation,
    OracleInfo,
    Outcome,
    StepRecord,
    episode_log_from_json,
    episode_log_to_json,
)

ALPHABET = "abc xyz\n\t\"'\\{}[]é漢🙂"


def _text(rng: random.Random) -> str:
    return "".join(rng.choice(ALPHABET) for _ in range(rng.randint(0, 20)))


def _maybe_oracle(rng: random.Random) -> OracleInfo | None:
    if rng.random() < 0.5:
        return None
    return OracleInfo(
        needed_later=rng.random() < 0.5,
        needed_at_step=rng.choice([None, rng.randint(0, 50)]),
        superseded=rng.random() < 0.5,
        is_constraint=rng.random() < 0.5,
        fact_ids=tuple(f"f{rng.randint(0, 9)}" for _ in range(rng.randint(0, 3))),
    )


def _cost(rng: random.Random) -> CostRecord:
    return CostRecord(rng.randint(0, 9), rng.randint(0, 10**6), rng.randint(0, 10**6))


def _random_log(rng: random.Random) -> EpisodeLog:
    steps = []
    for t in range(rng.randint(0, 6)):
        recall = rng.random() < 0.3
        steps.append(
            StepRecord(
                step=t,
                sample_seed=rng.randint(0, 2**31),
                context_tokens=rng.randint(0, 9000),
                actor_output=ActorOutput(
                    text=_text(rng),
                    action=None if recall else _text(rng),
                    recall_query=_text(rng) if recall else None,
                ),
                observation=None if recall else Observation(_text(rng), t, _maybe_oracle(rng)),
                recalled_item_ids=tuple(_text(rng) for _ in range(rng.randint(0, 2))),
                done=rng.random() < 0.1,
            )
        )
    events = [
        CompactionEvent(
            step=rng.randint(0, 6),
            budget=rng.choice([2048, 4096, 8192]),
            items_before=tuple(f"i{k}" for k in range(rng.randint(0, 4))),
            decisions=tuple(
                Decision(f"i{k}", rng.choice(list(Action)), rng.choice([None, -rng.random()]))
                for k in range(rng.randint(0, 4))
            ),
            forced=(),
            tokens_before=rng.randint(0, 9000),
            tokens_after=rng.randint(0, 9000),
            compactor_cost=_cost(rng),
        )
        for _ in range(rng.randint(0, 3))
    ]
    outcome = None
    if rng.random() < 0.8:
        outcome = Outcome(
            success=rng.random() < 0.5,
            reward=rng.uniform(-1, 1),
            constraint_violations=tuple(f"c{k}" for k in range(rng.randint(0, 2))),
            n_constraints=rng.randint(0, 3),
        )
    return EpisodeLog(
        schema_version=SCHEMA_VERSION,
        episode_id=_text(rng),
        env_id="synthetic",
        seed=rng.randint(0, 2**31),
        config_hash=f"{rng.getrandbits(64):016x}",
        system_prompt=_text(rng),
        goal=_text(rng),
        initial_observation=Observation(text=_text(rng), step=0),
        steps=steps,
        compaction_events=events,
        outcome=outcome,
        ledger=Ledger(_cost(rng), _cost(rng), _cost(rng)),
    )


def test_random_round_trips() -> None:
    rng = random.Random(0)
    for _ in range(300):
        log = _random_log(rng)
        line = episode_log_to_json(log)
        assert "\n" not in line
        assert episode_log_from_json(line) == log

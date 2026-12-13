import pytest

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
)


def make_episode_log() -> EpisodeLog:
    """An EpisodeLog that exercises every field type in the schema."""
    oracle = OracleInfo(
        needed_later=True, needed_at_step=3, is_constraint=True, fact_ids=("c0", "f1")
    )
    steps = [
        StepRecord(
            step=0,
            sample_seed=11,
            context_tokens=42,
            actor_output=ActorOutput(
                text="go north", action="go north", input_tokens=42, output_tokens=3
            ),
            observation=Observation(text="You are in the hall.", step=0, oracle=oracle),
        ),
        StepRecord(
            step=1,
            sample_seed=12,
            context_tokens=50,
            actor_output=ActorOutput(text="recall(key)", recall_query="key"),
            recalled_item_ids=("ep:0:1",),
        ),
        StepRecord(
            step=2,
            sample_seed=13,
            context_tokens=30,
            actor_output=ActorOutput(text="open door", action="open door"),
            observation=Observation(text="Done.", step=2),
            done=True,
        ),
    ]
    event = CompactionEvent(
        step=1,
        budget=40,
        items_before=("ep:0:0", "ep:0:1"),
        decisions=(Decision("ep:0:0", Action.KEEP, -0.25), Decision("ep:0:1", Action.ARCHIVE)),
        forced=(Decision("ep:0:0", Action.DROP),),
        tokens_before=50,
        tokens_after=30,
        compactor_cost=CostRecord(calls=1, input_tokens=7),
    )
    return EpisodeLog(
        schema_version=SCHEMA_VERSION,
        episode_id="ep",
        env_id="synthetic",
        seed=7,
        config_hash="abc123",
        system_prompt="You are an agent.",
        goal="Open the door.",
        initial_observation=Observation(text="You wake up.", step=0, oracle=oracle),
        steps=steps,
        compaction_events=[event],
        outcome=Outcome(success=True, reward=0.75, constraint_violations=("c0",), n_constraints=1),
        ledger=Ledger(actor=CostRecord(calls=3, input_tokens=122, output_tokens=9)),
    )


@pytest.fixture
def episode_log() -> EpisodeLog:
    return make_episode_log()

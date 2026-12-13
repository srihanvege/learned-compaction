from lcomp.actor.base import Actor
from lcomp.compactors.base import Compactor
from lcomp.core.types import (
    Action,
    ActorOutput,
    ContextItem,
    CostRecord,
    Decision,
    ToolSpec,
)
from lcomp.envs.base import Env


class _KeepAll:
    name = "keep_all"
    uses_archive = False

    def decide(self, items: list[ContextItem], goal: str, budget: int) -> list[Decision]:
        return [Decision(i.item_id, Action.KEEP) for i in items]

    def last_cost(self) -> CostRecord:
        return CostRecord()


class _Echo:
    def act(self, context: str, tools: list[ToolSpec], sample_seed: int) -> ActorOutput:
        return ActorOutput(text=context)


def test_structural_conformance() -> None:
    assert isinstance(_KeepAll(), Compactor)
    assert isinstance(_Echo(), Actor)
    assert not isinstance(_Echo(), Env)

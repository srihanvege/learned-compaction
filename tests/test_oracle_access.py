"""CLAUDE.md hard rule 6: oracle fields are off-limits to every compactor except
``compactors/oracle.py``. Checked statically (no ``.oracle`` attribute access in
source) and at runtime (non-oracle compactors never touch a poisoned oracle)."""

import ast
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pytest

import lcomp.compactors
from lcomp.compactors.base import Compactor
from lcomp.compactors.features import FEATURE_NAMES, FeatureCompactor, LogisticModel
from lcomp.compactors.heuristics import (
    FifoCompactor,
    FullCompactor,
    MemGPTPagingCompactor,
    RecursiveSummaryCompactor,
)
from lcomp.compactors.keep_moves import KeepMovesCompactor
from lcomp.compactors.prompted import PromptedCompactor
from lcomp.core.tokens import RegexTokenizer
from lcomp.core.types import ContextItem, ItemKind, OracleInfo


class _EchoEngine:
    def generate(self, prompt: str, seed: int) -> str:
        return "1: DROP\n2: ARCHIVE\n3: SUMMARIZE"


COMPACTOR_DIR = Path(lcomp.compactors.__file__).parent
ALLOWED = {"oracle.py"}
NON_ORACLE = [
    FullCompactor,
    FifoCompactor,
    partial(RecursiveSummaryCompactor, summary_max_tokens=1),
    partial(MemGPTPagingCompactor, 0.5, 6),
    partial(PromptedCompactor, _EchoEngine(), RegexTokenizer(), 8),
    partial(FeatureCompactor, LogisticModel(tuple([0.1] * len(FEATURE_NAMES)))),
    partial(KeepMovesCompactor, FifoCompactor()),
]


def _oracle_accesses(path: Path) -> list[int]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    lines = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute) and node.attr == "oracle") or (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"getattr", "vars"}
            and any(isinstance(a, ast.Constant) and a.value == "oracle" for a in node.args)
        ):
            lines.append(node.lineno)
    return lines


@pytest.mark.parametrize(
    "path", sorted(p for p in COMPACTOR_DIR.glob("*.py") if p.name not in ALLOWED), ids=str
)
def test_no_oracle_access_in_source(path: Path) -> None:
    assert _oracle_accesses(path) == [], f"{path.name} reads .oracle"


def test_static_check_catches_access(tmp_path: Path) -> None:
    bad = tmp_path / "bad.py"
    bad.write_text("def f(item):\n    return item.oracle.needed_later\n")
    assert _oracle_accesses(bad) == [2]


class _Poison(Exception):
    pass


@dataclass(frozen=True)
class _PoisonedOracle(OracleInfo):
    def __getattribute__(self, name: str) -> object:
        if name.startswith("__") and name.endswith("__"):
            return object.__getattribute__(self, name)
        raise _Poison(name)


class _PoisonedItem(ContextItem):
    def __getattribute__(self, name: str) -> object:
        if name == "oracle":
            raise _Poison("item.oracle")
        return object.__getattribute__(self, name)


@pytest.mark.parametrize("make", NON_ORACLE, ids=lambda c: c().name)
def test_non_oracle_compactors_never_touch_oracle(make: Callable[[], Compactor]) -> None:
    items = [
        _PoisonedItem(
            f"o{k}",
            ItemKind.OBSERVATION,
            "x y",
            k,
            n_tokens=2,
            oracle=_PoisonedOracle(needed_later=True),
        )
        for k in range(10)
    ]
    for budget in (1, 5, 100):
        make().decide(items, "goal", budget)  # raises _Poison on any oracle read


def test_poison_trips_on_oracle_compactor() -> None:
    from lcomp.compactors.oracle import OracleCompactor

    item = _PoisonedItem("o", ItemKind.OBSERVATION, "x", 0, n_tokens=1, oracle=None)
    with pytest.raises(_Poison):
        OracleCompactor().decide([item], "goal", 10)

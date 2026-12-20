"""T4.3: counterfactual labels and their agreement with the oracle."""

import ast
import math
from pathlib import Path

import pytest

import lcomp.credit.counterfactual as cf_module
from lcomp.compactors.heuristics import FifoCompactor
from lcomp.core.config import LabelingConfig
from lcomp.core.types import Action
from lcomp.credit.branching import CostGuardError
from lcomp.credit.counterfactual import (
    ContinuationResult,
    CounterfactualLabel,
    ReturnWeights,
    label_episode,
    labels_from_json,
    labels_to_json,
    sample_flips,
    select_events,
)
from lcomp.credit.validation import auroc, oracle_agreement
from test_branching import _components
from test_metrics import _log

CFG = LabelingConfig(k_continuations=2, n_alternatives=2, max_items_per_event=3)


def _res(reward: float, ctx: float = 0.0, comp: int = 0) -> ContinuationResult:
    return ContinuationResult(
        success=reward > 0,
        reward=reward,
        n_violations=0,
        mean_context_tokens=ctx,
        compactor_tokens=comp,
        total_tokens=0,
    )


# ------------------------------------------------------------------ AUROC


def test_auroc_perfect_inverse_and_ties() -> None:
    assert auroc([0.1, 0.2, 0.8, 0.9], [False, False, True, True]) == 1.0
    assert auroc([0.9, 0.8, 0.2, 0.1], [False, False, True, True]) == 0.0
    assert auroc([1.0, 1.0, 1.0, 1.0], [False, True, False, True]) == 0.5
    # One tie across classes counts half: pairs (p, n) = (0.5>0.2), (0.5=0.5) -> 1.5/2.
    assert auroc([0.5, 0.2, 0.5], [True, False, False]) == 0.75


def test_auroc_undefined_without_both_classes() -> None:
    assert math.isnan(auroc([0.1, 0.2], [True, True]))
    assert math.isnan(auroc([], []))


# ------------------------------------------------------------------ returns and values


def test_return_applies_token_and_compactor_penalties() -> None:
    w = ReturnWeights(lambda_tokens=0.5, lambda_compactor=0.25, budget=100)
    r = _res(1.0, ctx=40.0, comp=20)
    assert w.episode_return(r) == pytest.approx(1.0 - 0.5 * 0.4 - 0.25 * 0.2)
    assert ReturnWeights(budget=100).episode_return(r) == 1.0


def test_value_is_mean_modified_minus_mean_unmodified() -> None:
    lab = CounterfactualLabel(
        episode_id="e",
        event_index=0,
        step=3,
        item_id="e:1:0",
        logged_action=Action.KEEP,
        action=Action.DROP,
        modified=(_res(0.0), _res(1.0)),
        unmodified=(_res(1.0), _res(1.0)),
    )
    w = ReturnWeights(budget=100)
    assert lab.value(w) == pytest.approx(-0.5)
    assert lab.modified_std(w) == pytest.approx(math.sqrt(0.5))
    assert lab.unmodified_std(w) == 0.0


# ------------------------------------------------------------------ sampling


def test_sampling_is_deterministic_and_respects_the_plan() -> None:
    log = _log(FifoCompactor(), 0)
    for k in range(len(log.compaction_events)):
        a = sample_flips(log, k, CFG, master_seed=7)
        assert a == sample_flips(log, k, CFG, master_seed=7)
        logged = {d.item_id: d.action for d in log.compaction_events[k].decisions}
        items = list(dict.fromkeys(f.item_id for f in a))
        assert len(items) == min(len(logged), CFG.max_items_per_event)
        for item in items:
            acts = [f.action for f in a if f.item_id == item]
            assert len(acts) == CFG.n_alternatives
            assert logged[item] not in acts
            # DROP is always labeled when it differs: the oracle check needs it.
            if logged[item] is not Action.DROP:
                assert acts[0] is Action.DROP
    other = [sample_flips(log, k, CFG, master_seed=8) for k in range(len(log.compaction_events))]
    assert other != [sample_flips(log, k, CFG, 7) for k in range(len(log.compaction_events))]


def test_select_events_every_or_sampled() -> None:
    log = _log(FifoCompactor(), 0)
    n = len(log.compaction_events)
    assert n >= 3
    assert select_events(log, LabelingConfig(), 1) == list(range(n))
    picked = select_events(log, LabelingConfig(events_per_episode=2), 1)
    assert len(picked) == 2 and picked == sorted(set(picked))
    assert picked == select_events(log, LabelingConfig(events_per_episode=2), 1)


# ------------------------------------------------------------------ labeling job


def _labels(seed: int = 0) -> tuple:  # type: ignore[type-arg]
    log = _log(FifoCompactor(), seed)
    cfg = LabelingConfig(
        k_continuations=2, n_alternatives=1, max_items_per_event=2, events_per_episode=2
    )
    return log, label_episode(log, cfg, _components(), master_seed=3)


def test_label_episode_shapes() -> None:
    log, labels = _labels()
    assert labels
    for lab in labels:
        assert len(lab.modified) == 2 and len(lab.unmodified) == 2
        assert lab.episode_id == log.episode_id
        ev = log.compaction_events[lab.event_index]
        assert lab.step == ev.step
        assert {d.item_id: d.action for d in ev.decisions}[lab.item_id] is lab.logged_action
        assert lab.action is not lab.logged_action
    # Arms within one event share the unmodified continuations.
    by_event: dict[int, set] = {}  # type: ignore[type-arg]
    for lab in labels:
        by_event.setdefault(lab.event_index, set()).add(lab.unmodified)
    assert all(len(v) == 1 for v in by_event.values())


def test_label_episode_is_deterministic_and_serializes() -> None:
    _, a = _labels()
    _, b = _labels()
    assert a == b
    assert labels_from_json(labels_to_json(a)) == a


def test_label_episode_cost_guard() -> None:
    log = _log(FifoCompactor(), 0)
    cfg = LabelingConfig(k_continuations=2, max_items_per_event=2, max_job_tokens=1)
    with pytest.raises(CostGuardError):
        label_episode(log, cfg, _components(), master_seed=3)


def test_continuation_metrics_cover_only_the_suffix() -> None:
    log, labels = _labels()
    lab = labels[0]
    suffix = [s.context_tokens for s in log.steps if s.step >= lab.step]
    # With the logged decisions and these seeds, the unmodified arm can differ from the
    # log, but its mean is over post-fork steps: bounded by the budget.
    for r in lab.unmodified:
        assert 0 < r.mean_context_tokens <= max([*suffix, log.compaction_events[0].budget])


# ------------------------------------------------------------------ oracle agreement


def test_oracle_agreement_reports_both_label_sources() -> None:
    logs, labels = [], []
    for seed in range(3):
        log, lab = _labels(seed)
        logs.append(log)
        labels.extend(lab)
    rep = oracle_agreement(logs, labels, ReturnWeights(budget=140))
    assert rep.n_counterfactual > 0
    assert rep.n_hindsight >= rep.n_counterfactual
    for x in (rep.counterfactual_auroc, rep.hindsight_auroc, rep.hindsight_auroc_same_items):
        assert math.isnan(x) or 0.0 <= x <= 1.0
    assert rep.mean_value_std >= 0.0
    assert set(rep.to_dict()) >= {"counterfactual_auroc", "hindsight_auroc"}


def test_oracle_agreement_uses_minus_drop_value_as_score() -> None:
    # Two items: dropping the needed one hurts, dropping the other does not.
    log = _log(FifoCompactor(), 0)
    from lcomp.eval.metrics import item_oracles

    oracles = item_oracles(log)

    def labeled(ev_decisions):  # type: ignore[no-untyped-def]
        """Non-DROP decisions with an oracle label, as (decision, needed) pairs."""
        out = []
        for d in ev_decisions:
            o = oracles.get(d.item_id)
            if d.action is not Action.DROP and o is not None:
                out.append((d, o.needed_later))
        return out

    ev_k = next(
        k
        for k, ev in enumerate(log.compaction_events)
        if len({y for _, y in labeled(ev.decisions)}) == 2
    )
    ev = log.compaction_events[ev_k]
    needed = next(d for d, y in labeled(ev.decisions) if y)
    spare = next(d for d, y in labeled(ev.decisions) if not y)

    def lab(item_id: str, logged: Action, reward: float) -> CounterfactualLabel:
        return CounterfactualLabel(
            log.episode_id,
            ev_k,
            ev.step,
            item_id,
            logged,
            Action.DROP,
            modified=(_res(reward),),
            unmodified=(_res(1.0),),
        )

    labels = [lab(needed.item_id, needed.action, 0.0), lab(spare.item_id, spare.action, 1.0)]
    rep = oracle_agreement([log], labels, ReturnWeights(budget=140))
    assert rep.counterfactual_auroc == 1.0
    assert rep.n_counterfactual == 2


def test_counterfactual_labels_never_read_oracle_fields() -> None:
    tree = ast.parse(Path(cf_module.__file__).read_text(encoding="utf-8"))
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    strings = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)}
    assert "oracle" not in names | strings
    assert not {"item_oracles", "OracleInfo"} & names


def test_timed_truth_excludes_items_used_before_the_fork() -> None:
    """Score items exactly by timed truth: timed AUROC is 1, the static one is not,
    because a stale item (needed, but before the fork) looks unneeded."""
    from lcomp.eval.metrics import item_oracles

    log = _log(FifoCompactor(), 0)
    oracles = item_oracles(log)

    def rows(ev):  # type: ignore[no-untyped-def]
        out = []
        for d in ev.decisions:
            o = oracles.get(d.item_id)
            if d.action is Action.DROP or o is None:
                continue
            timed = o.needed_later and (o.needed_at_step is None or o.needed_at_step >= ev.step)
            out.append((d, o.needed_later, timed))
        return out

    k = next(
        k
        for k, ev in enumerate(log.compaction_events)
        if len({t for _, _, t in rows(ev)}) == 2 and any(n and not t for _, n, t in rows(ev))
    )
    ev = log.compaction_events[k]
    labs = [
        CounterfactualLabel(
            log.episode_id, k, ev.step, d.item_id, d.action, Action.DROP,
            modified=(_res(0.0 if timed else 1.0),), unmodified=(_res(1.0),),
        )
        for d, _, timed in rows(ev)
    ]  # fmt: skip
    rep = oracle_agreement([log], labs, ReturnWeights(budget=140))
    assert rep.counterfactual_auroc_timed == 1.0
    assert rep.counterfactual_auroc < 1.0

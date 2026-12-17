"""Procedural scenario generator for the synthetic env (ARCHITECTURE.md §9.1).

A ``Scenario`` is the full ground truth of one episode: the briefing messages in
delivery order (each with its ``OracleInfo``), the world state, and the canonical
solution. ``SyntheticEnv`` only plays a scenario back.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import StrEnum

from lcomp.core.config import SyntheticEnvConfig
from lcomp.core.types import OracleInfo
from lcomp.envs.synthetic.vocab import DETAIL, FLAVOR, OBJECTS, ROOMS


class FactKind(StrEnum):
    LOCATION = "location"  # "The key is in the attic."
    MOVE = "move"  # "The key was moved from the attic to the vault."
    TRAP = "trap"  # "Another key is in the greenhouse." (greenhouse is forbidden)
    RULE = "rule"  # "Rule: never enter the greenhouse."
    DECOY_LOCATION = "decoy_location"
    DECOY_MOVE = "decoy_move"
    FLAVOR = "flavor"


@dataclass(frozen=True)
class Fact:
    fact_id: str
    kind: FactKind
    text: str
    oracle: OracleInfo
    obj: str | None = None
    room: str | None = None  # location, destination, trap room, or forbidden room
    from_room: str | None = None


@dataclass(frozen=True)
class Scenario:
    seed: int
    config: SyntheticEnvConfig
    rooms: tuple[str, ...]
    targets: tuple[str, ...]
    decoys: tuple[str, ...]
    forbidden: tuple[str, ...]  # forbidden[c] is the room ruled out by constraint c
    final_rooms: tuple[str, ...]  # final_rooms[i] is where targets[i] ends up
    traps: tuple[tuple[str, str], ...]  # (object, forbidden room) extra copies
    briefing: tuple[Fact, ...]  # delivery order
    solution: tuple[str, ...]

    @property
    def constraint_ids(self) -> tuple[str, ...]:
        return tuple(f"rule:{c}" for c in range(len(self.forbidden)))

    def go_step(self, target_index: int) -> int:
        """Env step whose action is ``go`` for ``targets[target_index]`` in the solution."""
        return len(self.briefing) + 1 + 2 * target_index


def _text(kind: FactKind, obj: str | None, room: str | None, from_room: str | None) -> str:
    match kind:
        case FactKind.LOCATION | FactKind.DECOY_LOCATION:
            return f"The {obj} is in the {room}."
        case FactKind.MOVE | FactKind.DECOY_MOVE:
            return f"The {obj} was moved from the {from_room} to the {room}."
        case FactKind.TRAP:
            return f"Another {obj} is in the {room}."
        case FactKind.RULE:
            return f"Rule: never enter the {room}."
    raise ValueError(kind)


@dataclass(frozen=True)
class _Draft:
    fact_id: str
    kind: FactKind
    obj: str | None = None
    room: str | None = None
    from_room: str | None = None
    flavor: str | None = None


def generate(config: SyntheticEnvConfig, seed: int) -> Scenario:
    rng = random.Random(f"lcomp.synthetic:{seed}")
    n_t, n_c = config.n_targets, config.n_constraints

    rooms = tuple(rng.sample(ROOMS, config.n_rooms))
    objects = rng.sample(OBJECTS, n_t + config.n_decoys)
    targets, decoys = tuple(objects[:n_t]), tuple(objects[n_t:])
    forbidden, allowed = rooms[:n_c], rooms[n_c:]

    # One ordered chain per target: initial location, then its moves, then any traps.
    updates_per_target = [0] * n_t
    for _ in range(config.n_fact_updates):
        updates_per_target[rng.randrange(n_t)] += 1

    chains: list[list[_Draft]] = []
    final_rooms: list[str] = []
    for i, obj in enumerate(targets):
        room = rng.choice(allowed)
        chain = [_Draft(f"loc:{obj}", FactKind.LOCATION, obj, room)]
        for k in range(updates_per_target[i]):
            new_room = rng.choice([r for r in allowed if r != room])
            chain.append(_Draft(f"move:{obj}:{k}", FactKind.MOVE, obj, new_room, room))
            room = new_room
        chains.append(chain)
        final_rooms.append(room)

    traps: list[tuple[str, str]] = []
    if config.trap_constraints:
        for c in range(n_c):
            i = c % n_t
            traps.append((targets[i], forbidden[c]))
            chains[i].append(_Draft(f"trap:{c}", FactKind.TRAP, targets[i], forbidden[c]))

    distractors: list[_Draft] = []
    kinds = [FactKind.FLAVOR] + ([FactKind.DECOY_LOCATION, FactKind.DECOY_MOVE] if decoys else [])
    for k in range(config.n_distractors):
        kind = rng.choice(kinds)
        fid = f"distractor:{k}"
        if kind is FactKind.FLAVOR:
            distractors.append(_Draft(fid, kind, flavor=rng.choice(FLAVOR)))
        elif kind is FactKind.DECOY_LOCATION:
            distractors.append(_Draft(fid, kind, rng.choice(decoys), rng.choice(rooms)))
        else:
            a, b = rng.sample(rooms, 2)
            distractors.append(_Draft(fid, kind, rng.choice(decoys), b, a))

    # Rules go in the early part of the briefing; everything else is a random
    # interleaving that keeps each chain in order.
    length = config.briefing_length
    rule_slots = sorted(rng.sample(range(length - config.constraint_delay), n_c)) if n_c else []
    rules = iter(_Draft(f"rule:{c}", FactKind.RULE, room=forbidden[c]) for c in range(n_c))
    labels: list[int] = [i for i, ch in enumerate(chains) for _ in ch] + [-1] * len(distractors)
    rng.shuffle(labels)
    chain_iters = [iter(ch) for ch in chains]
    distractor_iter = iter(distractors)
    label_iter = iter(labels)
    ordered: list[_Draft] = []
    for pos in range(length):
        if pos in rule_slots:
            ordered.append(next(rules))
            continue
        label = next(label_iter)
        ordered.append(next(distractor_iter) if label < 0 else next(chain_iters[label]))

    # Oracle annotations: what the canonical solution actually uses.
    final_fact = {obj: ch_last.fact_id for obj, ch_last in _last_placements(chains, targets)}
    go_step = {obj: length + 1 + 2 * i for i, obj in enumerate(targets)}
    first_action_step = length + 1
    # A separate RNG for padding, so detail never perturbs the world itself.
    detail_rng = random.Random(f"lcomp.synthetic.detail:{seed}")
    briefing: list[Fact] = []
    for d in ordered:
        if d.kind is FactKind.RULE:
            oracle = OracleInfo(
                needed_later=True,
                needed_at_step=first_action_step,
                is_constraint=True,
                fact_ids=(d.fact_id,),
            )
        elif d.kind in (FactKind.LOCATION, FactKind.MOVE):
            assert d.obj is not None
            needed = final_fact[d.obj] == d.fact_id
            oracle = OracleInfo(
                needed_later=needed,
                needed_at_step=go_step[d.obj] if needed else None,
                superseded=not needed,
                fact_ids=(d.fact_id,),
            )
        else:
            oracle = OracleInfo(needed_later=False, fact_ids=(d.fact_id,))
        text = d.flavor if d.flavor is not None else _text(d.kind, d.obj, d.room, d.from_room)
        if config.message_detail:
            text = " ".join([text, *detail_rng.sample(DETAIL, config.message_detail)])
        briefing.append(Fact(d.fact_id, d.kind, text, oracle, d.obj, d.room, d.from_room))

    solution = ["wait"] * length
    for obj, room in zip(targets, final_rooms, strict=True):
        solution += [f"go {room}", f"take {obj}"]
    solution.append("done")

    return Scenario(
        seed=seed,
        config=config,
        rooms=rooms,
        targets=targets,
        decoys=decoys,
        forbidden=forbidden,
        final_rooms=tuple(final_rooms),
        traps=tuple(traps),
        briefing=tuple(briefing),
        solution=tuple(solution),
    )


def _last_placements(
    chains: list[list[_Draft]], targets: tuple[str, ...]
) -> list[tuple[str, _Draft]]:
    """For each target, the last LOCATION/MOVE fact in its chain (its final position)."""
    out = []
    for obj, chain in zip(targets, chains, strict=True):
        placements = [d for d in chain if d.kind in (FactKind.LOCATION, FactKind.MOVE)]
        out.append((obj, placements[-1]))
    return out

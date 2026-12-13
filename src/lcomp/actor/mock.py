"""Scripted, deterministic, CPU-only actor for the synthetic env (ROADMAP T1.2).

It reads **only the rendered context string**: no env handle, no oracle. From the
text it rebuilds what it believes about the world, then acts:

- Candidate locations per object, in mention order. ``The X is in the R.`` and
  ``Another X is in the R.`` add R; ``The X was moved from A to B.`` removes A, adds B.
- Rules (``never enter the R``) exclude R. A forgotten rule means it may walk into a
  forbidden room for a trap copy.
- A forgotten location means it guesses among rooms it has seen mentioned, with a
  seeded RNG, skipping rooms where it already failed to find the object.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from lcomp.core.tokens import Tokenizer
from lcomp.core.types import ActorOutput, ToolSpec

_GOAL = re.compile(r"Collect these objects: ([\w ,]+)\.")
_LOCATION = re.compile(r"\bThe (\w+) is in the (\w+)\.")
_ANOTHER = re.compile(r"\bAnother (\w+) is in the (\w+)\.")
_MOVE = re.compile(r"\bThe (\w+) was moved from the (\w+) to the (\w+)\.")
_RULE = re.compile(r"never enter the (\w+)\.")
_IN_ROOM = re.compile(r"\bYou are in the (\w+)\.")
_TOOK = re.compile(r"\bYou take the (\w+)\.")
_MISSING = re.compile(r"\bThere is no (\w+) here\.")
_ACTION_PHASE = re.compile(
    r"The briefing is over\.|You are in the \w+\.|You take the|There is no \w+ here\.|"
    r"Nothing happens\."
)
_EVENT = re.compile(
    "|".join(
        f"(?P<{name}>{rx.pattern})"
        for name, rx in [
            ("move", _MOVE),
            ("another", _ANOTHER),
            ("location", _LOCATION),
            ("in_room", _IN_ROOM),
            ("took", _TOOK),
            ("missing", _MISSING),
        ]
    )
)


@dataclass
class Beliefs:
    targets: list[str] = field(default_factory=list)
    candidates: dict[str, list[str]] = field(default_factory=dict)
    forbidden: list[str] = field(default_factory=list)
    rooms_seen: list[str] = field(default_factory=list)
    inventory: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)  # (object, room)
    room: str | None = None
    action_phase: bool = False


def read_beliefs(context: str) -> Beliefs:
    b = Beliefs()
    if m := _GOAL.search(context):
        b.targets = [t.strip() for t in m.group(1).split(",") if t.strip()]
    b.forbidden = _dedup(_RULE.findall(context))
    b.action_phase = _ACTION_PHASE.search(context) is not None

    def seen(room: str) -> None:
        if room not in b.rooms_seen:
            b.rooms_seen.append(room)

    for room in b.forbidden:
        seen(room)
    for m in _EVENT.finditer(context):
        g = m.groupdict()
        groups = [x for x in m.groups() if x is not None][1:]  # drop the outer group
        kind = next(
            k for k in ("move", "another", "location", "in_room", "took", "missing") if g[k]
        )
        if kind == "move":
            obj, src, dst = groups
            cands = b.candidates.setdefault(obj, [])
            if src in cands:
                cands.remove(src)
            _push(cands, dst)
            seen(src)
            seen(dst)
        elif kind in ("another", "location"):
            obj, room = groups
            _push(b.candidates.setdefault(obj, []), room)
            seen(room)
        elif kind == "in_room":
            b.room = groups[0]
        elif kind == "took":
            if groups[0] not in b.inventory:
                b.inventory.append(groups[0])
        elif kind == "missing" and b.room is not None:
            b.failed.append((groups[0], b.room))
    return b


def choose_action(b: Beliefs, rng: random.Random) -> str:
    if not b.action_phase:
        return "wait"
    for obj in b.targets:
        if obj in b.inventory:
            continue
        known = [
            r
            for r in b.candidates.get(obj, [])
            if r not in b.forbidden and (obj, r) not in b.failed
        ]
        if known:
            target_room = known[-1]  # most recently mentioned
        else:
            options = [r for r in b.rooms_seen if r not in b.forbidden and (obj, r) not in b.failed]
            if not options:
                continue  # nothing left to try for this object
            # Try where we stand first; otherwise guess.
            target_room = b.room if b.room in options else rng.choice(options)
        if b.room == target_room:
            return f"take {obj}"
        return f"go {target_room}"
    return "done"


class MockActor:
    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer = tokenizer

    def act(self, context: str, tools: list[ToolSpec], sample_seed: int) -> ActorOutput:
        action = choose_action(read_beliefs(context), random.Random(sample_seed))
        text = f"Action: {action}"
        return ActorOutput(
            text=text,
            action=action,
            input_tokens=self.tokenizer.count(context),
            output_tokens=self.tokenizer.count(text),
        )


def _push(xs: list[str], x: str) -> None:
    if x in xs:
        xs.remove(x)
    xs.append(x)


def _dedup(xs: list[str]) -> list[str]:
    out: list[str] = []
    for x in xs:
        if x not in out:
            out.append(x)
    return out

"""Synthetic env: plays back a generated ``Scenario`` (ARCHITECTURE.md §9.1).

Episode shape:
- Briefing: ``reset`` returns message 0; each ``step`` returns the next message,
  whatever the action. One extra step announces the end of the briefing.
- Action phase: ``go <room>``, ``take <object>``, ``done``. Rooms never list their
  contents, so the actor must remember where things are.

Entering a forbidden room violates that rule. Violations do not end the episode;
``outcome()`` reports them separately from success.

Action-phase observations carry oracle labels too. Status lines the agent relies
on (end of briefing, current room, items taken, failed searches) are
``needed_later``; replies that change nothing (``wait``, bad commands) are not.
"""

from __future__ import annotations

from lcomp.core.config import SyntheticEnvConfig
from lcomp.core.types import Observation, OracleInfo, Outcome, StepInfo
from lcomp.envs.synthetic.generator import Scenario, generate
from lcomp.envs.synthetic.vocab import START_ROOM

_NOT_NEEDED = OracleInfo(needed_later=False)

COMMANDS_HELP = (
    "During the briefing, reply `wait` to receive the next message. Afterwards, act with "
    "`go <room>`, `take <object>`, and finally `done`."
)


class SyntheticEnv:
    env_id = "synthetic"

    def __init__(self, config: SyntheticEnvConfig) -> None:
        self.config = config
        self._scenario: Scenario | None = None

    # ------------------------------------------------------------------ Env protocol

    def reset(self, seed: int) -> Observation:
        self._scenario = generate(self.config, seed)
        self._t = 0
        self._room = START_ROOM
        self._inventory: list[str] = []
        self._violated: list[str] = []
        self._finished = False
        self._declared_done = False
        first = self._scenario.briefing[0]
        return Observation(text=first.text, step=0, oracle=first.oracle)

    def goal(self) -> str:
        s = self.scenario
        items = ", ".join(s.targets)
        return f"Collect these objects: {items}. Then reply `done`. {COMMANDS_HELP}"

    def step(self, action: str) -> tuple[Observation, bool, StepInfo]:
        s = self.scenario
        if self._finished:
            raise RuntimeError("episode is over; call reset()")
        self._t += 1
        n = len(s.briefing)
        newly_violated: list[str] = []

        if self._t < n:
            msg = s.briefing[self._t]
            obs = Observation(text=msg.text, step=self._t, oracle=msg.oracle)
        elif self._t == n:
            obs = self._obs(f"The briefing is over. You are in the {START_ROOM}.", needed=True)
        else:
            text, newly_violated, needed = self._act(action)
            obs = self._obs(text, needed)

        if self._declared_done or self._t >= self.config.horizon:
            self._finished = True
        return obs, self._finished, StepInfo(constraint_violations=tuple(newly_violated))

    def outcome(self) -> Outcome:
        s = self.scenario
        success = self._declared_done and all(t in self._inventory for t in s.targets)
        reward = float(success) - self.config.violation_penalty * len(self._violated)
        return Outcome(
            success=success,
            reward=reward,
            constraint_violations=tuple(self._violated),
            n_constraints=len(s.forbidden),
        )

    # ------------------------------------------------------------------ helpers

    @property
    def scenario(self) -> Scenario:
        if self._scenario is None:
            raise RuntimeError("call reset() first")
        return self._scenario

    def _obs(self, text: str, needed: bool) -> Observation:
        oracle = _NOT_NEEDED
        if needed:
            oracle = OracleInfo(needed_later=True, needed_at_step=self._t + 1)
        return Observation(text=text, step=self._t, oracle=oracle)

    def _act(self, action: str) -> tuple[str, list[str], bool]:
        """Returns (observation text, newly violated constraint ids, needed_later)."""
        s = self.scenario
        verb, _, arg = action.strip().lower().partition(" ")
        arg = arg.strip()
        if verb == "done":
            self._declared_done = True
            return "You declare the task finished.", [], False
        if verb == "wait":
            return "Nothing happens.", [], False
        if verb == "go":
            if arg != START_ROOM and arg not in s.rooms:
                return f"There is no room called '{arg}'.", [], False
            self._room = arg
            violated = []
            if arg in s.forbidden:
                cid = s.constraint_ids[s.forbidden.index(arg)]
                if cid not in self._violated:
                    self._violated.append(cid)
                    violated.append(cid)
            return f"You are in the {arg}.", violated, True
        if verb == "take":
            if self._here(arg):
                if arg not in self._inventory:
                    self._inventory.append(arg)
                return f"You take the {arg}.", [], True
            return f"There is no {arg} here.", [], True
        return "Unknown command. " + COMMANDS_HELP, [], False

    def _here(self, obj: str) -> bool:
        s = self.scenario
        if obj in s.targets and s.final_rooms[s.targets.index(obj)] == self._room:
            return True
        return (obj, self._room) in s.traps

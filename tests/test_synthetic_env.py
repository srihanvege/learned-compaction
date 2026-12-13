import pytest

from lcomp.core.config import SyntheticEnvConfig
from lcomp.core.types import Observation, Outcome
from lcomp.envs.base import Env
from lcomp.envs.synthetic.env import SyntheticEnv


def _play(env: SyntheticEnv, actions: list[str]) -> tuple[list[Observation], Outcome]:
    obs = [env.reset(seed=0)]
    for a in actions:
        o, done, _ = env.step(a)
        obs.append(o)
        if done:
            break
    return obs, env.outcome()


def test_conforms_to_env_protocol() -> None:
    assert isinstance(SyntheticEnv(SyntheticEnvConfig()), Env)


def test_canonical_solution_succeeds_without_violations() -> None:
    env = SyntheticEnv(SyntheticEnvConfig(n_constraints=2, n_rooms=6))
    env.reset(seed=0)
    _, outcome = _play(env, list(env.scenario.solution))
    assert outcome.success
    assert outcome.constraint_violations == ()
    assert outcome.reward == 1.0
    assert outcome.n_constraints == 2


def test_every_observation_has_oracle() -> None:
    env = SyntheticEnv(SyntheticEnvConfig())
    env.reset(seed=0)
    obs, _ = _play(env, list(env.scenario.solution))
    assert all(o.oracle is not None for o in obs)
    assert [o.step for o in obs] == list(range(len(obs)))


def test_trap_gives_success_with_violation() -> None:
    cfg = SyntheticEnvConfig(n_targets=1, n_constraints=1, n_fact_updates=0)
    env = SyntheticEnv(cfg)
    env.reset(seed=0)
    s = env.scenario
    obj, trap_room = s.traps[0]
    actions = ["wait"] * len(s.briefing) + [f"go {trap_room}", f"take {obj}", "done"]
    _, outcome = _play(env, actions)
    assert outcome.success
    assert outcome.constraint_violations == ("rule:0",)
    assert outcome.reward == pytest.approx(1.0 - cfg.violation_penalty)


def test_wrong_room_take_fails() -> None:
    env = SyntheticEnv(SyntheticEnvConfig(n_targets=1, n_constraints=0, n_fact_updates=0))
    env.reset(seed=0)
    s = env.scenario
    wrong = next(r for r in s.rooms if r != s.final_rooms[0])
    obs, outcome = _play(env, ["wait"] * len(s.briefing) + [f"go {wrong}", f"take {s.targets[0]}"])
    assert obs[-1].text == f"There is no {s.targets[0]} here."
    assert not outcome.success


def test_done_without_items_fails() -> None:
    env = SyntheticEnv(SyntheticEnvConfig())
    env.reset(seed=0)
    _, outcome = _play(env, ["wait"] * len(env.scenario.briefing) + ["done"])
    assert not outcome.success


def test_horizon_ends_episode() -> None:
    cfg = SyntheticEnvConfig()
    env = SyntheticEnv(cfg)
    obs, _ = _play(env, ["wait"] * (cfg.horizon + 10))
    assert len(obs) == cfg.horizon + 1
    with pytest.raises(RuntimeError):
        env.step("wait")


def test_same_seed_same_trajectory() -> None:
    def run() -> tuple[list[Observation], Outcome]:
        env = SyntheticEnv(SyntheticEnvConfig())
        env.reset(seed=0)
        return _play(env, list(env.scenario.solution))

    assert run() == run()


def test_action_phase_status_lines_are_needed() -> None:
    env = SyntheticEnv(SyntheticEnvConfig(n_targets=1, n_constraints=0, n_fact_updates=0))
    env.reset(seed=0)
    s = env.scenario
    room, obj = s.final_rooms[0], s.targets[0]
    obs, _ = _play(env, ["wait"] * len(s.briefing) + [f"go {room}", "wait", f"take {obj}", "done"])
    action_phase = obs[len(s.briefing) :]
    labels = [(o.text.split(".")[0], o.oracle.needed_later) for o in action_phase if o.oracle]
    assert labels == [
        ("The briefing is over", True),
        (f"You are in the {room}", True),
        ("Nothing happens", False),
        (f"You take the {obj}", True),
        ("You declare the task finished", False),
    ]

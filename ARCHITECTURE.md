# Architecture: Learned Context Compaction for Frozen Agents

## 1. Research question

Can a **small, separate compaction policy**, trained with **counterfactual credit
assignment**, manage the context of a **frozen actor LLM**, preserve information that
task-success metrics miss (constraints, scope exclusions), and **transfer** to actors
it was not trained with?

Everything in this repo exists to answer that question. If a component does not
serve it, it does not belong here.

## 2. Design principles

1. **Logs are the source of truth.** Every episode writes a complete, versioned JSONL
   trajectory log. Credit assignment, training data, and evaluation all read logs.
   Nothing downstream re-runs the environment except the branching module.
2. **Everything is replayable.** An episode is fully determined by
   `(env_id, seed, config, logged actor outputs, logged compaction decisions)`.
   This is what makes counterfactual branching possible.
3. **The whole pipeline runs on CPU with a mock actor.** Unit and integration tests
   never need a GPU. The GPU is only for real experiments.
4. **All compute is counted.** Actor, summarizer, and compactor tokens are tracked
   in one ledger. A compactor that saves actor tokens but spends more of its own
   has not won.
5. **Interfaces are small and stable.** Components talk through the types in
   `lcomp/core/types.py`. Changing those types requires updating this document.

## 3. System overview

```mermaid
flowchart LR
    ENV[Environment<br/>synthetic / ALFWorld] -- observation --> CM[ContextManager]
    CM -- rendered context --> ACT[Actor<br/>frozen LLM]
    ACT -- env action --> ENV
    ACT -- recall(query) --> AR[Archive]
    AR -- results --> CM
    CM -- over budget: items + goal --> CP[Compactor<br/>heuristic / prompted / learned]
    CP -- per-item decisions --> CM
    CM -- SUMMARIZE --> SUM[Summarizer<br/>fixed, cached]
    CM -- ARCHIVE --> AR
    CM & ACT & CP --> LOG[(Episode logs<br/>JSONL)]
    LOG --> CREDIT[Credit assignment<br/>counterfactual / hindsight]
    CREDIT --> TRAIN[Training<br/>SFT then RL]
    TRAIN --> CP
    LOG --> EVAL[Eval<br/>Pareto, constraints, cost]
    LOG --> BR[Branching<br/>replay + fork]
    BR --> CREDIT
```

### 3.1 The idea in two loops

The same system, simplified. The helper (the compactor) is the only part that learns;
the agent (the actor) never changes.

```mermaid
flowchart TB
    subgraph LIVE["While the agent plays"]
        G[Game] --> MM[Memory manager<br/>plain code]
        MM --> AG[Agent<br/>frozen]
        AG --> G
        MM <-->|only when full| H[Helper<br/>scores each message]
    end
    MM --> L[(Log<br/>every step)]
    L --> R
    subgraph TRAINING["After the games"]
        R[Replays<br/>with and without a message] --> V[Message value<br/>difference in average return]
        V --> T[Train the helper]
    end
    T --> H
```

### 3.2 Built so far (2026-12-28)

This document describes the full design. ROADMAP.md tracks progress; this table shows
where the code differs from the design today.

| Part | Design | Today |
|---|---|---|
| Environment | Synthetic, then ALFWorld | Synthetic only |
| Actor | Frozen ~7–8B LLM | Every reported result uses the scripted mock. The vLLM actor is written, but the GPU sweep has not run. A Qwen3.5-9B pilot is running locally |
| Summarizer | Fixed LLM | Written, but every reported result uses the stand-in that cuts each message to 16 tokens |
| Compactor | Small LM encoder, 4 actions | `features` v6: logistic regression on 14 features, KEEP or DROP only. `learned.py` is empty |
| Credit assignment | Hindsight and counterfactual | Counterfactual works. Hindsight covers recalls, not failures |
| Training | SFT, then RL | Logistic fit only. `sft.py` and `pg.py` are empty |
| Evaluation | {2k, 4k, 8k}, 3+ seeds | Metrics, CIs and Pareto plots work. Learned-policy results are at 2k, one run per task |

## 4. Repository layout

```
learned-compaction/
├── ARCHITECTURE.md        # this file
├── ROADMAP.md             # milestones, each split into prompt-sized tasks
├── CLAUDE.md              # rules for coding agents working in this repo
├── pyproject.toml
├── configs/               # YAML experiment configs (validated by pydantic)
│   ├── env/  actor/  compactor/  train/  eval/
├── src/lcomp/
│   ├── core/
│   │   ├── types.py       # ContextItem, Decision, EpisodeLog, ... (the contract)
│   │   ├── config.py      # pydantic config models + YAML loading
│   │   ├── ledger.py      # token/compute accounting
│   │   └── tokens.py      # tokenizer wrapper used for ALL budget math
│   ├── envs/
│   │   ├── base.py        # Env protocol
│   │   ├── synthetic/     # generator, world, oracle annotations
│   │   └── alfworld/      # adapter (milestone 7)
│   ├── actor/
│   │   ├── base.py        # Actor protocol
│   │   ├── mock.py        # scripted, deterministic, CPU-only
│   │   ├── vllm_actor.py  # local frozen model
│   │   └── api_actor.py   # optional: hosted model for transfer tests
│   ├── memory/
│   │   ├── context_manager.py  # holds items, applies decisions, enforces budget
│   │   ├── summarizer.py       # fixed summarizer, content-hash cache
│   │   └── archive.py          # BM25 store first, embeddings later
│   ├── compactors/
│   │   ├── base.py        # Compactor protocol
│   │   ├── heuristics.py  # full, fifo, recursive_summary, memgpt_paging
│   │   ├── oracle.py      # synthetic env only: uses ground-truth relevance
│   │   ├── prompted.py    # small LM, zero-shot
│   │   ├── features.py    # hand features + logistic/GBT learned baseline
│   │   └── learned.py     # encoder + scoring head policy
│   ├── runner/
│   │   ├── episode.py     # the single-episode loop (section 6)
│   │   ├── rollout.py     # batched episodes across seeds
│   │   └── replay.py      # rebuild state at any compaction event from a log
│   ├── credit/
│   │   ├── branching.py   # fork at event k, flip decisions, K continuations
│   │   ├── counterfactual.py  # turn branch results into per-item labels
│   │   └── hindsight.py   # cheap labels from recall queries + failures
│   ├── training/
│   │   ├── dataset.py     # logs + labels -> tensors
│   │   ├── sft.py         # distill counterfactual labels
│   │   └── pg.py          # group-relative policy gradient (custom, see 8.3)
│   └── eval/
│       ├── metrics.py     # success, tokens, violations, compactor cost
│       ├── pareto.py      # sweep lambda x budget, plot frontiers
│       └── filter.py      # keep only compaction-sensitive tasks
├── scripts/               # thin CLIs: run_baselines, label, train, eval
├── tests/                 # pytest; CPU-only; mock actor
└── runs/                  # gitignored: logs, checkpoints, plots
```

## 5. Core types (`lcomp/core/types.py`)

These are the contract between components. `types.py` is authoritative; this
section summarizes it. Schema version: **1**.

```python
SCHEMA_VERSION = 1

class ItemKind(StrEnum):   # system, goal, observation, actor_turn, tool_result,
                           # summary, archive_stub
class Action(StrEnum):     # keep, summarize, archive, drop

@dataclass(frozen=True)
class OracleInfo:          # synthetic env only; NEVER visible to non-oracle compactors
    needed_later: bool
    needed_at_step: int | None = None
    superseded: bool = False
    is_constraint: bool = False
    fact_ids: tuple[str, ...] = ()

@dataclass(frozen=True)
class ContextItem:
    item_id: str               # stable, e.g. f"{episode_id}:{step}:{idx}"
    kind: ItemKind
    text: str
    step_created: int
    n_tokens: int              # computed with core.tokens, never ad hoc
    pinned: bool = False
    meta: dict[str, Any] = {}  # e.g. times_referenced, source tool
    oracle: OracleInfo | None = None

@dataclass(frozen=True)
class Decision:     item_id: str; action: Action; logprob: float | None = None
class CostRecord:   calls: int; input_tokens: int; output_tokens: int
class Ledger:       actor: CostRecord; summarizer: CostRecord; compactor: CostRecord
class ToolSpec:     name: str; description: str
class Observation:  text: str; step: int; oracle: OracleInfo | None
class StepInfo:     constraint_violations: tuple[str, ...]; meta: dict
class ActorOutput:  text: str; action: str | None; recall_query: str | None;
                    input_tokens: int; output_tokens: int

@dataclass(frozen=True)
class StepRecord:
    step: int
    sample_seed: int
    context_tokens: int                 # rendered context size fed to the actor
    actor_output: ActorOutput
    observation: Observation | None     # None for recall steps
    recalled_item_ids: tuple[str, ...]  # archive hits for recall steps
    done: bool

@dataclass(frozen=True)
class CompactionEvent:
    step: int
    budget: int
    items_before: tuple[str, ...]       # item_ids
    decisions: tuple[Decision, ...]
    forced: tuple[Decision, ...]        # budget fallback applied AFTER policy (section 7.2)
    tokens_before: int; tokens_after: int
    compactor_cost: CostRecord

@dataclass(frozen=True)
class Outcome:
    success: bool; reward: float
    constraint_violations: tuple[str, ...]   # ids of violated constraints
    n_constraints: int                       # constraints present in the episode

@dataclass
class EpisodeLog:
    schema_version: int
    episode_id: str; env_id: str; seed: int; config_hash: str
    system_prompt: str; goal: str       # needed to rebuild the pinned items on replay
    initial_observation: Observation    # env.reset() output; replay starts here (v2)
    steps: list[StepRecord]
    compaction_events: list[CompactionEvent]
    outcome: Outcome | None             # None until the episode finishes
    ledger: Ledger
```

Logs are JSONL, one `EpisodeLog` per line (`core/logio.py`). Serialization is
deterministic (sorted keys). Reading a log with a different `schema_version` raises
`SchemaVersionError`. Current version: 2 (v1 lacked `initial_observation`, so it
could not be replayed from the log alone; no v1 logs were ever produced).

Protocols (abridged):

```python
class Env(Protocol):
    env_id: str

    def reset(self, seed: int) -> Observation: ...
    def goal(self) -> str: ...
    def step(self, action: str) -> tuple[Observation, bool, StepInfo]: ...
    def outcome(self) -> Outcome: ...  # includes constraint violations


class Actor(Protocol):
    def act(self, context: str, tools: list[ToolSpec], sample_seed: int) -> ActorOutput: ...


class Compactor(Protocol):
    name: str

    def decide(self, items: list[ContextItem], goal: str, budget: int) -> list[Decision]: ...
    def last_cost(self) -> CostRecord: ...  # compute of the last decide(), for the ledger
```

## 6. Episode loop (`runner/episode.py`)

```
obs = env.reset(seed)
cm  = ContextManager(budget=B, pinned=[system_prompt, goal])
cm.add(obs)
for t in range(max_steps):
    if cm.tokens() > B:
        decisions = compactor.decide(cm.items(), goal, B)
        cm.apply(decisions, summarizer, archive)     # then budget fallback
        log.compaction_events.append(...)
    out = actor.act(cm.render(), tools=[recall], sample_seed=seed_for(t))
    cm.add(actor_turn(out))
    if out.is_recall:
        cm.add(tool_result(archive.search(out.query)))
        continue
    obs, done, info = env.step(out.action)
    cm.add(obs)
    if done: break
log.outcome = env.outcome()
```

Decisions:
- Compaction is triggered by budget, not every step. The trigger rule lives in config.
- `recall` is offered only when the compactor can ARCHIVE, so baselines without an
  archive aren't penalized by an unused tool in the prompt.
- `render()` is deterministic: the same items always produce the same string.

## 7. Memory subsystem

### 7.1 ContextManager
Owns the ordered item list. `apply()` runs decisions in a fixed order (DROP,
ARCHIVE, SUMMARIZE, KEEP) and is a pure function of `(items, decisions,
summarizer cache)`. Replay depends on that.

### 7.2 Budget fallback
If the policy's decisions still leave the context over budget, a deterministic
fallback drops the oldest unpinned items until it fits. **Fallback decisions are
logged separately in `forced`** and reported as a metric. A policy that leans on
the fallback is not doing the job.

### 7.3 Summarizer
A **fixed** model and prompt (the actor model by default). Not learned, which keeps
the action space small. Outputs are cached by `hash(item.text, prompt_version)`, so
replay and branching don't re-summarize. Summarizer tokens go into the ledger.

### 7.4 Archive
Starts as in-memory BM25 over archived items, with embedding retrieval as a later
option. An archived item leaves an `ARCHIVE_STUB` in context with its id and a short
title, so the actor knows something exists to recall.

## 8. Learning

### 8.1 Compactor policy (`compactors/learned.py`)
- **Input per item:** `(goal, item text truncated to N tokens, features)`. Features:
  kind, age, n_tokens, times_referenced, whether pinned, position.
- **Encoder:** a small LM (~0.5–1.7B, e.g. Qwen3-0.6B/1.7B class) runs once per
  `(goal, item)` pair. Embeddings are **cached by content hash**, since items don't
  change, which keeps compactor cost roughly linear in *new* items.
- **Head:** an MLP over `[embedding; features; budget pressure]` that outputs 4 logits.
  Decisions are sampled during RL and argmaxed during eval.
- **Cheaper learned baseline (`features.py`):** logistic regression or GBT on hand
  features only. If the LM policy can't beat this, the encoder isn't earning its cost.

### 8.2 Credit assignment (`credit/`)
Three label sources, from cheapest to most expensive:

1. **Outcome only:** episode reward broadcast to every decision. This is the RL baseline.
2. **Hindsight (`hindsight.py`):** an item gets a positive retention label if the actor
   later recalled it, or if the episode failed on a fact or constraint the item held.
   This is nearly free and computed from logs.
3. **Counterfactual (`branching.py`, `counterfactual.py`):**
   - `replay.py` rebuilds the exact state at compaction event *k* from the log.
   - For a sampled item *i* and an alternative action *a*, it applies the modified
     decision and runs **K continuations** with fresh actor seeds. It also runs **K
     continuations of the unmodified decision** from the same point. Never compare
     against the single original trajectory: one sample is too noisy.
   - `value(i, a) = mean_return(modified) − mean_return(unmodified)`, where return
     includes the token penalty.
   - Cost grows with `events × sampled items × alternatives × 2K`. All of these are
     config knobs. Run a cost estimate before every labeling job.

**Determinism caveat:** vLLM output can vary with batch composition even when greedy.
Counterfactual values must therefore come from K-sample means, not from exact
equality. Report variance.

**Validation:** on the synthetic env, oracle annotations give ground-truth relevance.
Before any counterfactual label is used for training, report its agreement with the
oracle (e.g. AUROC of `value(i, DROP)` against `oracle.needed_later`).

### 8.3 Training
- **SFT (`sft.py`):** cross-entropy toward the label-optimal action per item, or a
  soft target from the counterfactual values.
- **RL (`pg.py`):** a **custom group-relative policy gradient** over per-item
  categorical actions, with G rollouts per seed and advantages normalized within each
  group (GRPO-style). TRL's GRPO trainer assumes text generation, so it doesn't fit a
  scoring-head policy. Writing ~200 lines yourself is simpler and easier to explain.
- Reward: `success − λ·avg_context_tokens/B − λ₂·compactor_cost`. Sweep λ; never tune
  a single value.

### 8.4 Possible extensions (not built)
See "Future ideas" in ROADMAP.md: ranking items by value per token, charging for total
context tokens, and Shapley–Taylor scores for pairs of items.

## 9. Environments

### 9.1 Synthetic (`envs/synthetic/`) — build first
A procedurally generated text world with known ground truth. Generator parameters:
- `horizon` (steps), `n_distractors` (padding observations), `n_fact_updates` (facts
  that change: "the key moved to the attic"), `n_constraints` (planted early, matter
  late: "never enter the greenhouse"), `constraint_delay`, `message_detail`
  (descriptive sentences after each briefing fact, so items are long enough that
  summarizing or archiving saves tokens).
- Every item carries `OracleInfo`: whether and when it is needed later, whether it
  is superseded, and whether it holds a constraint.
- `outcome()` reports success **and** constraint violations separately.

This env does four jobs: development testbed, oracle compactor upper bound,
validation of counterfactual labels, and the controlled constraint-preservation study.

### 9.2 ALFWorld / TextWorld (`envs/alfworld/`)
An adapter over the existing environment. Determinism comes from seed plus replay
of logged actions. Add planted constraints by prepending rules to the task.

### 9.3 Task filtering (`eval/filter.py`)
Keep only tasks the actor **solves with full context in at least 2 of 3 runs** and
**fails under the tightest budget with FIFO**. Report how many tasks survive.

## 10. Evaluation (`eval/`)

| Metric | Definition |
|---|---|
| Success rate | fraction of episodes solved |
| Clean success rate | fraction solved with zero constraint violations (reported beside success) |
| Reward | mean env reward per episode, violation penalties included |
| Context tokens | mean and peak actor input tokens per step |
| Total compute | actor + summarizer + compactor tokens (ledger) |
| Constraint violation rate | violations / episodes with constraints |
| Fallback rate | forced decisions / all decisions |
| Recall usage | recall calls per episode; precision of recalled items |
| Transfer gap | success with unseen actor − success with training actor |

The headline figures are **Pareto frontiers** (success vs. total compute) for every
compactor at budgets {2k, 4k, 8k}, with 3+ seeds and 95% bootstrap CIs.

### Baselines
`full` (upper bound when it fits), `fifo`, `recursive_summary`, `memgpt_paging`,
`prompted` (same small LM, zero-shot), `features` (hand-feature learned),
`oracle` (synthetic only, upper bound), and MEM1 if its released code can be adapted.

## 11. Configuration and reproducibility
- Pydantic models validate YAML configs. `config_hash` is written into every log.
- One run directory per experiment: `runs/<date>-<name>/{config.yaml, logs/, ckpt/, plots/}`.
- Seeds: `env_seed`, `actor_seed(t)`, `policy_seed` are all derived from one master seed.
- `schema_version` is bumped on any log format change, with a migration or a
  hard error, never silent drift.

## 12. Compute assumptions (edit these)
- Assumed: 1× 24–48 GB GPU, actor ~7–8B served by vLLM, compactor ≤1.7B.
- The synthetic env with the mock actor runs on a laptop.
- Counterfactual labeling dominates cost. Start with K=4, 2 alternatives per item,
  ≤5 sampled items per event, and measure before scaling up.

## 13. Known risks
- **Weak actor:** every compactor looks the same. Mitigation: task filtering (9.3).
- **Reward hacking:** the policy drops everything to save tokens. Mitigation: λ sweep,
  fallback-rate metric, Pareto reporting.
- **Compactor cost exceeds savings:** caught by the ledger. Mitigation: embedding cache.
- **Novelty drift:** recheck MEM1, MemexRL, AgeMem, CompactionRL, CompAct-Bench and new
  arXiv work around week 6.

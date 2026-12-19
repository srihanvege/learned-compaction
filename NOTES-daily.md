# Daily session notes

## 2026-12-18

**Session stopped early: the disk is full (ENOSPC).**

- `git pull --ff-only` succeeded (already up to date at ccb5059) and the tree was clean.
- Partway through reading code, every Bash call began failing with ENOSPC on the volume
  holding `/tmp/claude-501` (Claude Code's temp dir). With no shell there was no way to run
  `uv run pytest`, `ruff`, or git, so nothing was implemented or committed. This file is
  uncommitted; commit it once space is freed.
- I deleted nothing to make room. It's your machine; please free space yourself
  (or set `CLAUDE_CODE_TMPDIR` to a directory on another volume).

**Commits made:** none.

**Next task:** T4.1, hindsight labels (`src/lcomp/credit/hindsight.py`, currently empty).
M2's GPU sweep can't run on this Mac, and M3 (T3.1, T3.2) is done.

**Open question for T4.1 (a design decision the docs leave open):**
ARCHITECTURE §8.2 says an item gets a positive hindsight label if "the episode failed on a
fact or constraint the item held". Logs record violated constraint ids (`rule:<c>`), but
nothing outside `OracleInfo` links a constraint id or a missing fact to the item that held
it. Options:
  (a) Use `OracleInfo.fact_ids` for that link. This is easy, but it leaks ground truth
      into hindsight labels, which inflates the T4.3 comparison of hindsight AUROC against
      `oracle.needed_later`.
  (b) Use only the recall half (items the actor later recalled are positive) plus a
      text-match heuristic: an item is positive if it names the room of a violated
      constraint, recovered from the "You are in the <room>." observation at the step
      that caused the violation. Per-step violations aren't logged, though, so this needs
      a non-oracle way to find that step.
  (c) Add per-step `constraint_violations` to `StepRecord`. That is a log schema change,
      which needs your approval and a `schema_version` bump.
  Recommendation: (b) for now, keeping hindsight labels oracle-free and leaving the failed-fact
  half as a documented limitation. I'd take (c) if you're willing to bump the schema.

**Concerns:** none beyond the disk.

## 2026-12-19

`git pull --ff-only` was already up to date at ccb5059. The tree was clean apart from this
untracked file, which is committed today.

**Commits made:**
- `T4.1: hindsight labels from later recalls, oracle-free`: `credit/hindsight.py`.
  There is one `HindsightLabel` per policy decision per compaction event. It is positive
  if the actor recalls the item, matched by source id so `x~sum` and `x~arc` count as `x`,
  at or after the event's step. A test checks that the module never touches oracle fields.
  `source_id` moved from `eval/metrics.py` to `memory/context_manager.py`.
- `T4.2: counterfactual branching with cost guard`: `credit/branching.py`.
  `branch_event(log, k, flips, K, components, max_tokens)` forks at event k. The
  context and archive come from `replay.cursor_before_event`, and the env is rebuilt by
  `reset(seed)` plus the logged actions, failing with an error if it diverges. It runs K
  continuations of the logged decisions and K for each single-item `Flip`. The cost guard
  estimates rollouts × `eval.cost.suffix_tokens` and raises `CostGuardError` before
  anything runs. The new knob is `LabelingConfig.max_job_tokens`.
  `runner/episode.py`'s loop body moved into a resumable `run_loop`. Behaviour is
  unchanged, and the existing replay and episode tests pass.

**What T4.2 does not do yet:** sample which items or alternatives to flip, run over many
episodes, or write results to disk. That is the labeling job, which goes in T4.3
alongside `counterfactual.py`.

**Decisions I made that you may want to overrule:**
1. **Common random numbers.** Continuation j of event k uses the same actor seeds,
   `seeding.branch_seed(seed, k, j, t)`, in every arm. The arms then differ only by the
   flip, which reduces the variance of `value(i, a)`. §8.2 only says "fresh actor seeds",
   so independent seeds per arm would also fit it; switching is a one-line change.
2. **Continuations keep the parent's `episode_id`.** Item ids embed the episode id, so a
   renamed continuation can't be replayed (I tried it, and replay fails). A continuation
   is identified by its position in `EventBranches` (event, arm, index). If continuations
   are to be stored as JSONL next to normal logs, they will need a separate file or a
   naming convention.
3. **A continuation's `ledger` covers only compute spent after the fork.** Its `steps`
   and `compaction_events` still include the logged prefix, so the log is complete and
   replayable. Any return with a token penalty (§8.3) has to compute context tokens from
   `steps`, not from the ledger.
4. The forked event records `compactor_cost = 0`, because no compactor call is made there.

**Open questions:**
- T4.1, failure half (from 2026-12-18, still unanswered): labels currently ignore the
  outcome, and a test pins that. Options (a), (b), and (c) are above. I still recommend
  (c), per-step `constraint_violations` in `StepRecord`, if you'll accept a schema bump.
  Otherwise I'd use (b).
- T4.3: the return used for `value(i, a)`. §8.3 defines reward as
  `success − λ·avg_context_tokens/B − λ₂·compactor_cost`, and labeling needs one λ.
  Should labels be stored as raw per-continuation (success, tokens) so that λ can be
  applied later? I'd do that unless you say otherwise.

**Next:** T4.3 will add `credit/counterfactual.py` (an item sampler, the labeling job,
`value(i, a)` with variance, and AUROC against `oracle.needed_later` alongside hindsight
AUROC), plus a config-driven script. All of it runs on CPU with the mock.

**Concerns:**
- **Disk is nearly full again: 1.2 GB free on the data volume, down from 2.0 GB at the
  start of the session.** Test runs stalled for minutes even though each test file takes
  about 1 s on its own, and one full-suite run was killed by the time limit. Please free
  space. I deleted nothing.
- With the mock actor, dropping some oracle-needed items, mostly rules, doesn't change
  success. Rules affect violations, not success, so counterfactual values based on
  success alone will rate rules near zero. T4.3's return should include violations.

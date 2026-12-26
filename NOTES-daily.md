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

## 2026-12-20 (interactive session with the user, after the automatic run stopped on a full disk)

**Commits:**
- T4.3 counterfactual labels, oracle AUROC, labeling job and script (finished from
  the test file that the automatic run left behind);
- a time-aware oracle truth;
- T5.1 feature compactor, training job, `features` compactor kind, a held-out
  sweep, and the goal-overlap fix.

**Results** (`docs/t4_3_credit_results.md`, `docs/t5_1_features_results.md`):
- Counterfactual DROP values reach AUROC 0.72–0.86 against the oracle when logged
  under recursive_summary. Under FIFO they sit at chance: the tasks already fail,
  and FIFO evicts the item anyway. Hindsight is 0.5 everywhere (no recalls).
- The feature compactor gets 62.5% held-out success at 2k, versus 81% for
  recursive_summary. It is weak on constraints.

**For the next automatic session:** the T5.1 next steps in
`docs/t5_1_features_results.md` are all CPU work. T5.2 (the LM-encoder policy)
needs PyTorch and an embedding model, which is a new dependency: ask first, don't
add it.

**Open questions for the user:**
1. **Logging policy for training labels:** recursive_summary plus ε=0.1 random flips?
   (FIFO labels are useless.)
2. **Log size: schema change proposal.** Each compaction event stores a decision for
   every item, nearly all KEEP. That's about 1.8 MB per mock episode, roughly 19 GB
   for the GPU sweep. Proposal for schema v3: store only non-KEEP decisions (KEEP is
   implied for `items_before` minus the listed ones). Or, with no schema change,
   gzip the JSONL in `logio`. Which do you want?
3. **Adding PyTorch** (plus a small HF encoder) for T5.2?
4. Still open from earlier: the failure half of hindsight labels (options a, b, c in
   2026-12-18), and the units for λ₂ (the code uses compactor tokens / B).

**Concerns:**
- **Disk: 2.3 GB free.** `runs/` is 636 MB, and today's work added ~330 MB of it.
  Something else on the Mac is taking the rest; the automatic run on 12-20 died at 0
  bytes free.
- `config_hash` changes whenever any config field is added, even with a default, and
  replay then refuses old runs. `tests/test_build.py::test_config_hash_golden` now
  pins the hash. If it ever has to change, regenerate `runs/`.


## 2026-12-21

`git pull --ff-only`: already up to date at 5dd2e42, and the tree was clean.
Task: T5.1 next step 1 (a lexical rule feature) from `docs/t5_1_features_results.md`.

**Commits:**
- `T5.1: rule-like hand feature for instructions`: adds the `rule_like` feature and
  its tests. It also fixes a pre-existing ruff E501 in `tests/test_feature_compactor.py`.
- `T5.1: rule-like feature results; success hid violations`: an update section in
  `docs/t5_1_features_results.md`.
- This notes entry.

**Result (mock actor, held-out, 2k, 16 tasks):** features v3 has 0 violations/ep and
mean reward +0.25, against −0.38 for recursive_summary (paired difference +0.63, CI
[+0.19, +1.06]). Its success rate is 25%, against 62.5% for v2 and 81% for
recursive_summary. **v2's 62.5% was all trap-room violations:** clean success
(solved with zero violations) was 0%. recursive_summary's clean success is 19%.

**Open questions for you:**
1. **What does the week-8 go/no-go measure?** ROADMAP says "beat
   recursive_summary", and §10 makes success rate the headline. Success counts
   episodes solved while violating rules, so a policy that forgets rules scores
   *higher*. On success, features loses (25% vs 81%). On env reward or clean
   success, it wins or ties. I'd use reward, or clean success, as the go/no-go
   metric, and add a `reward` and a `clean success` column to `results.md` (eval
   only, no schema change). I have done neither, because it changes a documented
   metric.
2. Still open from earlier: logging policy for training labels (ε-flips?), log size
   (schema v3 sparse decisions vs gzip), adding PyTorch for T5.2, the failure half of
   hindsight labels, and λ₂ units.

**What's next (CPU):** T5.1 steps 2 and 3 in the results doc: a continuous-value or
time-aware target, and stratified item sampling for labels. Step 3 needs relabeling,
which uses a lot of disk. Both are worth doing only once question 1 is settled,
because the metric decides what "better" means. T5.2 is blocked on PyTorch.

**Concerns:**
- **Disk: 249 MB free at the end of the session** (246 MB at the start). The sweep
  and figure step that took 38 s earlier took over 10 minutes the second time,
  probably from disk pressure. I deleted nothing. New files: ~9 MB of superseded
  cells under `runs/t5-1-heldout-mock/superseded/` and two small model JSONs in
  `runs/models/`.
- `rule_like` is tuned to how the synthetic env phrases rules ("Rule: never …").
  Expect to revisit it for ALFWorld.
- `make_figures.py --runs-dir runs` regenerates *every* run, including the 300 MB
  dry run. That is slow on this disk. A per-run option would help; I haven't added one.

### 2026-12-21, later (interactive session)

- `T5.1: clean success and reward columns in the results table`: open question 1
  above is half done. `results.md` now shows `clean success` and `reward` (with
  CIs) beside `success`. The headline metric is unchanged, and the go/no-go metric
  is still the user's call.
- `T3.2: make_figures can regenerate only the named runs`:
  `uv run python scripts/make_figures.py runs/<run>`.
- **Disk: 198 MB free.** Avoid relabeling or new sweeps until the user frees space.

## 2026-12-22

**The daily run did no project work.** It started at 01:16. `git pull --ff-only`
timed out reaching github.com, and then the disk filled (ENOSPC), so it could not write
this file either. Its log is `~/Library/Logs/lcomp-daily/2026-12-22.log`. The
interactive session recorded it here.

### 2026-12-22 (interactive session)

Commits, in order (T5.1 unless noted):
- Refuse episodes labeled twice. `features_mock.yaml` listed the dry run's labels
  beside the 100-episode run's, which contain them, so 400 DROP examples were counted
  twice. Retrained on the 1,999 unique ones: held-out results unchanged.
- Label breakdown by item category (`scripts/label_breakdown.py`).
- Paired task-level comparison (`scripts/compare_cells.py`).
- Margin 0.3 (v4): one changed rollout of K=4 moves a value by 0.25.
- Models name their own features; idf-weighted goal overlap.
- Validation tasks (`configs/sweeps/t5_1_val_mock.yaml`, master_seed 2); idf overlap is
  the default (v5).
- 3-letter goal words (v6).
- T2.4: a resumed sweep refuses stage logs from another config.
- This entry, the corrected budget paragraph, and the configs for on-policy labels.

**Result (mock actor, 2k):** features v6 has 100% clean success on 25 validation tasks
and 93.8% on the 16 held-out tasks. recursive_summary has 16% and 19%, with raw success
of 76% and 81%. On validation, v6 minus recursive_summary is +24 pts on success [+8, +40]
and +84 pts on clean success, using 17.7k fewer tokens/ep. Details:
`docs/t5_1_features_results.md`.

**Open questions for you:**
1. **The T5.2 bar, and the budgets.** At 2k, lexical features match the oracle. On
   validation, v6 scores 68% at 1.5k, 12% at 1k and 4% at 768, while the oracle stays
   at 100%. That is where an LM policy could show its value, and the M2 grid
   (2k/4k/8k) misses it. Suggestion: add 1k and 1.5k to the T5 grids, and have T5.2
   beat features v6 as well as recursive_summary. The ROADMAP names only
   recursive_summary.
2. The go/no-go metric (success vs clean success vs reward) matters less now: v6 beats
   recursive_summary on all three at 2k on validation.
3. Still open: the label logging policy (the on-policy experiment below should
   inform it), log size (schema v3 or gzip), PyTorch for T5.2, the failure half of
   hindsight labels, and λ₂ units.

**Next (CPU, only with disk to spare):**
1. Rerun `scripts/label.py configs/labeling/mock_features_v4_2k_train.yaml` (~1 h of
   CPU, ~5 MB written). Then run `scripts/label_breakdown.py
   configs/train/features_mock_onpolicy.yaml`, train that config, and score it on the
   validation tasks. The first run computed all 4,000 labels and then lost them: the
   disk filled at the final write.
2. Make `run_label_job` write labels per episode and resume from a partial file, so a
   failure no longer loses the whole job.
3. Rerun the budget table as a sweep (budgets [768, 1024, 1536, 2048], ~500 MB). Then
   try labels at 1k.

**Concerns:**
- **Disk: 149 MB free at the end.** Free space fell from 1.4 GB to 149 MB in about an
  hour. This project wrote ~250 MB in that time, so something else on the Mac is
  filling the disk. `runs/` is 980 MB. Nothing was deleted.
- **The daily runner's sign-in expires between 2026-12-27 and 2026-12-30** (warning in
  today's log). Run `claude auth login` before then, or set up `claude setup-token`,
  or the daily runs stop.
- Held-out tasks: one held-out episode was inspected while finding the "message" bug.
  From now on, use the validation tasks for choices.


## 2026-12-24

**The daily run stopped at step 1 and did no project work.** The working tree is dirty.
Five files are staged but were never committed:
`NOTES-daily.md` (the 2026-12-22 entry), `configs/labeling/mock_features_v4_2k_train.yaml`,
`configs/synthetic_m2_features_v4_2k.yaml`, `configs/train/features_mock_onpolicy.yaml`,
and `docs/t5_1_features_results.md`. The 2026-12-22 entry lists "this entry ... and the
configs for on-policy labels" as a commit, but HEAD is still `d1c8267` (T2.4). That
commit most likely failed when the disk filled. I did not pull, commit, or push, and I
left the staged changes as they were. This note is unstaged, on top of them.

**To unblock:** review the staged files and commit them (for example,
`T5.1: on-policy label configs; 2026-12-22 notes`), then push. The next daily run will
then pull and continue with the "Next" list from 2026-12-22.

**Disk:** 6.6 GB free now, up from 149 MB on 2026-12-22. That is enough for the on-policy
relabel (~5 MB) and the budget sweep (~500 MB).

**Reminder:** the daily runner's sign-in expires between 2026-12-27 and 2026-12-30. Run
`claude auth login` or `claude setup-token` before then.

## 2026-12-26

**The daily run stopped at step 1 again and did no project work.** The tree is in the
same state as on 2026-12-24: the five staged files from 2026-12-22 are still uncommitted,
HEAD is still `d1c8267`, and the 2026-12-24 note is unstaged on top of them. I did not
pull, commit, or push. This entry is unstaged too.

**To unblock:** see the 2026-12-24 entry. Commit the staged files, then commit this
file, then push.

**Disk:** 7.2 GB free.

**Reminder, now urgent:** the daily runner's sign-in expires between 2026-12-27 and
2026-12-30. Run `claude auth login` or `claude setup-token`, or later runs will fail
before they can write here.

# T5.1: hand-feature compactor (CPU dry run)

2026-12-20. Mock actor, M2 env, budget 2048. The model is trained on counterfactual
DROP labels from recursive_summary logs (master_seed 0) and evaluated on fresh
filtered tasks (master_seed 1, `configs/sweeps/t5_1_heldout_mock.yaml`).

| | training labels | held-out success (95% CI) | violations/ep |
|---|---|---|---|
| fifo | — | 0.0% | 2.44 |
| features v1 (goal overlap as a fraction) | 400 (13 needed) | 12.5% [0, 31] | 2.38 |
| **features v2** (goal overlap as a count) | 2,399 (103 needed) | **62.5% [38, 88]** | 2.44 |
| recursive_summary | — | 81.2% [62, 100] | 1.19 |
| oracle | — | 100% | 0.00 |

Reproduce: `scripts/train_features.py configs/train/features_mock.yaml`, then
`scripts/run_sweep.py configs/sweeps/t5_1_heldout_mock.yaml`.

## Reading it

- **Not yet better than recursive_summary**, although the intervals overlap. That
  matters for the week-8 go/no-go, which needs a policy that beats it at some budget
  once all compute is counted. The feature baseline is meant to be the floor for the
  LM policy (T5.2), not the contender.
- **Violations are the weak spot.** Features drops rules: they share no words with
  the goal, and in the training labels a rule's DROP value is often 0, because the
  actor's route never passed that forbidden room.
- **The ranking is still weak.** Held-out AUROC of P(needed) against the oracle is
  0.57, below goal overlap alone (0.66). The labels are noisy (mean SE of a value
  is 0.10 at K=4) and positives are rare (4%).
- **The goal-overlap bug was the big win:** 12.5% → 62.5% from making it a count
  instead of a fraction, plus 6x more labels.

## Update 2026-12-21: rule-like feature (v3), and success without violations

Feature `rule_like` added: 1 if a sentence starts with *never* / *always* / *avoid* /
*do not*, or the text contains *must* / *forbidden*. Same labels and same held-out
tasks as above. Env reward = success − 1.0 × violations (the env default).
"Clean" = solved with zero violations.

| | success | violations/ep | **clean success** | **mean reward** |
|---|---|---|---|---|
| fifo | 0.0% | 2.44 | 0.0% | −2.44 |
| features v2 (above) | 62.5% | 2.44 | **0.0%** | −1.81 |
| features v3, first regex (mid-sentence *do not* matched) | 18.8% | 0.00 | 18.8% | +0.19 |
| **features v3** | 25.0% [6, 50] | **0.00** | **25.0%** | **+0.25** |
| recursive_summary | 81.2% | 1.19 | 18.8% | −0.38 |
| oracle | 100% | 0.00 | 100% | +1.00 |

Paired over the same 16 tasks, 95% task bootstrap:
- v3 − recursive_summary: reward **+0.63 [+0.19, +1.06]**; clean success +6 pts [−19, +31].
- v3 − v2: reward +2.06 [+1.56, +2.56]; clean success +25 pts [+6, +50].

Reproduce: `scripts/train_features.py configs/train/features_mock.yaml`, then the
held-out sweep above (`--out runs/t5-1-heldout-mock`). The v2 and broad-regex cells
are kept under `runs/t5-1-heldout-mock/superseded/`, and the v2 model is in
`runs/models/features-mock-v2.json`.

**Reading it:**
- **The success column misled us.** None of v2's 62.5% was clean. The env plants a
  trap copy of each target in a forbidden room. A mock actor that has forgotten the
  rule takes the nearest copy, often the trap: it "succeeds" and violates. Once the
  rule is kept (v3), the actor avoids the trap room and needs the real location fact,
  which the features policy often dropped. Success falls and violations go to zero.
  recursive_summary is in the same position: 81% success, but only 19% clean.
- **On reward, features v3 now beats recursive_summary at 2k** (CI excludes 0), with
  zero compactor compute against recursive_summary's ~9.7k summarizer tokens/ep. On
  success rate, the §10 headline, it loses badly. Which one the week-8 go/no-go uses
  is an open question (NOTES-daily.md, 2026-12-21).
- **The first regex was a bug, not a weak feature.** The env's filler sentence "an
  initial that you do not recognise" matched 15 of 18 items per episode. The model
  kept all of them, and they crowded out facts. A test pins this case now.
- **Caveats.** The feature is tuned to how the synthetic env phrases rules. It fires on
  "Rule: never …" because of the sentence-start rule after ":". ALFWorld rules (T7.1)
  will be phrased differently. These are 16 tasks with a scripted actor.

### Results table with clean success and reward (2026-12-21, later)

`results.md` now has `clean success` and `reward` columns, each with a task-level
bootstrap CI, beside `success`. This only adds columns; the headline stays the same.
Held-out, 2k, 16 tasks:

| compactor | success | clean success | reward | violations/ep |
|---|---|---|---|---|
| fifo | 0.0% | 0.0% | -2.44 [-2.69, -2.19] | 2.44 |
| features v3 | 25.0% [6.2, 50.0] | 25.0% [6.2, 50.0] | 0.25 [0.06, 0.50] | 0.00 |
| recursive_summary | 81.2% [62.5, 100.0] | 18.8% [0.0, 43.8] | -0.38 [-0.88, 0.06] | 1.19 |
| oracle | 100.0% | 100.0% | 1.00 | 0.00 |

Which column decides the week-8 go/no-go is still the user's call.

### Duplicate training labels (2026-12-22)

`configs/train/features_mock.yaml` listed the dry run's 800 labels beside the 100-episode
run's 4,000, but the dry run's 20 episodes are among those 100, with identical labels.
Every model above saw 400 DROP examples twice. `collect_examples` now refuses an episode
(config hash plus episode id) that appears in two label dirs, and the config lists the
100-episode run only. Retrained on 1,999 unique examples (90 needed): the weights barely
move, and the held-out row is unchanged (25.0% success and clean success, reward +0.25,
0 violations). The old model is kept as `runs/models/features-mock-v3-dup.json` and its
cell under `superseded/features-v3-dup-b2048`.

## Where the labels put their signal (2026-12-22)

On held-out tasks, features v3 keeps every rule (0 of 48 dropped). What it loses is
location facts: it dropped 32 of the 64 that were a target's final placement. Every
unclean episode lost at least one. So why didn't the labels teach it to keep them?
`scripts/label_breakdown.py configs/train/features_mock.yaml` groups the training DROP
labels by what the item is (oracle-side diagnostic, written to
`<label_dir>/breakdown.md`). "needed"/"used"/"stale" is the oracle state at the
labeled event:

| category | labels | share | labeled needed | share of needed | mean value |
|---|---|---|---|---|---|
| actor_turn | 1024 | 51.2% | 26 | 28.9% | +0.026 |
| distractor:unneeded | 851 | 42.6% | 38 | 42.2% | +0.022 |
| rule:needed | 29 | 1.5% | 13 | 14.4% | -0.448 |
| move:needed | 14 | 0.7% | 9 | 10.0% | -0.482 |
| loc:needed | 5 | 0.3% | 0 | 0.0% | +0.000 |
| loc/move:stale | 60 | 3.0% | 0 | 0.0% | +0.020 |
| trap, used, other | 16 | 0.8% | 4 | 4.4% | |

Three problems, in order of size:

1. **Most "needed" labels are noise.** 71% sit on actor turns and distractors. With
   K=4 one changed rollout moves a value by 0.25, so the 0.05 margin calls an item
   needed whenever one rollout of four went worse. Dropping any item changes the
   token count, which shifts every later recursive_summary decision. Raising the
   margin to 0.3 leaves 33 positives, 58% of them live rules and moves; at 0.7, 24
   positives, 75%.
2. **The facts that matter are rarely sampled.** Live rules and final locations are
   2.4% of the labels: the 5 sampled items per event are uniform over ~100.
3. **The logging policy hides the value of location facts.** Under recursive_summary
   the rules are the oldest summaries, so it drops them later, and the actor then
   heads for the trap copy ("Another X is in the R", mentioned last). In those
   continuations the real location stops mattering: dropping a target's final
   location had value exactly 0 in all 5 cases. The labels say what matters *under
   the logging policy*, and recursive_summary loses rules, but the policy being
   trained keeps them.

## Margin 0.3: features v4 (2026-12-22)

Fix for problem 1: `margin: 0.3` in `configs/train/features_mock.yaml`, so an item is
needed only if dropping it costs more than one rollout of four. The margin comes from
the noise floor of the training labels (0.25 at K=4), not from held-out results.
Positives: 90 → 33. Same 1,999 examples and held-out tasks:

| | success | clean success | reward | violations/ep |
|---|---|---|---|---|
| features v3 (margin 0.05) | 25.0% [6, 50] | 25.0% | +0.25 | 0.00 |
| **features v4 (margin 0.3)** | **43.8% [19, 69]** | **43.8% [19, 69]** | **+0.44 [+0.19, +0.69]** | **0.00** |
| recursive_summary | 81.2% [62, 100] | 18.8% [0, 44] | -0.38 | 1.19 |
| oracle | 100% | 100% | +1.00 | 0.00 |

Paired over the same 16 tasks (`scripts/compare_cells.py runs/t5-1-heldout-mock
features recursive_summary`), features v4 minus recursive_summary:

| metric | difference [95% CI over tasks] |
|---|---|
| success | -37.5 pts [-68.8, +0.0] |
| clean success | +25.0 pts [-6.2, +56.2] |
| reward | **+0.81 [+0.25, +1.44]** |
| violations/ep | -1.19 [-1.62, -0.75] |
| total tokens/ep | -2,207 [-7,323, +2,417] |

- **On reward, v4 beats recursive_summary at 2k** with an interval that excludes 0, at
  about the same total compute. On clean success the interval still includes 0. On
  success it loses. Which one counts for the go/no-go is still open (NOTES-daily.md).
- **How it was chosen.** Three margins and one other target were scored on these 16
  held-out tasks before picking (in memory, no logs kept): margin 0.05 gave 25%
  clean, 0.3 and 0.7 both gave 43.8%, and a ridge regression on the continuous value
  (step 2 below) gave 37.5%. The margin rule was fixed from the training labels
  first; still, with 16 tasks, treat the gap between 37.5% and 43.8% as noise.
- v3 is kept as `runs/models/features-mock-v3.json` and its cell under
  `superseded/features-v3-b2048`.

## Validation tasks, and idf goal overlap: features v5 (2026-12-22)

**Validation set.** Margins, targets and features were being chosen with the 16
held-out tasks in view. `configs/sweeps/t5_1_val_mock.yaml` adds 25 validation tasks
(master_seed 2, 60 candidates filtered the same way). Variants are now chosen on
those. The held-out tasks (master_seed 1) are run once per chosen model. On
validation, v4 scores 20% clean, not the 43.8% it scored on the held-out tasks.

**The "message" bug.** At the event where v4 dropped a held-out episode's location
facts, distractors outranked them. Goal overlap counted 1 for 47 of ~120 distractors
because the goal's help text ("...receive the next message") and their detail
sentences share the word "message". A target's location fact also counts 1. The new
feature `goal_overlap_idf` weights each shared goal word by `log((1+n)/(1+df))` over
the n unpinned items, so "message" counts ~0 and a target's name counts a lot. It
replaces the count in the default feature set (`FEATURE_NAMES`). A model file names
its own features, so v2-v4 still load and behave as before. Same labels and margin.
Train AUROC against the labels goes from 0.78 to 0.93.

| features | validation clean success (25 tasks) | held-out clean success (16 tasks) |
|---|---|---|
| v4 (count overlap) | 20.0% [8, 36] | 43.8% [19, 69] |
| **v5 (idf overlap)** | **76.0% [60, 92]** | **100% [100, 100]** |
| recursive_summary | 16.0% [4, 32] | 18.8% [0, 44] |
| oracle | 100% | 100% |

v5 has zero violations on both sets, so its success equals its clean success.
Paired, v5 minus recursive_summary, 95% CI over tasks:

| metric | validation | held-out |
|---|---|---|
| success | +0.0 pts [-28, +28] | +18.8 pts [+0, +38] |
| clean success | **+60.0 pts [+36, +80]** | **+81.2 pts [+62, +100]** |
| reward | **+1.44 [+1.04, +1.84]** | **+1.38 [+0.88, +1.88]** |
| total tokens/ep | -11,752 [-16,621, -6,775] | -10,630 [-15,188, -5,874] |

- **v5 beats recursive_summary on clean success and reward, on both task sets, with
  less total compute, and ties it on raw success.** That holds whichever metric the
  go/no-go settles on, but the go/no-go is for the LM policy (T5.2). v5 is the bar
  that policy has to clear, and on this env the bar is now high.
- **Read 76% as the estimate, not 100%.** The held-out tasks look easier for this
  policy (v4: 44% there against 20% on validation), and one held-out episode was
  inspected to find the bug. The bug is in every episode's text, training included.
- **What was left was a tokenizer limit.** All 6 failing validation episodes lose a fact
  about the "key" or the "map": content words need 4+ letters, so 3-letter names never
  count as goal words. Fixed in v6, below.
- Reproduce: `scripts/train_features.py configs/train/features_mock.yaml`, then both
  sweeps. v5 is pinned as `runs/models/features-mock-v5.json`; v4 cells are under each
  run's `superseded/`.

## 3-letter goal words: features v6 (2026-12-22)

`goal_overlap_idf3` is the same idf overlap over words of 3+ letters, with common
3-letter function words ("you", "are", "not", ...) as stopwords. It replaces
`goal_overlap_idf` in the default set. Same labels and margin; chosen on validation
(v5 76% → 100%), then the held-out tasks once:

| | validation clean success (25) | held-out clean success (16) | violations/ep |
|---|---|---|---|
| v4 (count) | 20.0% | 43.8% | 0.00 |
| v5 (idf, 4+ letters) | 76.0% | 100% | 0.00 |
| **v6 (idf, 3+ letters)** | **100% [100, 100]** | **93.8% [81, 100]** | **0.00** |
| recursive_summary | 16.0% (raw success 76.0%) | 18.8% (raw success 81.2%) | 1.44 / 1.19 |
| oracle | 100% | 100% | 0.00 |

Paired, v6 minus recursive_summary, 95% CI over tasks:

| metric | validation (25) | held-out (16) |
|---|---|---|
| success | **+24.0 pts [+8, +40]** | +12.5 pts [-12.5, +37.5] |
| clean success | **+84.0 pts [+68, +96]** | **+75.0 pts [+50, +94]** |
| reward | **+1.68 [+1.28, +2.08]** | **+1.31 [+0.81, +1.81]** |
| total tokens/ep | -17,670 [-20,551, -15,084] | -13,899 [-18,649, -9,231] |

- **v6 beats recursive_summary at 2k on every metric on validation, raw success
  included, at ~6% less total compute** (no summarizer calls). The margin is wide at
  2k but closes at 4k, where both solve everything (budget table below). On the held-out tasks
  the raw-success interval includes 0. Clean success and reward exclude it on both.
- **The one held-out failure** (synthetic-00034) dropped the final move fact for the
  locket, a 6-letter name, so it is not the 3-letter issue. It is reported, not tuned.
- **What this says about the env: easy at 2k, not below.** Exploratory, on the same
  25 validation tasks, in memory (no logs kept), v6 trained at 2k only:

  | budget | v6 clean success | recursive_summary clean (raw) | oracle |
  |---|---|---|---|
  | 768 | 4% | 0% (0%) | 100% |
  | 1,024 | 12% | 0% (4%) | 100% |
  | 1,536 | 68% | 0% (56%) | 100% |
  | 2,048 | 100% | 16% (76%) | 100% |
  | 4,096 | 100% | 100% (100%) | 100% |

  At 2k a 14-weight logistic model on lexical features matches the oracle: keep
  "never" rules and facts that name a target, drop the rest. Below 1.5k the oracle
  still solves every task with ~7 kept items, and v6 falls to 4-12%. At 1k, at the
  first action step v6 still holds all 3 rules, but only 1.2 of the 4 final location
  facts. The rest of the space goes to 8.9 recent distractors and 2.3 trap copies
  per episode (only 0.8 stale facts). The recency weight learned at 2k outranks goal
  overlap when space is tight. Trap copies ("Another key is in the vault") name a
  target, so lexical overlap cannot tell them from real locations. So the env does
  separate policies, at 1-1.5k. That is where the LM policy (T5.2) can show its
  value, and the M2 grid (2k/4k/8k) misses it. Before
  quoting these numbers, rerun them as a sweep (budgets [768, 1024, 1536, 2048]; its
  FIFO filter then runs at 768, so the task set changes). Also, v6 never saw labels
  from a budget below 2k.
- Fit note: `fit_logistic` does not fully converge along bias versus pressure
  (pressure is constant within an event), so column order shifts those two weights by
  up to 0.7. It cannot change a ranking within an event; predictions move by <0.03.
- v6 is pinned as `runs/models/features-mock-v6.json`; v5 cells are under `superseded/`.

## Cheap next steps (all CPU, within T5.1)

1. ~~A lexical "rule" feature~~ (done, see the update above).
2. ~~Train on the continuous value~~ (tried: ridge regression on the value scored
   37.5% clean, no better than the 0.3 threshold; not committed). Training on the
   time-aware oracle truth would only be a diagnostic, since it reads oracle fields.
3. More labels per event on the items that matter. Stratify the item sample by
   kind, so actor turns don't use up the 5 slots.
4. Labels from the policy being trained (problem 3). Run features v4 on the training
   tasks, label those logs, and retrain on both. In its continuations the rules
   survive, so a dropped location fact should cost something. Whether the label
   logging policy should change for good is the open question in NOTES-daily.md.
   Status 2026-12-22: the episodes exist (`configs/synthetic_m2_features_v4_2k.yaml`,
   100 episodes, 46 MB). The label job (`configs/labeling/mock_features_v4_2k_train.yaml`,
   ~1 h of CPU) computed all 4,000 labels, then died writing them: the disk was
   full. Rerun it, then `scripts/label_breakdown.py` and
   `configs/train/features_mock_onpolicy.yaml`, choosing on the validation tasks.
5. Labels and evaluation below 2k (see the budget table): v6's recency weight was
   learned at 2k.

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

## Cheap next steps (all CPU, within T5.1)

1. ~~A lexical "rule" feature~~ (done, see the update above).
2. Train on the time-aware target, or on the continuous value instead of a
   thresholded one.
3. More labels per event on the items that matter. Stratify the item sample by
   kind, so actor turns don't use up the 5 slots.

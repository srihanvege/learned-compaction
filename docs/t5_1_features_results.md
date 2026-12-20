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

## Cheap next steps (all CPU, within T5.1)

1. A lexical "rule" feature (imperatives such as *never* / *must* / *do not*). This
   is a hand feature, which the baseline allows, and should cut violations.
2. Train on the time-aware target, or on the continuous value instead of a
   thresholded one.
3. More labels per event on the items that matter. Stratify the item sample by
   kind, so actor turns don't use up the 5 slots.

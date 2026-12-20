# T4.3: counterfactual labels vs the oracle (CPU dry run)

2026-12-20. Mock actor, logs from the M2 mock sweep at budget 2048 (20 filtered
tasks, `runs/m2-mock-dryrun`). Plan: K=4 continuations, 2 alternatives, ≤5 items,
4 events per episode, so 800 labels and 3,520 rollouts per job. Reproduce with
`scripts/label.py configs/labeling/mock_<policy>_2k.yaml`.

AUROC of `-value(i, DROP)` against `oracle.needed_later`, for items that have an
oracle label (briefing facts and rules):

| logging policy | n DROP labels (pos) | counterfactual AUROC, λ=0 / 0.1 / 0.5 | time-aware truth, λ=0 / 0.1 / 0.5 | hindsight AUROC | mean SE of value | rollout tokens |
|---|---|---|---|---|---|---|
| fifo | 188 (12) | 0.48 / 0.53 / 0.53 | 0.48 / 0.53 / 0.53 | 0.50 | 0.39 | 492M |
| recursive_summary | 205 (12) | **0.76 / 0.86 / 0.86** | 0.74 / 0.84 / 0.84 | 0.50 | 0.10 | 442M |
| oracle (diagnostic) | 19 (19) | undefined (one class) | 0.69 / 1.00 / 1.00 | 0.50 | 0.04 | 295M |

The time-aware truth counts an item as needed only if its `needed_at_step` is at
or after the labeled event, since an item already used before the fork can't be
needed by the continuation. Both truths are reported in `agreement.json`.

## What it means

- **The machinery works when the logging policy keeps what matters.** Under
  recursive_summary, counterfactual DROP values rank needed items well above
  unneeded ones. Hindsight sits at 0.5 because these policies never call `recall`,
  and the mock actor can't anyway. Hindsight carries no signal here.
- **FIFO is a useless logging policy for labels.** Two effects:
  - Floor: these tasks were filtered so that FIFO fails, and the mean unmodified
    reward is −2.2. Dropping one more item can't make it measurably worse.
  - Washout: FIFO evicts the item a few steps later in every continuation anyway.
  Only 1 of 12 needed items got a nonzero value.
- **The oracle is a loose upper bound on "needed".** Under the oracle policy, 7 of
  the 19 needed items have clearly negative DROP values (−0.25 to −1.0, including
  dropped rules that led to violations). The other 12 are 0, because:
  - the actor's route never passed the forbidden room, so the rule didn't matter
    in that episode;
  - the actor re-found a forgotten room within its slack;
  - the item had already been used (its needed-at step was before the fork). The
    time-aware truth fixes this case: under it, the oracle diagnostic scores 1.00
    with a token penalty.
  Counterfactual values measure causal necessity for *this* actor, so AUROC against
  the static oracle flag can't reach 1 even for perfect labels.
- **The token penalty helps.** With λ ≥ 0.1, the extra tokens of keeping an unneeded
  item give it a slightly positive DROP value, which separates it from needed items
  whose value is 0 by chance. AUROC rises from 0.76 to 0.86.
- **Cost:** about 25M rollout tokens per labeled episode at 2k with the mock, in
  line with the M2 estimate (16–29M).

## Decisions this raises (yours)

1. **Logging policy for training labels.** Not FIFO. Recursive_summary works; a mix
   with ε-random decisions would also cover actions recursive_summary never takes
   (it never archives). I'd use recursive_summary plus ε=0.1 random flips.
2. Earlier open questions still stand (NOTES-daily.md): the failure half of hindsight
   labels, and the units for λ₂. The code currently uses compactor tokens / B.

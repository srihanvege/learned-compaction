# M2 runbook and labeling cost estimate

Status, 2026-12-16: the pipeline is built and dry-run on CPU with the mock actor.
The GPU sweep has **not** been run yet; every number below comes from the mock and
is a stand-in until it has.

## Running the M2 sweep (GPU)

```bash
uv pip install vllm                     # on the GPU machine; not in the lockfile
uv run python scripts/run_sweep.py configs/sweeps/m2_synthetic_qwen3.yaml
uv run python scripts/make_figures.py   # results.md, cost.md, plots/pareto.png
```

What `run_sweep` does (config: `configs/sweeps/m2_synthetic_qwen3.yaml`):

1. **Filter** (§9.3): 600 candidate tasks, 3 full-context runs each at 16k, and 3
   FIFO runs at 2k. Keeps tasks solved in at least 2 of 3 full runs that FIFO never
   solves. `filter/report.json` holds the counts and the kept indices.
2. **Cells**: the first 200 kept tasks × 3 runs for each of full, fifo, oracle,
   recursive_summary, memgpt_paging and prompted, at budgets 2k, 4k and 8k.

It is resumable: rerun the same command with `--out <run dir>` and finished stages
are read back. Qwen3-8B loads once; the 0.6B compactor loads only for `prompted`.

## Env scale

136 briefing messages, each a fact followed by 4 descriptive sentences (about 60
tokens), 4 targets, 6 moves, 3 rules, 12 rooms. Horizon is the canonical solution
plus 8 steps. With the mock actor a full episode peaks around 8k tokens; with
ReAct turns from a real actor, expect about 12–13k.

## CPU dry run (`configs/sweeps/m2_synthetic_mock.yaml`)

The filter kept 26 of 60 tasks (34 were solved by FIFO). With the original
180-step horizon it kept 8 of 60, because spare steps let the mock search every
room. That is why the horizon was tightened.

Success on 20 kept tasks, with 95% task-bootstrap CIs:

| compactor | 2k | 4k | 8k |
|---|---|---|---|
| fifo | 0% | 65% [45, 85] | 100% |
| recursive_summary | 80% [60, 95] | 100% | 100% |
| memgpt_paging | 15% [0, 30] | 35% [15, 55] | 100% |
| oracle | 100% | 100% | 100% |

`full` equals `fifo` under budget: its fallback drops the oldest items.
memgpt_paging is low because the mock actor never calls `recall`; a real actor
will. The mock is scripted, so this table only shows that the pipeline
discriminates between policies, not how real actors behave.

## Counterfactual labeling cost (§12 defaults)

Plan: K=4 continuations, 2 alternative actions, at most 5 items per event. So
each labeled event costs 4 × (1 + 5 × 2) = 44 rollouts, and each rollout re-runs
the episode from the fork step to the end. `eval/cost.py` prices a rollout as the
logged cost of that remainder.

From the mock dry run at 2k, for 2,000 training episodes:

| events labeled per episode | rollouts | actor+other tokens |
|---|---|---|
| all (fifo fires ~105×/episode) | 9.3M | ~1.3T |
| 4 | 352k | ~30–80B |
| 2 | 176k | ~20–45B |

Labeling every event is out of reach, so the sweep config caps it at
`labeling.events_per_episode: 4`. Most rollout tokens are prefill of contexts
near the budget; vLLM prefix caching across the K rollouts of one fork will
absorb part of that, and that saving is not modeled.

**GPU-hours = these tokens ÷ the throughput you measure.** The GPU sweep's `s/ep`
column in `cost.md` gives the real number: label GPU-hours there are computed
from measured episode time, sequentially, with no batching.

## Decisions for you after the GPU sweep

1. **Does the labeling budget fit?** Compare `cost.md`'s label GPU-hours against
   what you can afford (set `labeling.gpu_hours_budget` to print it alongside).
2. **If it does not**, the levers, roughly in order of how much they cut:
   - fewer events per episode (4 → 2 halves the cost);
   - fewer training episodes (`labeling.n_episodes`);
   - a shorter env for labeling (the briefing is most of each rollout);
   - smaller K for the unmodified baseline, or 1 alternative instead of 2.
3. **Does the filter keep enough tasks** with the real actor? If fewer than 200
   survive out of 600, raise `n_candidates` or relax `max_fifo_success_rate`.

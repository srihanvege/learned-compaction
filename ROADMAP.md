# Roadmap

Each **task** is sized for one coding-agent session. Give the agent one task at a time,
with this file and ARCHITECTURE.md in context. A task is done only when its
acceptance criteria pass. "Looks right" doesn't count.

Assumed: ~14 weeks, solo, 1× 24–48 GB GPU. Adjust the week numbers to your situation.

## Status (2026-12-28)

| Milestone | Status | What is left |
|---|---|---|
| M0 Scaffold | Mostly done | `docs/related_work.md` is not written |
| M1 Synthetic env and loop | Done | — |
| M2 Real models and baselines | Code done, scripted-actor dry run done | The 200-task GPU sweep has not run, and its configs still name Qwen3-8B, not Qwen3.5-9B |
| M3 Evaluation harness | Done | — |
| M4 Credit assignment | Done on the scripted actor | Hindsight labels cover recalls only, not failures (§8.2) |
| M5 Supervised compactor | T5.1 done on the scripted actor (`docs/t5_1_features_results.md`) | T5.2 and the go/no-go |
| M6–M8 | Not started | — |

**Running now:** a first real-model pilot, Qwen3.5-9B (4-bit, local) on the 16 T5.1
held-out tasks at 2k. It is a small check and does not replace the M2 sweep.

**Next, in order:**
1. Finish the pilot and write up what it shows.
2. Harder tests on CPU: rerun budgets 768–2,048 as a logged sweep, and vary how the
   rules are worded.
3. Run the M2 sweep with Qwen3.5-9B and the real summarizer.
4. T5.2, then the go/no-go.

---

## M0 — Scaffold (week 1)

**T0.1 Project setup.** `pyproject.toml` (Python 3.11, uv), ruff, pytest, `src/lcomp`
package, empty module tree from ARCHITECTURE §4, GitHub Actions running lint + tests.
- Accept: `uv run pytest` and `uv run ruff check` pass on an empty test.

**T0.2 Core types.** Implement `core/types.py` per §5, with JSON (de)serialization
for `EpisodeLog`.
- Accept: round-trip test (`EpisodeLog -> JSON -> EpisodeLog` is equal); schema_version
  mismatch raises.

**T0.3 Config, tokens, ledger.** Pydantic config models with YAML loading and
`config_hash`; `tokens.py` wrapping one HF tokenizer; `ledger.py`.
- Accept: identical configs hash identically; reordered YAML keys hash identically.

**Reading (in parallel):** MEM1, MemexRL, AgeMem, CompactionRL, CompAct-Bench,
"Benchmarks Are Surprisingly Compaction-Friendly". Write `docs/related_work.md`:
one paragraph each plus "how this project differs."

## M1 — Synthetic env and the loop on CPU (weeks 2–3)

**T1.1 Synthetic generator.** Per §9.1: world, facts, updates, constraints,
distractors, `OracleInfo` on every observation, `outcome()` with violations.
- Accept: same seed gives identical episode; oracle marks every fact needed by the
  solution; property tests over 1,000 random configs.

**T1.2 Mock actor.** A scripted solver that reads *only the rendered context*. If a
needed fact or constraint is missing, it guesses or violates the constraint.
- Accept: solves 100% with full context; success falls predictably when the oracle-needed
  items are removed.

**T1.3 ContextManager + fallback.** Per §7.1–7.2. Stub summarizer (truncate) and
archive (dict) for now.
- Accept: `apply()` is pure (same inputs, same output); forced decisions logged separately.

**T1.4 Episode runner + heuristic compactors.** `runner/episode.py`, `full`, `fifo`,
`oracle`. Writes `EpisodeLog`.
- Accept: end-to-end test with mock actor; `oracle ≥ fifo` success at tight budget.

**T1.5 Replay.** `runner/replay.py` rebuilds the exact ContextManager state at any
compaction event from a log.
- Accept: replayed state equals live state at every event, across 200 episodes.

## M2 — Real models and full baselines (weeks 3–4)

**T2.1 vLLM actor.** ReAct-style prompt, action parsing, `recall` tool, seeded sampling.
**T2.2 Real summarizer + BM25 archive** with content-hash cache.
**T2.3 Remaining baselines:** `recursive_summary`, `memgpt_paging`, `prompted`.
**T2.4 Task filter** (§9.3) and **cost test:** measure time and tokens per episode
for each baseline, then estimate the counterfactual labeling cost using the §12 defaults.
- Accept (M2): a results table for all baselines on 200 filtered synthetic tasks
  at budgets {2k, 4k, 8k}, plus a written cost estimate. **Decide here whether the
  labeling budget fits your GPU time.**

## M3 — Evaluation harness (week 5)

**T3.1 Metrics** per ARCHITECTURE §10, all computed from logs only.
**T3.2 Pareto sweep + plots** with bootstrap CIs.
- Accept: one command regenerates every figure from `runs/`.

## M4 — Credit assignment (weeks 5–7)

**T4.1 Hindsight labels** from logs.
**T4.2 Branching:** fork at event k, flip decisions, K continuations each for modified
and unmodified, with a cost guard that refuses jobs over a configured budget.
**T4.3 Counterfactual labels + oracle validation.**
- Accept: AUROC of counterfactual DROP-values against `oracle.needed_later` is reported,
  alongside the same number for hindsight labels.

## M5 — Supervised compactor (weeks 7–8)

**T5.1 Feature baseline** (`features.py`) trained on counterfactual labels.
**T5.2 LM-encoder policy** (`learned.py`) with embedding cache, trained by SFT.

### ⛔ Go/no-go (end of week 8)
The SFT policy must beat `recursive_summary` on the synthetic env at ≥1 budget,
with total compute counted. If it doesn't, stop and diagnose (labels? features?
task difficulty?) before any RL.

## M6 — RL fine-tuning (weeks 9–10)

**T6.1 Group-relative policy gradient** (`training/pg.py`), initialized from SFT.
**T6.2 Credit ablation:** outcome-only RL vs. hindsight SFT vs. counterfactual SFT vs.
counterfactual SFT + RL. Plot sample efficiency and final Pareto curves.

## M7 — ALFWorld (weeks 11–12)

**T7.1 Adapter** with replay determinism test and planted constraints.
**T7.2 Run all baselines + best policies**, filtered tasks.

## M8 — Transfer and write-up (weeks 13–14)

**T8.1 Transfer:** evaluate policies trained with actor A on actors B and C (one of them
a different model family; optionally an API model).
**T8.2 Constraint study:** violation rates by constraint type and delay.
**T8.3 Write-up + repo cleanup:** README with reproduction commands, figures, honest
limitations, and negative results kept in.

---

## Future ideas (not scheduled)

Not tasks yet: neither has acceptance criteria or a week, and neither has been tested.
Turn one into a task before writing code for it.

**F1. Get the most value from limited tokens.** Two separate changes:
- **Value per token:** when space is tight, rank items by value per token instead of
  value alone (a greedy knapsack rule). Today `features.py` drops the lowest-scoring
  items first, whatever their length. Needs no new replays. It might help below 1.5k
  tokens, where features v6 struggles.
- **Total tokens:** charge the return for total context tokens instead of the average
  per step (§8.3), so extra steps cost more. This should matter little in the synthetic
  env, where the horizon is only 8 steps past the canonical solution, and more with a
  real actor. Needs a change to the §8.3 reward and new label values.

**F2. Shapley–Taylor interactions between items.** Counterfactual labels change one item
at a time, so two items that carry the same fact can both look worthless. The
Shapley–Taylor interaction index also scores pairs: negative means they overlap,
positive means they need each other. Exact scores need every subset of items, so sample
a few important pairs per event and run a cost estimate first (§8.2).

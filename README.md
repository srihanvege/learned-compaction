# learned-compaction

Learned context compaction for frozen agents. See `ARCHITECTURE.md` for the design and
`ROADMAP.md` for milestones.

```bash
uv sync
uv run ruff check && uv run pytest
```

## Running experiments

Every experiment runs from a config file (`configs/`). On CPU, with the scripted
mock actor:

```bash
# single experiment: N episodes -> runs/<date>-<name>/logs/episodes.jsonl
uv run python scripts/run_episodes.py configs/synthetic_oracle.yaml --episodes 50

# a sweep: task filter, then every (compactor, budget) cell on the kept tasks
uv run python scripts/run_sweep.py configs/sweeps/m2_synthetic_mock.yaml

# every table and figure under runs/, from logs only
uv run python scripts/make_figures.py
```

Each sweep run gets `results.md` (success with 95% task-bootstrap CIs, context,
compute, fallback), `cost.md` (per-episode cost and the counterfactual labeling
estimate) and `plots/pareto.png`.

GPU runs (Qwen3-8B via vLLM) need `uv pip install vllm` on the GPU machine. See
`docs/m2_runbook.md` for the M2 sweep and its cost estimate.

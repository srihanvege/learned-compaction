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

### Reproducing the learned compactor (T5.1)

`runs/` is not in git, so rebuild it: training episodes, counterfactual labels, the
model, then the validation sweep. Everything is seeded, so the numbers match
`docs/t5_1_features_results.md` exactly. Budget about 15 minutes with 8 workers and
500 MB of disk. The configs name fixed run directories, hence `--out`.

```bash
uv run python scripts/run_episodes.py configs/synthetic_m2_recursive_summary_2k.yaml \
  --episodes 100 --out runs/2026-12-20-synthetic-m2-recursive-summary-2k
uv run python scripts/label.py configs/labeling/mock_recursive_summary_2k_train.yaml --workers 8
uv run python scripts/train_features.py configs/train/features_mock.yaml
uv run python scripts/run_sweep.py configs/sweeps/t5_1_val_mock.yaml --out runs/t5-1-val-mock
uv run python scripts/make_figures.py runs/t5-1-val-mock
```

For a small real-model check on a laptop or a 6-8 GB GPU (Windows, macOS or Linux), see
`docs/qwen_pilot.md`.

GPU runs (Qwen3-8B via vLLM) need `uv pip install vllm` on the GPU machine. See
`docs/m2_runbook.md` for the M2 sweep and its cost estimate.

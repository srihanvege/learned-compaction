# Instructions for coding agents

Read `ARCHITECTURE.md` before writing code. Work on **one ROADMAP task at a time**.

## Stack
- Python 3.11, `uv` for environments, `ruff` for lint/format, `pytest` for tests.
- Type hints everywhere. Dataclasses or pydantic for data, not loose dicts.
- PyTorch for training; vLLM for serving the actor.

## Hard rules
1. **Never change `src/lcomp/core/types.py` or the log schema without asking.** If a
   change is needed, propose it, update ARCHITECTURE.md §5, and bump `schema_version`.
2. **Tests run on CPU with the mock actor.** No test may require a GPU, network, or a
   downloaded model. Put GPU checks in `scripts/`, not `tests/`.
3. **Determinism.** No unseeded randomness. Every RNG is derived from the master seed.
   No iteration over sets or dict orderings that affect output.
4. **All token counts go through `lcomp.core.tokens`.** Never estimate with `len(text)/4`.
5. **All compute is recorded in the ledger**: actor, summarizer, and compactor.
6. **Oracle fields are off-limits** to every compactor except `compactors/oracle.py`.
   Add a test that enforces this.
7. **Experiments run from config files.** No hard-coded hyperparameters in scripts.
8. Downstream code (credit, training, eval) **reads logs** and doesn't re-run envs,
   except `credit/branching.py`.

## Workflow per task
1. Restate the task and its acceptance criteria from ROADMAP.md.
2. Write or extend tests first for the acceptance criteria.
3. Implement the smallest thing that passes.
4. Run `uv run ruff check --fix && uv run pytest`.
5. Summarize what changed, what you did not do, and any concerns.

## Don't
- Don't add frameworks (Hydra, Lightning, LangChain) without asking.
- Don't silence failing tests or loosen acceptance criteria to make them pass.
- Don't build ahead of the current milestone.

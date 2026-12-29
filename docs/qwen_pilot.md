# Qwen3.5-9B pilot on a small machine

A first check of the compactors with a real model as the actor: Qwen3.5-9B, 4-bit, served
by Ollama, on the 16 T5.1 held-out games at a 2,048-token budget. Too small to replace the
M2 sweep. Config: `configs/pilots/qwen3_5_9b_2k.yaml`.

## Setup on Windows (PowerShell)

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
winget install --id Ollama.Ollama -e      # 0.30 or newer: qwen3.5 needs it
# open a new PowerShell window so the three commands are found
git clone https://github.com/srihanvege/learned-compaction.git
cd learned-compaction
uv sync
uv run pytest
ollama pull qwen3.5:9b                    # 6.6 GB download
```

On macOS or Linux, install the same three tools; every other command is identical.

## Run

```powershell
uv run python scripts/run_ollama_pilot.py configs/pilots/qwen3_5_9b_2k.yaml
uv run python scripts/run_ollama_pilot.py configs/pilots/qwen3_5_9b_2k.yaml --scores
```

The first command plays 96 games (16 games x 6 settings): `features`, `features_keepmoves`
and `recursive_summary` first, then full context, then `oracle` and `fifo`.
`features_keepmoves` is `features` that may never delete the model's own moves. Each game is
saved when it finishes. Stop with Ctrl+C and rerun the same command to resume. The second
command prints the table so far, from another window if you like.

It starts a private Ollama server on port 11500, so your normal Ollama is left alone. To see
how much of the model fits on the GPU while it runs:

```powershell
$env:OLLAMA_HOST = "127.0.0.1:11500"; ollama ps
```

The model took 5.5-6.1 GB on the Mac pilot, so on a 6 GB GPU Ollama may put part of it on
the CPU. That is slower but plays the same model. Keep the machine plugged in and the lid
open; closing a laptop lid still puts it to sleep.

## Reading the results

- **Seeds.** `run: 1` in the config samples the model with different seeds from the Mac
  pilot (run 0) on the same games. Compare the two runs; don't pool games from a half
  finished run with a finished one.
- **Same as the scripted runs:** games, regex token counts, the 16-token truncating
  summarizer, and the `features` v6 weights (copied to `configs/pilots/`).
- **Briefing turns are scripted.** The env ignores actions there, so the pilot writes
  `Action: wait` instead of calling the model. What each compactor keeps up to the end of
  the briefing is therefore the same as in the scripted runs, and the model takes no notes.
- **The 16 games were filtered with the scripted actor**, not with Qwen. Read every score
  against Qwen's own full-context score.

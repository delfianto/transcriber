# AGENTS.md

Guidance for AI agents (and humans) contributing to **transcriber**.

## What this project is

A small, composable CLI that turns long media into subtitles:

```
media → ffmpeg (16 kHz mono wav) → faster-whisper or nemo-speech → cue splitting → SRT/JSON
                                                            └→ optional diarization
```

Design goals, in order: **configurable paths**, **swappable models**, **no hidden
magic**, **honest output** (drop hallucinations, never invent dialogue).

## Layout

```
src/transcriber/
├── config.py     # config.toml → frozen dataclass Config (single source of truth)
├── media.py      # ffprobe + cached wav extraction
├── asr.py        # faster-whisper + Nemo-Speech wrapper, CUDA preload, cue splitting
├── diarize.py    # optional pyannote, speaker assignment (lazy imports)
├── postprocess.py# hallucination filter + text cleanup
├── srt.py        # timestamp formatting, wrapping, writer
├── models.py     # Segment / Turn dataclasses, speaker letters
└── cli.py        # argparse: run | asr | diarize | doctor
tests/            # pytest, must run without GPU/network
```

## Setup

```sh
uv sync --all-extras        # core + cuda12 wheels + pyannote
cp config.example.toml config.toml  # adjust project_dir / models_dir
```

`uv sync` is exact: it removes extras you do not pass. Always use `--all-extras`
locally, or both `--extra cuda12 --extra diarize`.

## Quality gates (must pass before commit)

```sh
uv run ruff check .
uv run ruff format --check .
uv run basedpyright          # 0 errors; warnings from untyped libs are tolerated
uv run pytest -q
```

- Ruff config lives in `[tool.ruff]` (pyproject): strict rule set, `line-length = 100`.
- Basedpyright runs in `typeCheckingMode = "strict"`. Unknown-type diagnostics are
  warnings because `faster_whisper` and `pyannote` ship no stubs; **errors are not
  acceptable**.
- Do not silence a check without a narrow reason (`# noqa: CODE` / `# pyright: ignore[...]`).

### CI notes

The GitHub repo is **SHA-256**, which `actions/checkout@v4` cannot fetch. The workflow
therefore initialises a SHA-256 worktree and fetches `$GITHUB_SHA` manually. Keep that
step unless the repository is ever recreated as SHA-1.

## Code conventions

- Every public function is fully annotated; third-party objects at the boundary may be
  `Any` (documented by the ignore).
- Heavy or optional dependencies (`torch`, `pyannote`, `faster_whisper`) are imported
  lazily inside the function that needs them — importing the package must stay cheap.
- All behaviour that depends on machine layout is a `Config` field. **Never hardcode
  paths, model names, device indices or languages.** Add a key to
  `config.example.toml` and a default in `config.py`.
- Errors: raise `MediaError` / `AsrError` / `DiarizationError`; `cli.main` converts them
  to exit code 2 with a concise message.
- Output: SRT + JSON; cues max two lines (`SRT_LINE_WIDTH`), no overlapping cues.
- Do not add network calls to tests. Tests must pass on CPU with no HF token.

## Environment and secrets

- `config.toml` is git-ignored and machine-specific. Never commit it.
- `[diarization] hf_token` may be provided in `config.toml`; otherwise fall
  back to `~/.cache/huggingface/token`.
- Model files live under `models_dir`; caches under `cache_dir`; nothing writable
  inside the repo except `.venv`.

## Adding a backend

1. Define the interface you need (segments, turns) — keep it small.
2. Add lazy import + explicit error if the optional extra is missing.
3. Wire it through `Config` (enable flag, model id/device) and `config.example.toml`.
4. Add a test for parsing/assignment logic; do not test the model itself.

## CLI contract

```
transcriber doctor                  # print resolved config + checks
transcriber run MEDIA [--diarize]   # SRT + JSON (+ .diarized.txt)
transcriber asr MEDIA               # SRT + JSON
transcriber diarize MEDIA           # .turns.json
```

Relative media paths resolve against `project_dir`. `--model`, `--language`,
`--out-dir`, `--suffix` override `config.toml` for one invocation only.

## Commit style

Conventional commits, imperative, scoped when useful:

```
feat: cue splitting for long segments
fix: preload cuBLAS from nvidia wheels
chore: bump basedpyright
```

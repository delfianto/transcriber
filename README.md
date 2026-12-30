# Transcriber

Transcriber turns speech in audio and video files into timed subtitles and a JSON
transcript. It uses FFmpeg to extract audio, faster-whisper or NVIDIA NeMo-Speech.cpp
to recognize speech, and optionally diarization to identify when each speaker talks.

For example, `transcriber run interview.mp4 --language en --diarize --labels`
writes `interview.en.srt`, `interview.en.json`, and `interview.diarized.txt`.
Speaker labels such as `[A]` and `[B]` distinguish voices within the recording.

## Quick start

Install [uv](https://docs.astral.sh/uv/) and make sure `ffmpeg` and `ffprobe`
are on your PATH. The checkout selects Python 3.14.11.

```sh
git clone https://github.com/delfianto/transcriber.git
cd transcriber
uv sync --locked --all-extras
source .venv/bin/activate
cp config.example.toml config.toml
```

Edit `config.toml` before the first run. Set `project_dir` under `[paths]` to
your media directory and `models_dir` to a writable directory for models and
cached audio. The example uses English and CUDA. For an English recording on a
CPU, start with these settings:

```toml
[paths]
project_dir = "/path/to/media"
models_dir = "/path/to/models/transcriber"

[asr]
model = "small"
language = "en"
device = "cpu"
compute_type = "int8"

[diarization]
device = "cpu"
```

```sh
transcriber asr interview.mp4
```

The default ASR language is `en`; set `[asr] language` in `config.toml` or pass
`--language <code>` on the command line to override it per run.

Relative media paths resolve under `project_dir`. A model name such as `small`
or `large-v3` downloads weights on first use. For offline use, set `[asr] model`
to a local CTranslate2 model directory. Both `[asr] model` and `--model` resolve
relative paths under `models_dir`. For example,
`model = "kotoba-whisper-v2.0-faster"` loads
`models_dir/kotoba-whisper-v2.0-faster`. Absolute paths also work.

Each model is self-contained under `models_dir/<name>/`:

```text
<name>/
  <weights>       GGUF/SafeTensors weights and any loader-required
                  config/tokenizer files
  README.md
  LICENSE
  <profile files> model-specific TOML profiles and runtime engine configs
```

Shared audio cache and HF state default to `models_dir/cache` and
`models_dir/hf`. Weights, profiles, README and LICENSE sit directly in the
model folder. Specialized runtimes such as NeMo-Speech are installed
separately (for example via an Arch package).

For a smaller installation, use `uv sync --locked` for transcription alone.
Add `--extra cuda12` for CUDA 12 libraries or `--extra diarize` for speaker
diarization. Include every extra you want to keep each time you run `uv sync`.

## NeMo-Speech speech-LLM backend

Set `backend = "nemo-speech"` under `[asr]` to run an NVIDIA NeMo-Speech.cpp
speech-LLM model (such as Nemotron 3.5 Transcribe) instead of faster-whisper.
Install the NeMo-Speech.cpp runtime separately (for example from an Arch
package that provides `nemo-speech` on `PATH`); `[nemo_speech] binary` names
it on `PATH` or gives its path.

For speech-LLM models, `[asr] model` points at the decoder GGUF file. Its
encoder GGUF must sit in the same directory with the filename embedded in the
decoder or be passed in the engine profile. Optional `[nemo_speech]` settings:

- `config`: NeMo-Speech YAML engine profile, e.g. GPU memory,
  `asr.salm.n_cpu_moe`, batching, and DFlash2. Relative paths resolve under
  `models_dir`.
- `dflash`: optional DFlash2 draft GGUF. DFlash2 needs the batched CUDA path
  with all experts on the GPU, so a 16 GB card should use an engine profile
  with `n_cpu_moe` and `mtp_draft: 0` instead.
- `instruction`: optional instruction prompt sent with the audio. When empty
  and a language is configured, transcriber sends a verbatim instruction
  naming that language (and asking to ignore background music/non-speech) so
  Nemo-Speech stays in the requested language instead of drifting to English
  on noisy or music-heavy stretches.

Example profile:

```toml
[paths]
models_dir = "/path/to/models/transcriber"
project_dir = "/path/to/media"

[asr]
backend = "nemo-speech"
model = "nemotron-3.5-transcribe/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-IQ4_NL.gguf"
language = "en"
device = "cuda"
device_index = 0

[nemo_speech]
binary = "nemo-speech"
config = "nemotron-3.5-transcribe/nemotron-3.5-transcribe-iq4_nl.yaml"
```

The backend calls `nemo-speech transcribe --format json`, so word timestamps come
from the model's CTC alignment and are grouped into subtitle cues by the same
`split_max_chars` / `split_max_duration` settings. Recordings longer than
25 minutes are automatically split into balanced chunks of at most 25 minutes
each (for example, a 30-minute file becomes two 15-minute chunks) and segment
times are shifted back to the full recording timeline. This keeps each request
within a 16 GB profile's context window. With `[asr] vad = true` (the default),
Nemo-Speech uses the Silero VAD bundled with faster-whisper to trim leading and
trailing non-speech before each request, skip silence-only chunks, and constrain
approximate fallback cues to detected speech regions instead of stretching them
across silent/music-only spans. With the `nemo-speech` backend,
`run --diarize` uses the speech-LLM's native speaker tags instead of
pyannote.audio. `transcriber doctor` also checks the runtime binary and any
configured YAML/DFlash2 files.

## Commands

| Command | Output |
| --- | --- |
| `transcriber asr film.mp4 --language ja` | Japanese subtitles and a timestamped JSON transcript |
| `transcriber run film.mp4 --diarize --labels` | Subtitles with speaker labels, JSON and a speaker-separated text transcript |
| `transcriber run film.mp4 --no-diarize` | Subtitles and JSON with diarization disabled for this run |
| `transcriber diarize film.mp4` | Speaker time ranges in `film.turns.json`, without speech recognition |
| `transcriber doctor` | Configuration, directory, local model and FFmpeg checks |

The local model check in `doctor` expects a directory. A downloadable model
name can work even when that check reports a missing path.

By default, subtitles and transcripts go to `project_dir`. Set `output_dir`
under `[paths]` or pass `--out-dir` to write elsewhere. The suffix defaults to
the language, so `--language en` produces `film.en.srt` and `film.en.json`. Use
`--suffix .draft` to produce `film.draft.srt` and `film.draft.json`.

## Speaker labels

Set `[diarization] model` to a pyannote pipeline you can access. For gated
models, accept the model terms on Hugging Face and provide `[diarization]
hf_token` in `config.toml` or sign in with `hf auth login`.

Set `[diarization] enabled = true` to enable diarization by default for `run`.
The speaker with the greatest time overlap gets assigned to each segment.
Use `--labels` or `[diarization] labels_in_srt = true` to include labels in the
subtitles. Review segments with overlapping voices, music or rapid speaker changes.

## Configuration and caching

See [`config.example.toml`](config.example.toml) for the complete settings. Use
`transcriber --config /path/to/profile.toml run film.mp4` or set
`TRANSCRIBER_CONFIG` to select a different profile. Environment variables in
uppercase (`PROJECT_DIR`, `MODELS_DIR`, `ASR_LANGUAGE`, etc.) still override
`config.toml` values for automation.

- `[paths] hf_home` defaults to `models_dir/hf`. Existing model directories can
  be reused.
- `[paths] cache_dir` defaults to `models_dir/cache`. Transcriber reuses
  extracted 16 kHz mono WAV files when the source path, size and modification
  time match. Pass `--no-cache` to extract the audio again.
- `[input] formats` limits accepted input extensions to common audio and
  video formats (`wav`, `mp3`, `flac`, `m4a`, `aac`, `ogg`, `opus`, `wma`,
  `aiff`, `aif`, `amr`, `mp4`, `mkv`, `mov`, `webm`, `avi`, `m4v`, `mpg`,
  `mpeg`, `ts`, `mts`, `m2ts`, `wmv`, `flv`, `3gp` by default). Entries are
  lowercased, stripped of whitespace and leading dots, required to be
  alphanumeric extensions, deduplicated, and capped at 32 entries. Files with
  other extensions are rejected before `ffprobe`/`ffmpeg` run. Audio-only
  files are accepted; `ffprobe` verifies that the input has an audio stream.
- `[asr] split_max_chars` and `split_max_duration` control long subtitle cues.
  Use `--line-width` to change wrapping and `--merge-gap` to join nearby
  segments.

## Development

Run the following from the activated environment. Tests run on CPU without
network access or media files. See [AGENTS.md](AGENTS.md) for the project layout.

```sh
ruff check .
ruff format --check .
basedpyright
pytest -q
```

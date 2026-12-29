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
cp .env.example .env
```

Edit `.env` before the first run. Set `PROJECT_DIR` to your media directory and
`MODELS_DIR` to a writable directory for models and cached audio. The example
uses English and CUDA. For an English recording on a CPU, start with these settings.

```dotenv
PROJECT_DIR=/path/to/media
MODELS_DIR=/path/to/models/transcriber
ASR_MODEL=small
ASR_LANGUAGE=en
ASR_DEVICE=cpu
ASR_COMPUTE_TYPE=int8
DIARIZATION_DEVICE=cpu
```

```sh
transcriber asr interview.mp4
```

The default ASR language is `en`; set `ASR_LANGUAGE` in `.env` or pass
`--language <code>` on the command line to override it per run.

Relative media paths resolve under `PROJECT_DIR`. A model name such as `small`
or `large-v3` downloads weights on first use. For offline use, set `ASR_MODEL`
to a local CTranslate2 model directory. Both `ASR_MODEL` and `--model` resolve
relative paths under `MODELS_DIR`. For example,
`ASR_MODEL=kotoba-whisper-v2.0-faster` loads
`MODELS_DIR/kotoba-whisper-v2.0-faster`. Absolute paths also work.

Each model is self-contained under `MODELS_DIR/<name>/`:

```text
<name>/
  <weights>       GGUF/SafeTensors weights and any loader-required
                  config/tokenizer files
  README.md
  LICENSE
  <profile files> model-specific env and runtime engine profiles
```

Shared audio cache and HF state stay at `MODELS_DIR/cache` and
`MODELS_DIR/hf`. Weights, profiles, README and LICENSE sit directly in the
model folder. Specialized runtimes such as NeMo-Speech are installed
separately (for example via an Arch package).

For a smaller installation, use `uv sync --locked` for transcription alone.
Add `--extra cuda12` for CUDA 12 libraries or `--extra diarize` for speaker
diarization. Include every extra you want to keep each time you run `uv sync`.

## NeMo-Speech speech-LLM backend

Set `ASR_BACKEND=nemo-speech` to run an NVIDIA NeMo-Speech.cpp speech-LLM model
(such as Nemotron 3.5 Transcribe) instead of faster-whisper. Install the
NeMo-Speech.cpp runtime separately (for example from an Arch package that
provides `nemo-speech` on `PATH`); `NEMO_SPEECH_BIN` names it on `PATH` or
gives its path.

For speech-LLM models, `ASR_MODEL` points at the decoder GGUF file. Its encoder
GGUF must sit in the same directory with the filename embedded in the decoder
or be passed in the engine profile. Optional settings:

- `NEMO_SPEECH_CONFIG`: NeMo-Speech YAML engine profile, e.g. GPU memory,
  `asr.salm.n_cpu_moe`, batching, and DFlash2. Relative paths resolve under
  `MODELS_DIR`.
- `NEMO_SPEECH_DFLASH`: optional DFlash2 draft GGUF. DFlash2 needs the batched
  CUDA path with all experts on the GPU, so a 16 GB card should use an engine
  profile with `n_cpu_moe` and `mtp_draft: 0` instead.
- `NEMO_SPEECH_INSTRUCTION`: optional instruction prompt sent with the audio.

Example profile:

```dotenv
MODELS_DIR=/path/to/models/transcriber
PROJECT_DIR=/path/to/media
ASR_BACKEND=nemo-speech
ASR_MODEL=nemotron-3.5-transcribe/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-IQ4_NL.gguf
ASR_LANGUAGE=en
ASR_DEVICE=cuda
ASR_DEVICE_INDEX=0
NEMO_SPEECH_BIN=nemo-speech
NEMO_SPEECH_CONFIG=nemotron-3.5-transcribe/nemotron-3.5-transcribe-iq4_nl.yaml
NEMO_SPEECH_DFLASH=
NEMO_SPEECH_INSTRUCTION=
```

The backend calls `nemo-speech transcribe --format json`, so word timestamps come
from the model's CTC alignment and are grouped into subtitle cues by the same
`ASR_SPLIT_MAX_CHARS` / `ASR_SPLIT_MAX_DURATION` settings. With the
`nemo-speech` backend, `run --diarize` uses the speech-LLM's native speaker tags
instead of pyannote.audio. `transcriber doctor` also checks the runtime binary
and any configured YAML/DFlash2 files.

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

By default, subtitles and transcripts go to `PROJECT_DIR`. Set `OUTPUT_DIR`
or pass `--out-dir` to write elsewhere. The suffix defaults to the language,
so `--language en` produces `film.en.srt` and `film.en.json`. Use `--suffix .draft`
to produce `film.draft.srt` and `film.draft.json`.

## Speaker labels

Set `DIARIZATION_MODEL` to a pyannote pipeline you can access. For gated models,
accept the model terms on Hugging Face and provide `HF_TOKEN` in your local
`.env` or sign in with `hf auth login`.

Set `DIARIZATION_ENABLED=true` to enable diarization by default for `run`.
The speaker with the greatest time overlap gets assigned to each segment.
Use `--labels` or `DIARIZATION_LABELS_IN_SRT=true` to include labels in the
subtitles. Review segments with overlapping voices, music or rapid speaker changes.

## Configuration and caching

See [`.env.example`](.env.example) for the complete settings. Use
`transcriber --env /path/to/profile.env run film.mp4` or set
`TRANSCRIBER_ENV_FILE` to select a different profile.

- `HF_HOME` defaults to `MODELS_DIR/hf`. Existing model directories can be reused.
- `CACHE_DIR` defaults to `MODELS_DIR/cache`. Transcriber reuses extracted
  16 kHz mono WAV files when the source path, size and modification time match.
  Pass `--no-cache` to extract the audio again.
- `ASR_SPLIT_MAX_CHARS` and `ASR_SPLIT_MAX_DURATION` control long subtitle cues.
  Use `--line-width` to change wrapping and `--merge-gap` to join nearby segments.

## Development

Run the following from the activated environment. Tests run on CPU without network
access or media files. See [AGENTS.md](AGENTS.md) for the project layout.

```sh
ruff check .
ruff format --check .
basedpyright
pytest -q
```

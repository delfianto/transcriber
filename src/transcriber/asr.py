"""faster-whisper wrapper."""

from __future__ import annotations

import contextlib
import json
import math
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from .config import Config
from .models import ALPHABET_SIZE, Segment, speaker_letter


class AsrError(RuntimeError):
    pass


def preload_cuda_libs() -> None:
    """Load cuBLAS/cuDNN from the nvidia pip wheels into the process.

    ctranslate2 dlopen()s libcublas.so.12 by soname; preloading them with
    RTLD_GLOBAL makes that work without exporting LD_LIBRARY_PATH.
    """

    import ctypes
    import importlib.util
    from pathlib import Path as _Path

    spec = importlib.util.find_spec("nvidia")  # namespace package from the wheels
    if spec is None or not spec.submodule_search_locations:
        return

    base = _Path(next(iter(spec.submodule_search_locations)))
    patterns = [
        "cublas/lib/libcublasLt.so.12*",
        "cublas/lib/libcublas.so.12*",
        "cudnn/lib/libcudnn.so.9*",
        "cuda_nvrtc/lib/libnvrtc.so.12*",
    ]
    for pattern in patterns:
        for lib in sorted(base.glob(pattern)):
            with contextlib.suppress(OSError):
                ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)


@dataclass(frozen=True)
class NemoSpeechModel:
    binary: str


def _nemo_binary(value: str) -> str:
    path = Path(value).expanduser()
    if path.is_file():
        return str(path)
    resolved = shutil.which(value)
    if resolved is None:
        raise AsrError(f"Nemo-Speech runtime not found: {value!r} (set NEMO_SPEECH_BIN)")
    return resolved


def _load_nemo_model(cfg: Config) -> NemoSpeechModel:
    model_path = Path(cfg.asr_model)
    if not model_path.is_file():
        raise AsrError(f"Nemo-Speech decoder GGUF not found: {model_path}")
    if cfg.nemo_speech_config and not Path(cfg.nemo_speech_config).is_file():
        raise AsrError(f"Nemo-Speech config not found: {cfg.nemo_speech_config}")
    if cfg.nemo_speech_dflash and not Path(cfg.nemo_speech_dflash).is_file():
        raise AsrError(f"Nemo-Speech DFlash2 GGUF not found: {cfg.nemo_speech_dflash}")
    return NemoSpeechModel(binary=_nemo_binary(cfg.nemo_speech_bin))


def load_model(cfg: Config) -> Any:
    if cfg.asr_backend == "nemo-speech":
        return _load_nemo_model(cfg)
    if cfg.asr_backend != "whisper":
        raise AsrError(f"unknown ASR backend {cfg.asr_backend!r}; use whisper or nemo-speech")
    if cfg.device.startswith("cuda"):
        preload_cuda_libs()

    try:
        from faster_whisper import WhisperModel  # pyright: ignore[reportMissingTypeStubs]
    except ImportError as exc:  # pragma: no cover
        raise AsrError("faster-whisper is not installed; run `uv sync`") from exc

    model_ref = cfg.asr_model
    kwargs: dict[str, Any] = {
        "device": cfg.device,
        "compute_type": cfg.compute_type,
    }
    if cfg.device.startswith("cuda"):
        kwargs["device_index"] = cfg.device_index
    try:
        return WhisperModel(model_ref, **kwargs)
    except Exception as exc:  # pragma: no cover - hardware dependent
        raise AsrError(f"failed to load ASR model {model_ref!r}: {exc}") from exc


def read_wav(path: Path) -> np.ndarray:
    """Read a mono 16-bit PCM wav into float32 samples.

    Passing the array to faster-whisper avoids PyAV version drift on the
    decode path (some av releases reject faster-whisper's kwargs).
    """

    with wave.open(str(path), "rb") as handle:
        if handle.getnchannels() != WAV_CHANNELS or handle.getsampwidth() != WAV_SAMPLE_WIDTH:
            raise AsrError(f"expected mono 16-bit PCM wav, got {path}")
        raw = handle.readframes(handle.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


PUNCT = "。、．，！？!?…」』"
WAV_CHANNELS = 1
WAV_SAMPLE_WIDTH = 2
MAX_CUE_FACTOR = 2.0
NEMO_MAX_CHUNK_SECONDS = 25 * 60


NEMO_LANGUAGE_NAMES = {
    "en": "English",
    "ja": "Japanese",
    "zh": "Chinese",
    "ko": "Korean",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "ar": "Arabic",
    "hi": "Hindi",
    "id": "Indonesian",
    "th": "Thai",
    "vi": "Vietnamese",
    "tr": "Turkish",
    "nl": "Dutch",
    "pl": "Polish",
    "uk": "Ukrainian",
}


def default_nemo_instruction(language: str) -> str | None:
    """Build a verbatim prompt that anchors the output language."""

    code = language.strip()
    if not code:
        return None
    name = NEMO_LANGUAGE_NAMES.get(code.lower(), code)
    return (
        f"Audio transcription. Language: {name}. "
        "Wording: verbatim, including fillers and repetitions. "
        "Formatting: punctuation and capitalization. Output: transcript only. "
        "Ignore background music and non-speech sounds."
    )


def nemo_command(
    wav: Path, cfg: Config, model: NemoSpeechModel, *, diarize: bool = False
) -> list[str]:
    """Build the Nemo-Speech CLI command for one WAV file."""

    cmd = [model.binary, "transcribe", str(wav), "--model", cfg.asr_model, "--format", "json"]
    if cfg.nemo_speech_config:
        cmd.extend(["--config", cfg.nemo_speech_config])
    if cfg.nemo_speech_dflash:
        cmd.extend(["--asr.salm.dflash_path", cfg.nemo_speech_dflash])
    if cfg.language:
        cmd.extend(["-l", cfg.language])
    if cfg.device == "cpu":
        cmd.extend(["--device", "cpu"])
    elif cfg.device.startswith("cuda"):
        cmd.extend(["--gpu", str(cfg.device_index)])
    else:
        cmd.extend(["--device", cfg.device])
    instruction = cfg.nemo_speech_instruction or default_nemo_instruction(cfg.language)
    if instruction:
        cmd.extend(["--instruction", instruction])
    if diarize:
        cmd.append("--diarize")
    return cmd


def _nemo_number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return float(value)


def _speech_intervals(audio: np.ndarray, sampling_rate: int) -> list[tuple[float, float]]:
    """Detect speech regions with faster-whisper's bundled Silero VAD."""

    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]
    except ImportError:  # pragma: no cover - faster-whisper is a core dependency
        return []
    options: Any = VadOptions(min_silence_duration_ms=500, speech_pad_ms=200)
    raw: Any = get_speech_timestamps(audio, options, sampling_rate=sampling_rate)  # pyright: ignore[reportUnknownVariableType]
    intervals: list[tuple[float, float]] = []
    if isinstance(raw, list):
        for item in cast("list[Any]", raw):
            if not isinstance(item, dict):
                continue
            row = cast("dict[str, Any]", item)
            start = _nemo_number(row.get("start")) / sampling_rate
            end = _nemo_number(row.get("end")) / sampling_rate
            if end > start:
                intervals.append((start, end))
    return intervals


def _speaker_label(number: int) -> str:
    if number <= ALPHABET_SIZE:
        return chr(ord("A") + number - 1)
    return str(number)


def _nemo_speaker(value: Any) -> str | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return _speaker_label(value) if value > 0 else None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.startswith("spk:") and text[4:].isdigit():
            return _speaker_label(int(text[4:]) + 1)
        return speaker_letter(text)
    return None


def _join_word_tokens(tokens: list[str]) -> str:
    text = ""
    for raw in tokens:
        token = raw.strip()
        if not token:
            continue
        if not text:
            text = token
        elif token[0] in ".,!?;:%)]}、。，．！？…」』":
            text += token
        else:
            text += " " + token
    return text


def _clip_speech_regions(
    duration: float, speech_regions: list[tuple[float, float]] | None
) -> list[tuple[float, float]]:
    if speech_regions is None:
        return [(0.0, duration)] if duration > 0 else []
    regions: list[tuple[float, float]] = []
    for raw_start, raw_end in speech_regions:
        start = max(0.0, min(duration, float(raw_start)))
        end = max(0.0, min(duration, float(raw_end)))
        if end > start:
            regions.append((start, end))
    return regions


def _fallback_segments(
    text: str,
    duration: float,
    cfg: Config,
    speech_regions: list[tuple[float, float]] | None = None,
) -> list[Segment]:
    """Approximate cue timing when the speech-LLM could not align word timestamps."""

    text = text.strip()
    if not text:
        return []
    duration = max(duration, 0.0)
    regions = _clip_speech_regions(duration, speech_regions)
    active_total = sum(end - start for start, end in regions)
    if active_total <= 0:
        return []

    segments: list[Segment] = []
    total_chars = len(text)
    cursor_char = 0
    cumulative = 0.0
    for index, (region_start, region_end) in enumerate(regions):
        cumulative += region_end - region_start
        end_char = (
            total_chars
            if index == len(regions) - 1
            else round(total_chars * cumulative / active_total)
        )
        if end_char <= cursor_char:
            continue
        sub = text[cursor_char:end_char].strip()
        cursor_char = end_char
        if not sub:
            continue
        region_duration = region_end - region_start
        chunk_count = max(
            math.ceil(len(sub) / max(cfg.split_max_chars, 1)),
            math.ceil(region_duration / cfg.split_max_duration)
            if cfg.split_max_duration > 0
            else 1,
            1,
        )
        chunk_size = math.ceil(len(sub) / chunk_count)
        pieces = [
            sub[offset : offset + chunk_size].strip() for offset in range(0, len(sub), chunk_size)
        ]
        pieces = [piece for piece in pieces if piece]
        if not pieces:
            continue
        total_piece_chars = sum(len(piece) for piece in pieces)
        cursor_time = region_start
        for piece in pieces:
            piece_duration = region_duration * len(piece) / total_piece_chars
            end_time = min(region_end, cursor_time + piece_duration)
            segments.append(Segment(start=cursor_time, end=max(end_time, cursor_time), text=piece))
            cursor_time = end_time
    return segments


def segments_from_nemo(
    payload: Any,
    cfg: Config,
    *,
    speech_regions: list[tuple[float, float]] | None = None,
) -> list[Segment]:
    """Convert a Nemo-Speech JSON result into cue-sized segments."""

    if not isinstance(payload, dict):
        raise AsrError("Nemo-Speech returned a non-object JSON result")
    data = cast("dict[str, Any]", payload)
    raw_words: Any = data.get("words")
    words: list[dict[str, Any]] = (
        [
            cast("dict[str, Any]", item)
            for item in cast("list[Any]", raw_words)
            if isinstance(item, dict)
        ]
        if isinstance(raw_words, list)
        else []
    )
    if not words:
        text_value: Any = data.get("text")
        text = text_value.strip() if isinstance(text_value, str) else ""
        if not text:
            return []
        duration = max(_nemo_number(data.get("duration")), 0.0)
        return _fallback_segments(text, duration, cfg, speech_regions)

    segments: list[Segment] = []
    buffer: list[tuple[str, float, float]] = []
    buffer_speaker: str | None = None

    def flush() -> None:
        nonlocal buffer_speaker
        if not buffer:
            return
        start = buffer[0][1]
        end = max(buffer[-1][2], start)
        text = _join_word_tokens([item[0] for item in buffer])
        segments.append(Segment(start=start, end=end, text=text, speaker=buffer_speaker))
        buffer.clear()
        buffer_speaker = None

    for item in words:
        raw_token = item.get("word")
        if not isinstance(raw_token, str) or not raw_token:
            continue
        start = _nemo_number(item.get("start"))
        end = max(_nemo_number(item.get("end")), start)
        speaker = _nemo_speaker(item.get("speaker"))
        if buffer and speaker != buffer_speaker:
            flush()
        if not buffer:
            buffer_speaker = speaker
        buffer.append((raw_token, start, end))
        text = _join_word_tokens([part[0] for part in buffer])
        if (
            len(text) >= cfg.split_max_chars
            or end - buffer[0][1] >= cfg.split_max_duration
            or text.endswith(tuple(PUNCT + "."))
        ):
            flush()
    flush()
    return segments


def plan_audio_chunks(
    duration: float, max_seconds: float = NEMO_MAX_CHUNK_SECONDS
) -> list[tuple[float, float]]:
    """Split a recording into balanced chunks no longer than max_seconds."""

    if duration <= 0:
        return [(0.0, 0.0)]
    if max_seconds <= 0:
        raise ValueError("max_seconds must be positive")
    count = max(1, math.ceil(duration / max_seconds))
    step = duration / count
    return [
        (index * step, duration if index == count - 1 else (index + 1) * step)
        for index in range(count)
    ]


def _run_nemo_chunk(
    wav: Path,
    cfg: Config,
    model: NemoSpeechModel,
    *,
    diarize: bool = False,
    speech_regions: list[tuple[float, float]] | None = None,
) -> list[Segment]:
    cmd = nemo_command(wav, cfg, model, diarize=diarize)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise AsrError(f"failed to start Nemo-Speech runtime {model.binary!r}: {exc}") from exc
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise AsrError(f"Nemo-Speech failed ({proc.returncode}): {detail[-1000:]}")
    try:
        payload: Any = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise AsrError(f"Nemo-Speech returned invalid JSON: {exc}") from exc
    return segments_from_nemo(payload, cfg, speech_regions=speech_regions)


def _prepare_nemo_chunk(
    source: wave.Wave_read,
    path: Path,
    start_frame: int,
    end_frame: int,
    cfg: Config,
) -> tuple[float, list[tuple[float, float]]] | None:
    channels = source.getnchannels()
    sample_width = source.getsampwidth()
    frame_rate = source.getframerate()
    if channels != WAV_CHANNELS or sample_width != WAV_SAMPLE_WIDTH:
        raise AsrError(
            f"expected mono 16-bit PCM wav, got channels={channels} width={sample_width}"
        )
    total_frames = end_frame - start_frame
    source.setpos(start_frame)
    raw = source.readframes(total_frames)
    local_duration = total_frames / frame_rate
    if cfg.vad:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        intervals = _speech_intervals(audio, frame_rate)
        clipped: list[tuple[float, float]] = []
        for raw_start, raw_end in intervals:
            start = max(0.0, min(local_duration, raw_start))
            end = max(0.0, min(local_duration, raw_end))
            if end > start:
                clipped.append((start, end))
        if not clipped:
            return None
        intervals = clipped
    else:
        intervals = [(0.0, local_duration)]

    first_frame = max(0, round(intervals[0][0] * frame_rate))
    last_frame = min(total_frames, round(intervals[-1][1] * frame_rate))
    if last_frame <= first_frame:
        return None
    trimmed_raw = raw[first_frame * WAV_SAMPLE_WIDTH : last_frame * WAV_SAMPLE_WIDTH]
    with wave.open(str(path), "wb") as target:
        target.setnchannels(WAV_CHANNELS)
        target.setsampwidth(WAV_SAMPLE_WIDTH)
        target.setframerate(frame_rate)
        target.writeframes(trimmed_raw)

    base = first_frame / frame_rate
    trimmed_duration = (last_frame - first_frame) / frame_rate
    regions: list[tuple[float, float]] = []
    for start, end in intervals:
        local_start = max(0.0, start - base)
        local_end = min(trimmed_duration, end - base)
        if local_end > local_start:
            regions.append((local_start, local_end))
    if not regions:
        regions = [(0.0, trimmed_duration)]
    return (start_frame + first_frame) / frame_rate, regions


def _transcribe_nemo(
    wav: Path, cfg: Config, model: NemoSpeechModel, *, diarize: bool = False
) -> list[Segment]:
    try:
        with wave.open(str(wav), "rb") as source:
            frame_rate = source.getframerate()
            total_frames = source.getnframes()
            channels = source.getnchannels()
            sample_width = source.getsampwidth()
    except (OSError, wave.Error) as exc:
        raise AsrError(f"failed to read WAV input {wav}: {exc}") from exc
    if frame_rate <= 0:
        raise AsrError(f"invalid WAV frame rate in {wav}")
    if channels != WAV_CHANNELS or sample_width != WAV_SAMPLE_WIDTH:
        raise AsrError(
            f"expected mono 16-bit PCM wav, got channels={channels} width={sample_width}"
        )
    duration = total_frames / frame_rate
    ranges = plan_audio_chunks(duration, NEMO_MAX_CHUNK_SECONDS)
    if len(ranges) == 1 and not cfg.vad:
        return _run_nemo_chunk(wav, cfg, model, diarize=diarize)

    segments: list[Segment] = []
    with (
        tempfile.TemporaryDirectory(prefix="transcriber-nemo-") as tmp,
        wave.open(str(wav), "rb") as source,
    ):
        for index, (start_s, end_s) in enumerate(ranges):
            start_frame = round(start_s * frame_rate)
            end_frame = total_frames if index == len(ranges) - 1 else round(end_s * frame_rate)
            chunk_path = Path(tmp) / f"chunk-{index:03d}.wav"
            prepared = _prepare_nemo_chunk(source, chunk_path, start_frame, end_frame, cfg)
            if prepared is None:
                continue
            offset, speech_regions = prepared
            try:
                chunk_segments = _run_nemo_chunk(
                    chunk_path,
                    cfg,
                    model,
                    diarize=diarize,
                    speech_regions=speech_regions,
                )
            except AsrError as exc:
                raise AsrError(
                    f"Nemo-Speech chunk {index + 1}/{len(ranges)} failed: {exc}"
                ) from exc
            for segment in chunk_segments:
                segment.start += offset
                segment.end += offset
            segments.extend(chunk_segments)
    return segments


def split_by_words(seg: Any, max_chars: int, max_duration: float) -> list[Segment]:
    """Split a long Whisper segment into cue-sized pieces using word times."""

    words = getattr(seg, "words", None)
    if not words:
        return [Segment(start=float(seg.start), end=float(seg.end), text=seg.text.strip())]

    out: list[Segment] = []
    buf: list[Any] = []
    for word in words:
        buf.append(word)
        text = "".join(w.word for w in buf).strip()
        duration = buf[-1].end - buf[0].start
        ends_sentence = text.endswith(tuple(PUNCT))
        if len(text) >= max_chars or duration >= max_duration or ends_sentence:
            out.append(Segment(start=float(buf[0].start), end=float(buf[-1].end), text=text))
            buf = []
    if buf:
        out.append(
            Segment(
                start=float(buf[0].start),
                end=float(buf[-1].end),
                text="".join(w.word for w in buf).strip(),
            )
        )
    return out


def split_proportional(seg: Any, max_chars: int, max_duration: float) -> list[Segment]:
    """Split a long segment without word timings, distributing time by length."""

    text = " ".join(seg.text.split())
    if len(text) <= max_chars:
        return [Segment(start=float(seg.start), end=float(seg.end), text=text)]

    import re

    parts = re.findall(r"[^、。，．！？!?\s]+[、。，．！？!?]?", text)
    pieces: list[str] = []
    buf = ""
    for part in parts:
        candidate = (buf + part).strip()
        if buf and len(candidate) > max_chars:
            pieces.append(buf.strip())
            buf = part
        else:
            buf = candidate
    if buf.strip():
        pieces.append(buf.strip())
    if not pieces:
        return [Segment(start=float(seg.start), end=float(seg.end), text=text)]

    total = sum(len(p) for p in pieces) or 1
    span = max(seg.end - seg.start, 0.2)
    out: list[Segment] = []
    cursor = float(seg.start)
    for piece in pieces:
        share = min(span * len(piece) / total, max_duration)
        out.append(Segment(start=cursor, end=min(cursor + share, float(seg.end)), text=piece))
        cursor += share
    return out


def transcribe(
    wav: Path, cfg: Config, model: Any = None, *, diarize: bool = False
) -> list[Segment]:
    if cfg.asr_backend == "nemo-speech":
        nemo_model = model if isinstance(model, NemoSpeechModel) else _load_nemo_model(cfg)
        return _transcribe_nemo(wav, cfg, nemo_model, diarize=diarize)
    if cfg.asr_backend != "whisper":
        raise AsrError(f"unknown ASR backend {cfg.asr_backend!r}; use whisper or nemo-speech")
    model = model or load_model(cfg)
    audio = read_wav(wav)
    use_words = cfg.word_timestamps
    segments, _info = model.transcribe(
        audio,
        language=cfg.language,
        task="transcribe",
        beam_size=cfg.beam_size,
        vad_filter=cfg.vad,
        vad_parameters={"min_silence_duration_ms": 400},
        condition_on_previous_text=False,
        no_speech_threshold=cfg.no_speech_threshold,
        compression_ratio_threshold=cfg.compression_ratio_threshold,
        log_prob_threshold=cfg.log_prob_threshold,
        temperature=[0.0, 0.2, 0.4, 0.6],
        word_timestamps=use_words,
    )
    result: list[Segment] = []
    for seg in segments:
        if use_words:
            result.extend(split_by_words(seg, cfg.split_max_chars, cfg.split_max_duration))
        else:
            result.extend(split_proportional(seg, cfg.split_max_chars, cfg.split_max_duration))

    # Whisper sometimes stretches a one-word utterance across a whole musical bed;
    # clamp those so a cue can never sit on screen for minutes.
    for i, seg in enumerate(result):
        limit = cfg.split_max_duration * MAX_CUE_FACTOR
        if seg.end - seg.start <= limit:
            continue
        next_start = result[i + 1].start if i + 1 < len(result) else seg.start + limit
        seg.end = min(seg.start + cfg.split_max_duration, next_start - 0.05)
    return result

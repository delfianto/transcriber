"""Configuration loading: config.toml -> typed settings, plus path helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from .media import DEFAULT_MEDIA_FORMATS, normalize_formats

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]  # pyright: ignore[reportMissingImports]

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config.toml"


class ConfigError(RuntimeError):
    pass


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip() or default


def _env_optional_str(name: str, default: str) -> str:
    if name in os.environ:
        return os.environ[name].strip()
    return default


def _path(value: str, default: Path) -> Path:
    text = value.strip()
    if not text:
        return default.expanduser()
    return Path(text).expanduser()


def resolve_model(ref: str, models_dir: Path) -> str:
    """Resolve local paths under MODELS_DIR and preserve bare Whisper size names."""
    ref = ref.strip() or "large-v3"
    candidate = models_dir / Path(ref).expanduser()
    if candidate.is_dir() or candidate.is_file():
        return str(candidate)
    # A missing owner/repo may be a Hub ID. Explicit paths stay local.
    if (
        ref.count("/") == 1
        and not ref.startswith((".", "/", "~"))
        and not candidate.parent.is_dir()
    ):
        return ref
    return str(candidate) if "/" in ref else ref


def _optional_model_path(value: str | None, models_dir: Path) -> str | None:
    raw = (value or "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = models_dir / path
    return str(path)


def _hf_token(explicit: str | None) -> str | None:
    if explicit and explicit.strip():
        return explicit.strip()
    cached = Path.home() / ".cache" / "huggingface" / "token"
    if cached.is_file():
        token = cached.read_text(encoding="utf-8").strip()
        if token:
            return token
    return None


def _table(data: dict[str, Any], section: str, allowed: set[str]) -> dict[str, Any]:
    raw: Any = data.get(section, {})
    if not isinstance(raw, dict):
        raise ConfigError(f"[{section}] must be a TOML table")
    table = cast("dict[str, Any]", raw)
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise ConfigError(f"unknown key(s) in [{section}]: {', '.join(unknown)}")
    return table


def _str(table: dict[str, Any], key: str, default: str, section: str) -> str:
    value: Any = table.get(key, default)
    if not isinstance(value, str):
        raise ConfigError(f"[{section}] {key} must be a string")
    return value


def _bool(table: dict[str, Any], key: str, default: bool, section: str) -> bool:
    value: Any = table.get(key, default)
    if not isinstance(value, bool):
        raise ConfigError(f"[{section}] {key} must be a boolean")
    return value


def _int(table: dict[str, Any], key: str, default: int, section: str) -> int:
    value: Any = table.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"[{section}] {key} must be an integer")
    return value


def _float(table: dict[str, Any], key: str, default: float, section: str) -> float:
    value: Any = table.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"[{section}] {key} must be a number")
    return float(value)


def _str_list(table: dict[str, Any], key: str, default: list[str], section: str) -> list[str]:
    value: Any = table.get(key, default)
    if not isinstance(value, list):
        raise ConfigError(f"[{section}] {key} must be a list of strings")
    items = cast("list[Any]", value)
    if not all(isinstance(item, str) for item in items):
        raise ConfigError(f"[{section}] {key} must be a list of strings")
    return cast("list[str]", items)


def _read_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"top level of {path} must be a TOML table")
    data = cast("dict[str, Any]", raw)
    sections = {"paths", "input", "asr", "nemo_speech", "diarization", "output"}
    unknown = sorted(set(data) - sections)
    if unknown:
        raise ConfigError(f"unknown top-level key(s) in {path}: {', '.join(unknown)}")
    return data


@dataclass(frozen=True)
class Config:
    project_dir: Path
    output_dir: Path
    models_dir: Path
    hf_home: Path
    input_formats: tuple[str, ...]

    asr_backend: str
    asr_model: str
    nemo_speech_bin: str
    nemo_speech_config: str | None
    nemo_speech_dflash: str | None
    nemo_speech_instruction: str | None
    language: str
    device: str
    device_index: int
    compute_type: str
    beam_size: int
    vad: bool
    no_speech_threshold: float
    compression_ratio_threshold: float
    log_prob_threshold: float
    word_timestamps: bool
    split_max_chars: int
    split_max_duration: float

    diarization_enabled: bool
    diarization_model: str
    diarization_device: str
    diarization_labels_in_srt: bool
    hf_token: str | None

    cache_root: Path
    ffmpeg: str
    ffprobe: str
    output_suffix: str
    line_width: int
    srt_crlf: bool
    srt_bom: bool
    cache_audio: bool

    @property
    def asr_is_local(self) -> bool:
        path = Path(self.asr_model)
        if self.asr_backend == "nemo-speech":
            return path.is_file()
        return path.is_dir()

    def output_path(self, media: Path, suffix: str | None = None, ext: str = "srt") -> Path:
        suffix = suffix if suffix is not None else (self.output_suffix or f".{self.language}")
        return self.output_dir / f"{media.stem}{suffix}.{ext}"

    def cache_dir(self) -> Path:
        return self.cache_root

    def describe(self) -> str:
        rows = [
            ("project_dir", self.project_dir),
            ("output_dir", self.output_dir),
            ("models_dir", self.models_dir),
            ("hf_home", self.hf_home),
            ("input_formats", ", ".join(self.input_formats)),
            ("asr_backend", self.asr_backend),
            ("asr_model", self.asr_model),
            ("asr_local", self.asr_is_local),
            ("nemo_speech_bin", self.nemo_speech_bin),
            ("nemo_speech_config", self.nemo_speech_config or ""),
            ("nemo_speech_dflash", self.nemo_speech_dflash or ""),
            ("nemo_speech_instruction", self.nemo_speech_instruction or ""),
            ("language", self.language),
            ("device", f"{self.device}:{self.device_index}"),
            ("compute_type", self.compute_type),
            ("diarization", f"{self.diarization_enabled} ({self.diarization_model})"),
            ("cache_root", self.cache_root),
            ("hf_token", "set" if self.hf_token else "missing"),
        ]
        width = max(len(k) for k, _ in rows)
        return "\n".join(f"{k:<{width}}  {v}" for k, v in rows)


def load_config(config_file: str | Path | None = None) -> Config:
    """Load settings from config.toml, then apply environment overrides."""

    if config_file is not None:
        path = Path(config_file).expanduser()
    else:
        configured = os.environ.get("TRANSCRIBER_CONFIG", "").strip()
        path = Path(configured).expanduser() if configured else DEFAULT_CONFIG
    data = _read_config(path)

    paths = _table(
        data,
        "paths",
        {
            "project_dir",
            "output_dir",
            "models_dir",
            "cache_dir",
            "hf_home",
            "ffmpeg",
            "ffprobe",
        },
    )
    input_cfg = _table(data, "input", {"formats"})
    try:
        input_formats = normalize_formats(
            _str_list(input_cfg, "formats", list(DEFAULT_MEDIA_FORMATS), "input")
        )
    except ValueError as exc:
        raise ConfigError(f"[input] formats: {exc}") from exc
    asr = _table(
        data,
        "asr",
        {
            "backend",
            "model",
            "language",
            "device",
            "device_index",
            "compute_type",
            "beam_size",
            "vad",
            "no_speech_threshold",
            "compression_ratio_threshold",
            "log_prob_threshold",
            "word_timestamps",
            "split_max_chars",
            "split_max_duration",
        },
    )
    nemo = _table(data, "nemo_speech", {"binary", "config", "dflash", "instruction"})
    diarization = _table(
        data, "diarization", {"enabled", "model", "device", "labels_in_srt", "hf_token"}
    )
    output = _table(data, "output", {"suffix", "line_width", "crlf", "bom", "cache_audio"})

    project_dir = _path(
        _env_optional_str("PROJECT_DIR", _str(paths, "project_dir", "", "paths")), Path.cwd()
    )
    output_raw = _env_optional_str("OUTPUT_DIR", _str(paths, "output_dir", "", "paths"))
    output_dir = _path(output_raw, project_dir)
    models_dir = _path(
        _env_optional_str("MODELS_DIR", _str(paths, "models_dir", "", "paths")),
        Path.home() / ".cache" / "transcriber" / "models",
    )
    hf_home = _path(
        _env_optional_str("HF_HOME", _str(paths, "hf_home", "", "paths")), models_dir / "hf"
    )
    cache_root = _path(
        _env_optional_str("CACHE_DIR", _str(paths, "cache_dir", "", "paths")),
        models_dir / "cache",
    )

    # Point every HF download at MODELS_DIR before any library imports it.
    os.environ.setdefault("HF_HOME", str(hf_home))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(hf_home / "hub"))

    asr_backend = (
        _env_str("ASR_BACKEND", _str(asr, "backend", "whisper", "asr")).strip().lower() or "whisper"
    )
    asr_model_raw = _env_str("ASR_MODEL", _str(asr, "model", "large-v3", "asr"))
    nemo_config = _env_optional_str("NEMO_SPEECH_CONFIG", _str(nemo, "config", "", "nemo_speech"))
    nemo_dflash = _env_optional_str("NEMO_SPEECH_DFLASH", _str(nemo, "dflash", "", "nemo_speech"))
    nemo_instruction = _env_optional_str(
        "NEMO_SPEECH_INSTRUCTION", _str(nemo, "instruction", "", "nemo_speech")
    ).strip()
    hf_token_value = _env_optional_str("HF_TOKEN", _str(diarization, "hf_token", "", "diarization"))

    return Config(
        project_dir=project_dir,
        output_dir=output_dir,
        models_dir=models_dir,
        hf_home=hf_home,
        input_formats=input_formats,
        asr_backend=asr_backend,
        asr_model=resolve_model(asr_model_raw, models_dir),
        nemo_speech_bin=_env_str(
            "NEMO_SPEECH_BIN", _str(nemo, "binary", "nemo-speech", "nemo_speech")
        ).strip()
        or "nemo-speech",
        nemo_speech_config=_optional_model_path(nemo_config, models_dir),
        nemo_speech_dflash=_optional_model_path(nemo_dflash, models_dir),
        nemo_speech_instruction=nemo_instruction or None,
        language=_env_str("ASR_LANGUAGE", _str(asr, "language", "en", "asr")).strip() or "en",
        device=_env_str("ASR_DEVICE", _str(asr, "device", "cuda", "asr")).strip() or "cuda",
        device_index=_env_int("ASR_DEVICE_INDEX", _int(asr, "device_index", 0, "asr")),
        compute_type=_env_str(
            "ASR_COMPUTE_TYPE", _str(asr, "compute_type", "int8_float16", "asr")
        ).strip(),
        beam_size=_env_int("ASR_BEAM_SIZE", _int(asr, "beam_size", 5, "asr")),
        vad=_env_bool("ASR_VAD", _bool(asr, "vad", True, "asr")),
        no_speech_threshold=_env_float(
            "ASR_NO_SPEECH_THRESHOLD", _float(asr, "no_speech_threshold", 0.6, "asr")
        ),
        compression_ratio_threshold=_env_float(
            "ASR_COMPRESSION_RATIO_THRESHOLD",
            _float(asr, "compression_ratio_threshold", 2.4, "asr"),
        ),
        log_prob_threshold=_env_float(
            "ASR_LOG_PROB_THRESHOLD", _float(asr, "log_prob_threshold", -1.0, "asr")
        ),
        word_timestamps=_env_bool(
            "ASR_WORD_TIMESTAMPS", _bool(asr, "word_timestamps", True, "asr")
        ),
        split_max_chars=_env_int("ASR_SPLIT_MAX_CHARS", _int(asr, "split_max_chars", 42, "asr")),
        split_max_duration=_env_float(
            "ASR_SPLIT_MAX_DURATION", _float(asr, "split_max_duration", 7.0, "asr")
        ),
        diarization_enabled=_env_bool(
            "DIARIZATION_ENABLED", _bool(diarization, "enabled", False, "diarization")
        ),
        diarization_model=_env_str(
            "DIARIZATION_MODEL",
            _str(diarization, "model", "pyannote/speaker-diarization-3.1", "diarization"),
        ).strip(),
        diarization_device=_env_str(
            "DIARIZATION_DEVICE", _str(diarization, "device", "cuda", "diarization")
        ).strip()
        or "cuda",
        diarization_labels_in_srt=_env_bool(
            "DIARIZATION_LABELS_IN_SRT",
            _bool(diarization, "labels_in_srt", False, "diarization"),
        ),
        hf_token=_hf_token(hf_token_value),
        cache_root=cache_root,
        ffmpeg=_env_str("FFMPEG_BIN", _str(paths, "ffmpeg", "ffmpeg", "paths")).strip() or "ffmpeg",
        ffprobe=_env_str("FFPROBE_BIN", _str(paths, "ffprobe", "ffprobe", "paths")).strip()
        or "ffprobe",
        output_suffix=_env_str("OUTPUT_SUFFIX", _str(output, "suffix", "", "output")).strip(),
        line_width=_env_int("SRT_LINE_WIDTH", _int(output, "line_width", 46, "output")),
        srt_crlf=_env_bool("SRT_CRLF", _bool(output, "crlf", True, "output")),
        srt_bom=_env_bool("SRT_BOM", _bool(output, "bom", False, "output")),
        cache_audio=_env_bool("CACHE_AUDIO", _bool(output, "cache_audio", True, "output")),
    )

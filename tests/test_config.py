from pathlib import Path

import pytest

from transcriber.config import ConfigError, load_config


def test_relative_model_uses_models_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "models"
    model = root / "kotoba"
    model.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODELS_DIR", str(root))
    monkeypatch.setenv("ASR_MODEL", "kotoba")
    cfg = load_config(tmp_path / "unused.toml")
    assert cfg.asr_model == str(model)
    assert cfg.asr_is_local


def test_absolute_model_and_size_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("ASR_MODEL", str(tmp_path))
    assert load_config(tmp_path / "unused.toml").asr_model == str(tmp_path)
    monkeypatch.setenv("ASR_MODEL", "large-v3")
    assert load_config(tmp_path / "unused.toml").asr_model == "large-v3"
    monkeypatch.setenv("ASR_MODEL", "owner/model")
    assert load_config(tmp_path / "unused.toml").asr_model == "owner/model"


def test_language_defaults_to_en_and_env_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ASR_LANGUAGE", raising=False)
    assert load_config(tmp_path / "unused.toml").language == "en"
    monkeypatch.setenv("ASR_LANGUAGE", "ja")
    assert load_config(tmp_path / "unused.toml").language == "ja"


def test_nemo_backend_resolves_model_and_runtime_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "models"
    model = root / "nemotron" / "decoder.gguf"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"gguf")
    monkeypatch.setenv("MODELS_DIR", str(root))
    monkeypatch.setenv("ASR_BACKEND", "nemo-speech")
    monkeypatch.setenv("ASR_MODEL", "nemotron/decoder.gguf")
    monkeypatch.setenv("NEMO_SPEECH_BIN", "/usr/bin/nemo-speech")
    monkeypatch.setenv("NEMO_SPEECH_CONFIG", "nemotron/nemotron.yaml")
    monkeypatch.setenv("NEMO_SPEECH_DFLASH", "nemotron/dflash.gguf")
    monkeypatch.setenv("NEMO_SPEECH_INSTRUCTION", "Transcribe verbatim.")
    cfg = load_config(tmp_path / "unused.toml")
    assert cfg.asr_backend == "nemo-speech"
    assert cfg.asr_model == str(model)
    assert cfg.asr_is_local
    assert cfg.nemo_speech_bin == "/usr/bin/nemo-speech"
    assert cfg.nemo_speech_config == str(root / "nemotron" / "nemotron.yaml")
    assert cfg.nemo_speech_dflash == str(root / "nemotron" / "dflash.gguf")
    assert cfg.nemo_speech_instruction == "Transcribe verbatim."


def test_toml_sections_and_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "PROJECT_DIR",
        "OUTPUT_DIR",
        "MODELS_DIR",
        "CACHE_DIR",
        "HF_HOME",
        "ASR_BACKEND",
        "ASR_MODEL",
        "ASR_LANGUAGE",
        "ASR_DEVICE",
        "ASR_DEVICE_INDEX",
        "ASR_COMPUTE_TYPE",
        "ASR_BEAM_SIZE",
        "ASR_VAD",
        "ASR_NO_SPEECH_THRESHOLD",
        "ASR_COMPRESSION_RATIO_THRESHOLD",
        "ASR_LOG_PROB_THRESHOLD",
        "ASR_WORD_TIMESTAMPS",
        "ASR_SPLIT_MAX_CHARS",
        "ASR_SPLIT_MAX_DURATION",
        "NEMO_SPEECH_BIN",
        "NEMO_SPEECH_CONFIG",
        "NEMO_SPEECH_DFLASH",
        "NEMO_SPEECH_INSTRUCTION",
        "DIARIZATION_ENABLED",
        "DIARIZATION_MODEL",
        "DIARIZATION_DEVICE",
        "DIARIZATION_LABELS_IN_SRT",
        "HF_TOKEN",
        "OUTPUT_SUFFIX",
        "SRT_LINE_WIDTH",
        "SRT_CRLF",
        "SRT_BOM",
        "CACHE_AUDIO",
    ):
        monkeypatch.delenv(name, raising=False)
    models = tmp_path / "models"
    (models / "nemotron").mkdir(parents=True)
    (models / "nemotron" / "decoder.gguf").write_bytes(b"gguf")
    (models / "nemotron" / "engine.yaml").write_text("asr: {}\n")
    (models / "nemotron" / "dflash.gguf").write_bytes(b"gguf")
    config = tmp_path / "config.toml"
    config.write_text(
        f"""
[paths]
project_dir = {str(tmp_path / "media")!r}
models_dir = {str(models)!r}
ffmpeg = "/usr/bin/ffmpeg"
ffprobe = "/usr/bin/ffprobe"

[asr]
backend = "nemo-speech"
model = "nemotron/decoder.gguf"
language = "fr"
device = "cpu"
device_index = 1
compute_type = "int8"
beam_size = 3
vad = false
word_timestamps = false
split_max_chars = 24
split_max_duration = 4.5

[nemo_speech]
binary = "/usr/bin/nemo-speech"
config = "nemotron/engine.yaml"
dflash = "nemotron/dflash.gguf"
instruction = "Transcribe."

[diarization]
enabled = true
model = "custom/model"
device = "cpu"
labels_in_srt = true
hf_token = "secret"

[output]
suffix = ".x"
line_width = 50
crlf = false
bom = true
cache_audio = false
"""
    )
    cfg = load_config(config)
    assert cfg.project_dir == tmp_path / "media"
    assert cfg.models_dir == models
    assert cfg.input_formats == (
        "wav",
        "mp3",
        "flac",
        "m4a",
        "aac",
        "ogg",
        "opus",
        "wma",
        "aiff",
        "aif",
        "amr",
        "mp4",
        "mkv",
        "mov",
        "webm",
        "avi",
        "m4v",
        "mpg",
        "mpeg",
        "ts",
        "mts",
        "m2ts",
        "wmv",
        "flv",
        "3gp",
    )
    assert cfg.asr_backend == "nemo-speech"
    assert cfg.asr_model == str(models / "nemotron" / "decoder.gguf")
    assert cfg.language == "fr"
    assert cfg.device == "cpu"
    assert cfg.device_index == 1
    assert cfg.compute_type == "int8"
    assert cfg.beam_size == 3
    assert cfg.vad is False
    assert cfg.word_timestamps is False
    assert cfg.split_max_chars == 24
    assert cfg.split_max_duration == 4.5
    assert cfg.nemo_speech_bin == "/usr/bin/nemo-speech"
    assert cfg.nemo_speech_config == str(models / "nemotron" / "engine.yaml")
    assert cfg.nemo_speech_dflash == str(models / "nemotron" / "dflash.gguf")
    assert cfg.nemo_speech_instruction == "Transcribe."
    assert cfg.diarization_enabled is True
    assert cfg.diarization_model == "custom/model"
    assert cfg.diarization_device == "cpu"
    assert cfg.diarization_labels_in_srt is True
    assert cfg.hf_token == "secret"
    assert cfg.output_suffix == ".x"
    assert cfg.line_width == 50
    assert cfg.srt_crlf is False
    assert cfg.srt_bom is True
    assert cfg.cache_audio is False
    assert cfg.ffmpeg == "/usr/bin/ffmpeg"
    assert cfg.ffprobe == "/usr/bin/ffprobe"

    monkeypatch.setenv("ASR_LANGUAGE", "ja")
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "other"))
    overridden = load_config(config)
    assert overridden.language == "ja"
    assert overridden.models_dir == tmp_path / "other"


def test_config_rejects_unknown_or_wrong_typed_keys(tmp_path: Path) -> None:
    unknown = tmp_path / "unknown.toml"
    unknown.write_text("[asr]\nlangauge = 'en'\n")
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(unknown)
    wrong = tmp_path / "wrong.toml"
    wrong.write_text("[asr]\ndevice_index = 'zero'\n")
    with pytest.raises(ConfigError, match="must be an integer"):
        load_config(wrong)


def test_input_formats_are_sanitized_and_validated(tmp_path: Path) -> None:
    config = tmp_path / "formats.toml"
    config.write_text('[input]\nformats = [" .MP3 ", "mp4", "mp3", ".WAV", "3gp"]\n')
    cfg = load_config(config)
    assert cfg.input_formats == ("mp3", "mp4", "wav", "3gp")

    config.write_text('[input]\nformats = ["mp3", "../evil"]\n')
    with pytest.raises(ConfigError, match="invalid format entry"):
        load_config(config)

    config.write_text("[input]\nformats = []\n")
    with pytest.raises(ConfigError, match="must not be empty"):
        load_config(config)

    config.write_text("[input]\nformats = [1, 2]\n")
    with pytest.raises(ConfigError, match="must be a list of strings"):
        load_config(config)

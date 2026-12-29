from pathlib import Path

import pytest

from transcriber.config import load_config


def test_relative_model_uses_models_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "models"
    model = root / "kotoba" / "binaries"
    model.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODELS_DIR", str(root))
    monkeypatch.setenv("ASR_MODEL", "kotoba/binaries")
    cfg = load_config(tmp_path / "unused.env")
    assert cfg.asr_model == str(model)
    assert cfg.asr_is_local


def test_absolute_model_and_size_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("ASR_MODEL", str(tmp_path))
    assert load_config(tmp_path / "unused.env").asr_model == str(tmp_path)
    monkeypatch.setenv("ASR_MODEL", "large-v3")
    assert load_config(tmp_path / "unused.env").asr_model == "large-v3"
    monkeypatch.setenv("ASR_MODEL", "owner/model")
    assert load_config(tmp_path / "unused.env").asr_model == "owner/model"


def test_nemo_backend_resolves_model_and_runtime_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "models"
    model = root / "nemotron" / "binaries" / "decoder.gguf"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"gguf")
    monkeypatch.setenv("MODELS_DIR", str(root))
    monkeypatch.setenv("ASR_BACKEND", "nemo-speech")
    monkeypatch.setenv("ASR_MODEL", "nemotron/binaries/decoder.gguf")
    monkeypatch.setenv("NEMO_SPEECH_BIN", "/opt/nemo-speech/bin/nemo-speech")
    monkeypatch.setenv("NEMO_SPEECH_CONFIG", "nemotron/profiles/nemotron.yaml")
    monkeypatch.setenv("NEMO_SPEECH_DFLASH", "nemotron/binaries/dflash.gguf")
    monkeypatch.setenv("NEMO_SPEECH_INSTRUCTION", "Transcribe verbatim.")
    cfg = load_config(tmp_path / "unused.env")
    assert cfg.asr_backend == "nemo-speech"
    assert cfg.asr_model == str(model)
    assert cfg.asr_is_local
    assert cfg.nemo_speech_bin == "/opt/nemo-speech/bin/nemo-speech"
    assert cfg.nemo_speech_config == str(root / "nemotron" / "profiles" / "nemotron.yaml")
    assert cfg.nemo_speech_dflash == str(root / "nemotron" / "binaries" / "dflash.gguf")
    assert cfg.nemo_speech_instruction == "Transcribe verbatim."

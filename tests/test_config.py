from pathlib import Path

import pytest

from transcriber.config import load_config


def test_relative_model_uses_models_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "models"
    model = root / "asr" / "local"
    model.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODELS_DIR", str(root))
    monkeypatch.setenv("ASR_MODEL", "asr/local")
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

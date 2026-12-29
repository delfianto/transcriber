from pathlib import Path

import pytest

from transcriber.asr import NemoSpeechModel, nemo_command, segments_from_nemo, transcribe
from transcriber.config import load_config


def test_nemo_command_maps_config_and_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "models"
    (root / "nemotron" / "profiles").mkdir(parents=True)
    (root / "nemotron" / "profiles" / "nemotron.yaml").write_text("asr: {}\n")
    (root / "nemotron" / "binaries").mkdir(parents=True)
    (root / "nemotron" / "binaries" / "decoder.gguf").write_bytes(b"gguf")
    (root / "nemotron" / "binaries" / "dflash.gguf").write_bytes(b"gguf")
    monkeypatch.setenv("MODELS_DIR", str(root))
    monkeypatch.setenv("ASR_BACKEND", "nemo-speech")
    monkeypatch.setenv("ASR_MODEL", "nemotron/binaries/decoder.gguf")
    monkeypatch.setenv("NEMO_SPEECH_CONFIG", "nemotron/profiles/nemotron.yaml")
    monkeypatch.setenv("NEMO_SPEECH_DFLASH", "nemotron/binaries/dflash.gguf")
    monkeypatch.setenv("NEMO_SPEECH_INSTRUCTION", "Transcribe verbatim.")
    monkeypatch.setenv("ASR_LANGUAGE", "ja")
    monkeypatch.setenv("ASR_DEVICE", "cuda")
    monkeypatch.setenv("ASR_DEVICE_INDEX", "1")
    cfg = load_config(tmp_path / "unused.env")
    cmd = nemo_command(
        Path("/tmp/sample.wav"),
        cfg,
        NemoSpeechModel(binary="/opt/nemo/bin/nemo-speech"),
        diarize=True,
    )
    assert cmd == [
        "/opt/nemo/bin/nemo-speech",
        "transcribe",
        "/tmp/sample.wav",
        "--model",
        str(root / "nemotron" / "binaries" / "decoder.gguf"),
        "--format",
        "json",
        "--config",
        str(root / "nemotron" / "profiles" / "nemotron.yaml"),
        "--asr.salm.dflash_path",
        str(root / "nemotron" / "binaries" / "dflash.gguf"),
        "-l",
        "ja",
        "--gpu",
        "1",
        "--instruction",
        "Transcribe verbatim.",
        "--diarize",
    ]


def test_segments_from_nemo_groups_words_speakers_and_punctuation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ASR_SPLIT_MAX_CHARS", "20")
    monkeypatch.setenv("ASR_SPLIT_MAX_DURATION", "7")
    cfg = load_config(tmp_path / "unused.env")
    payload = {
        "text": "Hello world. How are you?",
        "duration": 3.0,
        "words": [
            {"word": "Hello", "start": 0.0, "end": 0.5},
            {"word": "world.", "start": 0.5, "end": 1.0},
            {"word": "How", "start": 1.2, "end": 1.5, "speaker": 1},
            {"word": "are", "start": 1.5, "end": 1.8, "speaker": 1},
            {"word": "you?", "start": 1.8, "end": 2.1, "speaker": 2},
        ],
    }
    segments = segments_from_nemo(payload, cfg)
    assert [s.text for s in segments] == ["Hello world.", "How are", "you?"]
    assert [(s.start, s.end, s.speaker) for s in segments] == [
        (0.0, 1.0, None),
        (1.2, 1.8, "A"),
        (1.8, 2.1, "B"),
    ]


def test_segments_from_nemo_falls_back_to_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ASR_SPLIT_MAX_CHARS", "20")
    cfg = load_config(tmp_path / "unused.env")
    segments = segments_from_nemo({"text": "  hello  ", "duration": 2.5, "words": []}, cfg)
    assert [(s.start, s.end, s.text) for s in segments] == [(0.0, 2.5, "hello")]


def test_transcribe_uses_nemo_runtime_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ASR_BACKEND", "nemo-speech")
    monkeypatch.setenv("ASR_MODEL", str(tmp_path / "decoder.gguf"))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path))
    cfg = load_config(tmp_path / "unused.env")
    captured: dict[str, list[str]] = {}

    class Done:
        returncode = 0
        stdout = '{"text":"hello","duration":1.0,"words":[{"word":"hello","start":0.0,"end":1.0}]}'
        stderr = ""

    def fake_run(cmd: list[str], **kwargs: object) -> Done:
        captured["cmd"] = cmd
        assert kwargs["capture_output"] is True
        assert kwargs["text"] is True
        return Done()

    monkeypatch.setattr("transcriber.asr.subprocess.run", fake_run)
    segments = transcribe(
        Path("/tmp/sample.wav"),
        cfg,
        NemoSpeechModel(binary="nemo-speech"),
    )
    assert [s.text for s in segments] == ["hello"]
    assert captured["cmd"][:3] == ["nemo-speech", "transcribe", "/tmp/sample.wav"]

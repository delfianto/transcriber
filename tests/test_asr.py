import wave
from pathlib import Path

import pytest

from transcriber.asr import (
    NemoSpeechModel,
    default_nemo_instruction,
    nemo_command,
    plan_audio_chunks,
    segments_from_nemo,
    transcribe,
)
from transcriber.config import load_config


def _write_silence_wav(path: Path, seconds: float, rate: int = 16000) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x00" * round(seconds * rate))


def test_nemo_command_maps_config_and_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "models"
    (root / "nemotron").mkdir(parents=True)
    (root / "nemotron" / "nemotron.yaml").write_text("asr: {}\n")
    (root / "nemotron" / "decoder.gguf").write_bytes(b"gguf")
    (root / "nemotron" / "dflash.gguf").write_bytes(b"gguf")
    monkeypatch.setenv("MODELS_DIR", str(root))
    monkeypatch.setenv("ASR_BACKEND", "nemo-speech")
    monkeypatch.setenv("ASR_MODEL", "nemotron/decoder.gguf")
    monkeypatch.setenv("NEMO_SPEECH_CONFIG", "nemotron/nemotron.yaml")
    monkeypatch.setenv("NEMO_SPEECH_DFLASH", "nemotron/dflash.gguf")
    monkeypatch.setenv("NEMO_SPEECH_INSTRUCTION", "Transcribe verbatim.")
    monkeypatch.setenv("ASR_LANGUAGE", "ja")
    monkeypatch.setenv("ASR_DEVICE", "cuda")
    monkeypatch.setenv("ASR_DEVICE_INDEX", "1")
    cfg = load_config(tmp_path / "unused.toml")
    cmd = nemo_command(
        Path("/tmp/sample.wav"),
        cfg,
        NemoSpeechModel(binary="/usr/bin/nemo-speech"),
        diarize=True,
    )
    assert cmd == [
        "/usr/bin/nemo-speech",
        "transcribe",
        "/tmp/sample.wav",
        "--model",
        str(root / "nemotron" / "decoder.gguf"),
        "--format",
        "json",
        "--config",
        str(root / "nemotron" / "nemotron.yaml"),
        "--asr.salm.dflash_path",
        str(root / "nemotron" / "dflash.gguf"),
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
    cfg = load_config(tmp_path / "unused.toml")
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
    cfg = load_config(tmp_path / "unused.toml")
    segments = segments_from_nemo({"text": "  hello  ", "duration": 2.5, "words": []}, cfg)
    assert [(s.start, s.end, s.text) for s in segments] == [(0.0, 2.5, "hello")]


def test_segments_from_nemo_falls_back_to_approximate_cues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ASR_SPLIT_MAX_CHARS", "10")
    monkeypatch.setenv("ASR_SPLIT_MAX_DURATION", "2.0")
    cfg = load_config(tmp_path / "unused.toml")
    text = "あいうえおかきくけこ" * 6
    segments = segments_from_nemo({"text": text, "duration": 12.0, "words": []}, cfg)
    assert "".join(s.text for s in segments) == text
    assert len(segments) > 1
    assert all(s.end > s.start for s in segments)
    assert segments[0].start == 0.0
    assert segments[-1].end == 12.0
    assert all(len(s.text) <= 10 for s in segments)


def test_transcribe_uses_nemo_runtime_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ASR_BACKEND", "nemo-speech")
    monkeypatch.setenv("ASR_MODEL", str(tmp_path / "decoder.gguf"))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path))
    monkeypatch.setenv("ASR_VAD", "false")
    wav = tmp_path / "sample.wav"
    _write_silence_wav(wav, 0.5)
    cfg = load_config(tmp_path / "unused.toml")
    captured: dict[str, list[str]] = {}

    class Done:
        returncode = 0
        stdout = '{"text":"hello","duration":1.0,"words":[{"word":"hello","start":0.0,"end":0.5}]}'
        stderr = ""

    def fake_run(cmd: list[str], **kwargs: object) -> Done:
        captured["cmd"] = cmd
        assert kwargs["capture_output"] is True
        assert kwargs["text"] is True
        return Done()

    monkeypatch.setattr("transcriber.asr.subprocess.run", fake_run)
    segments = transcribe(
        wav,
        cfg,
        NemoSpeechModel(binary="nemo-speech"),
    )
    assert [s.text for s in segments] == ["hello"]
    assert captured["cmd"][:3] == ["nemo-speech", "transcribe", str(wav)]


def test_plan_audio_chunks_balances_long_files() -> None:
    assert plan_audio_chunks(600.0, 1500.0) == [(0.0, 600.0)]
    chunks = plan_audio_chunks(8873.0, 1500.0)
    assert len(chunks) == 6
    assert chunks[0][0] == 0.0
    assert chunks[-1][1] == 8873.0
    assert all(end - start <= 1500.0 for start, end in chunks)
    assert (
        max(end - start for start, end in chunks) - min(end - start for start, end in chunks) < 1e-6
    )
    short_over = plan_audio_chunks(1501.0, 1500.0)
    assert len(short_over) == 2
    assert short_over == [(0.0, 750.5), (750.5, 1501.0)]


def test_transcribe_nemo_chunks_long_audio_and_offsets_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ASR_BACKEND", "nemo-speech")
    monkeypatch.setenv("ASR_MODEL", str(tmp_path / "decoder.gguf"))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path))
    monkeypatch.setenv("ASR_VAD", "false")
    monkeypatch.setattr("transcriber.asr.NEMO_MAX_CHUNK_SECONDS", 1.0)
    wav = tmp_path / "long.wav"
    _write_silence_wav(wav, 2.5)
    cfg = load_config(tmp_path / "unused.toml")
    paths: list[Path] = []
    durations: list[float] = []

    class Done:
        returncode = 0
        stdout = '{"text":"hello","duration":0.8,"words":[{"word":"hello","start":0.1,"end":0.2}]}'
        stderr = ""

    def fake_run(cmd: list[str], **kwargs: object) -> Done:
        assert kwargs["capture_output"] is True
        chunk = Path(cmd[2])
        paths.append(chunk)
        with wave.open(str(chunk), "rb") as handle:
            durations.append(handle.getnframes() / handle.getframerate())
        return Done()

    monkeypatch.setattr("transcriber.asr.subprocess.run", fake_run)
    segments = transcribe(
        wav,
        cfg,
        NemoSpeechModel(binary="nemo-speech"),
    )
    assert len(paths) == 3
    assert len(set(paths)) == 3
    assert sum(durations) == pytest.approx(2.5, abs=1e-3)
    assert all(duration <= 1.0 for duration in durations)
    assert [round(s.start, 3) for s in segments] == [0.1, 0.933, 1.767]
    assert [s.text for s in segments] == ["hello", "hello", "hello"]
    assert all(not path.exists() for path in paths)


def test_nemo_command_uses_language_instruction_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ASR_LANGUAGE", "ja")
    monkeypatch.delenv("NEMO_SPEECH_INSTRUCTION", raising=False)
    cfg = load_config(tmp_path / "unused.toml")
    cmd = nemo_command(
        Path("/tmp/sample.wav"),
        cfg,
        NemoSpeechModel(binary="nemo-speech"),
    )
    instruction = default_nemo_instruction("ja")
    assert instruction is not None
    assert "Language: Japanese." in instruction
    idx = cmd.index("--instruction")
    assert "Language: Japanese." in cmd[idx + 1]
    assert "Ignore background music and non-speech sounds." in cmd[idx + 1]


def test_nemo_fallback_uses_speech_regions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ASR_SPLIT_MAX_CHARS", "20")
    monkeypatch.setenv("ASR_SPLIT_MAX_DURATION", "3")
    cfg = load_config(tmp_path / "unused.toml")
    text = "あいうえおかきくけこ" * 10
    segments = segments_from_nemo(
        {"text": text, "duration": 60.0, "words": []},
        cfg,
        speech_regions=[(10.0, 20.0), (35.0, 45.0)],
    )
    assert segments
    assert "".join(s.text for s in segments) == text
    for seg in segments:
        assert any(
            region_start <= seg.start and seg.end <= region_end
            for region_start, region_end in [(10.0, 20.0), (35.0, 45.0)]
        )


def test_nemo_vad_trims_silence_and_offsets_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ASR_BACKEND", "nemo-speech")
    monkeypatch.setenv("ASR_MODEL", str(tmp_path / "decoder.gguf"))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path))
    monkeypatch.setenv("ASR_VAD", "true")
    wav = tmp_path / "sample.wav"
    _write_silence_wav(wav, 2.0)
    cfg = load_config(tmp_path / "unused.toml")
    durations: list[float] = []

    class Done:
        returncode = 0
        stdout = '{"text":"hello","duration":0.8,"words":[{"word":"hello","start":0.1,"end":0.2}]}'
        stderr = ""

    def fake_vad(audio: object, rate: int) -> list[tuple[float, float]]:
        assert audio is not None
        assert rate == 16000
        return [(1.0, 1.8)]

    def fake_run(cmd: list[str], **kwargs: object) -> Done:
        assert kwargs["capture_output"] is True
        with wave.open(cmd[2], "rb") as handle:
            durations.append(handle.getnframes() / handle.getframerate())
        return Done()

    monkeypatch.setattr("transcriber.asr._speech_intervals", fake_vad)
    monkeypatch.setattr("transcriber.asr.subprocess.run", fake_run)
    segments = transcribe(wav, cfg, NemoSpeechModel(binary="nemo-speech"))
    assert durations == [pytest.approx(0.8)]
    assert [round(s.start, 3) for s in segments] == [1.1]
    assert [round(s.end, 3) for s in segments] == [1.2]

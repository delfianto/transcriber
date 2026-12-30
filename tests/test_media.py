from pathlib import Path

import pytest

from transcriber.media import DEFAULT_MEDIA_FORMATS, MediaError, validate_media_format


def test_default_formats_include_common_audio_and_video() -> None:
    for fmt in ("wav", "mp3", "flac", "m4a", "ogg", "opus", "mp4", "mkv", "mov", "webm"):
        assert fmt in DEFAULT_MEDIA_FORMATS


def test_validate_media_format_accepts_audio_and_video_case_insensitively() -> None:
    assert validate_media_format(Path("clip.MP3"), ("mp3", "mp4")) == "mp3"
    assert validate_media_format(Path("music.flac"), ("flac", "mp4")) == "flac"
    assert validate_media_format(Path("movie.MKV"), ("mp3", "mkv")) == "mkv"


def test_validate_media_format_rejects_unknown_and_extensionless() -> None:
    with pytest.raises(MediaError, match="unsupported input format"):
        validate_media_format(Path("payload.exe"), ("mp3", "mp4"))
    with pytest.raises(MediaError, match="no extension"):
        validate_media_format(Path("clip"), ("mp3", "mp4"))

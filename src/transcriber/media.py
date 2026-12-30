"""ffmpeg/ffprobe helpers: audio extraction with on-disk cache."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

MIN_WAV_BYTES = 1024
MAX_FORMATS = 32
DEFAULT_MEDIA_FORMATS: tuple[str, ...] = (
    # audio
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
    # video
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
_FORMAT_RE = re.compile(r"^[a-z0-9]{1,10}$")


class MediaError(RuntimeError):
    pass


def normalize_formats(values: Sequence[str]) -> tuple[str, ...]:
    """Lowercase, strip leading dots/whitespace, validate and deduplicate formats."""

    normalized: list[str] = []
    for raw in values:
        value = raw.strip().lower().lstrip(".")
        if not value:
            raise ValueError("format entries must not be empty")
        if not _FORMAT_RE.fullmatch(value):
            raise ValueError(f"invalid format entry {raw!r}; use alphanumeric extensions only")
        if value not in normalized:
            normalized.append(value)
    if not normalized:
        raise ValueError("formats list must not be empty")
    if len(normalized) > MAX_FORMATS:
        raise ValueError(f"formats list may contain at most {MAX_FORMATS} entries")
    return tuple(normalized)


def validate_media_format(media: Path, formats: Collection[str]) -> str:
    """Return the normalized extension if it is in the allowed format list."""

    suffix = media.suffix.lower().lstrip(".")
    if not suffix:
        supported = ", ".join(sorted(formats))
        raise MediaError(f"input file has no extension; supported formats: {supported}")
    if suffix not in formats:
        supported = ", ".join(sorted(formats))
        raise MediaError(f"unsupported input format '.{suffix}'; supported formats: {supported}")
    return suffix


@dataclass(frozen=True)
class MediaInfo:
    path: Path
    duration: float
    has_audio: bool


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def probe(media: Path, ffprobe: str = "ffprobe") -> MediaInfo:
    if not media.is_file():
        raise MediaError(f"not a file: {media}")
    proc = _run(
        [
            ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(media),
        ]
    )
    if proc.returncode != 0:
        raise MediaError(f"ffprobe failed: {proc.stderr.strip()[:300]}")
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams", [])
    duration = float(data.get("format", {}).get("duration") or 0.0)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    return MediaInfo(path=media, duration=duration, has_audio=has_audio)


def _cache_key(media: Path) -> str:
    stat = media.stat()
    raw = f"{media.resolve()}:{stat.st_size}:{int(stat.st_mtime)}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def extract_audio(  # noqa: PLR0913
    media: Path,
    cache_dir: Path,
    ffmpeg: str = "ffmpeg",
    *,
    sample_rate: int = 16000,
    cache: bool = True,
    keep: bool = False,
) -> Path:
    """Extract a mono 16 kHz PCM wav, cached by source path+size+mtime."""

    if shutil.which(ffmpeg) is None and not Path(ffmpeg).exists():
        raise MediaError(f"ffmpeg not found: {ffmpeg}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{media.stem}.{_cache_key(media)}.{sample_rate}.wav"
    if cache and target.is_file() and target.stat().st_size > MIN_WAV_BYTES:
        return target

    proc = _run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(media),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(target),
        ]
    )
    if proc.returncode != 0 or not target.is_file():
        target.unlink(missing_ok=True)
        raise MediaError(f"ffmpeg extraction failed: {proc.stderr.strip()[:300]}")
    if not keep and not cache:
        pass  # caller may delete; kept simple on purpose
    return target

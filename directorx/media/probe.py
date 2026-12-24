from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from .models import MediaAsset, MediaKind

SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".tiff", ".bmp", ".heic"}
SUPPORTED_AUDIO_SUFFIXES = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}
SUPPORTED_VIDEO_SUFFIXES = {
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
    ".webm",
    ".m4v",
    ".mpg",
    ".mpeg",
    ".ts",
}
SUPPORTED_SUFFIXES = (
    SUPPORTED_VIDEO_SUFFIXES | SUPPORTED_AUDIO_SUFFIXES | SUPPORTED_IMAGE_SUFFIXES
)
KIND_BY_SUFFIX = {
    **{suffix: "video" for suffix in SUPPORTED_VIDEO_SUFFIXES},
    **{suffix: "audio" for suffix in SUPPORTED_AUDIO_SUFFIXES},
    **{suffix: "image" for suffix in SUPPORTED_IMAGE_SUFFIXES},
}


def media_kind(path: Path) -> MediaKind | None:
    return KIND_BY_SUFFIX.get(path.suffix.lower())


def media_fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iso_mtime_ns(path: Path) -> str | None:
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    import datetime as _dt

    return _dt.datetime.fromtimestamp(mtime, tz=_dt.UTC).isoformat()


def _probe_media(path: Path, kind: MediaKind) -> dict[str, Any]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(result.stdout or "{}")
    streams = payload.get("streams") or []
    metadata: dict[str, Any] = {}
    if kind == "image":
        pixels = next(
            (stream for stream in streams if stream.get("codec_type") == "video"),
            None,
        )
        if pixels:
            metadata["width"] = _positive_int(pixels.get("width"))
            metadata["height"] = _positive_int(pixels.get("height"))
        return metadata
    video = next(
        (stream for stream in streams if stream.get("codec_type") == "video"),
        None,
    )
    audio = next(
        (stream for stream in streams if stream.get("codec_type") == "audio"), None
    )
    if kind == "video" and video is not None:
        metadata["width"] = _positive_int(video.get("width"))
        metadata["height"] = _positive_int(video.get("height"))
        metadata["fps"] = _parse_rate(
            video.get("avg_frame_rate") or video.get("r_frame_rate")
        )
        metadata["codec"] = video.get("codec_name")
        metadata["rotation"] = _rotation(video)
    if audio is not None:
        metadata["audio_channels"] = _positive_int(audio.get("channels"))
    if kind == "audio" and audio is not None:
        metadata["codec"] = audio.get("codec_name")
    duration = _positive_float((payload.get("format") or {}).get("duration"))
    if duration is None and video is not None:
        duration = _positive_float(video.get("duration"))
    if duration is None and audio is not None:
        duration = _positive_float(audio.get("duration"))
    if duration is not None:
        metadata["duration_s"] = duration
    if duration is None and kind in {"video", "audio"}:
        raise ValueError(f"Could not determine media duration for {path}")
    return metadata


def describe_asset(asset: MediaAsset) -> str:
    parts = [asset.id, asset.kind, asset.title]
    if asset.duration_s is not None and asset.kind != "image":
        parts.append(f"{_format_duration(asset.duration_s)}")
    if asset.resolution:
        parts.append(asset.resolution)
    if asset.fps:
        parts.append(f"{asset.fps:g}fps")
    if asset.audio_channels:
        parts.append(f"{asset.audio_channels}ch")
    if asset.tags:
        parts.append("tags=" + ",".join(asset.tags))
    if asset.status == "offline":
        parts.append("OFFLINE")
    return " | ".join(parts)


def _positive_int(value: Any) -> int | None:
    try:
        result = int(value)
    except (TypeError, ValueError):
        return None
    return result if result > 0 else None


def _positive_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if result > 0 else None


def _parse_rate(value: Any) -> float | None:
    if not isinstance(value, str) or not value.strip():
        return None
    if "/" in value:
        numerator, _, denominator = value.partition("/")
        try:
            top = float(numerator)
            bottom = float(denominator)
        except ValueError:
            return None
        return top / bottom if bottom else None
    return _positive_float(value)


def _rotation(stream: dict[str, Any]) -> int | None:
    side_data = stream.get("side_data_list") or []
    for item in side_data:
        if "rotation" in item:
            try:
                return int(round(float(item["rotation"])))
            except (TypeError, ValueError):
                pass
    tags = stream.get("tags") or {}
    if "rotate" in tags:
        try:
            return int(round(float(tags["rotate"])))
        except (TypeError, ValueError):
            pass
    return None


def _format_duration(seconds: float) -> str:
    total = int(round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:d}:{minutes:02d}:{secs:02d}"

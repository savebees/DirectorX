"""Content-addressed reuse of expensive TTS segments and exact final renders.

Neither cache trusts a filename, a model label or a previous recording alone.
Inputs are fingerprinted and every hit verifies the stored file before reuse.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def cache_key(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def _atomic_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, raw = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    os.close(fd)
    temporary = Path(raw)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


class SegmentCache:
    """Persist raw per-beat TTS output keyed by the actual TTS configuration."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.hits = 0
        self.misses = 0
        self.reused_beats: list[str] = []

    @staticmethod
    def key(text: str, voice: dict[str, Any]) -> str:
        return cache_key({"kind": "tts-segment-v1", "text": text, "voice": voice})

    def get(self, key: str) -> tuple[Path, dict[str, Any]] | None:
        audio = self.root / f"{key}.wav"
        meta_path = audio.with_suffix(".json")
        if not audio.is_file() or not meta_path.is_file():
            self.misses += 1
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("key") != key
                or meta.get("sha256") != file_digest(audio)
                or meta.get("bytes") != audio.stat().st_size
            ):
                self.misses += 1
                return None
        except (OSError, json.JSONDecodeError, KeyError):
            self.misses += 1
            return None
        self.hits += 1
        return audio, meta

    def put(
        self,
        key: str,
        path: Path,
        *,
        word_timings: list[dict[str, Any]],
        voice: dict[str, Any],
        duration: float,
    ) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        audio = self.root / f"{key}.wav"
        meta = self.root / f"{key}.json"
        _atomic_copy(path, audio)
        body = {
            "key": key,
            "sha256": file_digest(audio),
            "bytes": audio.stat().st_size,
            "word_timings": word_timings,
            "voice": voice,
            "duration_s": duration,
        }
        fd, raw = tempfile.mkstemp(dir=self.root, prefix=f".{key}.", suffix=".json")
        temporary = Path(raw)
        try:
            with temporary.open("w", encoding="utf-8") as stream:
                json.dump(body, stream, ensure_ascii=False)
            os.replace(temporary, meta)
        finally:
            temporary.unlink(missing_ok=True)


class RenderCache:
    """Reuse only a byte-verified final render for identical semantic inputs."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.hits = 0
        self.misses = 0
        self.hit_key: str | None = None

    def key(self, payload: Any) -> str:
        return cache_key(payload)

    def get(self, key: str) -> tuple[Path, Path] | None:
        video = self.root / f"{key}.mp4"
        subtitles = self.root / f"{key}.srt"
        meta_path = self.root / f"{key}.json"
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                not meta.get("subtitles")
                or not subtitles.is_file()
                or subtitles.stat().st_size != meta.get("subtitle_bytes")
                or file_digest(subtitles) != meta.get("subtitle_sha256")
            ):
                raise ValueError("subtitle mismatch")
            if (
                meta.get("video_sha256") != file_digest(video)
                or video.stat().st_size != meta.get("video_bytes")
                or video.stat().st_size == 0
            ):
                raise ValueError("video mismatch")
        except (OSError, json.JSONDecodeError, KeyError, ValueError):
            self.misses += 1
            return None
        self.hits += 1
        self.hit_key = key
        return video, subtitles

    def put(self, key: str, video: Path, subtitles: Path | None) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        cache_video = self.root / f"{key}.mp4"
        cache_subtitle = self.root / f"{key}.srt"
        _atomic_copy(video, cache_video)
        if subtitles is not None:
            _atomic_copy(subtitles, cache_subtitle)
        else:
            cache_subtitle.unlink(missing_ok=True)
        body = {
            "key": key,
            "video_sha256": file_digest(cache_video),
            "video_bytes": cache_video.stat().st_size,
            "subtitles": subtitles is not None,
            "subtitle_sha256": file_digest(cache_subtitle)
            if subtitles is not None
            else None,
            "subtitle_bytes": cache_subtitle.stat().st_size
            if subtitles is not None
            else 0,
        }
        meta_path = self.root / f"{key}.json"
        fd, raw = tempfile.mkstemp(dir=self.root, prefix=f".{key}.", suffix=".json")
        os.close(fd)
        temporary = Path(raw)
        try:
            temporary.write_text(
                json.dumps(body, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            os.replace(temporary, meta_path)
        finally:
            temporary.unlink(missing_ok=True)

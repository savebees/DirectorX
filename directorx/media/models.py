from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


MediaKind = Literal["video", "audio", "image"]
AssetStatus = Literal["available", "offline"]


class MediaSource(StrictModel):
    path: Path
    kind: MediaKind
    label: str = ""

    @field_validator("path", mode="before")
    @classmethod
    def _resolve_path(cls, value: object) -> Path:
        return Path(value).expanduser().resolve()

    @field_validator("path")
    @classmethod
    def _must_be_absolute(cls, value: Path) -> Path:
        if not value.is_absolute():
            raise ValueError("Media source paths must resolve to absolute paths")
        return value

    @field_validator("label")
    @classmethod
    def _strip_label(cls, value: str) -> str:
        return value.strip()


class MediaAsset(StrictModel):
    id: str
    kind: MediaKind
    title: str
    path: Path
    original_path: Path | None = None
    status: AssetStatus = "available"
    duration_s: float | None = Field(default=None, ge=0)
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    fps: float | None = Field(default=None, gt=0)
    codec: str | None = None
    audio_channels: int | None = Field(default=None, ge=0)
    size_bytes: int = Field(ge=0)
    fingerprint: str
    tags: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    rotation: int | None = None
    imported_at: str | None = None
    created_at: str | None = None

    @property
    def resolution(self) -> str | None:
        if self.width and self.height:
            return f"{self.width}x{self.height}"
        return None


class MediaCollection(StrictModel):
    scenes: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    transcripts: list[str] = Field(default_factory=list)
    transcript_terms: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    note_terms: list[str] = Field(default_factory=list)


class MediaSearchHit(StrictModel):
    asset: MediaAsset
    score: float = Field(ge=0, le=1)
    matched_by: list[str] = Field(default_factory=list)
    matched_terms: list[str] = Field(default_factory=list)
    matched_scene_ids: list[str] = Field(default_factory=list)


class ImportReport(StrictModel):
    copied: list[str] = Field(default_factory=list)
    skipped: list[str] = Field(default_factory=list)
    renamed: dict[str, str] = Field(default_factory=dict)
    scanned: int = 0


class MediaImportError(RuntimeError):
    pass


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

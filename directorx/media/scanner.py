from __future__ import annotations

from .ai_ops import MediaAIOperations
from .annotations_ops import MediaAnnotationOperations
from .directory_ops import SUBDIRECTORIES, MediaDirectoryOperations
from .ingest_ops import MediaIngestOperations
from .models import (
    AssetStatus,
    ImportReport,
    MediaAsset,
    MediaCollection,
    MediaImportError,
    MediaKind,
    MediaSearchHit,
    MediaSource,
)
from .probe import (
    KIND_BY_SUFFIX,
    SUPPORTED_AUDIO_SUFFIXES,
    SUPPORTED_IMAGE_SUFFIXES,
    SUPPORTED_SUFFIXES,
    SUPPORTED_VIDEO_SUFFIXES,
    describe_asset,
    media_fingerprint,
    media_kind,
)


class MediaLibrary(
    MediaDirectoryOperations,
    MediaIngestOperations,
    MediaAnnotationOperations,
    MediaAIOperations,
):
    """A self-contained media library that supports several ingestion styles.

    Professional workflows can organize by folder hierarchy, descriptive sidecar
    notes, spreadsheet CSV manifests, or subtitle/SRT files. Once ingested, all
    of these end up in one SQLite catalog with FTS5 search, tags, notes, SHA-256
    fingerprints, availability status, and safe online/offline relinking.
    """

    pass


__all__ = [
    "AssetStatus",
    "ImportReport",
    "MediaAsset",
    "MediaCollection",
    "MediaImportError",
    "MediaKind",
    "MediaLibrary",
    "MediaSearchHit",
    "MediaSource",
    "SUBDIRECTORIES",
    "SUPPORTED_AUDIO_SUFFIXES",
    "SUPPORTED_IMAGE_SUFFIXES",
    "SUPPORTED_SUFFIXES",
    "SUPPORTED_VIDEO_SUFFIXES",
    "KIND_BY_SUFFIX",
    "describe_asset",
    "media_fingerprint",
    "media_kind",
]

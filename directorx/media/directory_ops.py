from __future__ import annotations

import json
import re
import shutil
import sqlite3
from pathlib import Path

from .metadata import (
    _split_terms,
)
from .models import (
    AssetStatus,
    MediaAsset,
    MediaCollection,
    MediaImportError,
)
from .probe import _iso_mtime_ns, media_kind

SUBDIRECTORIES = (
    "videos",
    "audio",
    "images",
    "audio/subtitles",
    "selects",
    "notes",
    "exports",
    "proxies",
    "trash",
    ".directorx",
)


class MediaDirectoryOperations:
    SCHEMA_VERSION = 1

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()
        self.library_dir = self.root / ".directorx"
        self.db_path = self.library_dir / "media.sqlite3"
        self._initialize()

    # ------------------------------------------------------------------
    # Setup and path helpers
    # ------------------------------------------------------------------

    def _initialize(self) -> None:
        if self.root.exists() and not self.root.is_dir():
            raise NotADirectoryError(self.root)
        self.root.mkdir(parents=True, exist_ok=True)
        for subdir in SUBDIRECTORIES:
            (self.root / subdir).mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS assets (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    title TEXT NOT NULL,
                    path TEXT NOT NULL,
                    original_path TEXT,
                    status TEXT NOT NULL DEFAULT 'available',
                    duration_s REAL,
                    width INTEGER,
                    height INTEGER,
                    fps REAL,
                    codec TEXT,
                    audio_channels INTEGER,
                    rotation INTEGER,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    fingerprint TEXT NOT NULL,
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    notes_json TEXT NOT NULL DEFAULT '[]',
                    imported_at TEXT,
                    created_at TEXT,
                    updated_at TEXT
                );
                CREATE TABLE IF NOT EXISTS schema_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS subtitle_cues (
                    asset_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    start_s REAL NOT NULL,
                    end_s REAL NOT NULL,
                    text TEXT NOT NULL,
                    ordinal INTEGER NOT NULL,
                    PRIMARY KEY(asset_id, source, ordinal)
                );
                CREATE INDEX IF NOT EXISTS idx_subtitle_cues_time
                    ON subtitle_cues(asset_id, start_s, end_s);
                CREATE VIRTUAL TABLE IF NOT EXISTS assets_fts USING fts5(
                    id UNINDEXED,
                    title,
                    tags,
                    notes,
                    transcript,
                    extra
                );
                CREATE TABLE IF NOT EXISTS collections (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    title TEXT NOT NULL,
                    filters_json TEXT NOT NULL DEFAULT '{}',
                    asset_ids_json TEXT NOT NULL DEFAULT '[]',
                    created_text TEXT NOT NULL,
                    created_by TEXT NOT NULL DEFAULT '',
                    note TEXT NOT NULL DEFAULT ''
                );
                """
            )
            connection.execute(
                "INSERT OR IGNORE INTO schema_meta VALUES ('schema_version', ?)",
                (str(self.SCHEMA_VERSION),),
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def path_for(self, key: str, *, under: str | None = None) -> Path:
        candidate = Path(key).expanduser()
        if candidate.is_absolute():
            raise ValueError("Attached media paths must stay inside the library")
        resolved = (self.root / candidate).resolve()
        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise ValueError(f"Path escapes media library: {key}") from exc
        if under is not None:
            allowed = (self.root / under).resolve()
            try:
                resolved.relative_to(allowed)
            except ValueError as exc:
                raise ValueError(f"Path must stay under {under}/: {key}") from exc
        return resolved

    def _relative(self, path: Path) -> str:
        resolved = path.expanduser().resolve()
        try:
            return resolved.relative_to(self.root).as_posix()
        except ValueError as exc:
            raise ValueError(
                f"Media path is outside library {self.root}: {path}"
            ) from exc

    # ------------------------------------------------------------------
    # Asset reading and persistence
    # ------------------------------------------------------------------

    def _row_to_asset(
        self, row: sqlite3.Row, *, refresh_status: bool = True
    ) -> MediaAsset:
        path = self.root / row["path"]
        status: AssetStatus = row["status"]
        if refresh_status:
            status = "available" if path.is_file() else "offline"
            if status != row["status"]:
                with self._connect() as connection:
                    connection.execute(
                        "UPDATE assets SET status = ? WHERE id = ?",
                        (status, row["id"]),
                    )
        return MediaAsset(
            id=row["id"],
            kind=row["kind"],
            title=row["title"],
            path=path,
            original_path=(
                self.root / row["original_path"] if row["original_path"] else None
            ),
            status=status,
            duration_s=row["duration_s"],
            width=row["width"],
            height=row["height"],
            fps=row["fps"],
            codec=row["codec"],
            audio_channels=row["audio_channels"],
            rotation=row["rotation"],
            size_bytes=row["size_bytes"],
            fingerprint=row["fingerprint"],
            tags=json.loads(row["tags_json"] or "[]"),
            notes=json.loads(row["notes_json"] or "[]"),
            imported_at=row["imported_at"],
            created_at=row["created_at"],
        )

    def _next_asset_id(self, existing_ids: set[str]) -> str:
        highest = 0
        for value in existing_ids:
            match = re.fullmatch(r"asset-(\d+)", value)
            if match:
                highest = max(highest, int(match.group(1)))
        number = highest + 1
        while f"asset-{number:05d}" in existing_ids:
            number += 1
        return f"asset-{number:05d}"

    def _write_asset(self, asset: MediaAsset) -> None:
        payload = asset.model_dump(mode="json")

        def stored_key(value: Path) -> str:
            resolved = value.expanduser().resolve()
            try:
                return resolved.relative_to(self.root).as_posix()
            except ValueError:
                return str(resolved)

        payload["path"] = stored_key(asset.path)
        payload["original_path"] = (
            stored_key(asset.original_path) if asset.original_path is not None else None
        )
        payload["tags_json"] = json.dumps(asset.tags, ensure_ascii=False)
        payload["notes_json"] = json.dumps(asset.notes, ensure_ascii=False)
        payload["updated_at"] = _iso_mtime_ns(asset.path)
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO assets (
                    id, kind, title, path, original_path, status, duration_s,
                    width, height, fps, codec, audio_channels, rotation,
                    size_bytes, fingerprint, tags_json, notes_json, imported_at,
                    created_at, updated_at
                ) VALUES (
                    :id, :kind, :title, :path, :original_path, :status, :duration_s,
                    :width, :height, :fps, :codec, :audio_channels, :rotation,
                    :size_bytes, :fingerprint, :tags_json, :notes_json, :imported_at,
                    :created_at, :updated_at
                )
                ON CONFLICT(id) DO UPDATE SET
                    kind=excluded.kind, title=excluded.title, path=excluded.path,
                    original_path=excluded.original_path, status=excluded.status,
                    duration_s=excluded.duration_s, width=excluded.width,
                    height=excluded.height, fps=excluded.fps, codec=excluded.codec,
                    audio_channels=excluded.audio_channels, rotation=excluded.rotation,
                    size_bytes=excluded.size_bytes, fingerprint=excluded.fingerprint,
                    tags_json=excluded.tags_json, notes_json=excluded.notes_json,
                    imported_at=excluded.imported_at, created_at=excluded.created_at,
                    updated_at=excluded.updated_at
                """,
                payload,
            )
        self._reindex_fts(asset.id)

    def _transcript_text(self, asset_id: str) -> str:
        path = self._collection_path(asset_id, "transcripts.jsonl")
        if not path.is_file():
            return ""
        chunks = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = payload.get("text") if isinstance(payload, dict) else None
            if isinstance(text, str):
                chunks.append(text)
        return " ".join(chunks)

    def _extra_text(self, asset_id: str) -> str:
        parts: list[str] = []
        path = self._collection_path(asset_id, "extra.json")
        if path.is_file():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                payload = {}
            if isinstance(payload, dict):
                parts.extend(
                    str(value)
                    for key, value in payload.items()
                    if key != "scenes" and isinstance(value, (str, int, float))
                )
        scene_path = self._collection_path(asset_id, "scenes.jsonl")
        if scene_path.is_file():
            for line in scene_path.read_text(encoding="utf-8").splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(item, dict):
                    continue
                for key, value in item.items():
                    if key in {"scene_id", "id", "provenance"}:
                        continue
                    if isinstance(value, (str, int, float)):
                        parts.append(str(value))
                    elif isinstance(value, list):
                        parts.extend(str(part) for part in value)
                        parts.extend(
                            _split_terms(" ".join(str(part) for part in value))
                        )
        return " ".join(parts)

    def _reindex_fts(self, asset_id: str) -> None:
        """Rebuild one FTS row from catalog metadata plus collection text."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM assets WHERE id = ?", (asset_id,)
            ).fetchone()
            if row is None:
                return
            asset = self._row_to_asset(row, refresh_status=False)
            collection = self._read_collection(asset_id)
            connection.execute("DELETE FROM assets_fts WHERE id = ?", (asset_id,))
            connection.execute(
                "INSERT INTO assets_fts VALUES (?, ?, ?, ?, ?, ?)",
                (
                    asset_id,
                    asset.title,
                    " ".join(asset.tags),
                    " ".join(asset.notes),
                    " ".join(collection.transcripts),
                    " ".join(
                        (
                            *collection.transcript_terms,
                            *collection.note_terms,
                            self._extra_text(asset_id),
                        )
                    ),
                ),
            )

    def _rebuild_asset_index(self, asset_id: str) -> None:
        """Reconstruct cue rows and FTS from persisted catalog/collection data."""
        self._recache_subtitle_cues(asset_id)
        self._reindex_fts(asset_id)

    def _collection_dir(self, asset_id: str) -> Path:
        return self.root / ".directorx" / "assets" / asset_id

    def _collection_path(self, asset_id: str, filename: str) -> Path:
        return self._collection_dir(asset_id) / filename

    def _recache_subtitle_cues(self, asset_id: str) -> None:
        """Rebuild cue rows from subtitle transcript entries for this asset."""
        from .cues import cue_text, parse_subtitle_cues

        transcript_path = self._collection_path(asset_id, "transcripts.jsonl")
        if not transcript_path.is_file():
            with self._connect() as db:
                db.execute("DELETE FROM subtitle_cues WHERE asset_id=?", (asset_id,))
            return
        rows: list[tuple[object, ...]] = []
        for line in transcript_path.read_text(encoding="utf-8").splitlines():
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict) or not isinstance(
                payload.get("text"), str
            ):
                continue
            source = str(payload.get("source", ""))
            raw = payload.get("cues")
            # Clips carry already-parsed subtitle spans from their source. A
            # provenance label such as clip:<asset>:<start> is not a filename.
            if not source.lower().endswith((".srt", ".vtt")) and not isinstance(
                raw, list
            ):
                continue
            raw = payload.get("cues")
            if isinstance(raw, list):
                cues = []
                from .cues import SubtitleCue

                try:
                    cues = [
                        SubtitleCue(float(item[0]), float(item[1]), str(item[2]))
                        for item in raw
                    ]
                    cues = [
                        cue
                        for cue in cues
                        if cue.start_s >= 0 and cue.end_s > cue.start_s
                    ]
                except (TypeError, ValueError, IndexError):
                    cues = []
            else:
                cues = parse_subtitle_cues(
                    payload["text"], vtt=source.lower().endswith(".vtt")
                )
            if not cues:
                # Older records contain flattened text only. A source sidecar can
                # still be recovered when present; never fabricate timestamps.
                candidate = Path(source)
                if candidate.is_file():
                    cues = parse_subtitle_cues(
                        candidate.read_text(encoding="utf-8-sig", errors="replace"),
                        vtt=candidate.suffix.lower() == ".vtt",
                    )
            rows.extend(
                (asset_id, source, cue.start_s, cue.end_s, cue.text, ordinal)
                for ordinal, cue in enumerate(cues)
                if cue_text([cue])
            )
        with self._connect() as db:
            db.execute("DELETE FROM subtitle_cues WHERE asset_id=?", (asset_id,))
            db.executemany("INSERT INTO subtitle_cues VALUES (?,?,?,?,?,?)", rows)

    def subtitle_cues(self, asset_id: str) -> list[dict[str, object]]:
        """Timed cues for this media; legacy text-only imports have none."""
        with self._connect() as db:
            rows = db.execute(
                "SELECT source,start_s,end_s,text,ordinal FROM subtitle_cues "
                "WHERE asset_id=? ORDER BY start_s, ordinal, source",
                (asset_id,),
            ).fetchall()
        if not rows:
            self._recache_subtitle_cues(asset_id)
            with self._connect() as db:
                rows = db.execute(
                    "SELECT source,start_s,end_s,text,ordinal FROM subtitle_cues "
                    "WHERE asset_id=? ORDER BY start_s, ordinal, source",
                    (asset_id,),
                ).fetchall()
        return [
            {
                "start_s": row["start_s"],
                "end_s": row["end_s"],
                "text": row["text"],
                "source": row["source"],
            }
            for row in rows
        ]

    def _read_collection(self, asset_id: str) -> MediaCollection:
        directory = self._collection_dir(asset_id)
        scenes: list[str] = []
        scene_path = directory / "scenes.jsonl"
        if scene_path.is_file():
            for line in scene_path.read_text(encoding="utf-8").splitlines():
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict):
                    for key in ("scene_id", "id"):
                        value = payload.get(key)
                        if isinstance(value, str):
                            scenes.append(value)
                            break
        transcript_chunks: list[str] = []
        transcript_terms: set[str] = set()
        transcript_path = directory / "transcripts.jsonl"
        if transcript_path.is_file():
            for line in transcript_path.read_text(encoding="utf-8").splitlines():
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, dict):
                    continue
                text = payload.get("text")
                if not isinstance(text, str):
                    continue
                transcript_chunks.append(text)
                terms = payload.get("terms")
                if isinstance(terms, list):
                    transcript_terms.update(
                        str(term).casefold() for term in terms if str(term).strip()
                    )
        note_terms: set[str] = set()
        note_terms_path = directory / "note-terms.json"
        if note_terms_path.is_file():
            try:
                payload = json.loads(note_terms_path.read_text(encoding="utf-8"))
                if isinstance(payload, list):
                    note_terms.update(
                        str(term).casefold() for term in payload if str(term).strip()
                    )
            except json.JSONDecodeError:
                pass
        return MediaCollection(
            scenes=scenes,
            transcripts=transcript_chunks,
            transcript_terms=sorted(transcript_terms),
            note_terms=sorted(note_terms),
        )

    # ------------------------------------------------------------------
    # Adding media: folder scan, individual path, copy into library
    # ------------------------------------------------------------------

    def _find_existing(
        self, path: Path, fingerprint: str, *, allow_semantic: bool = False
    ) -> sqlite3.Row | None:
        relative = self._relative(path)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM assets WHERE path = ?", (relative,)
            ).fetchone()
            if row is not None:
                return row
        if allow_semantic:
            return self._find_imported_match(path, fingerprint)
        return None

    def _find_imported_match(self, path: Path, fingerprint: str) -> sqlite3.Row | None:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM assets WHERE fingerprint = ? ORDER BY id",
                (fingerprint,),
            ).fetchall()
        if len(rows) == 1:
            row = rows[0]
            existing = self.root / row["path"]
            if not existing.exists():
                return row
        for row in rows:
            if row["title"] == path.stem and row["kind"] == media_kind(path):
                existing = self.root / row["path"]
                if not existing.exists() or existing.resolve() == path.resolve():
                    return row
        return None

    def _destination_for(self, relative: Path, mode: str) -> Path:
        destination = self.root / relative
        if destination.resolve() == relative:
            raise MediaImportError("Refusing to import an existing library root")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            return destination
        stem = destination.stem
        suffix = destination.suffix
        parent = destination.parent
        number = 1
        while True:
            candidate = parent / f"{stem}-{number}{suffix}"
            if not candidate.exists():
                return candidate
            number += 1

    def _transfer(self, source: Path, destination: Path, mode: str) -> Path:
        if source.resolve() == destination.resolve():
            if mode == "move":
                raise MediaImportError("Cannot move a file onto itself")
            return destination
        if mode == "link":
            try:
                destination.hardlink_to(source)
            except OSError:
                shutil.copy2(source, destination)
        elif mode == "move":
            shutil.move(str(source), str(destination))
        else:
            shutil.copy2(source, destination)
        return destination

    # ------------------------------------------------------------------
    # Browse, search, status and relinking
    # ------------------------------------------------------------------

    def _asset_for_key(self, key: str | None) -> MediaAsset | None:
        if key is None or not str(key).strip():
            return None
        cleaned = str(key).strip()
        with self._connect() as connection:
            for column in ("id", "path"):
                row = connection.execute(
                    f"SELECT * FROM assets WHERE {column} = ?", (cleaned,)
                ).fetchone()
                if row is not None:
                    return self._row_to_asset(row)
            normalized = self.path_for(cleaned)
            relative = normalized.relative_to(self.root).as_posix()
            row = connection.execute(
                "SELECT * FROM assets WHERE path = ?", (relative,)
            ).fetchone()
            if row is not None:
                return self._row_to_asset(row)
        if Path(cleaned).exists():
            return self.add(cleaned)
        return None

    def _assets_in_folder(self, folder: str) -> list[MediaAsset]:
        directory = self.path_for(folder)
        assets = self.list_assets(refresh=False)
        return [
            asset
            for asset in assets
            if asset.path == directory or directory in asset.path.parents
        ]

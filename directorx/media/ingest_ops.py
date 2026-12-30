from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Literal

from .metadata import _dedupe, _normalise_tags, _tokens
from .models import (
    AssetStatus,
    ImportReport,
    MediaAsset,
    MediaCollection,
    MediaImportError,
    MediaKind,
    MediaSearchHit,
)
from .probe import (
    SUPPORTED_SUFFIXES,
    _iso_mtime_ns,
    _probe_media,
    media_fingerprint,
    media_kind,
)


class MediaIngestOperations:
    def scan(
        self,
        source: Path | None = None,
        *,
        recursive: bool = True,
        tags: list[str] | None = None,
        notes: list[str] | None = None,
        include_offline: bool = False,
    ) -> list[MediaAsset]:
        """Register supported media already inside the library.

        With ``source`` set, every supported file under that library-relative
        folder or absolute path inside the library is scanned. The method is
        idempotent: unchanged media reuse existing asset ids and annotations.
        """
        if source is None:
            search_root = self.root
        else:
            if Path(source).is_absolute():
                search_root = Path(source).expanduser().resolve()
                search_root.relative_to(self.root)
            else:
                search_root = self.path_for(str(source))
        if not search_root.exists():
            return []
        candidates: list[Path] = []
        if search_root.is_file():
            candidates = [search_root]
        else:
            iterator = search_root.rglob("*") if recursive else search_root.glob("*")
            for path in iterator:
                if not path.is_file():
                    continue
                try:
                    relative = path.resolve().relative_to(self.root)
                except ValueError:
                    continue
                if relative.parts and (
                    relative.parts[0]
                    in {".directorx", "exports", "proxies", "trash", "selects", "notes"}
                    or relative.name.startswith(".")
                ):
                    continue
                if path.suffix.lower() in SUPPORTED_SUFFIXES:
                    candidates.append(path)
        candidates.sort(key=lambda item: item.relative_to(self.root).as_posix())
        results: list[MediaAsset] = []
        for path in candidates:
            results.append(self._index_file(path, tags=tags, notes=notes))
        return results

    def _index_file(
        self,
        path: Path,
        *,
        tags: list[str] | None = None,
        notes: list[str] | None = None,
        asset_id: str | None = None,
        keep_existing_annotations: bool = True,
    ) -> MediaAsset:
        path = path.expanduser().resolve()
        self._relative(path)
        kind = media_kind(path)
        if kind is None:
            raise MediaImportError(f"Unsupported media type: {path}")
        if not path.is_file():
            raise MediaImportError(f"Media file does not exist: {path}")
        fingerprint = media_fingerprint(path)
        row = self._find_existing(path, fingerprint)
        existing_by_id = None
        if asset_id is not None:
            with self._connect() as connection:
                existing_by_id = connection.execute(
                    "SELECT * FROM assets WHERE id = ?", (asset_id,)
                ).fetchone()
        if row is not None and row["fingerprint"] != fingerprint:
            import datetime as _dt

            stamp = _dt.datetime.now(_dt.UTC).strftime("%Y%m%dT%H%M%S")
            archive_id = f"{row['id']}-v{stamp}"
            with self._connect() as connection:
                existing_ids = {
                    item[0] for item in connection.execute("SELECT id FROM assets")
                }
            if archive_id in existing_ids:
                archive_id += "-2"
            with self._connect() as connection:
                connection.execute(
                    "UPDATE assets SET id = ? WHERE id = ?",
                    (archive_id, row["id"]),
                )
                connection.execute(
                    "UPDATE assets_fts SET id = ? WHERE id = ?",
                    (archive_id, row["id"]),
                )
            row = None
        try:
            probe = _probe_media(path, kind)
        except (subprocess.CalledProcessError, ValueError, FileNotFoundError) as exc:
            raise MediaImportError(f"Could not inspect media {path}: {exc}") from exc
        existing_tags = list(tags or [])
        existing_notes = list(notes or [])
        if row is not None:
            if keep_existing_annotations:
                existing_tags = _normalise_tags(
                    [*json.loads(row["tags_json"] or "[]"), *existing_tags]
                )
                existing_notes = _dedupe(
                    [*json.loads(row["notes_json"] or "[]"), *existing_notes]
                )
            created_at = row["created_at"]
            imported_at = row["imported_at"]
        else:
            created_at = _iso_mtime_ns(path)
            imported_at = created_at
            existing_tags = _normalise_tags(existing_tags)
            existing_notes = _dedupe(existing_notes)
        if existing_by_id is not None and row is None:
            identifier = str(existing_by_id["id"])
        elif row is not None:
            identifier = str(row["id"])
        elif asset_id is not None:
            identifier = asset_id
        else:
            with self._connect() as connection:
                ids = {item[0] for item in connection.execute("SELECT id FROM assets")}
            identifier = self._next_asset_id(ids)
        asset = MediaAsset(
            id=identifier,
            kind=kind,
            # Existing titles are human annotations; rescanning must not reset
            # a captioned or hand-named asset back to its filename.
            title=(
                str(row["title"])
                if row is not None and str(row["title"]).strip()
                else path.stem
            ),
            path=path,
            status="available",
            duration_s=probe.get("duration_s"),
            width=probe.get("width"),
            height=probe.get("height"),
            fps=probe.get("fps"),
            codec=probe.get("codec"),
            audio_channels=probe.get("audio_channels"),
            rotation=probe.get("rotation"),
            size_bytes=path.stat().st_size,
            fingerprint=fingerprint,
            tags=existing_tags,
            notes=existing_notes,
            imported_at=imported_at,
            created_at=created_at,
        )
        self._write_asset(asset)
        self._collect_transcript_sidecar(self._asset_for_key(identifier) or asset)
        return self._asset_for_key(identifier) or asset

    def add(
        self,
        path: Path | str,
        *,
        tags: list[str] | None = None,
        notes: list[str] | None = None,
        asset_id: str | None = None,
    ) -> MediaAsset:
        """Catalog a media path inside the library or reference an external one.

        Relative paths resolve inside the library, while absolute paths outside
        the library are referenced in place, matching professional NLE media-link
        bins; files are never silently copied or moved.
        """
        key = str(path)
        if Path(key).expanduser().is_absolute():
            actual = Path(key).expanduser().resolve()
            if not actual.is_file():
                raise MediaImportError(f"Media file does not exist: {actual}")
            if not actual.is_relative_to(self.root):
                return self._external_asset(actual, tags=tags, notes=notes)
        else:
            actual = self.path_for(key)
        return self._index_file(actual, tags=tags, notes=notes, asset_id=asset_id)

    def ingest(
        self,
        input_path: Path,
        *,
        mode: Literal["copy", "move", "link"] = "copy",
        tags: list[str] | None = None,
        notes: list[str] | None = None,
    ) -> ImportReport:
        source = input_path.expanduser().resolve()
        if not source.exists():
            raise MediaImportError(f"Input path does not exist: {source}")
        if mode not in {"copy", "move", "link"}:
            raise ValueError("mode must be copy, move, or link")
        report = ImportReport()
        candidates: list[Path]
        if source.is_file():
            candidates = [source]
        else:
            candidates = sorted(
                (
                    path
                    for path in source.rglob("*")
                    if path.is_file()
                    and path.suffix.lower() in SUPPORTED_SUFFIXES
                    and not any(
                        part.startswith(".") for part in path.relative_to(source).parts
                    )
                ),
                key=lambda item: item.relative_to(source).as_posix(),
            )
        for candidate in candidates:
            if media_kind(candidate) is None:
                continue
            relative = (
                candidate.relative_to(source)
                if source.is_dir()
                else Path(candidate.name)
            )
            if any(part in {"raw", "."} for part in relative.parts):
                pass
            destination = self._destination_for(relative, mode)
            media_fingerprint(candidate)
            copied = self._transfer(candidate, destination, mode)
            report.copied.append(self._relative(destination))
            if copied != destination:
                report.renamed[str(candidate)] = str(destination)
            report.scanned += 1
            self._index_file(destination, tags=tags, notes=notes)
        return report

    def register_reference(
        self,
        input_path: Path,
        *,
        tags: list[str] | None = None,
        notes: list[str] | None = None,
    ) -> list[MediaAsset]:
        """Catalog external media in place, like a low-storage link bin.

        Like DaVinci Resolve's media link rather than a managed library, files
        stay where the camera or NAS put them. Paths are stored as absolute and
        status is refreshed like any other catalog entry.
        """
        source = input_path.expanduser().resolve()
        if not source.exists():
            raise MediaImportError(f"Input path does not exist: {source}")
        candidates = (
            [source]
            if source.is_file()
            else sorted(
                (
                    path
                    for path in source.rglob("*")
                    if path.is_file()
                    and path.suffix.lower() in SUPPORTED_SUFFIXES
                    and not any(
                        part.startswith(".") for part in path.relative_to(source).parts
                    )
                ),
                key=lambda item: item.relative_to(source).as_posix(),
            )
        )
        results: list[MediaAsset] = []
        for path in candidates:
            path = path.resolve()
            asset = self._external_asset(path, tags=tags, notes=notes)
            results.append(asset)
        return results

    def _external_asset(
        self,
        path: Path,
        *,
        tags: list[str] | None = None,
        notes: list[str] | None = None,
    ) -> MediaAsset:
        kind = media_kind(path)
        if kind is None:
            raise MediaImportError(f"Unsupported media type: {path}")
        fingerprint = media_fingerprint(path)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM assets WHERE path = ?", (str(path),)
            ).fetchone()
        existing_tags = list(tags or [])
        existing_notes = list(notes or [])
        if row is not None:
            existing_tags = _normalise_tags(
                [*json.loads(row["tags_json"] or "[]"), *existing_tags]
            )
            existing_notes = _dedupe(
                [*json.loads(row["notes_json"] or "[]"), *existing_notes]
            )
            identifier = str(row["id"])
            imported_at = row["imported_at"]
            previous_fp = row["fingerprint"]
        else:
            with self._connect() as connection:
                ids = {item[0] for item in connection.execute("SELECT id FROM assets")}
            identifier = self._next_asset_id(ids)
            imported_at = _iso_mtime_ns(path)
            previous_fp = None
        if previous_fp is not None and previous_fp != fingerprint:
            import datetime as _dt

            stamp = _dt.datetime.now(_dt.UTC).strftime("%Y%m%dT%H%M%S")
            archive_id = f"{identifier}-v{stamp}"
            with self._connect() as connection:
                duplicate = connection.execute(
                    "SELECT id FROM assets WHERE id = ?", (archive_id,)
                ).fetchone()
            suffix = 2
            while duplicate is not None:
                archive_id = f"{archive_id}-{suffix}"
                suffix += 1
                with self._connect() as connection:
                    duplicate = connection.execute(
                        "SELECT id FROM assets WHERE id = ?", (archive_id,)
                    ).fetchone()
            with self._connect() as connection:
                connection.execute(
                    "UPDATE assets SET id = ? WHERE id = ?",
                    (archive_id, identifier),
                )
        probe = _probe_media(path, kind)
        asset = MediaAsset(
            id=identifier,
            kind=kind,
            title=path.stem,
            path=path,
            original_path=path,
            status="available",
            duration_s=probe.get("duration_s"),
            width=probe.get("width"),
            height=probe.get("height"),
            fps=probe.get("fps"),
            codec=probe.get("codec"),
            audio_channels=probe.get("audio_channels"),
            rotation=probe.get("rotation"),
            size_bytes=path.stat().st_size,
            fingerprint=fingerprint,
            tags=existing_tags,
            notes=existing_notes,
            imported_at=imported_at,
            created_at=_iso_mtime_ns(path),
        )
        payload = asset.model_dump(mode="json")
        payload["path"] = str(path)
        payload["original_path"] = str(path)
        payload["tags_json"] = json.dumps(asset.tags, ensure_ascii=False)
        payload["notes_json"] = json.dumps(asset.notes, ensure_ascii=False)
        payload["updated_at"] = _iso_mtime_ns(path)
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
        return asset

    def _import_external_to_folder(self, source: Path, folder: str) -> MediaAsset:
        target_folder = self.path_for(folder)
        target_folder.mkdir(parents=True, exist_ok=True)
        destination = target_folder / source.name
        if destination.exists() and destination.resolve() != source.resolve():
            if media_fingerprint(destination) != media_fingerprint(source):
                base_stem = destination.stem
                number = 1
                while destination.exists():
                    destination = target_folder / f"{base_stem}-{number}{source.suffix}"
                    number += 1
            else:
                return self.add(destination)
        if not destination.exists():
            shutil.copy2(source, destination)
        return self.add(destination)

    @staticmethod
    def _search_evidence_text(
        asset: MediaAsset,
        collection: MediaCollection,
        *,
        transcript: str,
        extra: str,
    ) -> list[str]:
        """One evidence rule for library and workbench text search.

        Each field or alias must contain all query terms itself. Terms from
        separate subtitle cues, notes, or tags must not be combined.
        """
        fields = [
            asset.title,
            extra,
            *asset.tags,
            *asset.notes,
            *collection.note_terms,
        ]
        # A segmented subtitle uses individual cues as evidence. Unsegmented
        # text transcripts have no cue timings and remain a single field.
        if not collection.transcript_terms:
            fields.append(transcript)
        return fields

    def list_assets(
        self,
        *,
        kind: MediaKind | None = None,
        tag: str | None = None,
        folder: str | None = None,
        status: AssetStatus | None = None,
        refresh: bool = True,
    ) -> list[MediaAsset]:
        sql = "SELECT * FROM assets WHERE 1=1"
        params: list[object] = []
        if kind is not None:
            sql += " AND kind = ?"
            params.append(kind)
        if status is not None:
            sql += " AND status = ?"
            params.append(status)
        sql += " ORDER BY id"
        with self._connect() as connection:
            rows = connection.execute(sql, params).fetchall()
        assets = [self._row_to_asset(row, refresh_status=refresh) for row in rows]
        if tag is not None:
            wanted = tag.casefold()
            assets = [
                asset
                for asset in assets
                if any(item.casefold() == wanted for item in asset.tags)
            ]
        if folder is not None:
            prefix = folder.strip("/")
            assets = [
                asset
                for asset in assets
                if asset.path.relative_to(self.root).as_posix().startswith(prefix + "/")
                or asset.path.relative_to(self.root).as_posix() == prefix
            ]
        if status is not None:
            assets = [asset for asset in assets if asset.status == status]
        return assets

    def get(self, asset_id: str) -> MediaAsset:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM assets WHERE id = ?", (asset_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown media asset: {asset_id}")
        return self._row_to_asset(row)

    def search(
        self,
        query: str,
        *,
        kind: MediaKind | None = None,
        tag: str | None = None,
        folder: str | None = None,
        status: AssetStatus | None = None,
        limit: int = 20,
    ) -> list[MediaSearchHit]:
        if not query.strip():
            raise ValueError("Media library search query cannot be empty")
        if limit <= 0:
            raise ValueError("Media library search limit must be positive")
        assets = self.list_assets(
            kind=kind, tag=tag, folder=folder, status=status, refresh=True
        )
        if not assets:
            return []
        query_tokens = _tokens(query)
        phrase = query.strip().casefold()
        fts_ids: dict[str, float] = {}
        lexical_terms = sorted(query_tokens)
        expression = " OR ".join(
            f'"{term.replace(chr(34), chr(34) * 2)}"' for term in lexical_terms
        )
        if expression:
            with self._connect() as connection:
                try:
                    rows = connection.execute(
                        "SELECT id, bm25(assets_fts) AS rank FROM assets_fts "
                        "WHERE assets_fts MATCH ? ORDER BY rank LIMIT 100",
                        (expression,),
                    ).fetchall()
                    for position, row in enumerate(rows):
                        fts_ids[row["id"]] = 1.0 - min(position, 20) / 40
                except sqlite3.OperationalError:
                    pass
        hits: list[MediaSearchHit] = []
        for asset in assets:
            collection = self._read_collection(asset.id)
            transcript = " ".join(collection.transcripts)
            searchable = " ".join(
                (
                    asset.title,
                    " ".join(asset.tags),
                    " ".join(asset.notes),
                    transcript,
                    *collection.transcript_terms,
                    *collection.note_terms,
                    asset.kind,
                    asset.path.suffix,
                )
            ).casefold()
            candidate_tokens = _tokens(searchable)
            matched_terms = sorted(query_tokens & candidate_tokens)
            # Scene labels and subtitle/note terms are searchable evidence even
            # when they are not literal catalog notes. FTS rows are rebuilt
            # from the same collection, so OR candidates are gated by a true
            # all-term match in one normalized field, not across fields.
            # Tag and note-term aliases are phrase lists: every query token
            # for a hyphenated phrase must be in the same single alias, never
            # borrowed from another note or from a scene caption.
            # A field is one title, one note, or one subtitle cue. Never join
            # separate subtitle cues or unrelated notes into a synthetic hit.
            cues = self.subtitle_cues(asset.id) if transcript else []
            evidence_fields = self._search_evidence_text(
                asset,
                collection,
                transcript=transcript,
                extra=self._extra_text(asset.id),
            ) + [str(cue["text"]) for cue in cues]
            if not any(
                all(term in _tokens(field) for term in lexical_terms)
                for field in evidence_fields
                if field.strip()
            ):
                continue
            matched_by: list[str] = []
            score = 0.0
            if any(phrase in tag.casefold() for tag in asset.tags):
                score = max(score, 0.9)
                matched_by.append("tag")
            if phrase in asset.title.casefold():
                score = max(score, 0.86)
                matched_by.append("title")
            if phrase in " ".join(asset.notes).casefold():
                score = max(score, 0.78)
                matched_by.append("note")
            if phrase in transcript.casefold() or any(
                term in phrase for term in collection.transcript_terms
            ):
                score = max(score, 0.82)
                matched_by.append("transcript")
            if any(phrase in term.casefold() for term in collection.note_terms):
                score = max(score, 0.7)
                matched_by.append("description")
            if query_tokens and candidate_tokens:
                lexical = len(query_tokens & candidate_tokens) / len(query_tokens)
                if lexical >= 0.25:
                    score = max(score, round(0.35 + lexical * 0.45, 4))
                    matched_by.append("keyword")
            if asset.id in fts_ids:
                score = max(score, round(0.45 + fts_ids[asset.id] * 0.4, 4))
                matched_by.append("fts")
            if matched_by:
                hits.append(
                    MediaSearchHit(
                        asset=asset,
                        score=min(1.0, score),
                        matched_by=sorted(set(matched_by)),
                        matched_terms=matched_terms[:24],
                        matched_scene_ids=list(collection.scenes),
                    )
                )
        hits.sort(
            key=lambda hit: (
                -hit.score,
                hit.asset.kind != "video",
                hit.asset.id,
            )
        )
        return hits[:limit]

    def tags(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for asset in self.list_assets(refresh=False):
            for tag in asset.tags:
                counts[tag] = counts.get(tag, 0) + 1
        return dict(sorted(counts.items(), key=lambda item: item[0].casefold()))

    def rename(self, asset_id: str, new_title: str) -> MediaAsset:
        title = new_title.strip()
        if not title:
            raise ValueError("Asset title cannot be empty")
        asset = self.get(asset_id)
        updated = asset.model_copy(update={"title": title})
        self._write_asset(updated)
        return updated

    def edit(
        self,
        asset_id: str,
        *,
        title: str | None = None,
        tags: list[str] | None = None,
        notes: list[str] | None = None,
        add_tags: list[str] | None = None,
        add_notes: list[str] | None = None,
        remove_tags: list[str] | None = None,
    ) -> MediaAsset:
        asset = self.get(asset_id)
        merged_tags = list(asset.tags)
        merged_notes = list(asset.notes)
        if add_tags:
            merged_tags.extend(add_tags)
        if add_notes:
            merged_notes.extend(add_notes)
        if tags is not None:
            merged_tags = tags
        if notes is not None:
            merged_notes = notes
        if remove_tags:
            removed = {tag.casefold() for tag in remove_tags}
            merged_tags = [tag for tag in merged_tags if tag.casefold() not in removed]
        updated = asset.model_copy(
            update={
                "title": title.strip() if title and title.strip() else asset.title,
                "tags": _normalise_tags(merged_tags),
                "notes": _dedupe(merged_notes),
            }
        )
        self._write_asset(updated)
        if (self._collection_dir(asset_id) / "aliases.json").is_file():
            self.sync_alias_terms(asset_id)
        return updated

    def refresh(self) -> list[MediaAsset]:
        """Refresh availability and reconcile derived indexes without rewriting edits.

        Sidecars are re-read by their original path, so search and subtitle
        timing can be repaired after a restart or an upgrade. Existing catalog
        titles, tags and notes are not replaced; no paid model is called.
        """
        assets = self.list_assets(refresh=True)
        for asset in assets:
            if asset.status == "available":
                self._reconcile_sidecars(asset)
                self.sync_alias_terms(asset.id)
            self._rebuild_asset_index(asset.id)
        return assets

    def remove(self, asset_id: str, *, delete_file: bool = False) -> MediaAsset:
        asset = self.get(asset_id)
        with self._connect() as connection:
            connection.execute("DELETE FROM assets WHERE id = ?", (asset_id,))
            connection.execute("DELETE FROM assets_fts WHERE id = ?", (asset_id,))
        if delete_file and asset.path.is_file():
            asset.path.unlink()
        collection_dir = self._collection_dir(asset_id)
        if collection_dir.is_dir() and delete_file:
            shutil.rmtree(collection_dir)
        return asset

    def relink(
        self,
        asset_id: str,
        new_path: Path | str,
        *,
        move: bool = False,
    ) -> MediaAsset:
        """Reconnect an offline asset to a new copy of the same media.

        In-library targets keep the asset id and annotations; external targets
        must match the original SHA-256 fingerprint so edits do not accidentally
        attach unrelated footage. ``move=True`` brings a new source copy back
        into the library at the original relative location first.
        """
        asset = self.get(asset_id)
        raw_target = Path(str(new_path)).expanduser()
        target = (
            raw_target.resolve()
            if raw_target.is_absolute()
            else self.path_for(raw_target)
        )
        if target == asset.path.resolve():
            return self._index_file(target, asset_id=asset.id)
        if move:
            if not target.is_file():
                raise MediaImportError(f"Relink target does not exist: {target}")
            library_target = self.root / asset.path.relative_to(self.root)
            library_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(target), str(library_target))
            target = library_target.resolve()
        if not target.is_file():
            raise MediaImportError(f"Relink target does not exist: {target}")
        if media_fingerprint(target) != asset.fingerprint:
            raise MediaImportError(
                "Relink target does not match the original media fingerprint"
            )
        if asset.path.exists() and target.resolve() != asset.path.resolve():
            # Standard NLE-style replace: keep a working copy of the replaced
            # media in Trash before repointing the asset ID to the new file.
            trash_dir = self.root / "trash"
            trash_dir.mkdir(parents=True, exist_ok=True)
            backup = trash_dir / asset.path.name
            if backup.resolve() != asset.path.resolve():
                number = 1
                while backup.exists():
                    backup = (
                        trash_dir / f"{asset.path.stem}-{number}{asset.path.suffix}"
                    )
                    number += 1
                shutil.move(str(asset.path), str(backup))
        if target.is_relative_to(self.root):
            library_key = target.relative_to(self.root).as_posix()
            with self._connect() as connection:
                other = connection.execute(
                    "SELECT id FROM assets WHERE path = ? AND id != ?",
                    (library_key, asset.id),
                ).fetchone()
            if other is not None:
                raise MediaImportError(
                    f"Relink target already belongs to asset {other['id']}"
                )
            self._index_file(target, asset_id=asset.id)
            with self._connect() as connection:
                connection.execute(
                    "UPDATE assets SET status = 'available', original_path = ? "
                    "WHERE id = ?",
                    (library_key, asset.id),
                )
            return self.get(asset.id)
        with self._connect() as connection:
            connection.execute(
                "UPDATE assets SET path = ?, status = 'available' WHERE id = ?",
                (str(target), asset.id),
            )
        return self.get(asset.id)

    def link_online(self, asset_id: str, external_path: Path | str) -> MediaAsset:
        """Alias for relink() at an external location with fingerprint check."""
        return self.relink(asset_id, external_path)

    # ------------------------------------------------------------------
    # Secondary organization: folders, notes, sidecars, CSV, SRT
    # ------------------------------------------------------------------

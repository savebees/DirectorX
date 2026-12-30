from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from directorx.media import MediaAsset, MediaImportError, MediaLibrary
from directorx.media.catalog_search import query_terms, search_catalog, search_cues
from directorx.workbench.archive import export_archive, plan_restore, restore_archive
from directorx.workbench.clips import ClipService
from directorx.workbench.exports import ExportService
from directorx.workbench.preflight import preflight_project
from directorx.workbench.tasks import ProjectTasks


@dataclass
class WorkbenchState:
    closing: threading.Event
    initialized: threading.Event
    pause: threading.Event
    worker: threading.Thread | None = None


class MediaWorkbench:
    """Thread-safe facade behind the local web UI.

    There is deliberately no arbitrary filesystem browser endpoint. Registering
    an external directory is an explicit local action; read/edit/search only use
    cataloged media and library paths.
    """

    def __init__(self, library_path: Path, *, background: bool = True) -> None:
        self.library = MediaLibrary(Path(library_path).expanduser().resolve())
        self.library.ensure_ai_tables()
        with self.library._connect() as db:
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_assets_imported "
                "ON assets(imported_at, id)"
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_assets_kind_imported "
                "ON assets(kind, imported_at)"
            )
            db.execute("CREATE INDEX IF NOT EXISTS idx_assets_title ON assets(title)")
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_ai_state ON ai_status(state, asset_id)"
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_ai_updated "
                "ON ai_status(updated_at, asset_id)"
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_project_media "
                "ON project_media(asset_id, project_id)"
            )
        self.state = WorkbenchState(
            closing=threading.Event(),
            initialized=threading.Event(),
            pause=threading.Event(),
        )
        self._query_lock = threading.RLock()
        self._mutation_lock = threading.Lock()
        self._model_check_lock = threading.Lock()
        self._analysis_lock = threading.Lock()
        self._processed_since_start = 0
        self._folder_cache: list[dict[str, Any]] | None = None
        self._tag_cache: dict[str, int] | None = None
        self.state_directory = self.library.root / ".directorx" / "workbench"
        self.state_directory.mkdir(parents=True, exist_ok=True)
        self.clips = ClipService(self)
        self.tasks = ProjectTasks(self)
        self.exports = ExportService(self)
        self.state.initialized.set()
        if background:
            self._start_worker()

    def _start_worker(self) -> None:
        if self.state.worker and self.state.worker.is_alive():
            return

        def worker() -> None:
            while not self.state.closing.is_set():
                if self.state.pause.is_set():
                    time.sleep(0.2)
                    continue
                try:
                    result = self.process_next()
                except Exception:
                    time.sleep(0.4)
                    continue
                if not result:
                    time.sleep(0.18)

        self.state.worker = threading.Thread(
            target=worker, name="directorx-ai-queue", daemon=True
        )
        self.state.worker.start()

    def close(self) -> None:
        self.exports.close()
        self.state.closing.set()
        if self.state.worker:
            self.state.worker.join(timeout=1)

    def _assets_payload(self, assets: list[MediaAsset]) -> list[dict[str, Any]]:
        marks = self.library.ai_state_for([asset.id for asset in assets])
        payload = []
        for asset in assets:
            ai = marks.get(asset.id, {})
            relative = (
                asset.path.relative_to(self.library.root).as_posix()
                if asset.path.is_relative_to(self.library.root)
                else str(asset.path)
            )
            payload.append(
                {
                    **asset.model_dump(mode="json"),
                    "relative_path": relative,
                    "ai_state": ai.get("state", "unanalyzed"),
                    "ai_progress": ai.get("progress", 0),
                    "ai_message": ai.get("message", ""),
                    "ai_error": ai.get("error", ""),
                    "updated_at": ai.get("updated_at", ""),
                    "has_thumbnail": asset.kind in {"video", "image"}
                    and asset.status == "available",
                }
            )
        return payload

    def overview(self) -> dict[str, Any]:
        return self.library.ai_overview()

    def browse(
        self,
        *,
        kind: str | None = None,
        tag: str | None = None,
        folder: str | None = None,
        status: str | None = None,
        ai_state: str | None = None,
        search: str | None = None,
        sort: str = "recent",
        page: int = 1,
        page_size: int = 32,
    ) -> dict[str, Any]:
        """Fast DB-backed paging; typing browse search never probes files."""
        page = max(1, page)
        page_size = max(8, min(80, page_size))
        if kind not in {None, "video", "audio", "image"}:
            raise ValueError("Unknown media kind")
        if status not in {None, "available", "offline"}:
            raise ValueError("Unknown media status")
        sql = "SELECT * FROM assets WHERE 1=1"
        params: list[object] = []
        if kind:
            sql += " AND kind=?"
            params.append(kind)
        if status:
            sql += " AND status=?"
            params.append(status)
        if folder is not None:
            prefix = folder.strip("/")
            if prefix:
                sql += " AND (path = ? OR path LIKE ?)"
                params.extend([prefix + "", prefix + "/%"])
        if search and search.strip():
            needle = search.strip()
            sql += (
                " AND (title LIKE ? ESCAPE '\\' OR path LIKE ? ESCAPE '\\' "
                "OR tags_json LIKE ? ESCAPE '\\' OR notes_json LIKE ? ESCAPE '\\')"
            )
            escaped = (
                needle.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            )
            params.extend([f"%{escaped}%"] * 4)
        if tag:
            sql += (
                " AND EXISTS (SELECT 1 FROM json_each(assets.tags_json) "
                "WHERE value = ? COLLATE NOCASE)"
            )
            params.append(tag)
        if ai_state:
            if ai_state == "unanalyzed":
                sql += (
                    " AND NOT EXISTS (SELECT 1 FROM ai_status s "
                    "WHERE s.asset_id=assets.id AND s.state NOT IN ('unanalyzed'))"
                )
            else:
                sql += (
                    " AND EXISTS (SELECT 1 FROM ai_status s "
                    "WHERE s.asset_id=assets.id AND s.state=?)"
                )
                params.append(ai_state)
        order = {
            "title": "lower(title), id",
            "duration": "COALESCE(duration_s,0) DESC, id",
            "size": "size_bytes DESC, id",
            "oldest": "COALESCE(created_at,''), id",
            "recent": "COALESCE(imported_at,''), id",
        }.get(sort)
        if order is None:
            raise ValueError("Unknown sort order")
        count = self.library._connect()
        try:
            total = count.execute(
                "SELECT COUNT(*) FROM (" + sql + ")", params
            ).fetchone()[0]
            rows = count.execute(
                sql + f" ORDER BY {order} LIMIT ? OFFSET ?",
                [*params, page_size, (page - 1) * page_size],
            ).fetchall()
            assets = [self.library._row_to_asset(row) for row in rows]
        finally:
            count.close()
        # Folders come from the catalog paths already loaded, not a disk walk.
        all_folders = self._folders()
        return {
            "items": self._assets_payload(assets),
            "total": total,
            "page": page,
            "page_size": page_size,
            "pages": max(1, (total + page_size - 1) // page_size),
            "folders": all_folders,
            "overview": self.overview(),
            "tags": self._tag_counts(),
        }

    def _tag_counts(self) -> dict[str, int]:
        if self._tag_cache is None:
            self._tag_cache = self.library.tags()
        return self._tag_cache

    def _folders(self) -> list[dict[str, Any]]:
        with self.library._connect() as db:
            rows = db.execute("SELECT path FROM assets").fetchall()
        counts: dict[str, int] = {}
        for row in rows:
            parts = Path(row["path"]).parts
            # Show folders below known managed kinds, e.g. shoot/2026/camA.
            known = {"videos", "audio", "images"}
            if not parts:
                continue
            if parts[0] in known:
                parts = parts[1:]
            else:
                continue
            for index in range(1, len(parts)):
                folder = "/".join(parts[:index])
                counts[folder] = counts.get(folder, 0) + 1
        result = [
            {
                "path": key,
                "name": key.split("/")[-1],
                "count": value,
                "depth": key.count("/"),
            }
            for key, value in sorted(counts.items())
        ]
        self._folder_cache = result
        return result

    def asset_detail(self, asset_id: str, *, rich: bool = False) -> dict[str, Any]:
        asset = self.library.get(asset_id)
        items = self._assets_payload([asset])
        result: dict[str, Any] = items[0]
        collection = self.library._read_collection(asset.id)
        detail: dict[str, Any] = {
            "transcript": " ".join(collection.transcripts)
            or (
                (self.library._collection_dir(asset.id) / "transcript.txt")
                .read_text(encoding="utf-8")
                .strip()
                if (self.library._collection_dir(asset.id) / "transcript.txt").is_file()
                else ""
            ),
            "editable_notes": [
                note
                for note in asset.notes
                if not note.startswith(("Human observation: ", "Human scene: "))
            ],
            "transcript_terms": collection.transcript_terms,
            "note_terms": collection.note_terms,
            "human_observations": self.library._ai_observations(asset.id),
            "cues": self.library.subtitle_cues(asset.id),
            "collections": [
                {"id": row["id"], "title": row["title"], "kind": row["kind"]}
                for row in self.library.list_collections()
                if asset.id in row["asset_ids"]
            ],
            "projects": self.projects_for_asset(asset.id),
        }
        observations_file = (
            self.library._collection_dir(asset.id) / "ai-observations.json"
        )
        if observations_file.is_file():
            try:
                saved = json.loads(observations_file.read_text(encoding="utf-8"))
                detail["ai_observations"] = saved.get("summary", [])
            except Exception:
                detail["ai_observations"] = []
        scenes_file = self.library._collection_dir(asset.id) / "scenes.jsonl"
        scenes: list[dict[str, Any]] = []
        if scenes_file.is_file():
            for line in scenes_file.read_text(encoding="utf-8").splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict):
                    scenes.append(item)
        detail["scenes"] = scenes[:12]
        if rich:
            detail["media_available"] = asset.path.is_file()
        clip = self.clips.clip_info(asset.id)
        if clip:
            detail["clip"] = {
                "source_asset_id": clip["source_asset_id"],
                "source_fingerprint": clip["source_fingerprint"],
                "start_s": clip["start_s"],
                "end_s": clip["end_s"],
                "caption": clip["caption"],
            }
        result.update(detail)
        return result

    def create_clip(self, source_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self.clips.create(
            source_id,
            start_s=payload.get("start_s", 0),
            end_s=payload.get("end_s", 0),
            caption=str(payload.get("caption") or ""),
        )

    def edit_preview(self, asset_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Show concrete catalog/search effects without changing the library."""
        asset = self.library.get(asset_id)
        if set(payload) - {"title", "tags", "notes"}:
            raise ValueError("Only title, tags and notes can be edited here")
        tags = payload.get("tags", asset.tags)
        notes = payload.get("notes", asset.notes)
        if not isinstance(tags, list) or any(not isinstance(tag, str) for tag in tags):
            raise ValueError("tags must be a list of labels")
        if not isinstance(notes, list) or any(
            not isinstance(note, str) for note in notes
        ):
            raise ValueError("notes must be a list of text entries")
        generated = [
            (
                "Human observation: "
                if item["kind"] == "description"
                else "Human scene: "
            )
            + item["value"]
            for item in self.library._ai_observations(asset.id)
            if item["kind"] in {"description", "scene"}
        ]
        kept = [note for note in asset.notes if note in generated]
        old_tags, new_tags = (
            {tag.casefold() for tag in asset.tags},
            {tag.casefold() for tag in tags},
        )
        added = [tag for tag in tags if tag.casefold() not in old_tags]
        removed = [tag for tag in asset.tags if tag.casefold() not in new_tags]
        added_notes = [
            note for note in notes if note.strip() and note.strip() not in asset.notes
        ]
        removed_notes = [
            note for note in asset.notes if note not in notes and note not in generated
        ]
        protected_note_terms = self.library._read_collection(asset.id).note_terms
        remaining = " ".join((*tags, *notes, *kept)).casefold()
        removed_terms = [
            term
            for term in protected_note_terms
            if term.casefold() in " ".join((*removed, *removed_notes)).casefold()
            and term.casefold() not in remaining
        ]
        title = payload.get("title", asset.title)
        changed = bool(
            added
            or removed
            or added_notes
            or removed_notes
            or any(note.strip() not in asset.notes for note in notes)
            or title != asset.title
        )
        return {
            "asset_id": asset.id,
            "title": title,
            "tags_added": added,
            "tags_removed": removed,
            "notes_added": added_notes,
            "notes_removed": removed_notes,
            "derived_terms_removed": removed_terms,
            "protected_observation_notes_kept": len(kept),
            "changed": changed,
            "applied": False,
        }

    def restore_observation(self, asset_id: str) -> dict[str, Any]:
        """Undo the latest observation removal if affected fields are unchanged."""
        path = self.library._collection_dir(asset_id) / "undo.json"
        try:
            entries = (
                json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("The undo record could not be read") from exc
        if (
            not isinstance(entries, list)
            or not entries
            or not isinstance(entries[-1], dict)
            or entries[-1].get("entry") != "observation"
            or entries[-1].get("kind") not in {"label", "description", "scene"}
        ):
            raise ValueError("There is no observation removal to undo for this asset")
        item = entries[-1]
        with self._mutation_lock:
            asset = self.library.get(asset_id)
            if asset.tags != item.get("tags_after") or asset.notes != item.get(
                "notes_after"
            ):
                raise ValueError(
                    "Tags or notes changed after removal; "
                    "undo would overwrite newer work"
                )
            if any(
                obs["kind"] == item["kind"] and obs["value"] == item["value"]
                for obs in self.library._ai_observations(asset_id)
            ):
                raise ValueError("That observation already exists on this asset")
            with self.library._ai_db() as db:
                db.execute(
                    "INSERT INTO human_observations"
                    "(asset_id, kind, value, created_at) VALUES (?,?,?,?)",
                    (
                        asset_id,
                        item["kind"],
                        item["value"],
                        item.get("created_at") or self.library._now(),
                    ),
                )
            if item["kind"] == "label":
                self.library.edit(asset_id, add_tags=[item["value"]])
            elif item["kind"] == "description":
                self.library.edit(
                    asset_id, add_notes=[f"Human observation: {item['value']}"]
                )
            elif item["kind"] == "scene":
                self.library.record_alias_provenance(
                    asset_id, [f"Human scene: {item['value']}"], "observations"
                )
                self.library.edit(asset_id, add_notes=[f"Human scene: {item['value']}"])
                terms_path = self.library._collection_dir(asset_id) / "note-terms.json"
                terms = sorted(
                    set(item.get("note_terms_before", []))
                    | set(self.library._read_collection(asset_id).note_terms)
                )
                terms_path.write_text(
                    json.dumps(terms, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
            self.library.sync_alias_terms(asset_id)
        path.write_text(
            json.dumps(entries[:-1], ensure_ascii=False) + "\n", encoding="utf-8"
        )
        self._tag_cache = None
        return self.asset_detail(asset_id)

    def patch_asset(self, asset_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        asset = self.library.get(asset_id)
        allowed = {"title", "tags", "notes"}
        if set(payload) - allowed:
            raise ValueError("Only title, tags and notes can be edited here")
        if "tags" in payload and (
            not isinstance(payload["tags"], list) or len(payload["tags"]) > 80
        ):
            raise ValueError("tags must be a list of at most 80 labels")
        if "notes" in payload:
            notes = payload["notes"]
            if not isinstance(notes, list) or any(
                not isinstance(x, str) or len(x) > 2000 for x in notes
            ):
                raise ValueError("notes must be a list of text entries")
            payload["notes"] = [x.strip() for x in notes if x.strip()]
        title = payload.get("title")
        if title is not None and (
            not isinstance(title, str) or not title.strip() or len(title) > 200
        ):
            raise ValueError("title must be 1–200 characters")
        with self._mutation_lock:
            # Human observations have their own delete controls. Saving the
            # ordinary note textarea must never erase those structured records
            # or their derived notes.
            notes = payload.get("notes") if "notes" in payload else None
            if notes is not None:
                owned = self.library._ai_observations(asset.id)
                generated = [
                    (
                        "Human observation: "
                        if item["kind"] == "description"
                        else "Human scene: "
                    )
                    + item["value"]
                    for item in owned
                    if item["kind"] in {"description", "scene"}
                ]
                notes = [*notes, *[note for note in asset.notes if note in generated]]
            edited = self.library.edit(
                asset.id,
                title=title,
                tags=payload.get("tags") if "tags" in payload else None,
                notes=notes,
            )
        self._tag_cache = None
        return self.asset_detail(edited.id)

    def add_observation(self, asset_id: str, kind: str, value: str) -> dict[str, Any]:
        with self._mutation_lock:
            observation = self.library.add_human_observation(asset_id, kind, value)
        self._tag_cache = None
        return {"observation": observation, "asset": self.asset_detail(asset_id)}

    def delete_observation(self, asset_id: str, observation_id: int) -> dict[str, Any]:
        with self._mutation_lock:
            self.library.delete_human_observation(asset_id, observation_id)
        self._tag_cache = None
        return self.asset_detail(asset_id)

    def queue(
        self,
        *,
        asset_ids: list[str] | None = None,
        retry_failed: bool = False,
        only_missing: bool = True,
    ) -> dict[str, Any]:
        with self._mutation_lock:
            if retry_failed:
                count = self.library.recover_failed_analysis()
                return {"queued": count, **self.overview()}
            result = self.library.queue_analysis(asset_ids, only_missing=only_missing)
        overview = self.overview()
        return {**result, "overview": overview, "queued_total": overview["queued"]}

    def process_next(self) -> bool:
        if not self._analysis_lock.acquire(blocking=False):
            return False
        try:
            result = self.library.run_analysis(limit=1)
            self._processed_since_start += result["processed"]
            return bool(result["processed"] or result["failed"])
        finally:
            self._analysis_lock.release()

    def pause(self, paused: bool) -> dict[str, Any]:
        if paused:
            self.state.pause.set()
        else:
            self.state.pause.clear()
        return {"paused": paused, **self.overview()}

    def search(
        self,
        query: str,
        *,
        kind: str | None = None,
        tag: str | None = None,
        status: str | None = None,
        limit: int = 48,
        page: int = 1,
        cue_page: int = 1,
    ) -> dict[str, Any]:
        query = query.strip()
        if not query:
            return {
                "query": query,
                "hits": [],
                "total": 0,
                "page": 1,
                "pages": 0,
                "has_more": False,
                "notes": ["Enter a tag, caption phrase, note or transcript quote."],
            }
        if len(query) > 300:
            raise ValueError("Search query must be at most 300 characters")
        limit = max(1, min(80, int(limit)))
        page = int(page)
        if page < 1:
            raise ValueError("Search page must be positive")
        with self._query_lock:
            result = search_catalog(
                self.library,
                query,
                kind=kind,
                tag=tag,
                status=status,
                limit=limit,
                page=page,
            )
            # Timed captions are searched independently from broad asset text.
            # Cue matches always include the original asset in the same result.
            cue_limit = 25
            cue_page = max(1, int(cue_page))
            cue_result = search_cues(
                self.library,
                query,
                asset_ids=[h.asset.id for h in result["hits"]],
                limit=cue_limit,
                page=cue_page,
            )
            existing_hits = {hit.asset.id: hit for hit in result["hits"]}
            for cue in cue_result["hits"]:
                if cue["asset_id"] in existing_hits:
                    existing_hits[cue["asset_id"]].matched_by.append("transcript")
                    existing_hits[cue["asset_id"]].matched_by = sorted(
                        set(existing_hits[cue["asset_id"]].matched_by)
                    )
            payload = []
            from directorx.media.metadata import _tokens

            for hit in result["hits"]:
                item = self._assets_payload([hit.asset])[0]
                # Workbench and library share the same normalized per-field
                # evidence rule. OR-ranked FTS hits that bridge fields are not
                # shown as matches, and legitimate subtitle aliases get labels.
                collection = self.library._read_collection(hit.asset.id)
                terms = query_terms(query)
                cues = self.library.subtitle_cues(hit.asset.id)
                transcript = self.library._transcript_text(hit.asset.id)
                evidence_fields = self.library._search_evidence_text(
                    hit.asset,
                    collection,
                    transcript=transcript,
                    extra=self.library._extra_text(hit.asset.id),
                ) + [str(cue["text"]) for cue in cues]
                # Scene labels are extra indexed evidence, not human notes.
                evidence_fields.append(self.library._extra_text(hit.asset.id))
                if not any(
                    all(term.casefold() in _tokens(field) for term in terms)
                    for field in evidence_fields
                    if field.strip()
                ):
                    continue
                evidence = {
                    "title": "File name or title",
                    "tag": "Tag on this media",
                    "notes": "Notes or description",
                    "transcript": "Subtitle or transcript",
                    "fts": "Full-text index",
                    "keyword": "Matching text",
                }
                item.update(
                    {
                        "score": hit.score,
                        "matched_terms": hit.matched_terms,
                        "why": [
                            {
                                "label": evidence.get(by, by.replace("_", " ").title()),
                                "terms": hit.matched_terms[:3],
                            }
                            for by in hit.matched_by
                        ],
                    }
                )
                payload.append(item)
        return {
            "query": query,
            "hits": payload,
            "total": result["total"],
            "page": page,
            "page_size": limit,
            "pages": result["pages"],
            "has_more": result["has_more"],
            "cue_hits": [
                {
                    **item,
                    "asset": self._assets_payload([self.library.get(item["asset_id"])])[
                        0
                    ],
                }
                for item in cue_result["hits"]
            ],
            "cue_total": cue_result["total"],
            "cue_page": cue_page,
            "cue_pages": cue_result["pages"],
            "lexical": True,
            "notes": []
            if payload
            else [
                "No indexed match yet. Try a simpler word or tag; "
                "save a note or index the clip's available text."
            ],
        }

    def refresh(self) -> dict[str, Any]:
        with self._mutation_lock:
            assets = self.library.refresh()
        self._folder_cache = None
        self._tag_cache = None
        return {
            "offline": sum(a.status == "offline" for a in assets),
            **self.overview(),
        }

    def _project_record(
        self, row: sqlite3.Row, assets: list[MediaAsset]
    ) -> dict[str, Any]:
        return {
            "id": row["id"],
            "name": row["name"],
            "brief": row["brief"],
            "target_duration_s": row["target_duration_s"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "asset_ids": [asset.id for asset in assets],
            "assets": self._assets_payload(assets),
        }

    def _project_row(self, project_id: str) -> sqlite3.Row:
        with self.library._ai_db() as db:
            row = db.execute(
                "SELECT * FROM projects WHERE id=?", (project_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown project: {project_id}")
        return row

    def project(self, project_id: str) -> dict[str, Any]:
        row = self._project_row(project_id)
        with self.library._ai_db() as db:
            ids = [
                x["asset_id"]
                for x in db.execute(
                    "SELECT asset_id FROM project_media WHERE project_id=? "
                    "ORDER BY added_at, asset_id",
                    (project_id,),
                )
            ]
        assets = []
        for asset_id in ids:
            try:
                assets.append(self.library.get(asset_id))
            except KeyError:
                continue
        record = self._project_record(row, assets)
        clips = self.clips.annotations(assets)
        for item in record["assets"]:
            clip = clips.get(item["id"])
            if clip:
                item["clip"] = {
                    "source_asset_id": clip["source_asset_id"],
                    "source_fingerprint": clip["source_fingerprint"],
                    "start_s": clip["start_s"],
                    "end_s": clip["end_s"],
                    "caption": clip["caption"],
                }
        return record

    def projects_list(self) -> list[dict[str, Any]]:
        with self.library._ai_db() as db:
            rows = db.execute(
                "SELECT * FROM projects ORDER BY updated_at DESC"
            ).fetchall()
        result = []
        for row in rows:
            count = 0
            with self.library._ai_db() as db:
                count = db.execute(
                    "SELECT COUNT(*) FROM project_media WHERE project_id=?",
                    (row["id"],),
                ).fetchone()[0]
            result.append(
                {
                    "id": row["id"],
                    "name": row["name"],
                    "brief": row["brief"],
                    "count": count,
                    "updated_at": row["updated_at"],
                }
            )
        return result

    def projects_for_asset(self, asset_id: str) -> list[dict[str, str]]:
        with self.library._ai_db() as db:
            rows = db.execute(
                "SELECT p.id,p.name FROM projects p JOIN project_media m "
                "ON m.project_id=p.id WHERE m.asset_id=?",
                (asset_id,),
            ).fetchall()
        return [{"id": row["id"], "name": row["name"]} for row in rows]

    def create_project(
        self, name: str, brief: str = "", target_duration_s: float = 60.0
    ) -> dict[str, Any]:
        name = name.strip()
        if not name or len(name) > 100:
            raise ValueError("Project name must be 1–100 characters")
        if not 2 <= float(target_duration_s) <= 7200:
            raise ValueError("Target duration must be between 2 and 7200 seconds")
        if len(brief) > 4000:
            raise ValueError("Brief must be at most 4000 characters")
        project_id = f"project-{datetime.now(UTC).strftime('%Y%m%d%H%M%S%f')}"
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self.library._ai_db() as db:
            db.execute(
                "INSERT INTO projects VALUES (?,?,?,?,?,?)",
                (project_id, name, brief.strip(), float(target_duration_s), now, now),
            )
        return self.project(project_id)

    def update_project(
        self, project_id: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        row = self._project_row(project_id)
        name = str(payload.get("name", row["name"])).strip()
        brief = str(payload.get("brief", row["brief"])).strip()
        try:
            duration = float(payload.get("target_duration_s", row["target_duration_s"]))
        except (TypeError, ValueError) as exc:
            raise ValueError("Target duration must be a number") from exc
        if not name or len(name) > 100:
            raise ValueError("Project name must be 1–100 characters")
        if len(brief) > 4000 or not 2 <= duration <= 7200:
            raise ValueError(
                "Brief must be at most 4000 chars; duration 2–7200 seconds"
            )
        with self.library._ai_db() as db:
            db.execute(
                "UPDATE projects SET name=?,brief=?,target_duration_s=?,"
                "updated_at=? WHERE id=?",
                (
                    name,
                    brief,
                    duration,
                    datetime.now(UTC).isoformat(timespec="seconds"),
                    project_id,
                ),
            )
        return self.project(project_id)

    def assign_assets(
        self, project_id: str, asset_ids: list[str], *, remove: bool = False
    ) -> dict[str, Any]:
        self._project_row(project_id)
        asset_ids = list(dict.fromkeys(asset_ids))
        for asset_id in asset_ids:
            self.library.get(asset_id)
        with self.library._ai_db() as db:
            for asset_id in asset_ids:
                if remove:
                    db.execute(
                        "DELETE FROM project_media WHERE project_id=? AND asset_id=?",
                        (project_id, asset_id),
                    )
                else:
                    db.execute(
                        "INSERT OR IGNORE INTO project_media(project_id,"
                        "asset_id,added_at) VALUES (?,?,?)",
                        (
                            project_id,
                            asset_id,
                            datetime.now(UTC).isoformat(timespec="seconds"),
                        ),
                    )
            db.execute(
                "UPDATE projects SET updated_at=? WHERE id=?",
                (datetime.now(UTC).isoformat(timespec="seconds"), project_id),
            )
        return self.project(project_id)

    def create_selection(
        self, title: str, asset_ids: list[str], note: str = ""
    ) -> dict[str, Any]:
        title = title.strip()
        if not title or len(title) > 100:
            raise ValueError("Selection name must be 1–100 characters")
        if len(asset_ids) > 10000:
            raise ValueError("A selection can contain at most 10,000 items")
        if not asset_ids:
            raise ValueError("Choose at least one clip to save a selection")
        with self._mutation_lock:
            collection_id = self.library.create_collection(
                title, kind="selects", asset_ids=asset_ids, note=note.strip()[:2000]
            )
        return self.library.get_collection(collection_id)

    def list_selections(self) -> list[dict[str, Any]]:
        collections = self.library.list_collections()
        return [
            {**collection, "count": len(collection["asset_ids"])}
            for collection in collections
            if collection["kind"] == "selects"
        ]

    def link_reference(self, path: str) -> dict[str, Any]:
        if not path.strip():
            raise ValueError("Enter a folder or media path to register")
        with self._mutation_lock:
            assets = self.library.register_reference(Path(path))
        self._folder_cache = None
        self._tag_cache = None
        return {"added": len(assets), **self.overview()}

    def launch_project(
        self, project_id: str, *, config_path: str | None = None
    ) -> dict[str, Any]:
        return self.tasks.launch(
            project_id, config_path=Path(config_path) if config_path else None
        )

    def check_model_connections(self, project_id: str) -> dict[str, Any]:
        """User-triggered minimal connection tests for this project's config."""
        from directorx.config import AppConfig
        from directorx.services.connectivity import check_connections

        self.tasks._validated_project(project_id)
        config_file = Path.cwd() / "config.toml"
        if not config_file.is_file():
            raise ValueError(f"No config.toml found at {config_file}")
        try:
            config = AppConfig.load(config_file)
        except (OSError, ValueError) as exc:
            raise ValueError(f"Could not load configuration: {exc}") from exc
        if not self._model_check_lock.acquire(blocking=False):
            raise ValueError(
                "A model connection test is already in progress; wait for its result"
            )
        try:
            return asyncio.run(check_connections(config))
        finally:
            self._model_check_lock.release()

    def preflight_project(
        self, project_id: str, *, config_path: str | None = None
    ) -> dict[str, Any]:
        return preflight_project(
            self,
            project_id,
            config_path=Path(config_path) if config_path else None,
        )

    def project_plan(
        self, project_id: str, *, config_path: str | None = None
    ) -> dict[str, Any]:
        return self.tasks.build_plan(
            project_id,
            config_path=Path(config_path) if config_path else None,
            write=True,
        )

    def run_export(self, run_id: str) -> dict[str, Any]:
        """Start or inspect an opt-in local 720p review export."""
        return self.exports.start(run_id)

    def run_export_status(self, run_id: str) -> dict[str, Any]:
        return self.exports.record(run_id)

    def run_export_path(self, run_id: str) -> Path:
        return self.exports.path(run_id)

    def export_archive(self) -> dict[str, Any]:
        return export_archive(self.library, self)

    def preview_archive(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._query_lock:
            return plan_restore(self.library, self, payload)

    def restore_archive(
        self, payload: dict[str, Any], *, resolve: dict[str, str] | None = None
    ) -> dict[str, Any]:
        with self._mutation_lock, self._query_lock:
            result = restore_archive(self.library, self, payload, resolve=resolve)
        self._tag_cache = None
        self._folder_cache = None
        return result

    def serve(self, host: str = "127.0.0.1", port: int = 8787) -> None:
        server = create_server(self, host=host, port=port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            self.close()


class WorkbenchHandler(BaseHTTPRequestHandler):
    server_version = "DirectorXWorkbench/1.0"
    workbench: MediaWorkbench

    def log_message(self, fmt: str, *args: Any) -> None:
        if getattr(self.server, "quiet", False):
            return
        super().log_message(fmt, *args)

    @property
    def wb(self) -> MediaWorkbench:
        return self.server.workbench  # type: ignore[attr-defined]

    def _json(self, payload: Any, status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def _body(self, max_bytes: int = 2_000_000) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("Invalid content length") from exc
        if length < 0 or length > max_bytes:
            raise ValueError("Request is too large")
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw or b"{}")
        except json.JSONDecodeError as exc:
            raise ValueError("Request must be valid JSON") from exc
        if not isinstance(data, dict):
            raise ValueError("Request must be a JSON object")
        return data

    def _same_origin(self) -> bool:
        origin = self.headers.get("Origin")
        if origin is None:
            return True
        allowed = {
            f"http://{self.server.server_address[0]}:{self.server.server_address[1]}",
            f"http://localhost:{self.server.server_address[1]}",
        }
        return origin in allowed

    def _handle(self, method: str) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        query = {key: values[-1] for key, values in parse_qs(parsed.query).items()}
        try:
            if method == "GET" and path == "/api/health":
                self._json({"ok": True, "library": str(self.wb.library.root)})
                return
            if path.startswith("/api/"):
                if method != "GET" and not self._same_origin():
                    self._json({"error": "Cross-origin changes are not allowed"}, 403)
                    return
                self._route_api(method, path, query)
                return
            if method == "GET":
                self._static(path)
                return
            self._json({"error": "Not found"}, 404)
        except (ValueError, MediaImportError, KeyError) as exc:
            self._json(
                {"error": str(exc)}, 400 if not isinstance(exc, KeyError) else 404
            )
        except Exception as exc:
            self._json({"error": f"Internal workbench error: {exc}"}, 500)

    def _route_api(self, method: str, path: str, query: dict[str, str]) -> None:
        wb = self.wb
        if method == "GET" and path == "/api/overview":
            self._json({"overview": wb.overview(), "paused": wb.state.pause.is_set()})
            return
        if method == "GET" and path == "/api/assets":
            self._json(
                wb.browse(
                    kind=query.get("kind"),
                    tag=query.get("tag"),
                    folder=query.get("folder"),
                    status=query.get("status"),
                    ai_state=query.get("ai_state"),
                    search=query.get("search"),
                    sort=query.get("sort", "recent"),
                    page=int(query.get("page", "1")),
                    page_size=int(query.get("page_size", "32")),
                )
            )
            return
        if method == "GET" and path == "/api/search":
            self._json(
                wb.search(
                    query.get("q", ""),
                    kind=query.get("kind"),
                    tag=query.get("tag"),
                    status=query.get("status"),
                    limit=int(query.get("limit", query.get("page_size", "48"))),
                    page=int(query.get("page", "1")),
                    cue_page=int(query.get("cue_page", "1")),
                )
            )
            return
        if method == "GET" and path == "/api/projects":
            self._json({"projects": wb.projects_list()})
            return
        if method == "GET" and path == "/api/selections":
            self._json({"selections": wb.list_selections()})
            return
        parts = [unquote(part) for part in path.split("/") if part]
        # assets/<id>/{detail,thumbnail,preview,patch,observation,analyze}
        if len(parts) >= 3 and parts[:2] == ["api", "assets"]:
            asset_id = parts[2]
            if len(parts) == 3 and method == "GET":
                self._json(wb.asset_detail(asset_id))
                return
            if len(parts) == 4 and parts[3] == "detail" and method == "GET":
                self._json(wb.asset_detail(asset_id, rich=True))
                return
            if len(parts) == 4 and parts[3] == "clips" and method == "POST":
                self._json(wb.create_clip(asset_id, self._body()), 201)
                return
            if len(parts) == 4 and parts[3] == "thumbnail" and method == "GET":
                self._serve_thumbnail(asset_id)
                return
            if len(parts) == 4 and parts[3] == "media" and method == "GET":
                self._serve_media(asset_id, download=query.get("download") == "1")
                return
            if len(parts) == 4 and parts[3] == "patch" and method == "POST":
                self._json({"asset": wb.patch_asset(asset_id, self._body())})
                return
            if len(parts) == 4 and parts[3] == "observations" and method == "POST":
                body = self._body()
                self._json(
                    wb.add_observation(
                        asset_id, body.get("kind", ""), body.get("value", "")
                    ),
                    201,
                )
                return
            if len(parts) == 5 and parts[3] == "observations" and method == "DELETE":
                self._json({"asset": wb.delete_observation(asset_id, int(parts[4]))})
                return
            if (
                len(parts) == 5
                and parts[3] == "undo"
                and parts[4] == "observation"
                and method == "POST"
            ):
                self._json(wb.restore_observation(asset_id))
                return
            if len(parts) == 4 and parts[3] == "edit-preview" and method == "POST":
                self._json(wb.edit_preview(asset_id, self._body()))
                return
            if len(parts) == 4 and parts[3] == "analyze" and method == "POST":
                self._json(wb.queue(asset_ids=[asset_id]))
                return
        if path == "/api/analyze" and method == "POST":
            body = self._body()
            self._json(
                wb.queue(
                    asset_ids=body.get("asset_ids"),
                    retry_failed=bool(body.get("retry_failed")),
                )
            )
            return
        if path == "/api/analysis/pause" and method == "POST":
            self._json(wb.pause(bool(self._body().get("paused"))))
            return
        if path == "/api/archive/export" and method == "GET":
            archive = wb.export_archive()
            body = json.dumps(archive, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header(
                "Content-Disposition", 'attachment; filename="directorx-curation.json"'
            )
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)
            return
        if (
            len(parts) == 4
            and parts[:2] == ["api", "projects"]
            and parts[3] == "model-check"
            and method == "POST"
        ):
            self._json(wb.check_model_connections(parts[2]))
            return
        if path == "/api/archive/preview" and method == "POST":
            self._json(wb.preview_archive(self._body(25_000_000)))
            return
        if path == "/api/archive/restore" and method == "POST":
            payload = self._body(25_000_000)
            resolve = payload.pop("resolve", None)
            if resolve is not None and not isinstance(resolve, dict):
                raise ValueError("resolve must map archived asset IDs to catalog IDs")
            self._json(wb.restore_archive(payload, resolve=resolve))
            return
        if path == "/api/refresh" and method == "POST":
            self._json(wb.refresh())
            return
        if path == "/api/reference" and method == "POST":
            self._json(wb.link_reference(str(self._body().get("path", ""))), 201)
            return
        if path == "/api/runs" and method == "GET":
            self._json({"runs": wb.tasks.list(project_id=query.get("project_id"))})
            return
        if len(parts) >= 3 and parts[:2] == ["api", "runs"]:
            if method == "GET" and len(parts) == 3:
                self._json(wb.tasks.get(parts[2]))
                return
            if method == "GET" and len(parts) == 4 and parts[3] == "video":
                run = wb.tasks.get(parts[2])
                if run["status"] != "completed" or not run.get("final_video"):
                    raise KeyError("Final video is not available")
                video_path = Path(run["final_video"]).resolve()
                if not video_path.is_file():
                    raise KeyError("Final video is no longer available")
                self._file_response(video_path, "video/mp4")
                return
            if len(parts) == 4 and parts[3] == "export":
                if method == "POST":
                    self._json(wb.run_export(parts[2]), 202)
                    return
                if method == "GET":
                    if query.get("download") == "1":
                        export_path = wb.run_export_path(parts[2])
                        self._file_response(
                            export_path,
                            "video/mp4",
                            download=True,
                            export_name=f"{parts[2]}-720p.mp4",
                        )
                    else:
                        self._json(wb.run_export_status(parts[2]))
                    return
            if method == "GET" and len(parts) == 4 and parts[3] == "results":
                self._json(wb.tasks.result(parts[2]))
                return
            if method == "GET" and len(parts) == 5 and parts[3] == "artifacts":
                relative = unquote(parts[4])
                artifact_path = wb.tasks.safe_artifact(parts[2], relative)
                mime = (
                    "video/mp4"
                    if relative == "final.mp4"
                    else "text/plain; charset=utf-8"
                    if relative.endswith(".srt")
                    else "application/json; charset=utf-8"
                )
                if mime.startswith("application/json"):
                    self._json(json.loads(artifact_path.read_text(encoding="utf-8")))
                else:
                    self._file_response(artifact_path, mime)
                return
            if method == "DELETE" and len(parts) == 3:
                self._json(wb.tasks.stop(parts[2]))
                return
        if (
            len(parts) == 4
            and parts[:2] == ["api", "projects"]
            and method == "GET"
            and parts[3] == "preflight"
        ):
            self._json(
                wb.preflight_project(parts[2], config_path=query.get("config_path"))
            )
            return
        if (
            len(parts) == 4
            and parts[:2] == ["api", "projects"]
            and method == "POST"
            and parts[3] == "launch"
        ):
            body = self._body()
            self._json(
                wb.launch_project(
                    parts[2],
                    config_path=body.get("config_path") or query.get("config_path"),
                ),
                202,
            )
            return
        if path == "/api/projects" and method == "POST":
            body = self._body()
            self._json(
                wb.create_project(
                    str(body.get("name", "")),
                    str(body.get("brief", "")),
                    float(body.get("target_duration_s", 60.0)),
                ),
                201,
            )
            return
        if path == "/api/selections" and method == "POST":
            body = self._body()
            self._json(
                wb.create_selection(
                    str(body.get("title", "")),
                    list(body.get("asset_ids") or []),
                    str(body.get("note", "")),
                ),
                201,
            )
            return
        if len(parts) >= 3 and parts[:2] == ["api", "projects"]:
            project_id = parts[2]
            if len(parts) == 3 and method == "GET":
                self._json(wb.project(project_id))
                return
            if len(parts) == 4 and parts[3] == "content" and method == "PATCH":
                self._json(wb.update_project(project_id, self._body()))
                return
            if len(parts) == 4 and parts[3] == "plan" and method == "POST":
                body = self._body()
                self._json(
                    wb.project_plan(project_id, config_path=body.get("config_path")),
                    201,
                )
                return
            if (
                len(parts) == 4
                and parts[3] == "assets"
                and method in {"POST", "DELETE"}
            ):
                body = self._body()
                self._json(
                    wb.assign_assets(
                        project_id,
                        list(body.get("asset_ids") or []),
                        remove=method == "DELETE",
                    )
                )
                return
        self._json({"error": "Not found"}, 404)

    def _serve_thumbnail(self, asset_id: str) -> None:
        try:
            path = self.wb.library.asset_thumbnail_path(asset_id)
        except (
            MediaImportError,
            FileNotFoundError,
            subprocess.CalledProcessError,
            OSError,
        ):
            self._json({"error": "No preview available"}, 404)
            return
        self._file_response(
            path, "image/jpeg" if path.suffix != ".png" else "image/png", cache=True
        )

    def _serve_media(self, asset_id: str, *, download: bool = False) -> None:
        asset = self.wb.library.get(asset_id)
        if not asset.path.is_file():
            self._json({"error": "Media is offline"}, 404)
            return
        suffix = asset.path.suffix.lower()
        content_type = {
            ".mp4": "video/mp4",
            ".m4v": "video/mp4",
            ".webm": "video/webm",
            ".mov": "video/quicktime",
            ".mp3": "audio/mpeg",
            ".wav": "audio/wav",
            ".m4a": "audio/mp4",
            ".aac": "audio/aac",
            ".flac": "audio/flac",
            ".ogg": "audio/ogg",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
        }.get(suffix, "application/octet-stream")
        self._file_response(asset.path, content_type, download=download)

    def _file_response(
        self,
        path: Path,
        content_type: str,
        *,
        cache: bool = False,
        download: bool = False,
        export_name: str | None = None,
    ) -> None:
        """Serve byte ranges so browser video/audio seeking works on large files."""
        size = path.stat().st_size
        start, end = 0, size - 1
        status = 200
        range_header = self.headers.get("Range")
        if range_header and range_header.startswith("bytes="):
            try:
                first, _, last = range_header[6:].partition("-")
                if first:
                    start = int(first)
                    end = int(last) if last else end
                elif last:
                    start = max(0, size - int(last))
                if start < 0 or start >= size or end < start:
                    raise ValueError
                end = min(end, size - 1)
                status = 206
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if cache:
            self.send_header("Cache-Control", "private, max-age=3600")
        if download:
            filename = export_name or f"download{path.suffix}"
            if export_name is not None:
                from urllib.parse import quote

                self.send_header(
                    "Content-Disposition",
                    f'attachment; filename="{export_name}"; '
                    f"filename*=UTF-8''{quote(export_name)}",
                )
            else:
                self.send_header(
                    "Content-Disposition", f'attachment; filename="{filename}"'
                )
        self.end_headers()
        with path.open("rb") as stream:
            stream.seek(start)
            remaining = end - start + 1
            while remaining:
                chunk = stream.read(min(1024 * 256, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def _static(self, path: str) -> None:
        directory = Path(__file__).parent / "static"
        if path == "/logo.png":
            candidate = (
                Path(__file__).resolve().parents[2] / "assets" / "directorx-logo.png"
            )
            self._file_response(candidate, "image/png", cache=True)
            return
        relative = "index.html" if path in {"/", "/index.html"} else path.lstrip("/")
        candidate = (directory / relative).resolve()
        if not candidate.is_relative_to(directory.resolve()) or not candidate.is_file():
            if Path(path).suffix:
                self._json({"error": "Not found"}, 404)
                return
            candidate = directory / "index.html"
        content_type = {
            ".html": "text/html; charset=utf-8",
            ".js": "text/javascript; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".svg": "image/svg+xml",
            ".ico": "image/x-icon",
            ".png": "image/png",
        }.get(candidate.suffix, "application/octet-stream")
        self._file_response(candidate, content_type, cache=False)

    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")

    def do_DELETE(self) -> None:
        self._handle("DELETE")

    def do_PATCH(self) -> None:
        self._handle("PATCH")


def create_server(
    workbench: MediaWorkbench,
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
    quiet: bool = True,
) -> ThreadingHTTPServer:
    handler = type(
        "BoundWorkbenchHandler", (WorkbenchHandler,), {"workbench": workbench}
    )
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    server.workbench = workbench  # type: ignore[attr-defined]
    server.quiet = quiet  # type: ignore[attr-defined]
    return server

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .metadata import _dedupe, _normalise_tags, _sidecar_annotations, _split_terms
from .models import MediaAsset, MediaImportError


class MediaAIOperations:
    """Human-guided AI indexing on top of the media catalog.

    Media is always browsable before analysis. A background worker fills an
    explicit analysis queue; human corrections sit beside machine evidence and
    are never overwritten by a fresh scan or metadata refresh.
    """

    def _ai_dir(self) -> Path:
        path = self.library_dir / "ai"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _ai_db(self):
        connection = self._connect()
        connection.row_factory = __import__("sqlite3").Row
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS ai_status (
                asset_id TEXT PRIMARY KEY,
                state TEXT NOT NULL DEFAULT 'unanalyzed',
                progress REAL NOT NULL DEFAULT 0,
                message TEXT NOT NULL DEFAULT '',
                model TEXT NOT NULL DEFAULT 'local-metadata',
                fingerprint TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL DEFAULT '',
                attempts INTEGER NOT NULL DEFAULT 0,
                error TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS human_observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                asset_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                value TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                brief TEXT NOT NULL DEFAULT '',
                target_duration_s REAL NOT NULL DEFAULT 60,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS project_media (
                project_id TEXT NOT NULL,
                asset_id TEXT NOT NULL,
                added_at TEXT NOT NULL,
                PRIMARY KEY (project_id, asset_id)
            );
            """
        )
        return connection

    @staticmethod
    def _now() -> str:
        return datetime.now(UTC).isoformat(timespec="seconds")

    def ensure_ai_tables(self) -> None:
        with self._ai_db():
            pass

    def ai_overview(self) -> dict[str, Any]:
        """Compact, database-backed counts for large libraries (no scans)."""
        self.ensure_ai_tables()
        with self._ai_db() as db:
            total = db.execute("SELECT COUNT(*) AS n FROM assets").fetchone()["n"]
            available = db.execute(
                "SELECT COUNT(*) AS n FROM assets WHERE status='available'"
            ).fetchone()["n"]
            states = {
                row["state"]: row["n"]
                for row in db.execute(
                    "SELECT state, COUNT(*) AS n FROM ai_status GROUP BY state"
                )
            }
            failures = db.execute(
                "SELECT COUNT(*) AS n FROM ai_status WHERE state='failed'"
            ).fetchone()["n"]
            observed = db.execute(
                "SELECT COUNT(DISTINCT asset_id) AS n FROM human_observations"
            ).fetchone()["n"]
            analyzed = db.execute(
                "SELECT COUNT(*) AS n FROM ai_status WHERE state='analyzed'"
            ).fetchone()["n"]
            queued = db.execute(
                "SELECT COUNT(*) AS n FROM ai_status WHERE state IN "
                "('queued','running')"
            ).fetchone()["n"]
        return {
            "total": total,
            "available": available,
            "analyzed": analyzed,
            "queued": queued,
            "failed": failures,
            "human_corrected": observed,
            "states": states,
        }

    def ai_state_for(self, asset_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not asset_ids:
            return {}
        self.ensure_ai_tables()
        marks = ",".join("?" for _ in asset_ids)
        with self._ai_db() as db:
            rows = db.execute(
                f"SELECT * FROM ai_status WHERE asset_id IN ({marks})", asset_ids
            ).fetchall()
        return {row["asset_id"]: dict(row) for row in rows}

    def _set_ai_status(
        self,
        asset_id: str,
        state: str,
        *,
        progress: float = 0.0,
        message: str = "",
        fingerprint: str = "",
        error: str = "",
        attempts: int | None = None,
    ) -> None:
        with self._ai_db() as db:
            existing = db.execute(
                "SELECT attempts FROM ai_status WHERE asset_id=?", (asset_id,)
            ).fetchone()
            current_attempts = existing["attempts"] if existing else 0
            db.execute(
                """INSERT INTO ai_status(asset_id,state,progress,message,model,
                       fingerprint,updated_at,attempts,error)
                   VALUES (?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(asset_id) DO UPDATE SET state=excluded.state,
                       progress=excluded.progress, message=excluded.message,
                       fingerprint=excluded.fingerprint, updated_at=excluded.updated_at,
                       attempts=excluded.attempts, error=excluded.error""",
                (
                    asset_id,
                    state,
                    progress,
                    message,
                    "local-metadata-v1",
                    fingerprint,
                    self._now(),
                    current_attempts if attempts is None else attempts,
                    error,
                ),
            )

    def queue_analysis(
        self, asset_ids: list[str] | None = None, *, only_missing: bool = True
    ) -> dict[str, int]:
        """Queue local metadata, transcript and scene indexing for a batch."""
        self.ensure_ai_tables()
        selected = self.list_assets(refresh=False)
        if asset_ids is not None:
            selected = [self.get(item) for item in asset_ids]
        existing = self.ai_state_for([a.id for a in selected])
        count = 0
        with self._ai_db() as db:
            for asset in selected:
                status = existing.get(asset.id)
                if asset.status != "available":
                    continue
                if (
                    only_missing
                    and status
                    and status["state"] in {"queued", "running", "failed"}
                ):
                    continue
                if (
                    only_missing
                    and asset_ids is None
                    and status
                    and status["state"] == "analyzed"
                ):
                    continue
                db.execute(
                    """INSERT INTO ai_status(asset_id,state,progress,message,model,
                       fingerprint,updated_at,attempts,error)
                       VALUES (?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(asset_id) DO UPDATE SET state='queued',progress=0,
                       message='Waiting for analysis', fingerprint=excluded.fingerprint,
                       updated_at=excluded.updated_at,error=''""",
                    (
                        asset.id,
                        "queued",
                        0.0,
                        "Waiting for analysis",
                        "local-metadata-v1",
                        asset.fingerprint,
                        self._now(),
                        (status or {}).get("attempts", 0),
                        "",
                    ),
                )
                count += 1
        return {"queued": count}

    def _ai_observations(self, asset_id: str) -> list[dict[str, Any]]:
        with self._ai_db() as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT id,kind,value,created_at FROM human_observations "
                    "WHERE asset_id=? ORDER BY id DESC",
                    (asset_id,),
                )
            ]

    def add_human_observation(
        self, asset_id: str, kind: str, value: str
    ) -> dict[str, Any]:
        self.get(asset_id)
        cleaned = value.strip()
        if not cleaned or len(cleaned) > 2000:
            raise ValueError("Observation must contain 1–2000 characters")
        if kind not in {"description", "scene", "label"}:
            raise ValueError("Use description, scene, or label for corrections")
        with self._ai_db() as db:
            cursor = db.execute(
                "INSERT INTO human_observations(asset_id,kind,value,created_at) "
                "VALUES (?,?,?,?)",
                (asset_id, kind, cleaned, self._now()),
            )
            row_id = cursor.lastrowid
        if kind == "label":
            self.edit(asset_id, add_tags=[cleaned])
        elif kind == "description":
            self.edit(asset_id, add_notes=[f"Human observation: {cleaned}"])
        elif kind == "scene":
            self.record_alias_provenance(
                asset_id, [f"Human scene: {cleaned}"], "observations"
            )
            self.add_note_terms(asset_id, _split_terms(cleaned))
            self.edit(asset_id, add_notes=[f"Human scene: {cleaned}"])
        self._reindex_fts(asset_id)
        return {"id": row_id, "kind": kind, "value": cleaned}

    def delete_human_observation(self, asset_id: str, observation_id: int) -> None:
        self.get(asset_id)
        with self._ai_db() as db:
            row = db.execute(
                "SELECT kind,value FROM human_observations WHERE id=? AND asset_id=?",
                (observation_id, asset_id),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown observation {observation_id}")
            db.execute("DELETE FROM human_observations WHERE id=?", (observation_id,))
            # Keep the removed observation and the exact small mutations made
            # below for one-step, guarded undo. IDs are never silently reinserted.
            snapshot = dict(row)
            snapshot["note_terms_before"] = self._read_collection(asset_id).note_terms
            snapshot["asset_id"] = asset_id
        # Only derived annotations are removed. Do not replace the entire note
        # or tag collection: the user may have edited it since the observation
        # was created. Lookalike text from someone else is left unmodified.
        asset = self.get(asset_id)
        remaining = self._ai_observations(asset_id)
        if row["kind"] == "label":
            if row["value"] in asset.tags and not any(
                item["kind"] == "label"
                and item["value"].casefold() == row["value"].casefold()
                for item in remaining
            ):
                self.edit(asset_id, remove_tags=[row["value"]])
        elif row["kind"] in {"description", "scene"}:
            prefix = (
                "Human observation: "
                if row["kind"] == "description"
                else "Human scene: "
            )
            marker = prefix + row["value"]
            # _edit protects structured notes while ordinary note text is
            # independent. A plain note with the same words must survive.
            if marker in asset.notes:
                self.edit(asset_id, notes=[n for n in asset.notes if n != marker])
            if row["kind"] == "scene":
                self._remove_orphan_note_terms(
                    asset_id,
                    [*_split_terms(row["value"]), "Human scene: " + row["value"]],
                )
        self._reindex_fts(asset_id)
        import json as _json

        path = self._collection_dir(asset_id) / "undo.json"
        previous = []
        if path.is_file():
            try:
                loaded = _json.loads(path.read_text(encoding="utf-8"))
                previous = loaded if isinstance(loaded, list) else []
            except (_json.JSONDecodeError, OSError):
                previous = []
        previous.append(
            {
                **snapshot,
                "entry": "observation",
                "tags_after": self.get(asset_id).tags,
                "notes_after": self.get(asset_id).notes,
            }
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            _json.dumps(previous[-50:], ensure_ascii=False) + "\n", encoding="utf-8"
        )

    def _remove_orphan_note_terms(self, asset_id: str, candidates: list[str]) -> None:
        """Drop only terms no remaining description, note or transcript needs."""
        asset = self.get(asset_id)
        path = self._collection_dir(asset_id) / "note-terms.json"
        if not path.is_file() or not candidates:
            return
        try:
            current = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(current, list):
            return
        remaining_notes = [
            note
            for note in asset.notes
            if not note.startswith(("Human observation: ", "Human scene: "))
        ]
        remaining_observations = [
            item["value"].casefold() for item in self._ai_observations(asset_id)
        ]
        transcript = self._transcript_text(asset_id).casefold()
        keep: list[str] = []
        for term in current:
            key = str(term).casefold()
            if key not in {str(candidate).casefold() for candidate in candidates}:
                keep.append(term)
                continue
            if key in " ".join(remaining_notes).casefold():
                keep.append(term)
                continue
            if any(key in value for value in remaining_observations):
                keep.append(term)
                continue
            if key in transcript:
                keep.append(term)
                continue
            # Scene notes contributed their parsed metadata tokens, which are
            # intentionally broader than whitespace-delimited `_split_terms`.
            # Those tokens are removed unless a remaining text source needs them.
            if any(
                key in str(scene).casefold()
                for scene in self._read_collection(asset_id).scenes
            ):
                keep.append(term)
        path.write_text(
            json.dumps(_dedupe([str(x) for x in keep]), ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )
        self._reindex_fts(asset_id)

    def asset_thumbnail_path(self, asset_id: str) -> Path:
        asset = self.get(asset_id)
        if asset.kind == "image":
            return asset.path
        if asset.kind == "video":
            digest = hashlib.sha256(
                f"{asset.fingerprint}|{asset.width}|{asset.height}|v1".encode()
            ).hexdigest()[:20]
            destination = self.library_dir / "thumbnails" / f"{digest}.jpg"
            if destination.is_file() and destination.stat().st_size > 0:
                return destination
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".tmp.jpg")
            start = min(1.0, max(0.0, (asset.duration_s or 2.0) / 3.0))
            command = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{start:.3f}",
                "-i",
                str(asset.path),
                "-frames:v",
                "1",
                "-vf",
                "scale='min(640,iw)':-2",
                "-q:v",
                "4",
                str(temporary),
            ]
            subprocess.run(command, check=True, capture_output=True, timeout=20)
            if not temporary.is_file() or temporary.stat().st_size == 0:
                raise RuntimeError("No thumbnail could be generated")
            os.replace(temporary, destination)
            return destination
        raise MediaImportError("This asset has no visual thumbnail")

    def _analyze_asset_sync(self, asset: MediaAsset) -> dict[str, Any]:
        """Describe local technical observations + available human labels.

        Heavy model services can later enrich this provider without changing UI
        contracts. This first product slice is offline, deterministic, and safe
        to run on machines without API keys.
        """
        library = self
        # Sibling transcript/metadata artifacts are local facts (not generated
        # claims). Extract their content only where present.
        observations: list[str] = []
        if asset.kind == "video":
            observations.append(
                f"video, {asset.width or '?'}×{asset.height or '?'}, "
                f"{asset.duration_s or 0:.1f}s"
            )
        elif asset.kind == "audio":
            observations.append(f"audio, {asset.duration_s or 0:.1f}s")
        else:
            observations.append("still image")
        annotations = library._read_collection(asset.id)
        # Reconcile timed subtitle portions on every analysis pass so a newly
        # added SRT/VTT gets the same cue index whether analysis or refresh ran.
        library._collect_transcript_sidecar(asset)
        annotations = library._read_collection(asset.id)
        sidecar_tags, sidecar_notes = _sidecar_annotations(asset.path)
        # A unique loose Markdown shot-card belongs to one folder primary asset;
        # avoid copying its labels onto every unrelated sibling clip.
        media_suffixes = {
            ".mp4",
            ".mov",
            ".mkv",
            ".m4v",
            ".webm",
            ".wav",
            ".mp3",
            ".flac",
            ".m4a",
            ".jpg",
            ".png",
            ".jpeg",
        }
        folder_siblings = sorted(
            p
            for p in asset.path.parent.iterdir()
            if p.is_file() and p.suffix.lower() in media_suffixes
        )
        candidate_note = asset.path.with_suffix(".md")
        candidate_note2 = asset.path.with_name(asset.path.name + ".md")
        loose = [
            p
            for p in asset.path.parent.glob("*.md")
            if p.stem not in {asset.path.stem, asset.path.name, "schema", "manifest"}
        ]
        if (
            len(loose) == 1
            and folder_siblings
            and folder_siblings[0] != asset.path
            and candidate_note not in loose
            and candidate_note2 not in loose
        ):
            # Keep only explicit stem-matched sidecars for non-primary files.
            from .metadata import (
                _collect_sidecar_notes,
                _collect_sidecar_tags,
                _parse_markdown_note,
            )

            sidecar_tags, sidecar_notes = [], []
            for stem in (asset.path.stem, asset.path.name):
                explicit_md = asset.path.with_name(stem + ".md")
                if explicit_md.is_file():
                    t, nn = _parse_markdown_note(
                        explicit_md.read_text(encoding="utf-8")
                    )
                    sidecar_tags.extend(t)
                    sidecar_notes.extend(nn)
                json_file = asset.path.with_name(stem + ".meta.json")
                if json_file.is_file():
                    try:
                        payload = json.loads(json_file.read_text(encoding="utf-8"))
                        sidecar_tags.extend(_collect_sidecar_tags(payload))
                        sidecar_notes.extend(_collect_sidecar_notes(payload))
                    except (json.JSONDecodeError, OSError):
                        pass
        context_terms = [*sidecar_tags, *sidecar_notes]
        if sidecar_tags or sidecar_notes:
            annotations = annotations.model_copy(
                update={
                    "tags": _normalise_tags([*annotations.tags, *sidecar_tags]),
                    "notes": [*annotations.notes, *sidecar_notes],
                    "note_terms": sorted(
                        set(annotations.note_terms)
                        | set(_split_terms(" ".join(context_terms)))
                    ),
                }
            )
        if annotations.transcripts:
            observations.append(
                "transcript: " + " ".join(annotations.transcripts)[:240]
            )
        if sidecar_notes:
            observations.append("sidecar notes: " + " ".join(sidecar_notes)[:240])
        scene_file = library._collection_dir(asset.id) / "scenes.jsonl"
        scenes = []
        if scene_file.is_file():
            for line in scene_file.read_text(encoding="utf-8").splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict):
                    label = (
                        item.get("caption")
                        or item.get("label")
                        or item.get("description")
                    )
                    if label:
                        scenes.append(str(label))
        if scenes:
            observations.append("scene notes: " + "; ".join(scenes[:4]))
        observation_file = library._collection_dir(asset.id) / "ai-observations.json"
        observation_file.parent.mkdir(parents=True, exist_ok=True)
        # Ensure context discovered during this pass is searchable without
        # claiming original human tags changed or rewriting source files.
        search_terms = sorted(set(context_terms) | set(annotations.transcript_terms))
        if search_terms:
            for kind, values in (("tags", sidecar_tags), ("notes", sidecar_notes)):
                if values:
                    library.record_alias_provenance(asset.id, values, kind)
            library.add_note_terms(asset.id, search_terms)
        observation_file.write_text(
            json.dumps(
                {
                    "summary": observations,
                    "tags": annotations.tags,
                    "notes": annotations.notes,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return {"observations": observations, "frames": []}

    def run_analysis(self, *, limit: int = 8) -> dict[str, Any]:
        """Process queued assets in bounded batch; stop cleanly on shutdown signal."""
        self.ensure_ai_tables()
        with self._ai_db() as db:
            rows = db.execute(
                "SELECT asset_id FROM ai_status WHERE state='queued' "
                "ORDER BY updated_at, asset_id LIMIT ?",
                (limit,),
            ).fetchall()
        processed, failed = 0, 0
        for row in rows:
            asset_id = row["asset_id"]
            try:
                asset = self.get(asset_id)
                with self._ai_db() as db:
                    old = db.execute(
                        "SELECT attempts FROM ai_status WHERE asset_id=?", (asset_id,)
                    ).fetchone()
                    attempts = (old["attempts"] if old else 0) + 1
                self._set_ai_status(
                    asset_id,
                    "running",
                    progress=0.15,
                    message="Reading media metadata and annotations",
                    fingerprint=asset.fingerprint,
                    attempts=attempts,
                )
                self._analyze_asset_sync(asset)
                self._set_ai_status(
                    asset_id,
                    "analyzed",
                    progress=1.0,
                    message="Local metadata and available text indexed",
                    fingerprint=asset.fingerprint,
                    attempts=attempts,
                )
                processed += 1
            except Exception as exc:
                failed += 1
                self._set_ai_status(
                    asset_id,
                    "failed",
                    progress=0,
                    message="Analysis needs attention",
                    fingerprint=getattr(locals().get("asset"), "fingerprint", ""),
                    error=str(exc)[:500],
                )
        return {
            "processed": processed,
            "failed": failed,
            "remaining": self.ai_overview()["queued"],
        }

    def recover_failed_analysis(self) -> int:
        """Reset explicitly failed jobs so only requested files are retried."""
        self.ensure_ai_tables()
        with self._ai_db() as db:
            cursor = db.execute(
                "UPDATE ai_status SET state='queued', progress=0, error='', "
                "updated_at=? WHERE state='failed'",
                (self._now(),),
            )
            return cursor.rowcount

    def ai_notes_temp_root(self) -> Path:
        return self.library_dir / "analysis-temp"

    def remove_ai_notes(self) -> None:
        shutil.rmtree(self.ai_notes_temp_root(), ignore_errors=True)

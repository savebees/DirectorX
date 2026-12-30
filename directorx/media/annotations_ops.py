from __future__ import annotations

import csv
import datetime as _dt
import html
import json
import os
import shutil
from pathlib import Path
from typing import Any, Literal

from .cues import SubtitleCue, cue_text, parse_subtitle_cues
from .metadata import (
    _CSV_FIELDS,
    _dedupe,
    _list_of_strings,
    _normalise_tags,
    _parse_markdown_note,
    _read_folder_manifest,
    _sidecar_annotations,
    _split_terms,
    _srt_text,
    _template_tag_list,
)
from .models import MediaAsset, MediaImportError
from .probe import SUPPORTED_SUFFIXES


class MediaAnnotationOperations:
    def apply_schema(self, folder: str | None = None) -> int:
        """Apply folder schemas and sidecar annotations to already-scanned media.

        A folder schema lives in ``schema.json``, ``folder.json``, ``manifest.json``,
        ``.directorx.json``, or ``.directorx/folder.json``. Its ``tags`` apply to
        every asset directly in that folder; ``tag`` may be a Zettelkasten-like
        template such as ``{"shoot/{parent}/{year}/{~yyyy-MM-dd}"}``. JSON or
        markdown sidecars nested under that folder are applied matching the
        media's stem; SRT/VTT files matching the media's name become searchable
        transcript terms. Returns the number of assets whose metadata changed.
        """
        directory = self.path_for(folder) if folder is not None else self.root
        directory = directory.resolve()
        if not directory.is_dir():
            raise NotADirectoryError(directory)
        applied_count = 0
        assets_before = {asset.id: asset for asset in self.list_assets(refresh=False)}
        manifest = _read_folder_manifest(directory)
        schema_tags = _normalise_tags(manifest.get("tags", [])) if manifest else []
        schema_notes: list[str] = []
        if manifest:
            schema_notes = _dedupe(
                _list_of_strings(manifest.get("notes"))
                + _list_of_strings(manifest.get("note"))
                + _list_of_strings(manifest.get("description"))
            )
        folder_tags = list(schema_tags)
        if manifest:
            folder_tags.extend(
                _template_tag_list(
                    manifest.get("tag"), directory.relative_to(self.root)
                )
            )
        for asset in assets_before.values():
            asset_parent = asset.path.parent.resolve()
            if asset_parent != directory and not asset_parent.is_relative_to(directory):
                continue
            # Folder schemas are discovered in each directory as well as the
            # requested root; child folders inherit their own schema and the
            # tag template is evaluated against that directory.
            local_manifest = _read_folder_manifest(asset_parent)
            tags = list(asset.tags)
            notes = list(asset.notes)
            sidecar_tags, sidecar_notes = _sidecar_annotations(asset.path)
            tags.extend(sidecar_tags)
            notes.extend(sidecar_notes)
            tags.extend(schema_tags)
            notes.extend(schema_notes)
            if local_manifest:
                tags.extend(_normalise_tags(local_manifest.get("tags", [])))
                tags.extend(
                    _template_tag_list(
                        local_manifest.get("tag"),
                        asset_parent.relative_to(self.root),
                    )
                )
                notes.extend(_list_of_strings(local_manifest.get("notes")))
                notes.extend(_list_of_strings(local_manifest.get("note")))
                notes.extend(_list_of_strings(local_manifest.get("description")))
            updated_tags = _normalise_tags(tags)
            updated_notes = _dedupe(notes)
            if updated_tags != asset.tags or updated_notes != asset.notes:
                self._write_asset(
                    asset.model_copy(
                        update={"tags": updated_tags, "notes": updated_notes}
                    )
                )
                applied_count += 1
            self._collect_transcript_sidecar(asset)
            if updated_tags != asset.tags:
                added = sorted(set(updated_tags) - set(asset.tags))
                if added:
                    self.record_alias_provenance(asset.id, added, "tags")
            if updated_notes != asset.notes:
                added_notes = sorted(set(updated_notes) - set(asset.notes))
                if added_notes:
                    self.record_alias_provenance(asset.id, added_notes, "notes")
            self.sync_alias_terms(asset.id)
        return applied_count

    def record_alias_provenance(
        self, asset_id: str, values: list[str], source: str
    ) -> None:
        """Remember which imported values may become derived search aliases."""
        self.get(asset_id)
        path = self._collection_dir(asset_id) / "aliases.json"
        payload = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        if not isinstance(payload, dict):
            payload = {}
        aliases = payload.get("aliases", [])
        if not isinstance(aliases, list):
            aliases = []
        aliases = [item for item in aliases if isinstance(item, dict)]
        for value in (str(item).strip() for item in values):
            if value and not any(
                item.get("value") == value and item.get("source") == source
                for item in aliases
            ):
                aliases.append({"value": value, "source": source})
        payload["aliases"] = aliases
        directory = path.parent
        directory.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    def derived_aliases(self, asset_id: str) -> set[str]:
        path = self._collection_dir(asset_id) / "aliases.json"
        try:
            payload = (
                json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
            )
        except (OSError, json.JSONDecodeError):
            return set()
        values = payload.get("aliases", []) if isinstance(payload, dict) else []
        return (
            {
                str(item.get("value", "")).casefold()
                for item in values
                if isinstance(item, dict)
            }
            if isinstance(values, list)
            else set()
        )

    def sync_alias_terms(self, asset_id: str) -> None:
        """Rebuild search aliases from owned inputs without editing human notes/tags."""
        asset = self.get(asset_id)
        path = self._collection_dir(asset_id) / "aliases.json"
        if not path.is_file():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(payload, dict) or not isinstance(
            payload.get("aliases"), list
        ):
            return
        active: list[str] = []
        for record in payload["aliases"]:
            if not isinstance(record, dict):
                continue
            value = str(record.get("value", ""))
            source = record.get("source")
            if source == "tags" and not any(
                tag.casefold() == value.casefold() for tag in asset.tags
            ):
                continue
            if source == "notes" and value not in asset.notes:
                continue
            if (
                source == "subtitles"
                and value.casefold() not in self._transcript_text(asset_id).casefold()
            ):
                continue
            if source == "observations" and not any(
                item["kind"] == "scene" and "Human scene: " + item["value"] == value
                for item in self._ai_observations(asset_id)
            ):
                continue
            # Other provenance (e.g. independent AI aliases) stays active.
            terms = _split_terms(value)
            if terms:
                active.extend(terms)
                active.append(value.strip())
        terms_path = self._collection_dir(asset_id) / "note-terms.json"
        if terms_path.is_file():
            try:
                existing = json.loads(terms_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                existing = []
            if isinstance(existing, list):
                # Subtitle words live in the transcript field. Keeping the
                # same words in note_terms lets separate cues produce false
                # single-field matches; legacy subtitle-only aliases are retired.
                retired = {
                    str(record.get("value", "")).casefold()
                    for record in payload["aliases"]
                    if isinstance(record, dict) and record.get("source") == "subtitles"
                }
                # One note/tag owns an exact alias entry, not every token that
                # happens to share its wording. Keep independently recorded
                # aliases; remove only the full phrase that lost its source.
                gone_values = {
                    str(record.get("value", "")).casefold()
                    for record in payload["aliases"]
                    if isinstance(record, dict)
                    and record.get("source") in {"tags", "notes"}
                    and not (
                        record.get("source") == "tags"
                        and any(
                            tag.casefold() == str(record.get("value", "")).casefold()
                            for tag in asset.tags
                        )
                    )
                    and not (
                        record.get("source") == "notes"
                        and record.get("value") in asset.notes
                    )
                }
                active_text = " ".join(active).casefold()
                kept = [
                    term
                    for term in existing
                    if str(term).casefold() not in retired
                    and (
                        str(term).casefold() not in gone_values
                        or str(term).casefold() in active_text
                    )
                ]
                active = sorted(set(active) | {str(term) for term in kept})
        terms_path.write_text(
            json.dumps(
                sorted({term.casefold() for term in active}),
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        self._reindex_fts(asset_id)

    def _collect_transcript_sidecar(self, asset: MediaAsset) -> list[str]:
        """Import all currently readable sidecars for one cataloged media.

        This is deliberately source-driven and idempotent: unchanged files are
        compared by parsed text/cues instead of appended as duplicate chunks.
        """
        from .metadata import _transcript_sidecar_paths

        changed: list[str] = []
        for candidate in _transcript_sidecar_paths(asset.path):
            tracked = self._collection_path(asset.id, "transcripts.jsonl")
            before = tracked.read_text(encoding="utf-8") if tracked.is_file() else ""
            self.associate_subtitle(asset.id, candidate)
            after = tracked.read_text(encoding="utf-8") if tracked.is_file() else ""
            if before != after:
                changed.append(str(candidate))
        return changed

    def _reconcile_sidecars(self, asset: MediaAsset) -> None:
        """Re-read tracked sidecar paths, pruning imports that no longer exist."""
        from .metadata import _transcript_sidecar_paths

        current = {
            str(path.resolve()) for path in _transcript_sidecar_paths(asset.path)
        }
        tracked = self._collection_path(asset.id, "transcripts.jsonl")
        if tracked.is_file():
            kept = []
            for line in tracked.read_text(encoding="utf-8").splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    kept.append(line)
                    continue
                source = str(item.get("source", "")) if isinstance(item, dict) else ""
                is_sidecar = source.lower().endswith(
                    (".srt", ".vtt")
                ) and not source.startswith("clip:")
                if (
                    is_sidecar
                    and source != str(asset.path.resolve())
                    and source not in current
                ):
                    continue
                kept.append(line)
            tracked.write_text(
                "\n".join(kept) + ("\n" if kept else ""), encoding="utf-8"
            )
        # transcript.txt is a derived view; stale removed sidecars must leave it.
        display = []
        if tracked.is_file():
            for line in tracked.read_text(encoding="utf-8").splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    display.append(item["text"].strip())
        if tracked.is_file():
            self._collection_path(asset.id, "transcript.txt").write_text(
                "\n".join(part for part in display if part)
                + ("\n" if any(display) else ""),
                encoding="utf-8",
            )
        self._collect_transcript_sidecar(asset)
        if (self._collection_dir(asset.id) / "aliases.json").is_file():
            # Drop legacy subtitle word aliases; transcripts remain the single
            # source of truth, including single-word searches.
            aliases_path = self._collection_dir(asset.id) / "aliases.json"
            try:
                aliases = json.loads(aliases_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                aliases = {}
            if isinstance(aliases, dict) and isinstance(aliases.get("aliases"), list):
                aliases["aliases"] = [
                    item
                    for item in aliases["aliases"]
                    if not (
                        isinstance(item, dict) and item.get("source") == "subtitles"
                    )
                ]
                aliases_path.write_text(
                    json.dumps(aliases, ensure_ascii=False) + "\n", encoding="utf-8"
                )
            self.sync_alias_terms(asset.id)

    def _append_transcript(
        self,
        asset_id: str,
        source: str,
        text: str,
        terms: list[str] | None = None,
        *,
        cues: list[SubtitleCue] | None = None,
    ) -> bool:
        directory = self._collection_dir(asset_id)
        directory.mkdir(parents=True, exist_ok=True)
        line_path = directory / "transcripts.jsonl"
        payload = {
            "source": source,
            "text": text,
            "terms": (_split_terms(text) if terms is None else list(terms)),
        }
        if cues is not None:
            payload["cues"] = [[cue.start_s, cue.end_s, cue.text] for cue in cues]
        line = json.dumps(payload, ensure_ascii=False)
        lines = (
            line_path.read_text(encoding="utf-8").splitlines()
            if line_path.is_file()
            else []
        )
        if line in lines:
            if (self._collection_dir(asset_id) / "aliases.json").is_file() and (
                source.lower().endswith((".srt", ".vtt")) or cues is not None
            ):
                self.sync_alias_terms(asset_id)
            return False
        # Reimporting a revised SRT/VTT replaces the old parsed cues for the
        # same attached source rather than appending the obsolete text again.
        # Manual/text transcripts from other sources remain independent.
        if cues is not None and source.lower().endswith((".srt", ".vtt")):
            kept = []
            for old in lines:
                try:
                    item = json.loads(old)
                except json.JSONDecodeError:
                    kept.append(old)
                    continue
                if not isinstance(item, dict) or item.get("source") != source:
                    kept.append(old)
            lines = kept
            line_path.write_text("\n".join([*lines, line]) + "\n", encoding="utf-8")
        else:
            with line_path.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
        text_path = directory / "transcript.txt"
        existing = text_path.read_text(encoding="utf-8") if text_path.is_file() else ""
        if text.strip() and text.strip() not in existing:
            with text_path.open("a", encoding="utf-8") as stream:
                if existing and not existing.endswith("\n"):
                    stream.write("\n")
                stream.write(text.strip() + "\n")
        if source.lower().endswith((".srt", ".vtt")) or cues is not None:
            self._recache_subtitle_cues(asset_id)
        if (self._collection_dir(asset_id) / "aliases.json").is_file():
            # Index subtitle text as visible evidence, not as independent
            # aliases. This prevents separate cues' terms combining into a
            # false note-term hit after import or revision.
            aliases_path = self._collection_dir(asset_id) / "aliases.json"
            try:
                aliases = json.loads(aliases_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                aliases = {}
            if isinstance(aliases, dict) and isinstance(aliases.get("aliases"), list):
                kept = [
                    item
                    for item in aliases["aliases"]
                    if not (
                        isinstance(item, dict) and item.get("source") == "subtitles"
                    )
                ]
                aliases["aliases"] = kept
                aliases_path.write_text(
                    json.dumps(aliases, ensure_ascii=False) + "\n", encoding="utf-8"
                )
            self.sync_alias_terms(asset_id)
        else:
            self._reindex_fts(asset_id)
        return True

    def associate_subtitle(
        self,
        media: str,
        subtitle: Path | str,
    ) -> list[str]:
        """Parse an SRT/VTT file into searchable transcript metadata.

        Accepts either a library key or an asset id and a subtitle path; one SRT
        can attach to many assets when an editor works with multiple cuts.
        """

        asset = self._asset_for_key(media)
        if asset is None:
            raise MediaImportError(f"Unknown media asset for subtitle: {media}")
        subtitle_path = Path(subtitle).expanduser().resolve()
        if not subtitle_path.is_file():
            raise MediaImportError(f"Subtitle file does not exist: {subtitle_path}")
        raw = subtitle_path.read_text(encoding="utf-8-sig", errors="replace")
        cues = parse_subtitle_cues(raw, vtt=subtitle_path.suffix.lower() == ".vtt")
        # Plain dialogue files attached under an SRT/VTT name remain text-only.
        text = cue_text(cues) if cues else _srt_text(html.unescape(raw))
        terms = _split_terms(text)
        self._append_transcript(
            asset.id, str(subtitle_path), text, terms, cues=cues or None
        )
        return terms

    def add_scene_metadata(
        self,
        media: str,
        scenes: list[dict[str, Any]],
    ) -> list[str]:
        """Attach normalized per-scene metadata produced by external classifiers."""
        asset = self._asset_for_key(media)
        if asset is None:
            raise MediaImportError(f"Unknown media asset: {media}")
        directory = self._collection_dir(asset.id)
        directory.mkdir(parents=True, exist_ok=True)
        scene_path = directory / "scenes.jsonl"
        ids: list[str] = []
        existing_lines = (
            scene_path.read_text(encoding="utf-8").splitlines()
            if scene_path.is_file()
            else []
        )
        for payload in scenes:
            cleaned = dict(payload)
            scene_id = str(
                cleaned.get("scene_id")
                or cleaned.get("id")
                or f"scene-{len(existing_lines) + len(ids) + 1:05d}"
            )
            cleaned["scene_id"] = scene_id
            ids.append(scene_id)
            line = json.dumps(cleaned, ensure_ascii=False)
            if line not in existing_lines:
                existing_lines.append(line)
                with scene_path.open("a", encoding="utf-8") as stream:
                    stream.write(line + "\n")
        self._reindex_fts(asset.id)
        return ids

    def attach_yolo(
        self,
        media: str,
        label: str,
        confidence: float,
        frame_s: float | None = None,
        bbox: tuple[float, float, float, float] | None = None,
    ) -> str:
        """Attach optional object-detection annotation for picky visual shots."""
        asset = self._asset_for_key(media)
        if asset is None:
            raise MediaImportError(f"Unknown media asset: {media}")
        directory = self._collection_dir(asset.id)
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "scene_id": (
                f"scene-yolo-{len(self._read_collection(asset.id).scenes) + 1:05d}"
            ),
            "label": label,
            "confidence": round(float(confidence), 4),
            "frame_s": frame_s,
            "bbox": list(bbox) if bbox is not None else None,
            "provenance": "object-detection",
        }
        with (directory / "scenes.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._reindex_fts(asset.id)
        return payload["scene_id"]

    def add_transcript_file(
        self,
        media: str,
        transcript: Path | str,
        *,
        terms: list[str] | None = None,
    ) -> None:
        asset = self._asset_for_key(media)
        if asset is None:
            raise MediaImportError(f"Unknown media asset: {media}")
        transcript_path = Path(transcript).expanduser().resolve()
        if not transcript_path.is_file():
            raise MediaImportError(f"Transcript file does not exist: {transcript_path}")
        self._append_transcript(
            asset.id,
            str(transcript_path),
            transcript_path.read_text(encoding="utf-8-sig"),
            terms,
        )

    def add_note_terms(self, media: str, terms: list[str]) -> None:
        asset = self._asset_for_key(media)
        if asset is None:
            raise MediaImportError(f"Unknown media asset: {media}")
        directory = self._collection_dir(asset.id)
        directory.mkdir(parents=True, exist_ok=True)
        existing: list[str] = []
        for key in ("note-terms.json", "tags.json"):
            path = directory / key
            if path.is_file():
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(payload, list):
                        existing.extend(str(value) for value in payload)
                except json.JSONDecodeError:
                    pass
        merged = sorted(
            {
                *[item.casefold() for item in existing],
                *[item.casefold() for item in terms if str(item).strip()],
            }
        )
        (directory / "note-terms.json").write_text(
            json.dumps(merged, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        self._reindex_fts(asset.id)

    def import_csv(
        self,
        csv_path: Path | str,
        *,
        folder: str | None = None,
        source_root: Path | None = None,
    ) -> list[MediaAsset]:
        """Bulk-tag media from a UTF-8 CSV sheet (path/id/tags/notes/srt...)."""
        path = Path(csv_path).expanduser().resolve()
        if not path.is_file():
            raise MediaImportError(f"CSV file does not exist: {path}")
        text = path.read_text(encoding="utf-8-sig")
        stripped = text.lstrip()
        if stripped.startswith("["):
            rows = json.loads(stripped)
            if not isinstance(rows, list) or not all(
                isinstance(row, dict) for row in rows
            ):
                raise MediaImportError(
                    "JSON style metadata table must be a list of objects"
                )
            rows = [
                {str(key).strip().lower(): value for key, value in row.items()}
                for row in rows
            ]
        else:
            rows = list(csv.DictReader(text.splitlines()))
        results: list[MediaAsset] = []
        base = (
            source_root.expanduser().resolve()
            if source_root is not None
            else path.parent
        )
        for row in rows:
            normalised = {
                (key or "").strip().lower(): (
                    value.strip() if isinstance(value, str) else value
                )
                for key, value in row.items()
                if key is not None
            }
            unknown = set(normalised) - _CSV_FIELDS
            if unknown:
                raise MediaImportError(
                    f"Unsupported CSV columns: {', '.join(sorted(unknown))}"
                )
            asset = self._resolve_import_row(normalised, folder=folder, base=base)
            tags = _normalise_tags(normalised.get("tags", ""))
            notes = _normalise_tags(normalised.get("notes", normalised.get("note", "")))
            title = normalised.get("title") or None
            if title:
                asset = self.edit(asset.id, title=str(title))
            if normalised.get("folder"):
                asset = self.edit(asset.id, add_tags=[str(normalised["folder"])])
            merged = self.edit(asset.id, add_tags=tags, add_notes=notes)
            srt_value = normalised.get("srt")
            if srt_value:
                srt_path = Path(str(srt_value)).expanduser()
                if not srt_path.is_absolute():
                    srt_path = base / srt_path
                self.associate_subtitle(merged.id, srt_path)
            results.append(self.get(merged.id))
        return results

    def _resolve_import_row(
        self,
        row: dict[str, Any],
        *,
        folder: str | None,
        base: Path,
    ) -> MediaAsset:
        for column in ("asset_id", "id"):
            if row.get(column):
                try:
                    return self.get(str(row[column]))
                except KeyError as exc:
                    raise MediaImportError(
                        f"Unknown asset id in CSV: {row[column]}"
                    ) from exc
        path_columns = [
            column for column in ("path", "file", "filename") if row.get(column)
        ]
        # Spreadsheet exports often put an id in a ``path`` column. Resolve
        # every text value as id first, then as a filesystem path.
        for column in path_columns:
            try:
                return self.get(str(row[column]))
            except KeyError:
                continue
        for column in path_columns:
            raw = Path(str(row[column])).expanduser()
            if raw.is_absolute():
                if raw.is_file():
                    return self.add(raw)
                raise MediaImportError(
                    f"CSV references a missing media file: {row[column]}"
                )
            candidate = self.path_for(str(raw))
            if candidate.exists():
                return self.add(candidate)
            external = base / raw
            if external.exists():
                if folder is not None:
                    return self._import_external_to_folder(external, folder)
                return self.add(external)
            raise MediaImportError(
                f"CSV references a missing media file: {row[column]}"
            )
        raise MediaImportError("CSV row must contain asset_id/id or path/file/filename")

    def import_notes(
        self,
        notes_dir: Path | str,
        *,
        folder: str | None = None,
    ) -> list[MediaAsset]:
        """Attach markdown/text note files to existing assets.

        Each note file can start with ``media-name`` on its first line and then
        a ``MediaName | tags, comma-separated`` line plus free text. Without the
        second line, ``#tag`` / ``tags: a, b`` lines are parsed as tags and all
        non-empty prose becomes notes. Notes are mirrored under
        ``.directorx/assets/<id>/`` for search and can optionally be tagged
        with ``folder``.
        """
        directory = Path(notes_dir).expanduser().resolve()
        if not directory.is_dir():
            raise MediaImportError(f"Notes directory does not exist: {directory}")
        assets_by_stem = {asset.path.stem: asset for asset in self.list_assets()}
        results: list[MediaAsset] = []
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".md", ".txt"}:
                continue
            text = path.read_text(encoding="utf-8-sig")
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            if not lines:
                continue
            # Recognise either a standalone note identity first line or a
            # "Media | description" pipe line inside the body.
            media_stem = path.stem
            pipe = next(
                (line for line in lines if "|" in line),
                None,
            )
            notes: list[str] = []
            tags: list[str] = []
            if pipe is not None:
                name_part, _, body_part = pipe.partition("|")
                candidate_name = name_part.strip()
                if Path(candidate_name).stem in assets_by_stem:
                    media_stem = Path(candidate_name).stem
                title_line = lines[0]
                if (
                    title_line is not pipe
                    and "|" not in title_line
                    and Path(title_line).stem not in assets_by_stem
                ):
                    tags.extend(_normalise_tags(title_line))
                labels = _normalise_tags(body_part)
                # Treat a short comma-separated pipe body as tags; preserve prose
                # such as "Blue fog, moored boats" as the descriptive note too.
                tags.extend(labels)
                if body_part.strip():
                    notes.append(body_part.strip())
                first_line = lines[0]
                if (
                    first_line != pipe
                    and "|" not in first_line
                    and first_line not in notes
                ):
                    notes.append(first_line)
                for line in lines[1:]:
                    if line != pipe and line not in notes:
                        notes.append(line)
            else:
                first = lines[0]
                if Path(first).stem in assets_by_stem:
                    media_stem = Path(first).stem
                parsed_tags, parsed_notes = _parse_markdown_note(text)
                tags.extend(parsed_tags)
                notes.extend(parsed_notes)
            asset = assets_by_stem.get(media_stem)
            if asset is None:
                continue
            note_dir = self._collection_dir(asset.id)
            note_dir.mkdir(parents=True, exist_ok=True)
            note_copy = note_dir / f"note-{path.stem}.txt"
            note_copy.write_text(text, encoding="utf-8")
            note_terms: list[str] = []
            note_terms_path = note_dir / "note-terms.json"
            if note_terms_path.is_file():
                try:
                    loaded = json.loads(note_terms_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, list):
                        note_terms = [str(item) for item in loaded]
                except json.JSONDecodeError:
                    pass
            note_terms.extend(_split_terms(" ".join(notes + tags)))
            note_terms_path.write_text(
                json.dumps(sorted(set(note_terms)), ensure_ascii=False, indent=2)
                + "\n",
                encoding="utf-8",
            )
            folder_tags = [folder] if folder is not None else []
            updated = self.edit(
                asset.id,
                add_tags=[*tags, *folder_tags],
                add_notes=notes,
            )
            results.append(updated)
        return results

    # ------------------------------------------------------------------
    # Edit organization: selects / shot lists
    # ------------------------------------------------------------------

    def create_collection(
        self,
        title: str,
        *,
        kind: Literal["selects", "shots", "bin"] = "shots",
        asset_ids: list[str] | None = None,
        query: str | None = None,
        filters: dict[str, Any] | None = None,
        note: str = "",
    ) -> str:

        if not title.strip():
            raise ValueError("Collection title cannot be empty")
        ids = list(asset_ids or [])
        if query is not None:
            hits = self.search(query, limit=1000)
            ids.extend(hit.asset.id for hit in hits)
        elif asset_ids is None and filters:
            matches = self._filter_assets(filters)
            ids = [asset.id for asset in matches]
        elif asset_ids is None:
            raise ValueError("Provide asset_ids, query, or filters")
        for asset_id in ids:
            self.get(asset_id)
        merged_ids = _dedupe(ids)
        with self._connect() as connection:
            existing = {
                item[0] for item in connection.execute("SELECT id FROM collections")
            }
        number = len(existing) + 1
        collection_id = f"collection-{number:04d}"
        while collection_id in existing:
            number += 1
            collection_id = f"collection-{number:04d}"
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO collections (id, kind, title, filters_json, "
                "asset_ids_json, created_text, note) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    collection_id,
                    kind,
                    title.strip(),
                    json.dumps(filters or {}, ensure_ascii=False),
                    json.dumps(merged_ids, ensure_ascii=False),
                    _dt.datetime.now(_dt.UTC).isoformat(),
                    note,
                ),
            )
        if kind == "selects":
            for asset_id in merged_ids:
                self.edit(asset_id, add_tags=[f"select:{title.strip()}"])
        return collection_id

    def _filter_assets(self, filters: dict[str, Any]) -> list[MediaAsset]:
        assets = self.list_assets(
            kind=filters.get("kind"),
            tag=filters.get("tag"),
            folder=filters.get("folder"),
            status=filters.get("status"),
        )
        min_duration = filters.get("min_duration_s")
        max_duration = filters.get("max_duration_s")
        if min_duration is not None:
            assets = [
                asset
                for asset in assets
                if asset.duration_s is not None
                and asset.duration_s >= float(min_duration)
            ]
        if max_duration is not None:
            assets = [
                asset
                for asset in assets
                if asset.duration_s is not None
                and asset.duration_s <= float(max_duration)
            ]
        return assets

    def list_collections(self, *, kind: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM collections"
        params: list[object] = []
        if kind is not None:
            sql += " WHERE kind = ?"
            params.append(kind)
        sql += " ORDER BY created_text, id"
        with self._connect() as connection:
            rows = connection.execute(sql, params).fetchall()
        return [
            {
                "id": row["id"],
                "kind": row["kind"],
                "title": row["title"],
                "filters": json.loads(row["filters_json"]),
                "asset_ids": json.loads(row["asset_ids_json"]),
                "created_at": row["created_text"],
                "note": row["note"],
            }
            for row in rows
        ]

    def get_collection(self, collection_id: str) -> dict[str, Any]:
        for item in self.list_collections():
            if item["id"] == collection_id:
                return item
        raise KeyError(f"Unknown collection: {collection_id}")

    def export_selects(
        self,
        collection_id: str,
        destination: Path,
        *,
        csv_path: Path | None = None,
        mode: Literal["copy", "link", "symlink"] = "copy",
    ) -> dict[str, Any]:
        """Export collection picks to a working folder and/or spreadsheet."""
        collection = self.get_collection(collection_id)
        assets = [self.get(asset_id) for asset_id in collection["asset_ids"]]
        destination = destination.expanduser().resolve()
        available = [asset for asset in assets if asset.path.is_file()]
        offline = [asset.id for asset in assets if not asset.path.is_file()]
        if mode == "copy" and destination.is_dir():
            existing = [
                path
                for path in destination.iterdir()
                if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
            ]
            if existing:
                raise MediaImportError(
                    "Destination already contains files; choose a new export "
                    f"folder: {destination}"
                )
        destination.mkdir(parents=True, exist_ok=True)
        for asset in available:
            target = destination / asset.path.name
            if target.exists() and target.resolve() != asset.path.resolve():
                number = 1
                target = destination / f"{asset.id}{asset.path.suffix}"
                while target.exists():
                    target = destination / f"{asset.id}-{number}{asset.path.suffix}"
                    number += 1
            if mode == "copy":
                shutil.copy2(asset.path, target)
            elif mode == "link":
                try:
                    target.hardlink_to(asset.path)
                except OSError:
                    shutil.copy2(asset.path, target)
            else:
                os.symlink(asset.path, target)
        if csv_path is not None:
            output_csv = csv_path.expanduser().resolve()
            output_csv.parent.mkdir(parents=True, exist_ok=True)
            with output_csv.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(
                    [
                        "id",
                        "title",
                        "path",
                        "kind",
                        "duration_s",
                        "tags",
                        "notes",
                        "status",
                    ]
                )
                for asset in assets:
                    writer.writerow(
                        [
                            asset.id,
                            asset.title,
                            asset.path,
                            asset.kind,
                            asset.duration_s or "",
                            ",".join(asset.tags),
                            " | ".join(asset.notes),
                            asset.status,
                        ]
                    )
        return {
            "collection": collection,
            "destination": str(destination),
            "exported": len(available),
            "offline": offline,
        }

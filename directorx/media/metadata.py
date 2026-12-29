from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def _normalise_tags(values: list[str] | tuple[str, ...] | str | None) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        chunks = re.split(r"[,，;；\n]+", values)
    else:
        chunks = list(values)
    seen: dict[str, str] = {}
    for chunk in chunks:
        for piece in re.split(r"[,，;；]+", str(chunk)):
            clean = piece.strip()
            if not clean:
                continue
            lowered = clean.casefold()
            seen.setdefault(lowered, clean)
    return sorted(seen.values(), key=str.casefold)


def _dedupe(values: list[str], *, casefold: bool = False) -> list[str]:
    if casefold:
        seen: set[str] = set()
        result = []
        for value in values:
            key = value.casefold()
            if key in seen:
                continue
            seen.add(key)
            result.append(value)
        return result
    result = []
    for value in values:
        if value not in result:
            result.append(value)
    return result


def _tokens(text: str) -> set[str]:
    lowered = text.lower()
    words = set(re.findall(r"[a-z0-9_]+", lowered))
    cjk = "".join(re.findall(r"[\u4e00-\u9fff]", lowered))
    words.update(cjk[index : index + 2] for index in range(max(0, len(cjk) - 1)))
    words.update(cjk)
    return {word for word in words if word}


def _split_terms(text: str) -> list[str]:
    return [piece.casefold() for piece in re.split(r"[,\s;，；]+", text) if piece]


def _transcript_sidecar_paths(media_path: Path) -> list[Path]:
    """Return existing matching SRT/VTT sidecars without scanning directories."""
    candidates: list[Path] = []
    names = [
        media_path.with_suffix(".srt"),
        media_path.with_suffix(".vtt"),
        media_path.with_name(media_path.name + ".srt"),
        media_path.with_name(media_path.name + ".vtt"),
    ]
    for candidate in dict.fromkeys(names):
        if candidate.is_file() and candidate not in candidates:
            candidates.append(candidate)
    return candidates


def _srt_text(raw: str) -> str:
    lines = []
    for line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        stripped = line.strip()
        if not stripped or stripped.isdigit() or "-->" in stripped:
            continue
        lines.append(stripped)
    return " ".join(lines)


def _list_of_strings(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple)):
        return [
            str(item).strip()
            for item in value
            if isinstance(item, (str, int, float)) and str(item).strip()
        ]
    return []


def _template_tag_list(template: Any, relative: Path) -> list[str]:
    """Expand a folder schema tag template such as ``{year}/{project}``."""
    if not template:
        return []
    templates = template if isinstance(template, (list, tuple)) else [template]
    parts = relative.parts
    context = {
        "folder": relative.as_posix(),
        "parent": parts[-1] if parts else "",
        "grandparent": parts[-2] if len(parts) > 1 else "",
    }
    import datetime as _dt

    now = _dt.datetime.now()
    context["year"] = now.strftime("%Y")
    context["month"] = now.strftime("%m")
    context["day"] = now.strftime("%d")
    results: list[str] = []
    for raw in templates:
        if not isinstance(raw, str) or not raw.strip():
            continue
        expanded = raw.format(**context)
        expanded = re.sub(
            r"~yyyy[/-]MM[/-]dd",
            now.strftime("%Y-%m-%d"),
            expanded,
        )
        expanded = re.sub(r"~yyyy[/-]MM", now.strftime("%Y-%m"), expanded)
        expanded = re.sub(r"~yyyy", now.strftime("%Y"), expanded)
        for piece in expanded.split("/"):
            clean = piece.strip()
            if clean:
                results.append(clean)
    return results


def _parse_markdown_note(text: str) -> tuple[list[str], list[str]]:
    """Parse optional YAML-style front matter and the markdown body."""
    lines = text.replace("\r\n", "\n").split("\n")
    tags: list[str] = []
    notes: list[str] = []
    body_start = 0
    if len(lines) >= 3 and lines[0].strip() == "---":
        for index in range(1, len(lines)):
            if lines[index].strip() == "---":
                for line in lines[1:index]:
                    key, separator, value = line.partition(":")
                    if not separator:
                        continue
                    key = key.strip().casefold()
                    if key in {"tags", "tag", "labels"}:
                        cleaned = value.strip().strip("[]")
                        tags = _normalise_tags(cleaned)
                    elif key in {"note", "notes", "description"}:
                        notes.extend(_list_of_strings(value.strip().strip('"')))
                body_start = index + 1
                break
    for line in lines[body_start:]:
        stripped = line.strip().lstrip("#").strip()
        if stripped and not stripped.startswith("<!--"):
            notes.append(stripped)
    return tags, notes


def _collect_sidecar_tags(payload: dict[str, Any]) -> list[str]:
    tags: list[str] = []
    for key in ("tags", "tag", "labels", "label", "scene_labels"):
        value = payload.get(key)
        if isinstance(value, str):
            tags.extend(_normalise_tags(value))
        elif isinstance(value, list):
            tags.extend(str(item) for item in value if str(item).strip())
    return tags


def _collect_sidecar_notes(payload: dict[str, Any]) -> list[str]:
    notes: list[str] = []
    for key in ("notes", "note", "description", "summary", "comment", "caption"):
        notes.extend(_list_of_strings(payload.get(key)))
    return notes


def _read_folder_manifest(directory: Path) -> dict[str, Any] | None:
    for filename in ("schema.json", "folder.json", "manifest.json", ".directorx.json"):
        path = directory / filename
        if path.is_file():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                return payload
    path = directory / ".directorx" / "folder.json"
    if path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        return payload if isinstance(payload, dict) else None
    return None


def _sidecar_annotations(media_path: Path) -> tuple[list[str], list[str]]:
    tags: list[str] = []
    notes: list[str] = []
    for stem in [media_path.stem, media_path.name]:
        for suffix in (".md", ".json", ".meta.json", ".txt.json"):
            candidate = media_path.with_name(stem + suffix)
            if not candidate.is_file():
                continue
            try:
                text = candidate.read_text(encoding="utf-8")
            except OSError:
                continue
            if suffix in {".json", ".meta.json", ".txt.json"}:
                try:
                    payload = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict):
                    tags.extend(_collect_sidecar_tags(payload))
                    notes.extend(_collect_sidecar_notes(payload))
            else:
                parsed, markdown_notes = _parse_markdown_note(text)
                tags.extend(parsed)
                notes.extend(markdown_notes)
    extra_notes = [
        candidate
        for candidate in media_path.parent.glob("*.md")
        if candidate.stem
        not in {media_path.name, media_path.stem, "schema", "manifest"}
    ]
    if len(extra_notes) == 1:
        try:
            parsed, markdown_notes = _parse_markdown_note(
                extra_notes[0].read_text(encoding="utf-8")
            )
            tags.extend(parsed)
            notes.extend(markdown_notes)
        except OSError:
            pass
    return tags, notes


_NOTE_FIELDS = {"tags", "notes", "note", "description", "label", "labels", "title"}
_CSV_FIELDS = {
    "path",
    "file",
    "filename",
    "asset_id",
    "id",
    "title",
    "tags",
    "notes",
    "srt",
    "status",
    "kind",
    "duration",
    "duration_s",
    "folder",
    "folder_id",
    "folder_name",
}

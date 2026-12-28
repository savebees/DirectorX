"""Portable curation archive for the DirectorX workbench (JSON only)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ARCHIVE_FORMAT = "directorx-workbench-archive"
ARCHIVE_VERSION = 1
MAX_ITEMS = 25_000
OBSERVATION_PREFIXES = {"description": "Human observation: ", "scene": "Human scene: "}


class ArchiveError(ValueError):
    """An archive is malformed, incompatible or needs relinking."""


def _checksum(data: dict[str, Any]) -> str:
    encoded = json.dumps(
        data, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def _text(value: Any, limit: int, *, required: bool = False) -> str:
    if (
        not isinstance(value, str)
        or len(value) > limit
        or (required and not value.strip())
    ):
        raise ArchiveError("Archive contains an invalid text field")
    return value.strip()


def _strings(value: Any, limit: int) -> list[str]:
    if (
        not isinstance(value, list)
        or len(value) > limit
        or any(not isinstance(v, str) for v in value)
    ):
        raise ArchiveError("Archive contains an invalid list")
    return list(dict.fromkeys(v.strip() for v in value if v.strip()))


def export_archive(library: Any, workbench: Any) -> dict[str, Any]:
    """Consistent snapshot of human labels, notes, selects and project briefs.

    Includes the catalogue's recorded media fingerprints and paths for matching.
    Excludes binary footage, thumbnails, model context and raw transcript files.
    """
    with workbench._query_lock, library._connect() as db:
        db.isolation_level = None
        db.execute("BEGIN")
        try:
            rows = db.execute("SELECT * FROM assets ORDER BY id").fetchall()
            if len(rows) > MAX_ITEMS:
                raise ArchiveError("Archives support up to 25,000 catalogued assets")
            assets = []
            for index, row in enumerate(rows):
                asset = library._row_to_asset(row, refresh_status=False)
                assets.append(
                    {
                        "id": _text(asset.id, 128, required=True),
                        "title": _text(asset.title, 200, required=True),
                        "fingerprint": _text(asset.fingerprint, 128, required=True),
                        "relative_path": (
                            asset.path.relative_to(library.root).as_posix()
                            if asset.path.is_relative_to(library.root)
                            else None
                        ),
                        "size_bytes": asset.size_bytes,
                        "tags": _strings(asset.tags, 80),
                        "notes": _strings(asset.notes, 1000),
                    }
                )
                observations = library._ai_observations(asset.id)
                if index % 500 == 0 and not db.in_transaction:
                    db.execute("BEGIN")
                if len(observations) > 100_000:
                    raise ArchiveError("Archive supports up to 100,000 observations")
                for item in observations:
                    assets[-1].setdefault("observations", []).append(
                        {
                            "kind": item["kind"],
                            "value": item["value"],
                            "created_at": item["created_at"],
                        }
                    )
            collections = [
                {
                    key: value
                    for key, value in item.items()
                    if key
                    in (
                        "id",
                        "kind",
                        "title",
                        "asset_ids",
                        "filters",
                        "created_at",
                        "note",
                    )
                }
                for item in library.list_collections()
            ]
            projects = []
            for summary in workbench.projects_list():
                full = workbench.project(summary["id"])
                projects.append(
                    {
                        key: full[key]
                        for key in (
                            "id",
                            "name",
                            "brief",
                            "target_duration_s",
                            "created_at",
                            "updated_at",
                            "asset_ids",
                        )
                    }
                )
            data = {
                "format": ARCHIVE_FORMAT,
                "version": ARCHIVE_VERSION,
                "assets": assets,
                "collections": collections,
                "projects": projects,
            }
        except BaseException:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
    return {**data, "checksum": _checksum(data)}


def validate_archive(payload: Any) -> dict[str, Any]:
    try:
        if (
            not isinstance(payload, dict)
            or payload.get("format") != ARCHIVE_FORMAT
            or payload.get("version") != ARCHIVE_VERSION
        ):
            raise ArchiveError("Unsupported archive format or version")
        data = {
            key: payload.get(key)
            for key in ("format", "version", "assets", "collections", "projects")
        }
        if not isinstance(payload.get("checksum"), str) or payload[
            "checksum"
        ] != _checksum(data):
            raise ArchiveError("Archive checksum does not match its contents")
        for key, limit in (
            ("assets", MAX_ITEMS),
            ("collections", 10_000),
            ("projects", 10_000),
        ):
            if not isinstance(data[key], list) or len(data[key]) > limit:
                raise ArchiveError(f"Archive {key} must be a bounded list")
        ids: set[str] = set()
        fingerprints: set[str] = set()
        for item in data["assets"]:
            if not isinstance(item, dict):
                raise ArchiveError("Each archived asset must be an object")
            asset_id = _text(item["id"], 128, required=True)
            title = _text(item["title"], 200, required=True)
            fingerprint = _text(item["fingerprint"], 128, required=True)
            if len(fingerprint) < 16 or asset_id in ids or fingerprint in fingerprints:
                raise ArchiveError(
                    "Archive contains an invalid or duplicate media fingerprint"
                )
            ids.add(asset_id)
            fingerprints.add(fingerprint)
            tags = _strings(item.get("tags"), 80)
            notes = _strings(item.get("notes"), 1000)
            relative = item.get("relative_path")
            if relative is not None:
                relative = _text(relative, 2048)
                parts = Path(relative).parts
                if Path(relative).is_absolute() or ".." in parts or not parts:
                    raise ArchiveError("Archive contains a path outside the library")
            size = item.get("size_bytes", 0)
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                raise ArchiveError("Archive contains an invalid media size")
            observations = item.get("observations", [])
            if not isinstance(observations, list) or len(observations) > 2000:
                raise ArchiveError("Archive contains an invalid observation list")
            for obs in observations:
                if not isinstance(obs, dict) or obs.get("kind") not in {
                    "label",
                    "description",
                    "scene",
                }:
                    raise ArchiveError("Archive contains an invalid observation")
                _text(obs["value"], 2000, required=True)
                _text(obs.get("created_at", ""), 100)
            item.update(
                id=asset_id,
                title=title,
                fingerprint=fingerprint,
                relative_path=relative,
                size_bytes=size,
                tags=tags,
                notes=notes,
                observations=observations,
            )
        collection_ids: set[str] = set()
        for item in data["collections"]:
            if not isinstance(item, dict) or item.get("kind") not in {
                "selects",
                "shots",
                "bin",
            }:
                raise ArchiveError("Archive contains an invalid collection")
            collection_id = _text(item["id"], 128, required=True)
            if collection_id in collection_ids:
                raise ArchiveError("Archive contains a duplicate collection ID")
            collection_ids.add(collection_id)
            _text(item.get("created_at", ""), 100)
            if not isinstance(item.get("filters", {}), dict):
                raise ArchiveError("Archive contains invalid collection filters")
            _text(item["title"], 100, required=True)
            _text(item.get("note", ""), 2000)
            refs = _strings(item.get("asset_ids"), 10_000)
            if any(ref not in ids for ref in refs):
                raise ArchiveError(
                    "Collection refers to media not present in the archive"
                )
            item.update(asset_ids=refs)
        project_ids: set[str] = set()
        for item in data["projects"]:
            if not isinstance(item, dict):
                raise ArchiveError("Archive contains an invalid project")
            project_id = _text(item["id"], 100, required=True)
            if project_id in project_ids or Path(project_id).name != project_id:
                raise ArchiveError(
                    "Archive contains an invalid or duplicate project ID"
                )
            project_ids.add(project_id)
            _text(item["name"], 100, required=True)
            _text(item.get("brief", ""), 4000)
            _text(item.get("created_at", ""), 100)
            _text(item.get("updated_at", ""), 100)
            duration = item["target_duration_s"]
            if (
                isinstance(duration, bool)
                or not isinstance(duration, (float, int))
                or not 2 <= duration <= 7200
            ):
                raise ArchiveError("Archived project duration is out of range")
            refs = _strings(item.get("asset_ids"), MAX_ITEMS)
            if any(ref not in ids for ref in refs):
                raise ArchiveError("Project refers to media not present in the archive")
            item.update(asset_ids=refs)
        return data
    except KeyError as exc:
        raise ArchiveError(
            f"Archive is missing a required field: {exc.args[0]}"
        ) from exc


def _match(
    library: Any, archive: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    current = {asset.fingerprint: asset for asset in library.list_assets(refresh=False)}
    # SHA-256 is the identity boundary. A same filename or same path with new
    # bytes is NOT silently treated as the same shot, even if sizes match.
    matches = {
        item["id"]: current.get(item["fingerprint"]) for item in archive["assets"]
    }
    missing = [
        {
            "id": item["id"],
            "title": item["title"],
            "archived_path": item["relative_path"],
            "fingerprint": item["fingerprint"][:12],
        }
        for item in archive["assets"]
        if matches[item["id"]] is None
    ]
    return matches, missing


def plan_restore(
    library: Any, workbench: Any, archive: dict[str, Any]
) -> dict[str, Any]:
    """Non-destructive preflight. Does not scan, relink, import or write rows."""
    data = validate_archive(archive)
    matches, missing = _match(library, data)
    known = {item["id"] for item in workbench.projects_list()}
    return {
        "valid": True,
        "matched": len(data["assets"]) - len(missing),
        "missing": missing,
        "can_restore": not missing,
        "archive_counts": {
            "assets": len(data["assets"]),
            "observations": sum(len(item["observations"]) for item in data["assets"]),
            "collections": len(data["collections"]),
            "projects": len(data["projects"]),
        },
        "existing_project_ids": sorted(known & {p["id"] for p in data["projects"]}),
        "assets": [
            {
                "id": item["id"],
                "title": item["title"],
                "status": "matched" if matches[item["id"]] else "missing",
            }
            for item in data["assets"]
        ],
        "note": (
            "Nothing changed. Restore needs every archived asset to exist here "
            "or be relinked by an exact fingerprint match."
        ),
    }


def restore_archive(
    library: Any,
    workbench: Any,
    archive: dict[str, Any],
    *,
    resolve: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Merge missing human annotations, collections and projects.

    Existing labels, notes, observations, collections and projects win; archive
    values fill only absent fields. Asset, observation, collection and project
    writes commit in a single SQLite transaction. Project/collection side files
    are rebuilt only after commit; tags added by a newly created selection are
    included in that transaction as well.
    """
    data = validate_archive(archive)
    matches, missing = _match(library, data)
    for old, new in (resolve or {}).items():
        source = next((a for a in data["assets"] if a["id"] == old), None)
        if source is None:
            raise ArchiveError(f"Unknown archived asset in mapping: {old}")
        target = library.get(new)
        if target.fingerprint != source["fingerprint"]:
            raise ArchiveError(f"Fingerprint check failed for relinked asset: {old}")
        matches[old] = target
    if any(target is None for target in matches.values()):
        raise ArchiveError(
            "Restore needs all archived media to be matched by fingerprint "
            "before applying"
        )
    mapping = {old: target.id for old, target in matches.items() if target is not None}
    db = library._ai_db()
    try:
        db.execute("BEGIN IMMEDIATE")
        counts = {
            "assets_updated": 0,
            "observations_added": 0,
            "collections_added": 0,
            "collections_updated": 0,
            "projects_added": 0,
            "projects_skipped": 0,
        }
        for item in data["assets"]:
            asset = matches[item["id"]]
            assert asset is not None
            tags, notes = list(asset.tags), list(asset.notes)
            for obs in item["observations"]:
                exists = db.execute(
                    "SELECT 1 FROM human_observations "
                    "WHERE asset_id=? AND kind=? AND value=?",
                    (asset.id, obs["kind"], obs["value"]),
                ).fetchone()
                if not exists:
                    db.execute(
                        "INSERT INTO human_observations"
                        "(asset_id,kind,value,created_at) VALUES (?,?,?,?)",
                        (
                            asset.id,
                            obs["kind"],
                            obs["value"],
                            obs.get("created_at", "") or library._now(),
                        ),
                    )
                    counts["observations_added"] += 1
                if obs["kind"] in OBSERVATION_PREFIXES:
                    derived = OBSERVATION_PREFIXES[obs["kind"]] + obs["value"]
                    if not exists and derived not in notes:
                        notes.append(derived)
                elif obs["value"].casefold() not in {t.casefold() for t in tags}:
                    tags.append(obs["value"])
            tag_names = {t.casefold() for t in tags}
            for tag in item["tags"]:
                if tag.casefold() not in tag_names:
                    tags.append(tag)
                    tag_names.add(tag.casefold())
            for note in item["notes"]:
                if note not in notes:
                    notes.append(note)
            if tags != asset.tags or notes != asset.notes:
                from directorx.media.metadata import _normalise_tags

                db.execute(
                    "UPDATE assets SET tags_json=?, notes_json=? WHERE id=?",
                    (
                        json.dumps(_normalise_tags(tags), ensure_ascii=False),
                        json.dumps(notes, ensure_ascii=False),
                        asset.id,
                    ),
                )
                counts["assets_updated"] += 1

        def map_ids(ids: list[str]) -> list[str]:
            return list(dict.fromkeys(mapping.get(item, item) for item in ids))

        existing_collections = db.execute("SELECT * FROM collections").fetchall()
        existing_ids = {row["id"] for row in existing_collections}
        for item in data["collections"]:
            ids = map_ids(item["asset_ids"])
            existing = next(
                (
                    row
                    for row in existing_collections
                    if row["title"] == item["title"] and row["kind"] == item["kind"]
                ),
                None,
            )
            if existing is not None:
                union = list(
                    dict.fromkeys([*json.loads(existing["asset_ids_json"]), *ids])
                )
                if union != json.loads(existing["asset_ids_json"]):
                    db.execute(
                        "UPDATE collections SET asset_ids_json=? WHERE id=?",
                        (json.dumps(union, ensure_ascii=False), existing["id"]),
                    )
                    counts["collections_updated"] += 1
                collection_id, collection_title = existing["id"], existing["title"]
            else:
                collection_id = item["id"]
                if collection_id in existing_ids:
                    # ID collision with different title/type: derive a safe
                    # unique ID rather than overwrite another collection.
                    base = collection_id
                    i = 2
                    while collection_id in existing_ids:
                        collection_id = f"{base}-restored-{i}"
                        i += 1
                db.execute(
                    "INSERT INTO collections(id,kind,title,filters_json,"
                    "asset_ids_json,created_text,created_by,note) "
                    "VALUES (?,?,?,?,?,?,'',?)",
                    (
                        collection_id,
                        item["kind"],
                        item["title"],
                        json.dumps(item.get("filters", {}), ensure_ascii=False),
                        json.dumps(ids, ensure_ascii=False),
                        item.get("created_at", "") or library._now(),
                        item.get("note", ""),
                    ),
                )
                existing_collections.append(
                    {
                        "id": collection_id,
                        "kind": item["kind"],
                        "title": item["title"],
                        "asset_ids_json": json.dumps(ids),
                    }
                )
                existing_ids.add(collection_id)
                counts["collections_added"] += 1
                collection_title = item["title"]
            if item["kind"] == "selects":
                # Re-place select:* until every mapped item in the merged set.
                for aid in ids:
                    row = db.execute(
                        "SELECT tags_json FROM assets WHERE id=?", (aid,)
                    ).fetchone()
                    tags = json.loads(row["tags_json"] or "[]")
                    wanted = f"select:{collection_title}"
                    if wanted not in tags:
                        tags.append(wanted)
                        db.execute(
                            "UPDATE assets SET tags_json=? WHERE id=?",
                            (
                                json.dumps(
                                    sorted(dict.fromkeys(tags), key=str.casefold),
                                    ensure_ascii=False,
                                ),
                                aid,
                            ),
                        )
        projects = db.execute("SELECT id,name FROM projects").fetchall()
        existing_project_ids = {row["id"] for row in projects}
        existing_names = {row["name"].casefold() for row in projects}
        for item in data["projects"]:
            if (
                item["id"] in existing_project_ids
                or item["name"].casefold() in existing_names
            ):
                counts["projects_skipped"] += 1
                continue
            now = item.get("created_at", "") or library._now()
            db.execute(
                "INSERT INTO projects VALUES (?,?,?,?,?,?)",
                (
                    item["id"],
                    item["name"],
                    item.get("brief", ""),
                    float(item["target_duration_s"]),
                    now,
                    item.get("updated_at", "") or now,
                ),
            )
            for aid in map_ids(item["asset_ids"]):
                db.execute(
                    "INSERT OR IGNORE INTO project_media VALUES (?,?,?)",
                    (item["id"], aid, now),
                )
            existing_project_ids.add(item["id"])
            existing_names.add(item["name"].casefold())
            counts["projects_added"] += 1
        db.execute("COMMIT")
    except BaseException:
        if db.in_transaction:
            db.execute("ROLLBACK")
        raise
    finally:
        db.close()
    # FTS and tag sidecar indexes must match the merged values, not their old
    # copies, even when no physical media was changed.
    for item in data["assets"]:
        asset = matches[item["id"]]
        assert asset is not None
        library._reindex_fts(asset.id)
    library.apply_schema()
    workbench._tag_cache = None
    workbench._folder_cache = None
    return {"valid": True, "restored": counts, "matched": len(mapping)}

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from directorx.media import (
    MediaImportError,
    MediaLibrary,
    describe_asset,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m directorx.cli.media",
        description=(
            "Manage a DirectorX media library: scan folder trees, import files, "
            "browse and search by tag/notes/subtitles, organize selects, and "
            "import CSV or note metadata."
        ),
    )
    parser.add_argument(
        "--library",
        type=Path,
        default=Path("media"),
        help="Media library root (default: media)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.toml"),
        help="Config whose paths.media_dir is used when --library is omitted",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    init = subparsers.add_parser("init", help="Create the library folders")
    init.add_argument("--json", action="store_true")

    scan = subparsers.add_parser(
        "scan",
        help="Scan directories for video, audio, and still images",
    )
    scan.add_argument("--source", type=Path, default=None)
    scan.add_argument("--no-recursive", action="store_true")
    scan.add_argument("--tag", action="append", default=[])
    scan.add_argument("--note", action="append", default=[])
    scan.add_argument("--apply-schema", action="store_true")
    scan.add_argument("--json", action="store_true")

    add = subparsers.add_parser("add", help="Register one file inside the library")
    add.add_argument("path")
    add.add_argument("--tag", action="append", default=[])
    add.add_argument("--note", action="append", default=[])
    add.add_argument("--json", action="store_true")

    ingest = subparsers.add_parser(
        "ingest",
        help="Copy, move, or hard-link external files/folders into the library",
    )
    ingest.add_argument("source", type=Path)
    ingest.add_argument(
        "--mode",
        choices=("copy", "move", "link", "reference"),
        default="copy",
        help=(
            "copy/move/hard-link files into the library, or reference "
            "external media in place (like a project-only media link bin)"
        ),
    )
    ingest.add_argument("--tag", action="append", default=[])
    ingest.add_argument("--note", action="append", default=[])
    ingest.add_argument("--json", action="store_true")

    listing = subparsers.add_parser("list", help="List cataloged assets")
    listing.add_argument("--kind", choices=("video", "audio", "image"))
    listing.add_argument("--tag")
    listing.add_argument("--folder")
    listing.add_argument("--status", choices=("available", "offline"))
    listing.add_argument("--json", action="store_true")

    search = subparsers.add_parser(
        "search",
        help="Search tags, notes, file names, and subtitle/transcript terms",
    )
    search.add_argument("query")
    search.add_argument("--kind", choices=("video", "audio", "image"))
    search.add_argument("--tag")
    search.add_argument("--folder")
    search.add_argument("--status", choices=("available", "offline"))
    search.add_argument("--limit", type=int, default=20)
    search.add_argument("--json", action="store_true")

    show = subparsers.add_parser("show", help="Show one asset")
    show.add_argument("asset_id")
    show.add_argument("--json", action="store_true")

    tag = subparsers.add_parser("tag", help="Edit tags on an asset")
    tag.add_argument("asset_id")
    tag.add_argument("--add", action="append", default=[])
    tag.add_argument("--remove", action="append", default=[])
    tag.add_argument("--set", dest="set_tags", action="append", default=None)
    tag.add_argument("--json", action="store_true")

    note = subparsers.add_parser("note", help="Edit text notes on an asset")
    note.add_argument("asset_id")
    note.add_argument("--add", action="append", default=[])
    note.add_argument("--set", dest="set_notes", action="append", default=None)
    note.add_argument("--json", action="store_true")

    rename = subparsers.add_parser("rename", help="Rename an asset's display title")
    rename.add_argument("asset_id")
    rename.add_argument("title")
    rename.add_argument("--json", action="store_true")

    refresh = subparsers.add_parser(
        "refresh", help="Refresh online/offline status of all assets"
    )
    refresh.add_argument("--json", action="store_true")

    relink = subparsers.add_parser(
        "relink", help="Re-link offline or replaced media by asset id"
    )
    relink.add_argument("asset_id")
    relink.add_argument("path", type=Path)
    relink.add_argument(
        "--move",
        action="store_true",
        help="Move the replacement target back into the library first",
    )
    relink.add_argument("--json", action="store_true")

    remove = subparsers.add_parser("remove", help="Remove an asset from the catalog")
    remove.add_argument("asset_id")
    remove.add_argument("--delete-file", action="store_true")
    remove.add_argument("--json", action="store_true")

    schema = subparsers.add_parser(
        "schema",
        help="Apply folder schema + sidecar notes/subtitles",
    )
    schema.add_argument("--folder")
    schema.add_argument("--json", action="store_true")

    csv_cmd = subparsers.add_parser(
        "import-csv",
        help="Import bulk tags/notes/titles/subtitles from a CSV or JSON table",
    )
    csv_cmd.add_argument("csv_path", type=Path)
    csv_cmd.add_argument("--folder", help="Folder for external relative paths")
    csv_cmd.add_argument("--source-root", type=Path)
    csv_cmd.add_argument("--json", action="store_true")

    notes = subparsers.add_parser(
        "import-notes",
        help="Import simple markdown/text notes or paragraph lists",
    )
    notes.add_argument("notes_dir", type=Path)
    notes.add_argument("--folder")
    notes.add_argument("--json", action="store_true")

    transcribe = subparsers.add_parser(
        "transcribe", help="Attach SRT/VTT/plain transcript search terms"
    )
    transcribe.add_argument("media")
    transcribe.add_argument("transcript", type=Path)
    transcribe.add_argument("--term", action="append", default=None)

    scenes = subparsers.add_parser(
        "scenes", help="Attach scene descriptions or object/detection metadata"
    )
    scenes.add_argument("media")
    scenes.add_argument(
        "--file",
        type=Path,
        required=True,
        help="JSON file containing a list of scene metadata objects",
    )

    yolo = subparsers.add_parser(
        "yolo", help="Record a lightweight object detection annotation"
    )
    yolo.add_argument("media")
    yolo.add_argument("label")
    yolo.add_argument("--confidence", type=float, default=0.5)
    yolo.add_argument("--frame-s", type=float)
    yolo.add_argument("--bbox", nargs=4, type=float)

    tags = subparsers.add_parser("tags", help="List tags and usage counts")
    tags.add_argument("--json", action="store_true")

    selects = subparsers.add_parser(
        "selects", help="Create and export selects/shot-list collections"
    )
    selects_sub = selects.add_subparsers(dest="selects_command", required=True)
    create = selects_sub.add_parser("create", help="Create a collection")
    create.add_argument("title")
    create.add_argument("--kind", choices=("selects", "shots", "bin"), default="shots")
    create.add_argument("--asset-id", action="append", default=[])
    create.add_argument("--query")
    create.add_argument("--filter-kind", choices=("video", "audio", "image"))
    create.add_argument("--filter-tag")
    create.add_argument("--filter-folder")
    create.add_argument("--min-duration", type=float)
    create.add_argument("--max-duration", type=float)
    create.add_argument("--note", default="")
    create.add_argument("--json", action="store_true")
    list_cmd = selects_sub.add_parser("list", help="List collections")
    list_cmd.add_argument("--kind", choices=("selects", "shots", "bin"))
    list_cmd.add_argument("--json", action="store_true")
    export = selects_sub.add_parser(
        "export", help="Export picks into a destination folder and CSV"
    )
    export.add_argument("collection_id")
    export.add_argument("destination", type=Path)
    export.add_argument("--mode", choices=("copy", "link", "symlink"), default="copy")
    export.add_argument("--csv", type=Path)
    export.add_argument("--json", action="store_true")

    return parser


def _print_assets(assets: list[Any], *, as_json: bool) -> None:
    if as_json:
        print(
            json.dumps(
                [asset.model_dump(mode="json") for asset in assets],
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    for asset in assets:
        print(describe_asset(asset))


def run(args: argparse.Namespace) -> int:
    if args.library == Path("media") and args.config.is_file():
        from directorx.config import AppConfig

        media_config = AppConfig.load(args.config)
        library = MediaLibrary(media_config.resolve(media_config.paths.media_dir))
    else:
        library = MediaLibrary(args.library)
    command = args.command
    if command == "init":
        if args.json:
            print(json.dumps({"root": str(library.root), "db": str(library.db_path)}))
        else:
            print(f"LIBRARY={library.root}")
        return 0
    if command == "scan":
        assets = library.scan(
            args.source,
            recursive=not args.no_recursive,
            tags=args.tag,
            notes=args.note,
        )
        changed = library.apply_schema() if args.apply_schema else 0
        if args.json:
            print(
                json.dumps(
                    {
                        "count": len(assets),
                        "metadata_updated": changed,
                        "assets": [asset.model_dump(mode="json") for asset in assets],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            for asset in assets:
                print(describe_asset(asset))
            print(f"SCANNED={len(assets)}")
            if changed:
                print(f"METADATA_UPDATED={changed}")
        return 0
    if command == "add":
        asset = library.add(args.path, tags=args.tag, notes=args.note)
        _print_assets([asset], as_json=args.json)
        return 0
    if command == "ingest":
        if args.mode == "reference":
            referenced = library.register_reference(
                args.source,
                tags=args.tag,
                notes=args.note,
            )
            print(
                json.dumps(
                    [asset.model_dump(mode="json") for asset in referenced],
                    ensure_ascii=False,
                    indent=2,
                )
                if args.json
                else f"REFERENCED={len(referenced)}"
            )
            return 0
        report = library.ingest(
            args.source,
            mode=args.mode,
            tags=args.tag,
            notes=args.note,
        )
        print(
            json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2)
            if args.json
            else f"IMPORTED={report.scanned}"
        )
        return 0
    if command == "list":
        assets = library.list_assets(
            kind=args.kind,
            tag=args.tag,
            folder=args.folder,
            status=args.status,
        )
        _print_assets(assets, as_json=args.json)
        return 0
    if command == "search":
        hits = library.search(
            args.query,
            kind=args.kind,
            tag=args.tag,
            folder=args.folder,
            status=args.status,
            limit=args.limit,
        )
        if args.json:
            print(
                json.dumps(
                    [hit.model_dump(mode="json") for hit in hits],
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            for hit in hits:
                print(
                    f"{hit.score:.2f} | {describe_asset(hit.asset)}"
                    + (
                        " | matched=" + ",".join(hit.matched_by)
                        if hit.matched_by
                        else ""
                    )
                )
        return 0
    if command == "show":
        _print_assets([library.get(args.asset_id)], as_json=args.json)
        return 0
    if command == "tag":
        asset = library.edit(
            args.asset_id,
            add_tags=args.add,
            remove_tags=args.remove,
            tags=args.set_tags,
        )
        _print_assets([asset], as_json=args.json)
        return 0
    if command == "note":
        asset = library.edit(
            args.asset_id,
            add_notes=args.add,
            notes=args.set_notes,
        )
        _print_assets([asset], as_json=args.json)
        return 0
    if command == "rename":
        asset = library.rename(args.asset_id, args.title)
        _print_assets([asset], as_json=args.json)
        return 0
    if command == "refresh":
        assets = library.refresh()
        if args.json:
            print(
                json.dumps(
                    [{"id": asset.id, "status": asset.status} for asset in assets],
                    ensure_ascii=False,
                )
            )
        else:
            for asset in assets:
                if asset.status == "offline":
                    print(f"OFFLINE {asset.id} {asset.path}")
            print(f"OFFLINE={sum(asset.status == 'offline' for asset in assets)}")
        return 0
    if command == "relink":
        asset = library.relink(args.asset_id, args.path, move=args.move)
        _print_assets([asset], as_json=args.json)
        return 0
    if command == "remove":
        removed = library.remove(args.asset_id, delete_file=args.delete_file)
        print(f"REMOVED={removed.id}")
        return 0
    if command == "schema":
        changed = library.apply_schema(args.folder)
        print(f"METADATA_UPDATED={changed}")
        return 0
    if command == "import-csv":
        assets = library.import_csv(
            args.csv_path,
            folder=args.folder,
            source_root=args.source_root,
        )
        _print_assets(assets, as_json=args.json)
        return 0
    if command == "import-notes":
        assets = library.import_notes(args.notes_dir, folder=args.folder)
        _print_assets(assets, as_json=args.json)
        return 0
    if command == "transcribe":
        if args.transcript.suffix.lower() in {".srt", ".vtt"}:
            terms = library.associate_subtitle(args.media, args.transcript)
        else:
            library.add_transcript_file(args.media, args.transcript, terms=args.term)
            terms = args.term or []
        print(f"TRANSCRIPT_TERMS={','.join(terms)}")
        return 0
    if command == "scenes":
        payload = json.loads(args.file.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise MediaImportError("Scene metadata JSON must be a list")
        ids = library.add_scene_metadata(args.media, payload)
        print(f"SCENES_ADDED={','.join(ids)}")
        return 0
    if command == "yolo":
        scene_id = library.attach_yolo(
            args.media,
            args.label,
            args.confidence,
            frame_s=args.frame_s,
            bbox=tuple(args.bbox) if args.bbox else None,
        )
        print(f"SCENE_ID={scene_id}")
        return 0
    if command == "tags":
        counts = library.tags()
        if args.json:
            print(json.dumps(counts, ensure_ascii=False, indent=2))
        else:
            for tag, count in counts.items():
                print(f"{tag} ({count})")
        return 0
    if command == "selects":
        return _run_selects(library, args)
    raise ValueError(f"Unsupported media command: {command}")


def _run_selects(library: MediaLibrary, args: argparse.Namespace) -> int:
    if args.selects_command == "create":
        filters: dict[str, Any] = {}
        if args.filter_kind:
            filters["kind"] = args.filter_kind
        if args.filter_tag:
            filters["tag"] = args.filter_tag
        if args.filter_folder:
            filters["folder"] = args.filter_folder
        if args.min_duration is not None:
            filters["min_duration_s"] = args.min_duration
        if args.max_duration is not None:
            filters["max_duration_s"] = args.max_duration
        collection_id = library.create_collection(
            args.title,
            kind=args.kind,
            asset_ids=args.asset_id if args.asset_id else None,
            query=args.query,
            filters=filters or None,
            note=args.note,
        )
        collection = library.get_collection(collection_id)
        print(
            json.dumps(collection, ensure_ascii=False, indent=2)
            if args.json
            else (
                f"{collection['id']} {collection['kind']} {collection['title']} "
                f"ASSETS={len(collection['asset_ids'])}"
            )
        )
        return 0
    if args.selects_command == "list":
        collections = library.list_collections(kind=args.kind)
        if args.json:
            print(json.dumps(collections, ensure_ascii=False, indent=2))
        else:
            for collection in collections:
                print(
                    f"{collection['id']} | {collection['kind']} | "
                    f"{collection['title']} | {len(collection['asset_ids'])} assets"
                )
        return 0
    if args.selects_command == "export":
        report = library.export_selects(
            args.collection_id,
            args.destination,
            csv_path=args.csv,
            mode=args.mode,
        )
        serializable = dict(report)
        serializable["destination"] = str(report["destination"])
        print(
            json.dumps(serializable, ensure_ascii=False, indent=2)
            if args.json
            else f"EXPORTED={report['exported']} OFFLINE={len(report['offline'])}"
        )
        return 0
    raise ValueError("Unsupported selects command")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        code = run(args)
    except (MediaImportError, ValueError, KeyError) as exc:
        parser.exit(2, f"media: {exc}\n")
    raise SystemExit(code)


if __name__ == "__main__":
    main()

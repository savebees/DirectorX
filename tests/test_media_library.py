from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from directorx.cli import media as media_cli
from directorx.media import MediaImportError, MediaLibrary, describe_asset, media_kind

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="FFmpeg and ffprobe are required to build media fixtures",
)


def _video(path: Path, *, color: str = "blue", duration: float = 2.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=160x90:r=12:d={duration}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={duration}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
        check=True,
    )
    return path


def _audio(path: Path, duration: float = 1.5) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=330:duration={duration}",
            "-c:a",
            "pcm_s16le",
            str(path),
        ],
        check=True,
    )
    return path


def test_library_init_and_metadata_scan_are_idempotent(tmp_path: Path) -> None:
    library = MediaLibrary(tmp_path / "media")

    assert (tmp_path / "media" / "videos").is_dir()
    assert (tmp_path / "media" / "selects").is_dir()
    assert (tmp_path / "media" / "notes").is_dir()
    assert (tmp_path / "media" / "trash").is_dir()

    video = _video(library.root / "videos" / "shoot" / "ridge_001.mp4")
    audio = _audio(library.root / "audio" / "vo_001.wav", 1.2)

    first = library.scan(tags=["daily rushes"])
    second = library.scan()
    assert len(first) == 2
    assert [asset.id for asset in second] == [asset.id for asset in first]
    assert {asset.kind for asset in second} == {"video", "audio"}
    video_asset = next(asset for asset in second if asset.path == video.resolve())
    assert video_asset.duration_s == pytest.approx(2.0, abs=0.1)
    assert video_asset.width == 160 and video_asset.height == 90
    assert video_asset.fps == pytest.approx(12)
    assert video_asset.audio_channels == 1
    assert video_asset.tags == ["daily rushes"]
    assert len(video_asset.fingerprint) == 64
    audio_asset = next(asset for asset in second if asset.path == audio.resolve())
    assert audio_asset.kind == "audio"
    assert "vo_001" in describe_asset(audio_asset)


def test_ingest_copy_move_link_handles_name_collisions(tmp_path: Path) -> None:
    source = tmp_path / "camera"
    first = _video(source / "camA" / "clip.mp4", duration=1.5)
    second = _video(source / "camB" / "clip.mp4", color="red", duration=2.0)
    library = MediaLibrary(tmp_path / "media")

    copied = library.ingest(source, mode="copy")
    assert copied.scanned == 2
    assert (library.root / "camA" / "clip.mp4").is_file()
    assert (library.root / "camB" / "clip.mp4").is_file()

    another = tmp_path / "other" / "clip.mp4"
    _video(another, color="green", duration=1.0)
    linked_report = library.ingest(another, mode="link")
    assert linked_report.scanned == 1
    assert (library.root / "clip.mp4").is_file()
    linked_again = library.ingest(another, mode="link")
    assert linked_again.scanned == 1
    assert any("-1.mp4" in item for item in linked_again.copied)

    movable = tmp_path / "move_me" / "take.mp4"
    _video(movable, color="yellow", duration=1.0)
    library.ingest(movable.parent, mode="move")
    assert (library.root / "take.mp4").is_file()
    assert not movable.exists()
    assert first.exists() and second.exists()


def test_apply_schema_supports_folder_templates_markdown_and_json_sidecars(
    tmp_path: Path,
) -> None:
    library = MediaLibrary(tmp_path / "media")
    folder = library.root / "videos" / "shoot" / "2026" / "camA"
    video = _video(folder / "ridge_001.mp4")
    (folder / "schema.json").write_text(
        json.dumps(
            {
                "tags": ["principal photography"],
                "tag": "shoot/{parent}/{year}",
                "notes": ["Rushes for the opening scene."],
            }
        ),
        encoding="utf-8",
    )
    (folder / "ridge_001.md").write_text(
        "---\ntags: drone, sunrise\n---\nGolden hour establishing shot.",
        encoding="utf-8",
    )
    _audio(folder / "ridge_001.wav", 1.0)
    (folder / "ridge_001.meta.json").write_text(
        json.dumps({"description": "Paired guide track", "labels": ["sync"]}),
        encoding="utf-8",
    )
    assets = library.scan()
    assert len(assets) == 2

    changed = library.apply_schema()
    assert changed == 2
    assert library.apply_schema() == 0
    video_asset = next(a for a in library.list_assets() if a.path == video.resolve())
    assert {
        "principal photography",
        "shoot",
        "camA",
        "2026",
        "drone",
        "sunrise",
    } <= set(video_asset.tags)
    assert any("Golden hour establishing shot." in note for note in video_asset.notes)
    audio_asset = next(a for a in library.list_assets() if a.kind == "audio")
    assert "sync" in audio_asset.tags
    assert "Paired guide track" in audio_asset.notes


def test_subtitle_and_scene_annotations_drive_search_and_collections(
    tmp_path: Path,
) -> None:
    library = MediaLibrary(tmp_path / "media")
    _video(library.root / "videos" / "station.mp4")
    (library.root / "videos" / "station.srt").write_text(
        "1\n00:00:00,000 --> 00:00:01,500\nThe spy waits under the clock.\n",
        encoding="utf-8",
    )
    asset = library.scan()[0]
    library.apply_schema()
    assert library.search("spy")[0].asset.id == asset.id
    assert "transcript" in library.search("spy")[0].matched_by

    scene_ids = library.add_scene_metadata(
        asset.id,
        [{"id": "station-open", "caption": "rain on platform", "tags": ["noir"]}],
    )
    assert scene_ids == ["station-open"]
    assert library.search("noir")[0].matched_scene_ids == ["station-open"]

    library.add_note_terms(asset.id, ["exterior", "night"])
    assert library.search("exterior")[0].asset.id == asset.id

    collection_id = library.create_collection(
        "Night picks", kind="selects", query="exterior"
    )
    collection = library.get_collection(collection_id)
    assert collection["asset_ids"] == [asset.id]
    assert any(tag.startswith("select:") for tag in library.get(asset.id).tags)
    assert library.list_collections(kind="selects")[0]["id"] == collection_id

    output = tmp_path / "export"
    csv_path = tmp_path / "export.csv"
    report = library.export_selects(collection_id, output, csv_path=csv_path)
    assert report["exported"] == 1
    assert (output / "station.mp4").is_file()
    assert asset.id in csv_path.read_text(encoding="utf-8-sig")
    with pytest.raises(MediaImportError):
        library.export_selects(collection_id, output, mode="copy")


def test_csv_import_bulk_tags_titles_and_relative_files(tmp_path: Path) -> None:
    library = MediaLibrary(tmp_path / "media")
    external = tmp_path / "incoming"
    clip = _video(external / "clip.mp4")
    sheet = tmp_path / "sheet.csv"
    sheet.write_text(
        "path,tags,notes,title\n"
        'clip.mp4,"interview, soundbite","usable lower-third",Interview peak\n',
        encoding="utf-8",
    )
    assets = library.import_csv(sheet, folder="videos", source_root=external)
    assert len(assets) == 1
    assert assets[0].title == "Interview peak"
    assert assets[0].tags == ["interview", "soundbite"]
    assert "usable lower-third" in assets[0].notes
    assert (library.root / "videos" / "clip.mp4").is_file()
    assert clip.exists()
    assert library.search("lower-third")[0].asset.id == assets[0].id


def test_import_notes_and_asset_editing(tmp_path: Path) -> None:
    library = MediaLibrary(tmp_path / "media")
    _video(library.root / "videos" / "harbor.mp4")
    library.scan()
    notes_dir = library.root / "notes"
    (notes_dir / "harbor.md").write_text(
        "harbor\nHarbor | Blue fog, moored boats\n",
        encoding="utf-8",
    )
    updated = library.import_notes(notes_dir, folder="field notes")
    assert len(updated) == 1
    assert "field notes" in updated[0].tags
    assert any("moored boats" in note for note in updated[0].notes)
    edited = library.edit(
        updated[0].id,
        title="Harbor dawn",
        add_tags=["select"],
        remove_tags=["field notes"],
        add_notes=["Grade: cool LUT"],
    )
    assert edited.title == "Harbor dawn"
    assert "field notes" not in edited.tags
    assert "Grade: cool LUT" in edited.notes
    assert library.tags()["select"] == 1


def test_offline_detection_and_verified_relink(tmp_path: Path) -> None:
    library = MediaLibrary(tmp_path / "media")
    video = _video(library.root / "videos" / "take.mp4")
    asset = library.scan()[0]
    archive = tmp_path / "archive" / "take.mp4"
    archive.parent.mkdir()
    video.replace(archive)

    offline = library.refresh()[0]
    assert offline.status == "offline"
    assert library.search("take")[0].asset.id == asset.id

    wrong = _video(tmp_path / "wrong.mp4", color="red", duration=1.0)
    with pytest.raises(MediaImportError):
        library.relink(asset.id, wrong)

    back = library.relink(asset.id, archive, move=True)
    assert back.status == "available"
    assert back.path == video.resolve()
    assert back.id == asset.id
    assert back.tags == asset.tags


def test_cli_exposes_scan_search_tag_selects_and_json(tmp_path: Path, capsys) -> None:
    library = MediaLibrary(tmp_path / "media")
    _video(library.root / "videos" / "sunrise.mp4")
    parser = media_cli.build_parser()

    code = media_cli.run(
        parser.parse_args(
            [
                "--library",
                str(library.root),
                "scan",
                "--tag",
                "sunrise",
                "--json",
            ]
        )
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["count"] == 1
    asset_id = payload["assets"][0]["id"]

    code = media_cli.run(
        parser.parse_args(
            [
                "--library",
                str(library.root),
                "tag",
                asset_id,
                "--add",
                "hero shot",
            ]
        )
    )
    assert code == 0
    assert "hero shot" in capsys.readouterr().out

    code = media_cli.run(
        parser.parse_args(
            [
                "--library",
                str(library.root),
                "search",
                "hero",
            ]
        )
    )
    assert code == 0
    assert "matched=" in capsys.readouterr().out

    code = media_cli.run(
        parser.parse_args(
            [
                "--library",
                str(library.root),
                "selects",
                "create",
                "Hero picks",
                "--asset-id",
                asset_id,
                "--kind",
                "selects",
            ]
        )
    )
    assert code == 0
    assert "collection-0001" in capsys.readouterr().out


def test_media_kind_for_image() -> None:
    assert media_kind(Path("still.JPG")) == "image"
    assert media_kind(Path("voice.flac")) == "audio"
    assert media_kind(Path("notes.txt")) is None


def test_reference_mode_catalogs_external_media_without_moving_it(
    tmp_path: Path,
) -> None:
    external = tmp_path / "nas"
    video = _video(external / "arrival" / "camA.mp4", duration=1.2)
    library = MediaLibrary(tmp_path / "media")

    assets = library.register_reference(external, tags=["project alpha"])
    again = library.register_reference(external)

    assert len(assets) == 1
    assert assets[0].id == again[0].id
    assert assets[0].path == video.resolve()
    assert video.is_file()
    assert library.search("alpha")[0].asset.id == assets[0].id
    video.rename(external / "camA-moved.mp4")
    offline = library.refresh()[0]
    assert offline.status == "offline"
    relinked = library.relink(offline.id, external / "camA-moved.mp4")
    assert relinked.status == "available"
    assert relinked.path == (external / "camA-moved.mp4").resolve()
    assert "project alpha" in relinked.tags


def test_ingest_reference_cli_does_not_copy_media(tmp_path: Path, capsys) -> None:
    external = _video(tmp_path / "remote" / "take.mp4")
    library = MediaLibrary(tmp_path / "media")
    parser = media_cli.build_parser()

    code = media_cli.run(
        parser.parse_args(
            [
                "--library",
                str(library.root),
                "ingest",
                str(external),
                "--mode",
                "reference",
            ]
        )
    )

    assert code == 0
    assert "REFERENCED=1" in capsys.readouterr().out
    assert external.is_file()
    assert not list((library.root / "videos").rglob("take.mp4"))


def test_csv_import_supports_absolute_and_in_library_paths(tmp_path: Path) -> None:
    library = MediaLibrary(tmp_path / "media")
    outside = _video(tmp_path / "anywhere" / "outside.mp4")
    inside = _video(library.root / "videos" / "inside.mp4")
    library.scan()
    sheet = tmp_path / "paths.csv"
    sheet.write_text(
        f"path,tags\n{outside},imported\nlibrary:videos/inside.mp4,existing\n",
        encoding="utf-8",
    )
    # Use canonical IDs instead of invented path prefixes; the row below is
    # rewritten with the actual asset id produced by the scanner.
    inside_asset = next(a for a in library.list_assets() if a.path == inside.resolve())
    sheet.write_text(
        f"path,tags\n{outside},imported\n{inside_asset.id},existing\n",
        encoding="utf-8",
    )

    assets = library.import_csv(sheet)

    assert [asset.tags for asset in assets] == [["imported"], ["existing"]]
    assert assets[0].path == outside.resolve()
    assert assets[1].path == inside.resolve()


def test_media_cli_batch_schema_csv_export_and_offline(tmp_path: Path, capsys) -> None:
    library = MediaLibrary(tmp_path / "media")
    folder = library.root / "videos" / "interview"
    _video(folder / "take-01.mp4")
    _video(folder / "take-02.mp4", color="red")
    (folder / "schema.json").write_text(
        json.dumps({"tags": ["interview"], "tag": "shoot/{parent}"}),
        encoding="utf-8",
    )
    parser = media_cli.build_parser()
    assert (
        media_cli.run(
            parser.parse_args(
                [
                    "--library",
                    str(library.root),
                    "scan",
                    "--apply-schema",
                    "--json",
                ]
            )
        )
        == 0
    )
    scan_payload = json.loads(capsys.readouterr().out)
    assert scan_payload["count"] == 2
    ids = [asset["id"] for asset in scan_payload["assets"]]

    sheet = tmp_path / "tags.csv"
    sheet.write_text(
        "asset_id,tags,notes\n"
        f"{ids[0]},b-roll,Lower third available\n"
        f"{ids[1]},soundbite,Strong answer\n",
        encoding="utf-8",
    )
    assert (
        media_cli.run(
            parser.parse_args(
                [
                    "--library",
                    str(library.root),
                    "import-csv",
                    str(sheet),
                    "--json",
                ]
            )
        )
        == 0
    )
    csv_payload = json.loads(capsys.readouterr().out)
    assert any("b-roll" in item["tags"] for item in csv_payload)
    assert any("soundbite" in item["tags"] for item in csv_payload)
    assert any("Lower third" in " ".join(item["notes"]) for item in csv_payload)

    assert (
        media_cli.run(
            parser.parse_args(
                [
                    "--library",
                    str(library.root),
                    "selects",
                    "create",
                    "Interview picks",
                    "--kind",
                    "selects",
                    "--filter-tag",
                    "interview",
                    "--filter-kind",
                    "video",
                    "--min-duration",
                    "1.5",
                ]
            )
        )
        == 0
    )
    assert "collection-0001" in capsys.readouterr().out

    export_dir = tmp_path / "export"
    export_csv = tmp_path / "export.csv"
    assert (
        media_cli.run(
            parser.parse_args(
                [
                    "--library",
                    str(library.root),
                    "selects",
                    "export",
                    "collection-0001",
                    str(export_dir),
                    "--csv",
                    str(export_csv),
                    "--json",
                ]
            )
        )
        == 0
    )
    export_payload = json.loads(capsys.readouterr().out)
    assert export_payload["exported"] == 2
    assert not export_payload["offline"]
    assert len(list(export_dir.glob("*.mp4"))) == 2
    exported_text = export_csv.read_text(encoding="utf-8-sig")
    assert "select:Interview picks" in exported_text
    assert "interview" in exported_text

    (library.root / "videos" / "interview" / "take-01.mp4").unlink()
    assert (
        media_cli.run(
            parser.parse_args(["--library", str(library.root), "refresh", "--json"])
        )
        == 0
    )
    statuses = json.loads(capsys.readouterr().out)
    assert {item["id"]: item["status"] for item in statuses}[ids[0]] == "offline"


def test_media_cli_attaches_scene_and_object_metadata_for_search(
    tmp_path: Path, capsys
) -> None:
    library = MediaLibrary(tmp_path / "media")
    _video(library.root / "videos" / "street.mp4")
    assets = library.scan()
    scene_file = tmp_path / "scenes.json"
    scene_file.write_text(
        json.dumps([{"id": "s-01", "caption": "neon street crossing"}]),
        encoding="utf-8",
    )
    parser = media_cli.build_parser()

    code = media_cli.run(
        parser.parse_args(
            [
                "--library",
                str(library.root),
                "scenes",
                assets[0].id,
                "--file",
                str(scene_file),
            ]
        )
    )
    assert code == 0
    assert "s-01" in capsys.readouterr().out

    code = media_cli.run(
        parser.parse_args(
            [
                "--library",
                str(library.root),
                "yolo",
                assets[0].id,
                "traffic light",
                "--confidence",
                "0.87",
                "--frame-s",
                "1.2",
            ]
        )
    )
    assert code == 0
    assert "scene-yolo" in capsys.readouterr().out
    hits = library.search("traffic")
    assert hits and hits[0].asset.id == assets[0].id
    assert len(hits[0].matched_scene_ids) == 2


def test_subtitle_sidecars_are_consistently_indexed_on_add_scan_refresh_and_rebuild(
    tmp_path: Path, monkeypatch
) -> None:
    library = MediaLibrary(tmp_path / "media")
    video = _video(library.root / "videos" / "scene.mp4")
    srt = video.with_suffix(".srt")
    srt.write_text(
        "1\n00:00:00,200 --> 00:00:01,000\nFirst <b>lantern</b> phrase\n\n"
        "2\n00:00:01,200 --> 00:00:01,900\nSecond quiet harbor\n"
    )
    vtt = video.with_suffix(".vtt")
    vtt.write_text("WEBVTT\n\n00:00.100 --> 00:00.800\nA separate tide note\n")
    asset = library.add(video)
    cues = library.subtitle_cues(asset.id)
    assert [(c["start_s"], c["end_s"], c["text"]) for c in cues] == [
        (0.1, 0.8, "A separate tide note"),
        (0.2, 1.0, "First lantern phrase"),
        (1.2, 1.9, "Second quiet harbor"),
    ]
    assert library.search("lantern")[0].asset.id == asset.id
    assert "transcript" in library.search("lantern")[0].matched_by
    assert len(library._read_collection(asset.id).transcripts) == 2
    library.refresh()
    library.refresh()
    assert len(library._read_collection(asset.id).transcripts) == 2
    assert len(library.subtitle_cues(asset.id)) == 3
    # A later VTT-only asset is found on refresh without reprocessing all files.
    late = _video(library.root / "videos" / "late.mp4")
    late_vtt = late.with_suffix(".vtt")
    late_vtt.write_text("WEBVTT\n\n00:00.500 --> 00:00.900\nArriving ferry\n")
    late_asset = next(
        item for item in library.scan(late.parent) if item.path == late.resolve()
    )
    assert any(
        c["text"] == "Arriving ferry" for c in library.subtitle_cues(late_asset.id)
    )
    assert library.search("Arriving ferry")[0].asset.id == late_asset.id
    # Revising timing/text replaces only that source's previous cues.
    srt.write_text("1\n00:00:00,400 --> 00:00:01,100\nChanged lighthouse line\n")
    library.refresh()
    current = library.subtitle_cues(asset.id)
    assert any(
        c["text"] == "Changed lighthouse line" and c["start_s"] == 0.4 for c in current
    )
    assert all("lantern" not in c["text"] for c in current)
    assert library.search("lantern") == []
    assert len(library._read_collection(asset.id).transcripts) == 2
    # Removing a sidecar makes refresh drop its stale searchable cues.
    srt.unlink()
    vtt.unlink()
    library.refresh()
    assert library.subtitle_cues(asset.id) == []
    assert library.search("lighthouse") == []
    assert len(library._read_collection(asset.id).transcripts) == 0


def test_refresh_rebuilds_old_ai_note_terms_without_inventing_human_notes_or_tags(
    tmp_path: Path,
) -> None:
    library = MediaLibrary(tmp_path / "media")
    _video(library.root / "videos" / "archive.mp4")
    asset = library.scan()[0]
    artifact = library._collection_dir(asset.id)
    artifact.mkdir(parents=True, exist_ok=True)
    (artifact / "note-terms.json").write_text(
        json.dumps(["archival-ember", "old phrase"])
    )
    (artifact / "scenes.jsonl").write_text(
        json.dumps(
            {"scene_id": "old", "caption": "Bridge in mist", "tags": ["misty-bridge"]}
        )
        + "\n"
    )
    # Simulate an old catalog row with stale FTS missing collections.
    with library._connect() as db:
        db.execute("DELETE FROM assets_fts WHERE id=?", (asset.id,))
        db.execute(
            "INSERT INTO assets_fts VALUES (?,?,?,?,?,?)",
            (asset.id, asset.title, "", "", "", ""),
        )
    # Old catalog rows can retain an indexed `description` term. Refresh must
    # rebuild from the stored note terms rather than leaving parts stale; we
    # deliberately seed only this alias so it cannot be found via literal text.
    with library._connect() as db:
        db.execute("DELETE FROM assets_fts")
        db.execute(
            "INSERT INTO assets_fts VALUES (?,?,?,?,?,?)",
            (asset.id, asset.title, "", "", "", "stale-alias-only"),
        )
    assert library.search("stale-alias-only") == []
    refreshed = library.refresh()
    assert refreshed[0].notes == [] and refreshed[0].tags == []
    # A hyphenated alias is searchable as a literal normalized phrase, while
    # separate words must occur together on that same note term, not from two
    # rows (`archival`/`ember` and `old`/`phrase`).
    hit = library.search("archival")
    assert hit and hit[0].asset.id == asset.id and "old" not in hit[0].matched_terms
    assert library.search("misty-bridge")[0].asset.id == asset.id
    assert library.search("archival-ember old") == []
    assert library.search("old phrase")[0].asset.id == asset.id
    library.apply_schema()
    assert library.get(asset.id).notes == [] and library.get(asset.id).tags == []


def test_library_edits_remove_retired_alias_but_keep_unowned_aliases(
    tmp_path: Path,
) -> None:
    library = MediaLibrary(tmp_path / "media")
    _video(library.root / "videos" / "shot.mp4")
    asset = library.scan()[0]
    library.record_alias_provenance(asset.id, ["retired-tag"], "tags")
    library.record_alias_provenance(asset.id, ["removed sentence words"], "notes")
    library.add_note_terms(
        asset.id, ["retired-tag", "removed sentence words", "independent-a"]
    )
    edited = library.edit(
        asset.id, add_tags=["retired-tag"], add_notes=["removed sentence words"]
    )
    assert library.search("retired-tag")[0].asset.id == edited.id
    library.sync_alias_terms(asset.id)
    assert "retired-tag" in library._read_collection(asset.id).note_terms
    assert "removed sentence words" in library._read_collection(asset.id).note_terms
    edited = library.edit(asset.id, tags=[], notes=["survivor"])
    assert "retired-tag" not in library._read_collection(asset.id).note_terms
    assert "removed sentence words" not in library._read_collection(asset.id).note_terms
    assert "independent-a" in library._read_collection(asset.id).note_terms
    assert library.search("retired-tag") == []
    assert library.search("independent-a")[0].asset.id == edited.id
    assert edited.notes == ["survivor"]
    library.refresh()
    assert "independent-a" in library._read_collection(asset.id).note_terms
    assert "retired-tag" not in library._read_collection(asset.id).note_terms

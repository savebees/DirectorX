from __future__ import annotations

from pathlib import Path

import pytest

from directorx.workbench import MediaWorkbench


def test_workbench_catalog_api_corrections_and_project_flow(tmp_path: Path) -> None:
    from directorx.workbench import MediaWorkbench

    class FakeLibrary:
        root = tmp_path / "lib"

    workbench = MediaWorkbench(tmp_path / "lib", background=False)
    # Seed catalog via the existing library contract; no probe needed for API tests.
    from directorx.media.models import MediaAsset

    asset = MediaAsset(
        id="asset-00001",
        kind="video",
        title="harbor_001",
        path=workbench.library.root / "videos" / "harbor_001.mp4",
        size_bytes=100,
        fingerprint="a" * 64,
        status="available",
        duration_s=8,
        width=640,
        height=360,
        tags=["harbor"],
        notes=["Morning rush"],
    )
    asset.path.parent.mkdir(parents=True, exist_ok=True)
    asset.path.write_bytes(b"placeholder")
    workbench.library._write_asset(asset)
    browsed = workbench.browse(page=1, page_size=8, sort="recent")
    assert browsed["total"] == 1
    assert browsed["items"][0]["title"] == "harbor_001"
    assert browsed["items"][0]["ai_state"] == "unanalyzed"
    assert browsed["folders"] == []

    queued = workbench.queue(asset_ids=[asset.id])
    assert queued["queued"] == 1

    edited = workbench.patch_asset(
        asset.id,
        {
            "title": "Harbor original",
            "tags": ["harbor", "dawn"],
            "notes": ["Needs colour pass"],
        },
    )
    assert edited["tags"] == ["dawn", "harbor"]
    assert edited["notes"] == ["Needs colour pass"]

    observed = workbench.add_observation(asset.id, "label", "fire engine")
    assert any(
        item["value"] == "fire engine"
        for item in observed["asset"]["human_observations"]
    )
    assert "fire engine" in observed["asset"]["tags"]

    created = workbench.create_project("Fireside", "A quiet harbor story", 30)
    assert created["assets"] == []
    assigned = workbench.assign_assets(created["id"], [asset.id])
    assert [item["id"] for item in assigned["assets"]] == [asset.id]
    updated = workbench.update_project(
        created["id"],
        {
            "name": "Harbor after storm",
            "brief": "Returning boats",
            "target_duration_s": 45,
        },
    )
    assert updated["name"] == "Harbor after storm"
    assert updated["target_duration_s"] == 45

    selected = workbench.create_selection("Hero shots", [asset.id], "Opening options")
    assert selected["kind"] == "selects"
    assert selected["title"] == "Hero shots"
    assert workbench.list_selections()[0]["count"] == 1
    removed = workbench.assign_assets(created["id"], [asset.id], remove=True)
    assert removed["assets"] == []

    # Unauthorized-looking unknown ids fail clearly.
    import pytest

    with pytest.raises(KeyError):
        workbench.assign_assets(created["id"], ["asset-999"])
    assert workbench.browse(search="nothing here")["total"] == 0


def test_workbench_http_server_serves_assets_and_ui_shell(tmp_path: Path) -> None:
    import json
    import threading
    import urllib.error
    import urllib.request

    from directorx.workbench import MediaWorkbench
    from directorx.workbench.api import create_server

    workbench = MediaWorkbench(tmp_path / "lib", background=False)
    server = create_server(workbench, port=0, quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urllib.request.urlopen(base + "/") as response:
            html = response.read().decode()
        assert "DirectorX" in html and "mediaGrid" not in html
        with urllib.request.urlopen(base + "/api/health") as response:
            assert json.loads(response.read())["ok"] is True
        with urllib.request.urlopen(base + "/api/assets") as response:
            assert json.loads(response.read())["total"] == 0
        request = urllib.request.Request(
            base + "/api/projects",
            data=json.dumps({"name": "Empty bin"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request) as response:
            project = json.loads(response.read())
        assert project["name"] == "Empty bin"
        assert project["assets"] == []
        # Cross-origin mutations are rejected.
        with urllib.request.urlopen(base + "/logo.png") as response:
            assert response.headers["Content-Type"] == "image/png"
        request = urllib.request.Request(
            base + "/api/refresh",
            data=b"{}",
            headers={
                "Content-Type": "application/json",
                "Origin": "https://attacker.invalid",
            },
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(request)
        assert caught.value.code == 403
    finally:
        server.shutdown()
        server.server_close()
        workbench.close()


def test_ai_indexing_leaves_human_labels_and_notes_intact_and_makes_searchable(
    tmp_path: Path,
) -> None:
    from directorx.media.models import MediaAsset
    from directorx.workbench import MediaWorkbench

    wb = MediaWorkbench(tmp_path / "lib", background=False)
    asset = MediaAsset(
        id="asset-00001",
        kind="video",
        title="clips",
        path=wb.library.root / "videos" / "clips.mp4",
        size_bytes=1,
        fingerprint="f" * 64,
        duration_s=8,
        width=640,
        height=360,
        tags=["human-tag"],
        notes=["Original human note"],
    )
    asset.path.parent.mkdir(parents=True, exist_ok=True)
    asset.path.write_bytes(b"data")
    wb.library._write_asset(asset)
    asset.path.with_suffix(".srt").write_text(
        "1\n00:00:00,000 --> 00:00:02,000\nA blue boat crosses the harbor.\n",
        encoding="utf-8",
    )

    assert wb.queue(asset_ids=[asset.id])["queued"] == 1
    assert wb.process_next() is True
    assert wb.overview()["analyzed"] == 1
    detail = wb.asset_detail(asset.id)
    assert detail["tags"] == ["human-tag"]
    assert detail["notes"] == ["Original human note"]
    assert "blue boat" in detail["transcript"].lower()
    assert wb.search("harbor")["hits"][0]["id"] == asset.id


def test_human_observation_corrections_are_removable_and_searchable(
    tmp_path: Path,
) -> None:
    from directorx.media.models import MediaAsset
    from directorx.workbench import MediaWorkbench

    wb = MediaWorkbench(tmp_path / "lib", background=False)
    asset = MediaAsset(
        id="asset-00001",
        kind="video",
        title="street",
        path=wb.library.root / "videos" / "street.mp4",
        size_bytes=1,
        fingerprint="f" * 64,
        duration_s=4,
        width=640,
        height=360,
        tags=["car"],
    )
    asset.path.parent.mkdir(parents=True, exist_ok=True)
    asset.path.write_bytes(b"data")
    wb.library._write_asset(asset)
    result = wb.add_observation(asset.id, "label", "fire engine")
    obs = result["observation"]
    assert "fire engine" in result["asset"]["tags"]
    assert wb.search("fire engine")["hits"][0]["id"] == asset.id
    cleaned = wb.delete_observation(asset.id, obs["id"])
    assert "fire engine" not in cleaned["tags"]
    assert "car" in cleaned["tags"]


def test_analysis_queue_coalesces_duplicate_jobs_and_pause_stops_processing(
    tmp_path: Path,
) -> None:
    from directorx.media.models import MediaAsset
    from directorx.workbench import MediaWorkbench

    wb = MediaWorkbench(tmp_path / "lib", background=False)
    asset = MediaAsset(
        id="asset-00001",
        kind="video",
        title="clip",
        path=wb.library.root / "videos" / "clip.mp4",
        size_bytes=1,
        fingerprint="f" * 64,
        duration_s=4,
        width=640,
        height=360,
    )
    asset.path.parent.mkdir(parents=True, exist_ok=True)
    asset.path.write_bytes(b"data")
    wb.library._write_asset(asset)
    assert wb.queue(asset_ids=[asset.id])["queued"] == 1
    # Already queued work is not duplicated by repeated clicks/batches.
    assert wb.queue(asset_ids=[asset.id])["queued"] == 0
    assert wb.queue(only_missing=True)["queued"] == 0
    assert wb.pause(True)["paused"] is True
    assert wb.pause(False)["paused"] is False
    assert wb.process_next() is True
    assert wb.process_next() is False
    assert wb.queue()["queued"] == 0


def test_human_edits_survive_metadata_refresh_and_only_this_asset_gets_its_sidecar(
    tmp_path: Path,
) -> None:
    from directorx.media.models import MediaAsset
    from directorx.workbench import MediaWorkbench

    wb = MediaWorkbench(tmp_path / "lib", background=False)
    folder = wb.library.root / "videos"
    assets = [
        MediaAsset(
            id=f"asset-0000{i + 1}",
            kind="video",
            title=f"shot-{i}",
            path=folder / f"shot-{i}.mp4",
            size_bytes=1,
            fingerprint=str(i) * 64,
            duration_s=2,
            width=640,
            height=360,
        )
        for i in range(1, 4)
    ]
    folder.mkdir(parents=True, exist_ok=True)
    for item in assets:
        item.path.write_bytes(b"data")
        wb.library._write_asset(item)
    (folder / "shot-1.md").write_text(
        "---\ntags: only-first\n---\nOnly the first shot has this note.\n",
        encoding="utf-8",
    )
    first = wb.patch_asset(
        assets[0].id,
        {"title": "Human title", "tags": ["human-owned"], "notes": ["Human note"]},
    )
    assert wb.queue()["queued"] == 3
    for _ in range(3):
        assert wb.process_next()
    assert wb.search("only-first")["hits"][0]["id"] == assets[0].id
    assert len(wb.search("only-first")["hits"]) == 1
    assert wb.asset_detail(assets[0].id)["tags"] == ["human-owned"]
    assert wb.asset_detail(assets[0].id)["title"] == first["title"] == "Human title"
    assert wb.asset_detail(assets[0].id)["notes"] == ["Human note"]


def test_project_and_selection_persist_across_restart(tmp_path: Path) -> None:
    from directorx.workbench import MediaWorkbench

    wb = MediaWorkbench(tmp_path / "lib", background=False)
    project = wb.create_project("Restart test", "Notes", 12)
    wb.close()
    wb = MediaWorkbench(tmp_path / "lib", background=False)
    assert wb.project(project["id"])["name"] == "Restart test"
    assert wb.project(project["id"])["brief"] == "Notes"
    wb.close()


def test_thumbnail_media_range_download_and_reject_unknown_asset(
    tmp_path: Path,
) -> None:
    import threading
    import urllib.error
    import urllib.request

    from directorx.media.models import MediaAsset
    from directorx.workbench import MediaWorkbench
    from directorx.workbench.api import create_server

    wb = MediaWorkbench(tmp_path / "lib", background=False)
    asset = MediaAsset(
        id="asset-00001",
        kind="audio",
        title="Tone",
        path=wb.library.root / "audio" / "tone.wav",
        size_bytes=8,
        fingerprint="c" * 64,
        duration_s=1,
        audio_channels=1,
        codec="pcm_s16le",
    )
    asset.path.write_bytes(b"01234567")
    wb.library._write_asset(asset)
    server = create_server(wb, port=0, quiet=True)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        request = urllib.request.Request(
            base + "/api/assets/asset-00001/media", headers={"Range": "bytes=2-5"}
        )
        with urllib.request.urlopen(request) as res:
            assert res.status == 206 and res.read() == b"2345"
            assert res.headers["Content-Range"] == "bytes 2-5/8"
        with urllib.request.urlopen(
            base + "/api/assets/asset-00001/media?download=1"
        ) as res:
            assert res.read() == b"01234567"
            assert "attachment" in res.headers["Content-Disposition"]
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(base + "/api/assets/asset-99999/media")
        assert error.value.code == 404
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(base + "/missing.png")
        assert error.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        wb.close()


def _make_asset(wb, name="clip", *, fingerprint="a" * 64, asset_id="asset-00001", **kw):
    from directorx.media.models import MediaAsset

    path = wb.library.root / "videos" / f"{name}.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"media-" + asset_id.encode())
    return MediaAsset(
        id=asset_id,
        kind="video",
        title=name,
        path=path,
        size_bytes=1,
        fingerprint=fingerprint,
        duration_s=4,
        width=640,
        height=360,
        **kw,
    )


def test_removing_observation_keeps_other_notes_and_search_is_accurate(
    tmp_path: Path,
) -> None:
    wb = MediaWorkbench(tmp_path / "lib", background=False)
    asset = _make_asset(wb)
    wb.library._write_asset(asset)
    observed = wb.add_observation(asset.id, "scene", "blue boat at harbor")
    wb.patch_asset(asset.id, {"notes": ["human note kept"]})
    note = wb.add_observation(asset.id, "description", "human shot")
    assert wb.search("harbor")["total"] == 1
    assert "blue" in wb.asset_detail(asset.id)["note_terms"]
    assert "boat" in wb.asset_detail(asset.id)["note_terms"]
    detail = wb.delete_observation(asset.id, observed["observation"]["id"])
    assert "blue" not in detail["note_terms"]
    assert "boat" not in detail["note_terms"]
    assert detail["notes"] == ["human note kept", "Human observation: human shot"]
    assert wb.search("harbor")["total"] == 0
    wb.delete_observation(asset.id, note["observation"]["id"])
    assert wb.asset_detail(asset.id)["notes"] == ["human note kept"]
    assert wb.search("human observation")["total"] == 0
    assert wb.search("human shot")["total"] == 0
    assert wb.search("harbor")["total"] == 0
    assert wb.search("kept")["total"] == 1


def test_search_pages_cover_all_matches_and_honor_type(tmp_path: Path) -> None:
    wb = MediaWorkbench(tmp_path / "lib", background=False)
    for i in range(70):
        asset = _make_asset(
            wb, f"harbor-{i}", fingerprint=f"{i + 1:064}", asset_id=f"asset-{i + 1:05}"
        )
        wb.library._write_asset(asset)
    first = wb.search("harbor", limit=32, page=1)
    second = wb.search("harbor", limit=32, page=2)
    third = wb.search("harbor", limit=32, page=3)
    assert first["total"] == 70 and first["pages"] == 3 and first["has_more"]
    ids = [hit["id"] for hit in first["hits"] + second["hits"] + third["hits"]]
    assert len(set(ids)) == 70 and len(ids) == 70
    assert wb.search("harbor", kind="audio")["total"] == 0
    assert len(wb.search("harbor", kind="video", limit=8)["hits"]) == 8
    with pytest.raises(ValueError):
        wb.search("harbor", page=0)


def test_restored_observation_notes_do_not_get_lost_on_subsequent_manual_save(
    tmp_path: Path,
) -> None:
    wb = MediaWorkbench(tmp_path / "lib", background=False)
    asset = _make_asset(wb)
    wb.library._write_asset(asset)
    observation = wb.add_observation(asset.id, "scene", "harbor gate")
    # An explicit human UI save must not overwrite notes it doesn't own.
    saved = wb.patch_asset(asset.id, {"notes": ["Only ordinary notes"]})
    assert saved["notes"] == ["Only ordinary notes", "Human scene: harbor gate"]
    after = wb.delete_observation(asset.id, observation["observation"]["id"])
    assert after["notes"] == ["Only ordinary notes"]
    assert after["human_observations"] == []
    assert wb.search("harbor gate")["total"] == 0


def test_archive_export_preview_and_restore_match_by_fingerprint_and_keep_local_work(
    tmp_path: Path,
) -> None:
    from directorx.workbench.archive import (
        export_archive,
        plan_restore,
        restore_archive,
    )

    src = MediaWorkbench(tmp_path / "source", background=False)
    asset = _make_asset(src, "harbor", fingerprint="e" * 64, tags=["sea"])
    src.library._write_asset(asset)
    first = src.add_observation(asset.id, "label", "night harbor")
    scene = src.add_observation(asset.id, "scene", "distant boats")
    desc = src.add_observation(asset.id, "description", "blue lantern")
    src.patch_asset(asset.id, {"title": "Edited title", "notes": ["My note"]})
    src.create_selection("Opening shots", [asset.id], "Quiet start")
    project = src.create_project("Harbor", "Returning boats", 42)
    src.assign_assets(project["id"], [asset.id])
    archive = export_archive(src.library, src)
    assert archive["assets"][0]["title"] == "Edited title"
    assert len(archive["assets"][0]["observations"]) == 3

    target = MediaWorkbench(tmp_path / "target", background=False)
    moved = _make_asset(
        target,
        "harbor",
        fingerprint="e" * 64,
        asset_id="asset-00007",
        tags=["local"],
        notes=["Kept local note"],
    )
    target.library._write_asset(moved)
    before = plan_restore(target.library, target, archive)
    assert before["can_restore"] and before["matched"] == 1
    untouched = target.asset_detail(moved.id)
    assert untouched["tags"] == ["local"] and untouched["notes"] == ["Kept local note"]
    result = restore_archive(target.library, target, archive)
    assert result["matched"] == 1
    restored = target.asset_detail(moved.id)
    assert {"local", "sea", "night harbor"} <= set(restored["tags"])
    assert "Kept local note" in restored["notes"] and "My note" in restored["notes"]
    assert len(restored["human_observations"]) == 3
    assert any(row["title"] == "Opening shots" for row in target.list_selections())
    target_project = target.project(project["id"])
    assert (
        target_project["name"] == "Harbor" and target_project["target_duration_s"] == 42
    )
    assert [row["id"] for row in target_project["assets"]] == [moved.id]
    assert restored["title"] == moved.title == "harbor"
    assert target.search("blue lantern")["total"] == 1
    repeated = restore_archive(target.library, target, archive)
    assert repeated["restored"]["observations_added"] == 0
    assert len(target.list_selections()) == 1 and len(target.projects_list()) == 1
    assert first["observation"]["kind"] == "label"
    assert scene["observation"]["kind"] == "scene"
    assert desc["observation"]["kind"] == "description"


def test_archive_restore_refuses_unmatched_or_changed_media_atomically(
    tmp_path: Path,
) -> None:
    from directorx.workbench.archive import (
        ArchiveError,
        export_archive,
        plan_restore,
        restore_archive,
        validate_archive,
    )

    src = MediaWorkbench(tmp_path / "src", background=False)
    asset = _make_asset(src, "clip", fingerprint="2" * 64)
    src.library._write_asset(asset)
    src.add_observation(asset.id, "label", "harbor keeper")
    archive = export_archive(src.library, src)
    target = MediaWorkbench(tmp_path / "target", background=False)
    assert plan_restore(target.library, target, archive)["can_restore"] is False
    with pytest.raises(ArchiveError):
        restore_archive(target.library, target, archive)
    assert target.overview()["human_corrected"] == 0
    wrong = _make_asset(target, "clip", fingerprint="3" * 64)
    target.library._write_asset(wrong)
    with pytest.raises(ArchiveError):
        restore_archive(target.library, target, archive, resolve={asset.id: wrong.id})
    changed = dict(archive)
    changed["assets"] = [dict(archive["assets"][0], tags=["tampered"])]
    with pytest.raises(ArchiveError):
        validate_archive(changed)
    with pytest.raises(ArchiveError):
        validate_archive({**archive, "version": 99})


def test_project_plan_contains_the_project_sources_brief_and_cli_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from directorx.workbench.tasks import LaunchError

    wb = MediaWorkbench(tmp_path / "lib", background=False)
    videos = [
        _make_asset(
            wb, f"shot-{i}", fingerprint=f"{i + 4:064}", asset_id=f"asset-0000{i + 1}"
        )
        for i in range(2)
    ]
    for video in videos:
        wb.library._write_asset(video)
    still = _make_asset(wb, "cover", fingerprint="9" * 64, asset_id="asset-00009")
    still.kind = "image"
    wb.library._write_asset(still)
    project = wb.create_project(
        "Harbor", "A brief with a newline\nand a second line", 24
    )
    wb.assign_assets(project["id"], [videos[1].id, videos[0].id, still.id])
    with pytest.raises(LaunchError):
        wb.project_plan(project["id"], config_path=str(tmp_path / "missing.toml"))
    config = tmp_path / "config.toml"
    config.write_text("not an actual config", encoding="utf-8")
    plan = wb.project_plan(project["id"], config_path=str(config))
    assert plan["project_id"] == project["id"]
    assert plan["source_ids"] == [videos[0].id, videos[1].id]
    assert plan["excluded_assets"][0]["id"] == still.id
    assert (
        Path(plan["brief_path"]).read_text(encoding="utf-8")
        == project["brief"].rstrip() + "\n"
    )
    assert plan["source_paths"] == [
        str(videos[0].path.resolve()),
        str(videos[1].path.resolve()),
    ]
    assert "--target-duration" in plan["argv"] and "24.0" in plan["argv"]
    assert plan["command"].count("--video") == 2
    assert (
        "newline" not in plan["command"]
    )  # brief is written to file, never interpolated into a shell
    project = wb.assign_assets(
        project["id"], [video.id for video in videos], remove=True
    )
    with pytest.raises(LaunchError):
        wb.project_plan(project["id"])
    assert not wb.tasks.list(project_id=project["id"])


def test_launch_refuses_missing_director_dependency_before_starting_a_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from directorx.workbench.tasks import LaunchError

    wb = MediaWorkbench(tmp_path / "lib", background=False)
    asset = _make_asset(wb, "shot", fingerprint="7" * 64)
    wb.library._write_asset(asset)
    project = wb.create_project("Test", "Brief", 20)
    wb.assign_assets(project["id"], [asset.id])
    config = tmp_path / "config.toml"
    config.write_text("[render]\nwidth=640\n", encoding="utf-8")
    with pytest.raises(LaunchError) as caught:
        wb.launch_project(project["id"], config_path=str(config))
    assert "configuration" in str(caught.value).lower()
    assert wb.tasks.list(project_id=project["id"]) == []
    with pytest.raises(LaunchError):
        wb.launch_project(project["id"], config_path=str(tmp_path / "missing.toml"))


def test_task_status_requires_real_final_video_and_review_pass(tmp_path: Path) -> None:
    wb = MediaWorkbench(tmp_path / "lib", background=False)
    asset = _make_asset(wb)
    wb.library._write_asset(asset)
    project = wb.create_project("Harbor", "A story", 20)
    wb.assign_assets(project["id"], [asset.id])
    plan = (
        wb.project_plan(project["id"])
        if (Path.cwd() / "config.toml").is_file()
        else None
    )
    if plan is None:
        pytest.skip("requires repository config for plan check")
    plan_path = Path(plan["brief_path"])
    assert plan_path.read_text(encoding="utf-8").strip() == project["brief"]
    assert "--brief-file" in plan["argv"]
    assert str(plan_path.resolve()) in plan["argv"]
    run_dir = Path(plan["artifacts_dir"]) / plan["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    run_id = plan["run_id"]
    record = {
        "id": "run-fake01",
        "project_id": project["id"],
        "project_name": project["name"],
        "run_id": run_id,
        "artifacts_dir": plan["artifacts_dir"],
        "log_path": str(tmp_path / "run.log"),
        "pid": None,
        "status": "running",
        "message": "running",
        "argv": [],
        "cancelled": False,
        "exit_code": None,
        "created_at": "now",
        "updated_at": "now",
        "final_video": None,
    }
    wb.tasks._write(record)
    assert wb.tasks.get("run-fake01")["status"] == "failed"
    (run_dir / "final.mp4").write_bytes(b"nonempty video")
    (run_dir / "review.json").write_text('{"passed": false}', encoding="utf-8")
    record.update(status="running", exit_code=None, cancelled=False)
    wb.tasks._write(record)
    assert wb.tasks.get("run-fake01")["status"] == "failed"
    (run_dir / "review.json").write_text('{"passed": true}', encoding="utf-8")
    record.update(status="running", exit_code=0, cancelled=False)
    wb.tasks._write(record)
    status = wb.tasks.get("run-fake01")
    assert status["status"] == "completed" and status["final_video"] == str(
        (run_dir / "final.mp4").resolve()
    )


def test_workbench_archive_http_roundtrip_and_upload_limit(tmp_path: Path) -> None:
    import json
    import threading
    import urllib.error
    import urllib.request

    from directorx.workbench import MediaWorkbench
    from directorx.workbench.api import create_server

    wb = MediaWorkbench(tmp_path / "lib", background=False)
    asset = _make_asset(wb)
    wb.library._write_asset(asset)
    wb.add_observation(asset.id, "label", "harbor")
    project = wb.create_project("Harbor", "Brief", 20)
    wb.assign_assets(project["id"], [asset.id])
    server = create_server(wb, port=0, quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urllib.request.urlopen(base + "/api/archive/export") as res:
            payload = json.load(res)
            assert res.headers["Content-Type"].startswith("application/json")
            assert "attachment" in res.headers["Content-Disposition"]
        req = urllib.request.Request(
            base + "/api/archive/preview",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req) as res:
                preview = json.load(res)
        except urllib.error.HTTPError as exc:
            raise AssertionError(exc.read().decode()) from exc
        assert preview["valid"] and preview["matched"] == 1
        with pytest.raises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(
                urllib.request.Request(
                    base + "/api/archive/preview",
                    data=b'{"bad": true}',
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
            )
        assert caught.value.code == 400
        with urllib.request.urlopen(
            urllib.request.Request(
                base + "/api/projects/" + project["id"] + "/plan",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        ) as res:
            plan = json.load(res)
            assert plan["source_ids"] == [asset.id]
        with urllib.request.urlopen(
            base + "/api/runs?project_id=" + project["id"]
        ) as res:
            assert json.load(res)["runs"] == []
    finally:
        server.shutdown()
        server.server_close()
        wb.close()


def test_archive_restore_keeps_same_name_project_and_avoids_duplicate_collections(
    tmp_path: Path,
) -> None:
    from directorx.workbench.archive import export_archive, restore_archive

    source = MediaWorkbench(tmp_path / "source", background=False)
    asset = _make_asset(source)
    source.library._write_asset(asset)
    original = source.create_project("Harbor", "Old direction", 30)
    source.assign_assets(original["id"], [asset.id])
    source.create_selection("Picks", [asset.id], "Archive note")
    export = export_archive(source.library, source)
    target = MediaWorkbench(tmp_path / "target", background=False)
    local = _make_asset(target, "new-name", asset_id="asset-00009")
    target.library._write_asset(local)
    current = target.create_project("Harbor", "New local direction", 24)
    result = restore_archive(target.library, target, export)
    assert result["restored"]["projects_added"] == 0
    assert result["restored"]["projects_skipped"] == 1
    assert target.project(current["id"])["brief"] == "New local direction"
    assert [item["title"] for item in target.list_selections()] == ["Picks"]
    assert target.search("Picks")["total"] == 1
    assert result["restored"]["observations_added"] == 0


def test_workbench_static_shell_has_session_store_and_named_controls() -> None:
    root = Path(__file__).resolve().parents[1] / "directorx" / "workbench" / "static"
    script = (root / "app.js").read_text(encoding="utf-8")
    html = (root / "index.html").read_text(encoding="utf-8")
    assert all(
        part in script
        for part in (
            "const reviewMemory =",
            "sessionStorage.setItem(this.key",
            "sessionStorage.getItem(this.key)",
            "directorx:workspace:v1:",
            "async function validateRestoredSelection",
            "runSearch(state.searchQuery, {background,page:state.searchPage})",
            "host.setAttribute('role','status')",
            "/api/archive/preview",
            "/api/projects/",
        )
    )
    assert 'id="archiveButton"' in html and 'data-view="search"' in html
    assert ".archive-panel .file-picker" in (root / "app.css").read_text(
        encoding="utf-8"
    )


def test_timed_subtitles_are_searchable_and_have_source_ranges(tmp_path: Path) -> None:
    wb = MediaWorkbench(tmp_path / "lib", background=False)
    asset = _make_asset(wb, "film")
    wb.library._write_asset(asset)
    srt = tmp_path / "dialogue.srt"
    srt.write_text(
        "1\n00:00:02,250 --> 00:00:04,500\nA moving <i>lesson</i> begins.\n\n"
        "2\n00:00:10,000 --> 00:00:12,000\nWe learned how to stay calm.\n\n"
        "3\n00:00:22,000 --> 00:00:24,000\nCompletely unrelated dialogue.\n",
        encoding="utf-8",
    )
    wb.library.associate_subtitle(asset.id, srt)
    wb.library.associate_subtitle(asset.id, srt)  # idempotent imports
    detail = wb.asset_detail(asset.id)
    assert [(c["start_s"], c["end_s"], c["text"]) for c in detail["cues"]] == [
        (2.25, 4.5, "A moving lesson begins."),
        (10.0, 12.0, "We learned how to stay calm."),
        (22.0, 24.0, "Completely unrelated dialogue."),
    ]
    response = wb.search("lesson")
    assert response["cue_total"] == 1
    assert (
        response["cue_hits"][0]["start_s"] == 2.25
        and response["cue_hits"][0]["end_s"] == 4.5
    )
    assert "transcript" in response["hits"][0]["why"] or any(
        r["label"] == "Subtitle or transcript" for r in response["hits"][0]["why"]
    )
    assert wb.search("lesson learned")["cue_total"] == 0
    assert wb.search("lesson learned")["hits"] == []
    assert wb.search("lesson")["cue_total"] == 1
    assert wb.search("learned how")["cue_total"] == 1
    assert wb.search("lesson neverappeared")["cue_total"] == 0
    assert wb.search("unrelated dialogue")["cue_hits"][0]["start_s"] == 22.0


def test_legacy_flattened_subtitles_recover_cue_timestamps_when_source_is_available(
    tmp_path: Path,
) -> None:
    wb = MediaWorkbench(tmp_path / "lib", background=False)
    asset = _make_asset(wb, "film")
    wb.library._write_asset(asset)
    source = asset.path.with_suffix(".vtt")
    source.write_text(
        "WEBVTT\n\n00:00.500 --> 00:01.500\nA phrase under test.\n", encoding="utf-8"
    )
    wb.library._append_transcript(asset.id, str(source), "A phrase under test.")
    rows = wb.asset_detail(asset.id)["cues"]
    assert len(rows) == 1 and rows[0]["start_s"] == 0.5 and rows[0]["end_s"] == 1.5
    source.unlink()
    wb.library._read_collection(asset.id)
    wb.library._recache_subtitle_cues(asset.id)
    assert wb.asset_detail(asset.id)["cues"] == []


def test_timed_subtitle_search_respects_filters_and_actual_cue_terms(
    tmp_path: Path,
) -> None:
    wb = MediaWorkbench(tmp_path / "lib", background=False)
    first = _make_asset(wb, "film", asset_id="asset-00001")
    second = _make_asset(wb, "other", asset_id="asset-00002", fingerprint="b" * 64)
    wb.library._write_asset(first)
    wb.library._write_asset(second)
    first_srt, second_srt = tmp_path / "first.srt", tmp_path / "second.srt"
    first_srt.write_text(
        "1\n00:00:10,500 --> 00:00:12,000\nThe ocean is quiet.\n\n"
        "2\n00:00:30,000 --> 00:00:32,000\nAnother ocean line.\n",
        encoding="utf-8",
    )
    second_srt.write_text(
        "1\n00:00:01,000 --> 00:00:02,500\nThe ocean is loud.\n", encoding="utf-8"
    )
    wb.library.associate_subtitle(first.id, first_srt)
    wb.library.associate_subtitle(second.id, second_srt)
    hits = wb.search("ocean")
    assert hits["cue_total"] == 3
    assert [hit["start_s"] for hit in hits["cue_hits"]] == [1.0, 10.5, 30.0]
    # A two-word cue query must be contained in one source span, not pieced
    # together across separate cues for the same movie.
    assert wb.search("ocean quiet")["cue_total"] == 1
    assert wb.search("ocean quiet")["cue_hits"][0]["start_s"] == 10.5
    assert wb.search("ocean loud")["cue_total"] == 1
    assert wb.search("ocean absent")["cue_total"] == 0
    assert wb.search("ocean absent")["total"] == 0
    assert wb.search("ocean", kind="audio", status="available")["cue_total"] == 0


def test_corrupt_or_empty_cues_do_not_become_searchable_subtitles(
    tmp_path: Path,
) -> None:
    from directorx.media.cues import parse_subtitle_cues, render_srt

    cues = parse_subtitle_cues(
        "99\n00:00:01,000 --> nope\nBroken timing\n\n"
        "2\n00:00:05,000 --> 00:00:05,000\nZero length\n\n"
        "3\n00:00:08,000 --> 00:00:09,250\nHello <i>world</i>.\n"
    )
    assert [(c.start_s, c.end_s, c.text) for c in cues] == [(8.0, 9.25, "Hello world.")]
    assert parse_subtitle_cues(render_srt(cues)) == cues
    vtt = parse_subtitle_cues(
        "WEBVTT\n\nSTYLE\n::cue { color: red; }\n\n"
        "00:01.000 --> 00:02.250\nA tiny cue.\n"
    )
    assert len(vtt) == 1 and vtt[0].start_s == 1.0 and vtt[0].end_s == 2.25


def test_source_clips_extract_only_their_range_and_keep_subtitles_searchable(
    tmp_path: Path,
) -> None:
    import shutil
    import subprocess

    import pytest

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe are required for source clip extraction")
    wb = MediaWorkbench(tmp_path / "lib", background=False)
    path = tmp_path / "source.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=10:duration=6",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )
    full = wb.library.add(path)
    original_bytes = path.read_bytes()
    srt = tmp_path / "dialogue.srt"
    srt.write_text(
        "1\n00:00:01,000 --> 00:00:02,000\nFirst important <i>lesson</i>\n\n"
        "2\n00:00:04,000 --> 00:00:05,500\nSecond unique phrase\n\n"
        "3\n00:00:05,800 --> 00:00:06,000\nTail\n",
        encoding="utf-8",
    )
    wb.library.associate_subtitle(full.id, srt)
    clip = wb.create_clip(
        full.id, {"start_s": 0.5, "end_s": 2.5, "caption": "The lesson"}
    )
    assert clip["id"] != full.id and clip["path"] != path
    assert (
        clip["clip"]["source_asset_id"] == full.id
        and clip["clip"]["start_s"] == 0.5
        and clip["clip"]["end_s"] == 2.5
    )
    assert clip["clip"]["caption"] == "The lesson"
    assert 1.6 <= clip["duration_s"] <= 2.3
    assert clip["tags"] and "source-clip" in clip["tags"]
    assert path.read_bytes() == original_bytes
    # Full-source library search still finds the original full film, while
    # the saved short clip contains only a locally timed matching subtitle.
    assert wb.search("unique phrase")["cue_total"] == 1
    assert wb.search("unique phrase")["hits"][0]["id"] == full.id
    found = wb.search("lesson")
    assert found["cue_total"] == 2
    clip_hit = next(hit for hit in found["cue_hits"] if hit["asset_id"] == clip["id"])
    assert clip_hit["start_s"] == 0.5 and clip_hit["end_s"] == 1.5
    source_hit = next(hit for hit in found["cue_hits"] if hit["asset_id"] == full.id)
    assert source_hit["start_s"] == 1.0 and source_hit["end_s"] == 2.0
    assert len(wb.library.subtitle_cues(clip["id"])) == 1
    assert wb.search("The lesson")["hits"][0]["id"] == clip["id"]
    same = wb.create_clip(
        full.id, {"start_s": 0.5, "end_s": 2.5, "caption": "Renamed range"}
    )
    assert same["id"] == clip["id"] and same["clip"]["caption"] == "Renamed range"
    wb.library.scan(wb.library.root / "clips")
    assert wb.library.get(clip["id"]).title == "Renamed range"
    assert wb.library.get(full.id).title == "source"
    with pytest.raises(ValueError, match="End is beyond"):
        wb.create_clip(full.id, {"start_s": 5.5, "end_s": 30})
    with pytest.raises(ValueError, match="later than start"):
        wb.create_clip(full.id, {"start_s": 3, "end_s": 3})
    with pytest.raises(ValueError, match="max 300"):
        wb.create_clip(full.id, {"start_s": 0, "end_s": 301})
    # Source clip appears in a project bin and can be used without whole-film inputs.
    project = wb.create_project("Clip only", "Use the selected phrase", 10)
    wb.assign_assets(project["id"], [clip["id"]])
    record = wb.project(project["id"])
    assert record["assets"][0]["clip"]["start_s"] == 0.5
    assert record["assets"][0]["path"] == clip["path"]


def test_project_plan_passes_only_clip_sources_and_records_time_windows(
    tmp_path: Path,
) -> None:
    from directorx.workbench import MediaWorkbench

    wb = MediaWorkbench(tmp_path / "lib", background=False)
    video = _make_asset(wb, "source")
    wb.library._write_asset(video)
    project = wb.create_project("Range test", "Use exact source ranges", 10)
    wb.assign_assets(project["id"], [video.id])
    config = tmp_path / "config.toml"
    config.write_text("not an actual config", encoding="utf-8")
    plan = wb.tasks.build_plan(project["id"], config_path=config)
    assert plan["video_source_windows"] == []
    assert plan["argv"].count("--video") == 1
    # A project-bin range view records exact source windows, independent of the
    # run's allowed-source scope; a whole source without a view needs no window.
    videos = wb.tasks._validated_project(project["id"])[1]
    videos[0]["clip"] = {"source_asset_id": video.id, "start_s": 3.0, "end_s": 8.0}
    assert wb.tasks._pending_ranges(videos) == [
        {"path": str(video.path), "start_s": 3.0, "end_s": 8.0}
    ]


def test_workbench_and_library_subtitle_refresh_use_identical_cue_evidence(
    tmp_path: Path,
) -> None:
    import subprocess

    from directorx.workbench import MediaWorkbench

    wb = MediaWorkbench(tmp_path / "lib", background=False)
    path = wb.library.root / "videos" / "sidecars.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=10:duration=3",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )
    path.with_suffix(".srt").write_text(
        "1\n00:00:00,200 --> 00:00:00,800\nA <i>glowing</i> harbor\n\n"
        "2\n00:00:01,000 --> 00:00:01,700\nQuiet morning ferry\n"
    )
    path.with_suffix(".vtt").write_text(
        "WEBVTT\n\n00:00.300 --> 00:00.900\nAnother dock note\n"
    )
    asset = wb.library.add(path)
    assert len(wb.library.subtitle_cues(asset.id)) == 3
    for query in (
        "glowing harbor",
        "ferry",
        "dock note",
        "glowing ferry",
        "harbor morning",
    ):
        web, lib = wb.search(query), wb.library.search(query)
        assert [hit["id"] for hit in web["hits"]] == [hit.asset.id for hit in lib]
    assert wb.search("glowing harbor")["cue_total"] == 1
    assert wb.search("glowing ferry")["cue_total"] == 0
    assert wb.search("glowing ferry")["hits"] == []

    def timing():
        return [
            (c["start_s"], c["end_s"], c["text"])
            for c in wb.library.subtitle_cues(asset.id)
        ]

    original = timing()
    wb.refresh()
    wb.refresh()
    assert timing() == original
    assert wb.search("glowing harbor")["hits"][0]["id"] == asset.id
    assert len(wb.library._read_collection(asset.id).transcripts) == 2
    # Sidecars appearing after initial lookup are repaired by refresh, and
    # removing both drops stale cue hits rather than retaining removed text.
    path.with_suffix(".srt").unlink()
    path.with_suffix(".vtt").unlink()
    wb.refresh()
    assert wb.search("glowing harbor")["hits"] == []
    assert wb.search("dock note")["cue_total"] == 0


def test_refresh_restores_indexed_notes_and_scene_context_without_duplicating_them(
    tmp_path: Path,
) -> None:
    wb = MediaWorkbench(tmp_path / "lib", background=False)
    asset = _make_asset(wb, "old-index")
    wb.library._write_asset(asset)
    collection = wb.library._collection_dir(asset.id)
    collection.mkdir(parents=True, exist_ok=True)
    (collection / "note-terms.json").write_text('["cobalt-ember", "harbor glow"]')
    (collection / "scenes.jsonl").write_text(
        '{"scene_id":"s1","caption":"A crane by the quay","tags":["quayside"]}\n'
    )
    with wb.library._connect() as db:
        db.execute("DELETE FROM assets_fts WHERE id=?", (asset.id,))
        db.execute(
            "INSERT INTO assets_fts VALUES (?,?,?,?,?,?)",
            (asset.id, asset.title, "", "", "", ""),
        )
    wb.refresh()
    assert any(hit["id"] == asset.id for hit in wb.search("cobalt-ember")["hits"])
    assert any(hit["id"] == asset.id for hit in wb.search("harbor glow")["hits"])
    assert any(hit["id"] == asset.id for hit in wb.search("quayside")["hits"])
    assert not any(hit["id"] == asset.id for hit in wb.search("cobalt winter")["hits"])
    assert wb.search("crane by the quay")["hits"][0]["title"] == "old-index"
    wb.refresh()
    saved = wb.asset_detail(asset.id)
    assert (
        saved["title"] == "old-index" and saved["tags"] == [] and saved["notes"] == []
    )


def _preflight_fixture(tmp_path: Path):
    """A valid local setup using tiny synthetic media; still no provider calls."""
    import json
    import subprocess

    from directorx.workbench import MediaWorkbench

    wb = MediaWorkbench(tmp_path / "lib", background=False)
    path = tmp_path / "source.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=10:duration=4",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )
    asset = wb.library.add(path)
    project = wb.create_project("Demo ready", "Make a short story from the harbor.", 2)
    wb.assign_assets(project["id"], [asset.id])
    config = tmp_path / "config.toml"
    # The full strict schema is still required; reuse the known working config.
    config.write_text(
        (Path.cwd() / "config.toml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    music = tmp_path / "music"
    music.mkdir()
    (music / "harbor.wav").write_bytes(b"RIFF mock music fixture")
    config.write_text(
        config.read_text(encoding="utf-8")
        .replace('music_dir = "media/music"', f'music_dir = "{music.as_posix()}"')
        .replace(
            'artifacts_dir = "artifacts"',
            f'artifacts_dir = "{(tmp_path / "output").as_posix()}"',
        ),
        encoding="utf-8",
    )
    output = tmp_path / "output"
    output.mkdir()
    (output / "music-index.json").write_text(
        json.dumps(
            {
                "model_name": "laion/larger_clap_music",
                "embedding_dimension": 4,
                "entries": [
                    {
                        "track": {
                            "path": str(music / "harbor.wav"),
                            "title": "harbor",
                            "duration_s": 10,
                        },
                        "embedding": [1, 0, 0, 0],
                        "analysis_windows": [],
                        "model_name": "laion/larger_clap_music",
                    }
                ],
                "library_fingerprint": None,
            }
        ),
        encoding="utf-8",
    )
    return wb, project, config, path, music, output


def test_preflight_reports_actionable_blockers_without_starting_or_changing_media(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from directorx.workbench.tasks import LaunchError

    wb, project, config, video, music, output = _preflight_fixture(tmp_path)
    monkeypatch.delenv("VLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    report = wb.preflight_project(project["id"], config_path=str(config))
    blockers = {
        item["name"]: item for item in report["checks"] if item["status"] == "blocker"
    }
    assert set(blockers) == {"VLM API key", "LLM API key"}
    assert "VLM_API_KEY" in blockers["VLM API key"]["detail"]
    assert "VLM_API_KEY" in blockers["VLM API key"]["next"]
    assert report["status"] == "blocked" and report["summary"]["blockers"] == 2
    assert any(
        item["area"] == "Music" and item["status"] == "pass"
        for item in report["checks"]
    )
    assert any(
        item["area"] == "Output" and item["status"] == "pass"
        for item in report["checks"]
    )
    assert wb.tasks.list(project_id=project["id"]) == []
    assert not list(output.glob("run-*.json"))
    before = video.read_bytes()
    with pytest.raises(LaunchError, match="Preflight found blockers: VLM API key"):
        wb.launch_project(project["id"], config_path=str(config))
    assert wb.tasks.list(project_id=project["id"]) == []
    assert video.read_bytes() == before

    # A stale index is a separate, clearly actionable music blocker.
    index_path = output / "music-index.json"
    stale = json.loads(index_path.read_text(encoding="utf-8"))
    stale["model_name"] = "different-model"
    index_path.write_text(json.dumps(stale), encoding="utf-8")
    report = wb.preflight_project(project["id"], config_path=str(config))
    blocker = next(
        item
        for item in report["checks"]
        if item["name"] == "Music index" and item["status"] == "blocker"
    )
    assert "embedding model changed" in blocker["detail"]
    assert "music_index" in blocker["next"] and "--force" in blocker["next"]
    # Missing config, brief, music and malformed media have distinct guidance.
    (music / "harbor.wav").unlink()
    index_path.unlink()
    report = wb.preflight_project(
        project["id"], config_path=str(tmp_path / "missing.toml")
    )
    names = {
        item["name"]: item for item in report["checks"] if item["status"] == "blocker"
    }
    assert "Configuration file" in names
    wb.update_project(project["id"], {"brief": ""})
    report = wb.preflight_project(project["id"], config_path=str(config))
    assert any(
        item["name"] == "Creative brief" and item["status"] == "blocker"
        for item in report["checks"]
    )
    assert any(
        item["name"] == "Music library" and item["status"] == "blocker"
        for item in report["checks"]
    )
    video.unlink()
    report = wb.preflight_project(project["id"], config_path=str(config))
    assert any(
        item["name"].startswith("Source ·") and item["status"] == "blocker"
        for item in report["checks"]
    )


def test_preflight_ready_when_local_prerequisites_pass_and_warns_on_short_media(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    wb, project, config, video, music, output = _preflight_fixture(tmp_path)
    monkeypatch.setenv("VLM_API_KEY", "test-only-not-sent")
    monkeypatch.setenv("LLM_API_KEY", "test-only-not-sent")
    # CI hosts may not have Chinese fonts. Pin the probe in both directions
    # instead of asserting that the test machine's font inventory is "ready".
    monkeypatch.setattr(
        "directorx.workbench.preflight.choose_subtitle_font",
        lambda preferred, fallbacks: "Test CJK Font",
    )
    report = wb.preflight_project(project["id"], config_path=str(config))
    assert report["status"] == "ready", [
        item for item in report["checks"] if item["status"] in {"blocker", "warning"}
    ]
    assert report["live"] is False and "read-only" in report["note"].lower()
    assert (
        wb.preflight_project(project["id"], config_path=str(config))["summary"]
        == report["summary"]
    )
    wb.update_project(project["id"], {"target_duration_s": 60})
    report = wb.preflight_project(project["id"], config_path=str(config))
    assert report["status"] == "warning"
    assert any(
        item["name"] == "Target duration" and item["status"] == "warning"
        for item in report["checks"]
    )
    # Missing fonts are surfaced as warnings with guidance; other local
    # prerequisites remain valid, and this must behave identically on CI.
    monkeypatch.setattr(
        "directorx.workbench.preflight.choose_subtitle_font",
        lambda preferred, fallbacks: None,
    )
    report = wb.preflight_project(project["id"], config_path=str(config))
    font = next(item for item in report["checks"] if item["name"] == "Subtitle font")
    assert font["status"] == "warning"
    assert "render.subtitle_font" in font["next"]
    assert report["status"] == "warning"
    assert report["summary"]["blockers"] == 0


def test_preflight_http_endpoint_is_read_only_and_exposes_blockers(
    tmp_path: Path,
) -> None:
    import json
    import threading
    import urllib.request

    from directorx.workbench.api import create_server

    wb, project, config, video, music, output = _preflight_fixture(tmp_path)
    server = create_server(wb, port=0, quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        quoted = urllib.request.quote(str(config))
        path = f"/api/projects/{project['id']}/preflight?config_path={quoted}"
        with urllib.request.urlopen(base + path) as response:
            report = json.loads(response.read())
        assert set(report) >= {"status", "checks", "summary", "live", "project_id"}
        assert report["project_id"] == project["id"] and report["live"] is False
        assert wb.tasks.list(project_id=project["id"]) == []
        with urllib.request.urlopen(base + "/") as response:
            html = response.read().decode()
        assert 'src="/app.js' in html
    finally:
        server.shutdown()


def test_new_run_ids_are_fresh_and_do_not_overwrite_previous_plans(
    tmp_path: Path,
) -> None:
    from directorx.workbench import MediaWorkbench

    wb = MediaWorkbench(tmp_path / "lib", background=False)
    asset = _make_asset(wb, "source")
    wb.library._write_asset(asset)
    project = wb.create_project("V1", "Repeated previews", 8)
    wb.assign_assets(project["id"], [asset.id])
    config = tmp_path / "config.toml"
    config.write_text("[paths]\n", encoding="utf-8")
    first = wb.tasks.build_plan(project["id"], config_path=config)
    first_path = Path(first["brief_path"])
    first_brief = first_path.read_text(encoding="utf-8")
    # Save a run record without launching it, then rerun planning from scratch
    # for the same project. The earlier brief and run id remain distinct.
    target = Path(first["artifacts_dir"]) / first["run_id"]
    target.mkdir(parents=True)
    (target / "old-marker.txt").write_text("previous result", encoding="utf-8")
    second = wb.tasks.build_plan(project["id"], config_path=config)
    assert first["run_id"] != second["run_id"]
    assert first["run_id"] not in second["argv"] and second["run_id"] in second["argv"]
    assert first_path.read_text(encoding="utf-8") == first_brief
    assert (target / "old-marker.txt").read_text(encoding="utf-8") == "previous result"
    assert not (Path(second["artifacts_dir"]) / second["run_id"]).exists()
    third = wb.tasks.build_plan(project["id"], config_path=config)
    assert len({first["run_id"], second["run_id"], third["run_id"]}) == 3
    assert not (Path(third["artifacts_dir"]) / third["run_id"]).exists()


def test_run_results_preview_maps_beats_to_sources_and_compares_revisions(
    tmp_path: Path,
) -> None:
    import json

    from directorx.core.models import (
        EditTimeline,
        GroundedClip,
        GroundingManifest,
        ReviewIssue,
        ReviewReport,
        StoryBeat,
        Storyboard,
        TimelineBeat,
        TimeRange,
    )
    from directorx.workbench.results import build_run_results

    source_a = tmp_path / "harbor.mp4"
    source_b = tmp_path / "studio.mp4"
    source_a.write_bytes(b"source")
    source_b.write_bytes(b"source")
    root = tmp_path / "artifacts" / "run-example"

    def clip(beat, start, end, src=source_a):
        return GroundedClip(
            shot_id=f"shot-{beat}",
            beat_id=beat,
            source_scene_ids=["scene-0001"],
            source_range=TimeRange(start_s=start, end_s=end),
            source_video=src,
            target_duration_s=2,
            confidence=0.9,
            evidence_frame_ids=["frame-1"],
            evidence_timestamps_s=[start + 0.1],
            rationale="Verified.",
        )

    def beat(identifier, narration, intent="Watch the harbor"):
        return StoryBeat(
            id=identifier,
            purpose="Advance the story",
            story_content=f"Scene {identifier}",
            narration=narration,
            visual_intent=intent,
            mood="calm",
            target_duration_s=2,
            source_sequence_ids=["seq"],
            evidence_scene_ids=["scene-0001"],
        )

    old_board = Storyboard(
        title="Cut",
        logline="Logline",
        narrative_angle="Angle",
        target_duration_s=4,
        beats=[beat("beat-1", "First."), beat("beat-2", "Second.")],
    )
    new_board = old_board.model_copy(
        update={
            "beats": [
                old_board.beats[0],
                beat("beat-2", "Second revised.", "Watch the studio"),
            ]
        }
    )

    def timeline(c1, c2):
        return EditTimeline(
            source_video=source_a,
            clips=[c1, c2],
            beats=[
                TimelineBeat(
                    beat_id="beat-1",
                    clip_ids=[c1.shot_id],
                    start_s=0,
                    duration_s=2,
                    narration_duration_s=2,
                ),
                TimelineBeat(
                    beat_id="beat-2",
                    clip_ids=[c2.shot_id],
                    start_s=2,
                    duration_s=2,
                    narration_duration_s=2,
                ),
            ],
            target_duration_s=4,
            duration_s=4,
            voice_coverage=0.75,
            freeze_duration_s=0,
        )

    def grounding(c1, c2):
        return GroundingManifest(
            source_video=source_a,
            clips=[c1, c2],
            target_duration_s=4,
            source_duration_s=4,
        )

    old_c1, old_c2 = clip("beat-1", 1, 3), clip("beat-2", 5, 7)
    new_c1, new_c2 = clip("beat-1", 1, 3), clip("beat-2", 8, 10, source_b)
    timeline_path = root / "timeline.json"

    def write_model(path, model):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(model.model_dump_json(), encoding="utf-8")

    write_model(timeline_path, timeline(new_c1, new_c2))
    write_model(root / "storyboard.json", new_board)
    write_model(root / "grounding.json", grounding(new_c1, new_c2))
    write_model(
        root / "review.json",
        ReviewReport(passed=True, summary="Revised shot is coherent now."),
    )
    original = root / "revisions" / "00-original"
    write_model(original / "timeline.json", timeline(old_c1, old_c2))
    write_model(original / "storyboard.json", old_board)
    write_model(original / "grounding.json", grounding(old_c1, old_c2))
    write_model(
        original / "review.json",
        ReviewReport(
            passed=False,
            summary="The second shot is wrong.",
            issues=[
                ReviewIssue(
                    timestamp_s=2.5, kind="visual", description="Wrong studio shot."
                )
            ],
        ),
    )
    revision = root / "revisions" / "01"
    write_model(revision / "timeline.json", timeline(new_c1, new_c2))
    write_model(revision / "grounding.json", grounding(new_c1, new_c2))
    write_model(revision / "storyboard.json", old_board)
    write_model(
        revision / "review.json",
        ReviewReport(passed=True, summary="Revised shot is coherent now."),
    )
    (revision / "revision.json").write_text(
        json.dumps(
            {
                "revision": 1,
                "revision_target": "grounding",
                "revision_targets": ["grounding"],
                "affected_beat_ids": ["beat-2"],
                "issues": [
                    ReviewIssue(
                        timestamp_s=2.5, kind="visual", description="Wrong studio shot."
                    ).model_dump(mode="json")
                ],
            }
        ),
        encoding="utf-8",
    )
    record = {
        "id": "run-example",
        "project_id": "p1",
        "run_id": "run-example",
        "status": "completed",
        "artifacts_dir": str(root.parent),
    }
    result = build_run_results(record)
    assert result["available"] and len(result["beats"]) == 2
    assert [(b["output_start_s"], b["output_end_s"]) for b in result["beats"]] == [
        (0, 2),
        (2, 4),
    ]
    assert [
        (Path(c["source_video"]), c["source_start_s"], c["source_end_s"])
        for c in result["beats"][1]["clips"]
    ] == [(source_b, 8.0, 10.0)]
    assert (
        result["review_passed"] is True
        and "beat-2" in result["comparisons"][0]["changed_source_ranges"]
    )
    changed = result["comparisons"][0]["changed_source_ranges"]["beat-2"]
    assert (
        changed["before"][0]["source_start_s"] == 5.0
        and changed["after"][0]["source_start_s"] == 8.0
    )
    assert "beat-1" not in result["comparisons"][0]["changed_source_ranges"]
    assert result["comparisons"][0]["before_review_passed"] is False
    assert "finished video preview" in result["notice"]
    # Empty/partial run stays explicit instead of fabricating beats.
    absent = build_run_results({**record, "run_id": "never-started"})
    assert absent["available"] is False and absent["beats"] == []


def test_run_result_artifacts_reject_traversal_and_non_artifact_files(
    tmp_path: Path,
) -> None:
    import json
    import threading
    import urllib.error
    import urllib.request

    from directorx.workbench.api import create_server

    wb = MediaWorkbench(tmp_path / "lib", background=False)
    assets_dir = tmp_path / "artifacts"
    run_id = "project-edit-01"
    run_dir = assets_dir / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "review.json").write_text(
        '{"passed": true, "summary": "Looks coherent"}', encoding="utf-8"
    )
    (run_dir / "secret.txt").write_text("must not be served", encoding="utf-8")
    (tmp_path / "secret.json").write_text('{"secret": true}', encoding="utf-8")
    wb.tasks._write(
        {
            "id": "run-safe",
            "project_id": "p",
            "run_id": run_id,
            "artifacts_dir": str(assets_dir),
            "status": "completed",
            "created_at": "now",
            "updated_at": "now",
        }
    )
    server = create_server(wb, port=0, quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}/api/runs/run-safe"
        with urllib.request.urlopen(base + "/artifacts/review.json") as res:
            assert json.load(res)["passed"] is True
        with urllib.request.urlopen(base + "/results") as res:
            assert json.load(res)["available"] is False
        for suffix in (
            "/artifacts/secret.txt",
            "/artifacts/../secret.json",
            "/artifacts/%2E%2E/asset-00001.json",
            "/artifacts/%2Fetc%2Fpasswd",
        ):
            with pytest.raises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(base + suffix)
            assert caught.value.code in {400, 404}
    finally:
        server.shutdown()


def test_edit_preview_changes_nothing_and_derived_search_terms_follow_removed_source(
    tmp_path: Path,
) -> None:
    from directorx.workbench import MediaWorkbench

    wb = MediaWorkbench(tmp_path / "lib", background=False)
    asset = _make_asset(wb, "harbor-edit")
    wb.library._write_asset(asset)
    wb.library.record_alias_provenance(asset.id, ["cobalt-ember", "remove-me"], "tags")
    wb.library.record_alias_provenance(asset.id, ["hidden phrase"], "notes")
    wb.library.record_alias_provenance(asset.id, ["independent-ai"], "ai")
    wb.library.add_note_terms(
        asset.id, ["cobalt-ember", "remove-me", "hidden phrase", "independent-ai"]
    )
    wb.patch_asset(
        asset.id,
        {
            "title": "Harbor original",
            "tags": ["cobalt-ember", "remove-me"],
            "notes": ["hidden phrase", "keep this note"],
        },
    )
    assert wb.search("remove-me")["hits"][0]["id"] == asset.id
    preview = wb.edit_preview(
        asset.id,
        {"title": "New name", "tags": ["cobalt-ember"], "notes": ["keep this note"]},
    )
    assert preview["applied"] is False and preview["changed"] is True
    assert preview["tags_removed"] == ["remove-me"] and preview["notes_removed"] == [
        "hidden phrase"
    ]
    assert "remove-me" in preview["derived_terms_removed"]
    assert wb.asset_detail(asset.id)["title"] == "Harbor original"
    assert wb.search("remove-me")["hits"]
    wb.patch_asset(
        asset.id,
        {"title": "New name", "tags": ["cobalt-ember"], "notes": ["keep this note"]},
    )
    assert wb.search("New name")["hits"][0]["id"] == asset.id
    assert wb.search("remove-me")["hits"] == []
    assert wb.search("hidden phrase")["hits"] == []
    # An unowned derived alias is deliberately preserved rather than guessed.
    wb.refresh()
    assert wb.search("independent-ai")["hits"][0]["id"] == asset.id
    assert wb.search("remove-me")["hits"] == []
    assert wb.search("cobalt-ember")["hits"][0]["id"] == asset.id
    assert wb.asset_detail(asset.id)["notes"] == ["keep this note"]


def test_observation_removal_has_guarded_undo_without_overwriting_new_edits(
    tmp_path: Path,
) -> None:
    from directorx.workbench import MediaWorkbench

    wb = MediaWorkbench(tmp_path / "lib", background=False)
    asset = _make_asset(wb, "obs-undo")
    wb.library._write_asset(asset)
    wb.patch_asset(asset.id, {"notes": ["freeform survives"], "tags": ["handmade"]})
    for kind, value in (
        ("label", "indigo-crane"),
        ("description", "A stormy quay"),
        ("scene", "blue harbor boat"),
    ):
        removed = wb.add_observation(asset.id, kind, value)
        assert wb.search(value)["hits"]
        detail = wb.delete_observation(asset.id, removed["observation"]["id"])
        assert detail["id"] == asset.id and "freeform survives" in detail["notes"]
        assert wb.search(value)["hits"] == []
        assert wb.restore_observation(asset.id)["notes"] == detail["notes"] + (
            []
            if kind == "label"
            else [
                f"Human {'observation' if kind == 'description' else 'scene'}: {value}"
            ]
        )
        assert wb.search(value)["hits"][0]["id"] == asset.id
    assert "handmade" in wb.asset_detail(asset.id)["tags"]
    # If a later edit makes the undo unsafe, it is refused instead of clobbering.
    added = wb.add_observation(asset.id, "scene", "amber lantern")
    wb.delete_observation(asset.id, added["observation"]["id"])
    wb.patch_asset(asset.id, {"notes": ["newer manual edit"]})
    with pytest.raises(ValueError, match="changed after removal"):
        wb.restore_observation(asset.id)
    assert wb.asset_detail(asset.id)["notes"][0] == "newer manual edit"
    with pytest.raises(ValueError, match="changed after removal"):
        wb.restore_observation(asset.id)


def _wait_export(wb: MediaWorkbench, run_id: str) -> dict:
    import time

    end = time.monotonic() + 30
    while time.monotonic() < end:
        status = wb.run_export_status(run_id)
        if status["status"] in {"ready", "failed", "unavailable", "cancelled"}:
            return status
        time.sleep(0.05)
    raise AssertionError(f"Export did not settle: {wb.run_export_status(run_id)}")


@pytest.mark.parametrize("orientation", ["landscape", "portrait"])
def test_local_720p_export_keeps_original_and_has_bounded_dimensions(
    tmp_path: Path, orientation: str
) -> None:
    import json
    import subprocess
    import threading
    import time
    import urllib.request

    from directorx.workbench.api import create_server

    size = "360x640" if orientation == "portrait" else "960x540"
    original = tmp_path / "original.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={size}:rate=10:duration=1.2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1.2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(original),
        ],
        check=True,
    )
    before = original.read_bytes()
    wb = MediaWorkbench(tmp_path / "lib", background=False)
    run_dir = tmp_path / "run-artifacts" / "run-export"
    run_dir.mkdir(parents=True)
    (run_dir / "final.mp4").write_bytes(before)
    (run_dir / "review.json").write_text(
        '{"passed": true, "summary": "Ready"}', encoding="utf-8"
    )
    wb.tasks._write(
        {
            "id": "run-export",
            "run_id": "run-export",
            "artifacts_dir": str(run_dir.parent),
            "status": "completed",
            "final_video": str(run_dir / "final.mp4"),
            "created_at": "now",
            "updated_at": "now",
        }
    )
    start = time.monotonic()
    job = wb.run_export("run-export")
    assert job["status"] in {"queued", "running", "ready", "failed"}
    status = _wait_export(wb, "run-export")
    assert status["status"] == "ready", status
    assert time.monotonic() - start < 30
    export = wb.run_export_path("run-export")
    assert export.is_file() and export != run_dir / "final.mp4"
    assert original.read_bytes() == before == (run_dir / "final.mp4").read_bytes()
    assert status["size_bytes"] == export.stat().st_size > 0
    probe = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(export)]
        )
    )
    video = next(
        stream for stream in probe["streams"] if stream["codec_type"] == "video"
    )
    assert max(video["width"], video["height"]) <= 1280
    assert min(video["width"], video["height"]) <= 720
    if orientation == "portrait":
        assert video["height"] > video["width"]
    else:
        assert video["width"] > video["height"]
    # Small originals are not upscaled; the output aspect stays unchanged.
    expected_w, expected_h = (960, 540) if orientation == "landscape" else (360, 640)
    assert (video["width"], video["height"]) == (expected_w, expected_h)
    assert any(stream["codec_type"] == "audio" for stream in probe["streams"])
    assert wb.run_export("run-export")["status"] == "ready"
    assert wb.run_export_path("run-export") == export
    # Only completed work with a final video may be exported. Nothing is created
    # during status checks and no export can point outside the service root.
    wb.tasks._write(
        {
            "id": "run-incomplete",
            "run_id": "run-incomplete",
            "artifacts_dir": str(run_dir.parent),
            "status": "failed",
        }
    )
    assert wb.run_export_status("run-incomplete")["status"] == "unavailable"
    with pytest.raises(ValueError, match="completed run"):
        wb.run_export("run-incomplete")
    server = create_server(wb, port=0, quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}/api/runs/run-export/export?download=1"
        with urllib.request.urlopen(base) as response:
            assert response.headers["Content-Type"].startswith("video/mp4")
            assert "attachment" in response.headers["Content-Disposition"]
            assert "720p" in response.headers["Content-Disposition"]
            assert response.read() == export.read_bytes()
    finally:
        server.shutdown()
        wb.close()


def test_review_export_downscales_1080p_sources_to_720p_and_rejects_stale_review(
    tmp_path: Path,
) -> None:
    import json
    import subprocess

    wb = MediaWorkbench(tmp_path / "lib", background=False)
    source = tmp_path / "hd.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1920x1080:rate=10:duration=0.5",
            "-pix_fmt",
            "yuv420p",
            str(source),
        ],
        check=True,
    )
    root = tmp_path / "artifacts"
    run_dir = root / "hd-run"
    run_dir.mkdir(parents=True)
    original = run_dir / "final.mp4"
    original.write_bytes(source.read_bytes())
    (run_dir / "review.json").write_text(
        '{"passed": true, "summary": "approved"}', encoding="utf-8"
    )
    wb.tasks._write(
        {
            "id": "hd-run",
            "run_id": "hd-run",
            "artifacts_dir": str(root),
            "status": "completed",
            "final_video": str(original),
        }
    )
    wb.run_export("hd-run")
    status = _wait_export(wb, "hd-run")
    assert status["status"] == "ready", status
    out = wb.run_export_path("hd-run")
    data = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "json",
                str(out),
            ]
        )
    )
    stream = data["streams"][0]
    assert (stream["width"], stream["height"]) == (1280, 720)
    assert original.read_bytes() == source.read_bytes()
    assert status["download_url"].endswith("/export?download=1")
    # Deleting the approval means the original run is no longer exportable.
    (run_dir / "review.json").unlink()
    assert wb.run_export_status("hd-run")["status"] == "unavailable"
    with pytest.raises(ValueError, match="completed run"):
        wb.run_export_path("hd-run")


def test_connectivity_check_uses_minimal_requests_and_safe_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    from types import SimpleNamespace

    from directorx.services import connectivity

    wb, project, config, video, music, output = _preflight_fixture(tmp_path)
    config_content = config.read_text(encoding="utf-8")
    # Accept the test's config explicitly in the same way the workbench does
    # for its default runtime; avoid changing a real user's config during CI.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.toml").write_text(config_content, encoding="utf-8")
    calls = []

    class FakeCompletions:
        async def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="OK"))]
            )

    class FakeClient:
        def __init__(self, **kwargs):
            assert kwargs["max_retries"] == 0
            assert kwargs["timeout"] == 15.0
            self.chat = SimpleNamespace(completions=FakeCompletions())

        async def close(self):
            pass

    monkeypatch.setattr("openai.AsyncOpenAI", FakeClient)
    monkeypatch.setenv("LLM_API_KEY", "llm-secret-value-never-display")
    monkeypatch.setenv("VLM_API_KEY", "vlm-secret-value-never-display")
    config_obj = connectivity.AppConfig.load(config)
    assert (
        config_obj.llm.api_key_env == "LLM_API_KEY"
        and config_obj.vlm.api_key_env == "VLM_API_KEY"
    )
    report = wb.check_model_connections(project["id"])
    assert report["call_count"] == 2 and report["attempted"] == 2
    assert [item["status"] for item in report["results"]] == ["reachable", "reachable"]
    assert [call["max_tokens"] for call in calls] == [24, 24]
    assert len(calls[0]["messages"][0]["content"]) == len("Reply OK.")
    assert any(
        part["type"] == "image_url" for part in calls[1]["messages"][0]["content"]
    )
    assert "no user media was sent" in report["results"][1]["note"].lower()
    assert "llm-secret-value-never-display" not in json.dumps(report)
    assert "vlm-secret-value-never-display" not in json.dumps(report)
    assert wb.tasks.list(project_id=project["id"]) == []
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("VLM_API_KEY", raising=False)
    skipped = wb.check_model_connections(project["id"])
    assert skipped["call_count"] == 0 and all(
        item["status"] == "not_run" for item in skipped["results"]
    )
    assert len(calls) == 2


def test_connectivity_errors_are_actionable_and_do_not_echo_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    from types import SimpleNamespace

    from directorx.config import AppConfig
    from directorx.services.connectivity import check_connections

    settings = AppConfig.load(Path.cwd() / "config.toml")
    monkeypatch.setenv(settings.llm.api_key_env, "secret-api-key")
    monkeypatch.setenv(settings.vlm.api_key_env, "secret-api-key")

    class ProviderError(Exception):
        status_code = 429

    class Failing:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=self)

        async def close(self):
            pass

        async def create(self, **kwargs):
            raise ProviderError("secret-api-key is restricted")

    class Slow:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=self)

        async def close(self):
            pass

        async def create(self, **kwargs):
            await asyncio.sleep(3)

    monkeypatch.setattr("openai.AsyncOpenAI", Slow)
    report = asyncio.run(check_connections(settings, timeout_s=1.0))
    assert all(
        item["status"] == "failed" and item["kind"] == "timeout"
        for item in report["results"]
    )


def test_model_check_http_is_explicit_origin_protected_and_skips_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import threading
    import urllib.error
    import urllib.request

    from directorx.workbench.api import create_server

    wb, project, config, video, music, output = _preflight_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.toml").write_text(
        config.read_text(encoding="utf-8"), encoding="utf-8"
    )
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("VLM_API_KEY", raising=False)
    server = create_server(wb, port=0, quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/api/projects/{project['id']}/model-check"
        with urllib.request.urlopen(
            f"http://127.0.0.1:{server.server_port}/api/projects/{project['id']}/preflight?config_path={config}"
        ) as response:
            assert json.loads(response.read())["live"] is False
        request = urllib.request.Request(
            url,
            data=b"{}",
            headers={
                "Content-Type": "application/json",
                "Origin": "https://attacker.invalid",
            },
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(request)
        assert caught.value.code == 403
        request = urllib.request.Request(
            url, data=b"{}", headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(request) as response:
            report = json.loads(response.read())
        assert report["call_count"] == 0 and all(
            item["status"] == "not_run" for item in report["results"]
        )
        assert wb.tasks.list(project_id=project["id"]) == []
    finally:
        server.shutdown()
        wb.close()


def test_connectivity_vlm_probe_uses_decodable_image_and_distinguishes_bad_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import base64
    import io
    import json
    from types import SimpleNamespace

    from PIL import Image

    from directorx.config import AppConfig
    from directorx.services import connectivity

    config = AppConfig.load(Path.cwd() / "config.toml")
    monkeypatch.setenv(config.vlm.api_key_env, "not-a-real-key")
    content = []

    class Client:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=self)
            self.closed = False

        async def close(self):
            self.closed = True

        async def create(self, **kwargs):
            content.append(kwargs["messages"][0]["content"])
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="OK"))]
            )

    monkeypatch.setattr("openai.AsyncOpenAI", Client)
    report = asyncio.run(
        connectivity._probe_provider("VLM", config.vlm, vision=True, timeout_s=15)
    )
    assert report["status"] == "reachable"
    image_url = next(
        part["image_url"]["url"] for part in content[0] if part["type"] == "image_url"
    )
    raw = base64.b64decode(image_url.split(",", 1)[1])
    with Image.open(io.BytesIO(raw)) as image:
        assert image.format == "PNG" and image.size == (64, 64)
        image.load()

    class Rejected(Exception):
        status_code = 400
        response = SimpleNamespace(status_code=400)

    class BadRequestClient(Client):
        async def create(self, **kwargs):
            raise Rejected("Cannot parse model answer")

    monkeypatch.setattr("openai.AsyncOpenAI", BadRequestClient)
    report = asyncio.run(
        connectivity._probe_provider("VLM", config.vlm, vision=True, timeout_s=15)
    )
    assert report["status"] == "failed" and report["kind"] == "request_rejected"
    assert "Cannot parse" not in json.dumps(report)

from __future__ import annotations

from pathlib import Path

import pytest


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

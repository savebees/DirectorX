from __future__ import annotations

from pathlib import Path

import pytest

from directorx.cli import run as run_cli


def test_cli_accepts_repeated_video_arguments() -> None:
    parser = run_cli.parser()
    args = parser.parse_args(
        [
            "--video",
            "one.mp4",
            "--video",
            "two.mp4",
            "--brief",
            "Combine them",
        ]
    )

    run_cli._validate_arguments(parser, args)

    assert args.video == [Path("one.mp4"), Path("two.mp4")]
    assert args.target_duration is None


def test_cli_allows_resume_with_only_project_id() -> None:
    parser = run_cli.parser()
    args = parser.parse_args(["--resume", "--project-id", "demo"])

    run_cli._validate_arguments(parser, args)

    assert args.video is None
    assert args.brief is None
    assert args.target_duration is None


def test_cli_requires_video_and_brief_for_fresh_runs() -> None:
    parser = run_cli.parser()
    args = parser.parse_args(["--project-id", "demo"])

    with pytest.raises(SystemExit):
        run_cli._validate_arguments(parser, args)


def test_cli_requires_project_id_with_resume() -> None:
    parser = run_cli.parser()
    args = parser.parse_args(["--resume"])

    with pytest.raises(SystemExit):
        run_cli._validate_arguments(parser, args)


def test_check_cli_accepts_repeated_video_paths() -> None:
    from directorx.cli import check as check_cli

    parser = check_cli.parser()
    args = parser.parse_args(["--video", "one.mp4", "--video", "two.mp4"])

    assert args.video == [Path("one.mp4"), Path("two.mp4")]


def test_run_cli_refreshes_media_library_before_single_source_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from directorx.cli import run as run_cli
    from directorx.media import MediaLibrary

    media_root = tmp_path / "workspace" / "media"
    MediaLibrary(media_root)
    video = media_root / "videos" / "take.mp4"
    video.write_bytes(b"not-probed-during-catalog-refresh")
    config_path = tmp_path / "workspace" / "config.toml"
    config_text = Path("config.toml").read_text(encoding="utf-8")
    config_path.write_text(config_text, encoding="utf-8")
    # Avoid ffprobe on the placeholder binary in this orchestration test.
    processed: list[Path] = []

    def stub_add(self, path, **kwargs):
        processed.append(Path(path))
        return None

    monkeypatch.setattr(MediaLibrary, "_index_file", stub_add)
    captured: dict[str, object] = {}

    class FakeWorkflow:
        def __init__(self, director, **kwargs):
            captured["kwargs"] = kwargs

        async def run(self, **kwargs):
            captured["run"] = kwargs
            return {
                "project_id": "catalog-project",
                "statuses": {"review": "completed"},
                "artifacts": {},
            }

    monkeypatch.setattr(run_cli, "create_director", lambda *a, **kw: object())
    monkeypatch.setattr(run_cli, "DirectorWorkflow", FakeWorkflow)
    args = run_cli.parser().parse_args(
        [
            "--config",
            str(config_path),
            "--project-id",
            "catalog-project",
            "--video",
            str(video),
            "--brief",
            "brief",
        ]
    )

    import asyncio

    asyncio.run(run_cli._run(args))

    assert processed == [video.resolve()]
    assert captured["run"]["resume"] is False
    assert MediaLibrary(media_root).db_path.is_file()


def test_cli_music_track_option_is_passed_to_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from directorx.cli import run as run_cli

    config_path = tmp_path / "config.toml"
    config_path.write_text(
        Path("config.toml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    video = tmp_path / "movie.mp4"
    video.write_bytes(b"video")
    captured: dict[str, object] = {}

    class FakeWorkflow:
        def __init__(self, director, **kwargs):
            pass

        async def run(self, **kwargs):
            captured.update(kwargs)
            return {
                "project_id": "music-pick",
                "statuses": {},
                "artifacts": {},
            }

    monkeypatch.setattr(run_cli, "create_director", lambda *a, **kw: object())
    monkeypatch.setattr(run_cli, "DirectorWorkflow", FakeWorkflow)
    args = run_cli.parser().parse_args(
        [
            "--config",
            str(config_path),
            "--video",
            str(video),
            "--project-id",
            "music-pick",
            "--brief",
            "Brief",
            "--music-track",
            "Long",
        ]
    )
    import asyncio

    asyncio.run(run_cli._run(args))
    assert captured["music_track"] == "Long"
    assert captured["resume"] is False


def test_cli_parses_project_report_flag() -> None:
    args = run_cli.parser().parse_args(
        [
            "--video",
            "movie.mp4",
            "--brief",
            "Report it",
            "--project-report",
        ]
    )
    run_cli._validate_arguments(run_cli.parser(), args)
    assert args.project_report is True


def test_check_rejects_project_and_video_together(capsys) -> None:
    from directorx.cli import check as check_cli

    args = check_cli.parser().parse_args(
        ["--project", "artifacts/demo", "--video", "movie.mp4"]
    )
    assert check_cli._check(args) == 1
    assert "cannot be combined" in capsys.readouterr().out

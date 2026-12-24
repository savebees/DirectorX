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

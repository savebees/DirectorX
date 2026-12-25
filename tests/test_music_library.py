from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from directorx.cli import check as check_cli
from directorx.config import AppConfig
from directorx.services.providers import (
    MUSIC_FILE_SUFFIXES,
    DirectoryMusicLibrary,
    discover_music_files,
)


def test_music_discovery_recurses_supports_ogg_opus_and_skips_hidden(
    tmp_path: Path,
) -> None:
    root = tmp_path / "music"
    (root / "action").mkdir(parents=True)
    (root / "ambient").mkdir()
    (root / ".cache").mkdir()
    (root / "action" / "pulse.ogg").write_bytes(b"ogg")
    (root / "ambient" / "drift.opus").write_bytes(b"opus")
    (root / "ambient" / "take.FLAC").write_bytes(b"flac")
    (root / "skip.wma").write_bytes(b"wma")
    (root / ".hidden.flac").write_bytes(b"hidden")
    (root / ".cache" / "junk.ogg").write_bytes(b"junk")
    (root / "readme.txt").write_text("notes", encoding="utf-8")
    (root / ".gitkeep").write_text("", encoding="utf-8")

    assert ".ogg" in MUSIC_FILE_SUFFIXES and ".opus" in MUSIC_FILE_SUFFIXES
    assert discover_music_files(root) == [
        root / "action" / "pulse.ogg",
        root / "ambient" / "drift.opus",
        root / "ambient" / "take.FLAC",
        root / "skip.wma",
    ]


def test_directory_music_library_probes_nested_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "music"
    nested = root / "action" / "hero_theme.ogg"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b"ogg")
    monkeypatch.setattr(
        "directorx.services.providers._probe_duration", lambda _path: 42.5
    )

    tracks = asyncio.run(DirectoryMusicLibrary(root).tracks())

    assert [track.path for track in tracks] == [nested]
    assert tracks[0].title == "hero_theme"
    assert tracks[0].duration_s == 42.5
    assert tracks[0].tags == ["hero", "theme"]


def test_check_cli_and_music_discovery_agree_on_supported_files(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.toml"
    config_text = Path("config.toml").read_text(encoding="utf-8")
    config_text = config_text.replace(
        'subtitle_path = "media/videos/Casino.Royale.movie/Subs/5_English.srt"',
        'subtitle_path = ""',
    )
    config_text = config_text.replace(
        'music_dir = "media/music"', 'music_dir = "music"'
    )
    config_text = config_text.replace(
        'api_key_env = "VLM_API_KEY"', 'api_key_env = "DX_TEST_VLM_MISSING"'
    )
    config_text = config_text.replace(
        'api_key_env = "LLM_API_KEY"', 'api_key_env = "DX_TEST_LLM_MISSING"'
    )
    config_path.write_text(config_text, encoding="utf-8")
    AppConfig.load(config_path)
    (tmp_path / "music" / "sub").mkdir(parents=True)
    (tmp_path / "music" / "sub" / "theme.ogg").write_bytes(b"ogg")
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "music-index.json").write_text("{}", encoding="utf-8")
    video = tmp_path / "movie.mp4"
    video.write_bytes(b"video")

    assert discover_music_files(tmp_path / "music") == [
        tmp_path / "music" / "sub" / "theme.ogg"
    ]
    # A Music library containing supported files must pass the music blocker
    # even when other prerequisites fail in an isolated test environment.
    import contextlib
    import io

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = check_cli._check(
            check_cli.parser().parse_args(
                ["--config", str(config_path), "--video", str(video)]
            )
        )
    assert code == 1
    assert "MUSIC_FILES=1" in buffer.getvalue()
    assert "music directory has no supported audio files" not in buffer.getvalue()

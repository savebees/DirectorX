from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from directorx.core.models import MusicTrack
from directorx.services.sound import (
    LocalMusicIndexBuilder,
    music_index_freshness,
)
from tests.fakes import FixedAudioTextEmbeddingProvider, FixedMusicLibrary


def _tracks(tmp_path: Path) -> list[MusicTrack]:
    calm = tmp_path / "calm.mp3"
    tense = tmp_path / "tense.wav"
    calm.write_bytes(b"calm bytes")
    tense.write_bytes(b"tense bytes")
    return [
        MusicTrack(path=calm, title="Calm", tags=["calm"], duration_s=25),
        MusicTrack(path=tense, title="Tense", tags=["tense"], duration_s=4),
    ]


def test_built_index_has_library_fingerprint_and_is_fresh(tmp_path: Path) -> None:
    tracks = _tracks(tmp_path)
    builder = LocalMusicIndexBuilder(
        FixedMusicLibrary(tracks),
        FixedAudioTextEmbeddingProvider(
            {"calm.mp3": [[1.0, 0.0]], "tense.wav": [[0.0, 1.0]]}
        ),
        model_name="fake-clap",
    )

    index = asyncio.run(builder.build())

    assert index.library_fingerprint and len(index.library_fingerprint) == 64
    assert index.library_file_count == 2
    assert music_index_freshness(index, tracks, model_name="fake-clap") == []


def test_freshness_detects_added_removed_and_changed_music(tmp_path: Path) -> None:
    tracks = _tracks(tmp_path)
    builder = LocalMusicIndexBuilder(
        FixedMusicLibrary(tracks),
        FixedAudioTextEmbeddingProvider(
            {"calm.mp3": [[1.0, 0.0]], "tense.wav": [[0.0, 1.0]]}
        ),
        model_name="fake-clap",
    )
    index = asyncio.run(builder.build())

    tracks[0].path.write_bytes(b"changed content")
    assert "music file content changed" in music_index_freshness(
        index, tracks, model_name="fake-clap"
    )

    removed = tracks[:1]
    assert any(
        "added, removed, or renamed" in reason
        for reason in music_index_freshness(index, removed, model_name="fake-clap")
    )

    added = [
        *tracks,
        MusicTrack(path=tmp_path / "new.mp3", title="New", duration_s=10),
    ]
    assert any(
        "added, removed, or renamed" in reason
        for reason in music_index_freshness(index, added, model_name="fake-clap")
    )


def test_freshness_detects_model_change_and_legacy_index_without_fingerprint(
    tmp_path: Path,
) -> None:
    tracks = _tracks(tmp_path)
    builder = LocalMusicIndexBuilder(
        FixedMusicLibrary(tracks),
        FixedAudioTextEmbeddingProvider(
            {"calm.mp3": [[1.0, 0.0]], "tense.wav": [[0.0, 1.0]]}
        ),
        model_name="fake-clap",
    )
    index = asyncio.run(builder.build())

    assert music_index_freshness(index, tracks, model_name="new-clap") == [
        "embedding model changed"
    ]
    legacy = index.model_copy(
        update={"library_fingerprint": None, "library_file_count": None}
    )
    assert legacy.library_fingerprint is None
    assert music_index_freshness(legacy, tracks, model_name="fake-clap") == []


def test_force_replaces_existing_index_atomically(tmp_path: Path) -> None:
    tracks = _tracks(tmp_path)
    destination = tmp_path / "artifacts"
    builder = LocalMusicIndexBuilder(
        FixedMusicLibrary(tracks),
        FixedAudioTextEmbeddingProvider(
            {"calm.mp3": [[1.0, 0.0]], "tense.wav": [[0.0, 1.0]]}
        ),
        model_name="fake-clap",
    )
    path = asyncio.run(builder.build_and_persist(destination))
    old_fingerprint = path.read_text(encoding="utf-8")

    with pytest.raises(FileExistsError):
        asyncio.run(builder.build_and_persist(destination))

    assert path.read_text(encoding="utf-8") == old_fingerprint
    tracks[0].path.write_bytes(b"new bytes")
    replacement = asyncio.run(builder.build_and_persist(destination, force=True))
    assert replacement == path
    assert replacement.read_text(encoding="utf-8") != old_fingerprint
    assert list(destination.glob(".music-index.*")) == []


def test_force_does_not_leave_partial_or_overwrite_after_provider_failure(
    tmp_path: Path,
) -> None:
    tracks = _tracks(tmp_path)
    destination = tmp_path / "artifacts"
    good = LocalMusicIndexBuilder(
        FixedMusicLibrary(tracks),
        FixedAudioTextEmbeddingProvider(
            {"calm.mp3": [[1.0, 0.0]], "tense.wav": [[0.0, 1.0]]}
        ),
        model_name="fake-clap",
    )
    path = asyncio.run(good.build_and_persist(destination))
    original = path.read_bytes()
    provider = FixedAudioTextEmbeddingProvider(
        {"calm.mp3": [[1.0, 0.0]], "tense.wav": [[0.0, 1.0]]}
    )
    provider.failing_path = tracks[0].path
    broken = LocalMusicIndexBuilder(
        FixedMusicLibrary(tracks), provider, model_name="fake-clap"
    )

    with pytest.raises(RuntimeError):
        asyncio.run(broken.build_and_persist(destination, force=True))
    assert path.read_bytes() == original
    assert list(destination.glob(".music-index.*")) == []


def test_music_index_cli_force_flag_is_accepted() -> None:
    from directorx.cli.music_index import parser

    args = parser().parse_args(["--config", "config.toml", "--force"])
    assert args.force is True
    assert parser().parse_args([]).force is False


def test_check_warns_when_existing_index_fingerprint_is_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from directorx.cli import check as check_cli
    from directorx.core.models import MusicIndex

    tracks = _tracks(tmp_path)
    index = MusicIndex(
        model_name="fake-clap",
        embedding_dimension=2,
        entries=[],
        library_fingerprint="0" * 64,
        library_file_count=2,
    )
    destination = tmp_path / "artifacts"
    destination.mkdir()
    (destination / "music-index.json").write_text(
        index.model_dump_json(), encoding="utf-8"
    )
    config = Path("config.toml").read_text(encoding="utf-8")
    config = config.replace('music_dir = "media/music"', 'music_dir = "music"')
    config = config.replace(
        'artifacts_dir = "artifacts"', f'artifacts_dir = "{destination}"'
    )
    config = config.replace(
        'subtitle_path = "media/videos/Casino.Royale.movie/Subs/5_English.srt"',
        'subtitle_path = ""',
    )
    config_path = tmp_path / "config.toml"
    config_path.write_text(config, encoding="utf-8")
    # Move files under music/ so discovery sees the fixture library.
    library = tmp_path / "music"
    library.mkdir()
    for track in tracks:
        replacement = library / track.path.name
        if track.path != replacement:
            track.path.rename(replacement)
    video = tmp_path / "movie.mp4"
    video.write_bytes(b"video")

    args = check_cli.parser().parse_args(
        ["--config", str(config_path), "--video", str(video)]
    )
    code = check_cli._check(args)
    output = capsys.readouterr().out
    assert code == 1
    assert "music index is stale" in output
    assert "music_index --force" in output
    assert "music files were added, removed, or renamed" in output

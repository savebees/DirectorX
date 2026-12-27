from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import shutil
from pathlib import Path

from directorx.config import AppConfig
from directorx.core.models import MusicIndex, MusicTrack
from directorx.delivery import inspect_project, render_project_report
from directorx.rendering.fonts import choose_subtitle_font
from directorx.services.providers import MUSIC_FILE_SUFFIXES, discover_music_files
from directorx.services.sound import music_index_freshness

REQUIRED_PACKAGES = {
    "pydantic": "pydantic",
    "edge-tts": "edge_tts",
    "openai": "openai",
    "numpy": "numpy",
    "Pillow": "PIL",
    "scenedetect": "scenedetect",
    "sentence-transformers": "sentence_transformers",
    "torch": "torch",
    "transformers": "transformers",
    "langgraph": "langgraph",
    "langgraph-checkpoint-sqlite": "langgraph.checkpoint.sqlite",
}


def _check(args: argparse.Namespace) -> int:
    config = AppConfig.load(args.config)
    if getattr(args, "project", None) is not None:
        if getattr(args, "video", None):
            print(
                "BLOCKER=--project cannot be combined with --video; "
                "use one mode at a time"
            )
            return 1
        return _check_project(args)
    failures: list[str] = []

    for distribution, module in REQUIRED_PACKAGES.items():
        try:
            if importlib.util.find_spec(module) is None:
                raise ModuleNotFoundError
            importlib.import_module(module)
        except Exception:
            failures.append(f"missing Python package: {distribution}")

    for executable in ("ffmpeg", "ffprobe"):
        if shutil.which(executable) is None:
            failures.append(f"missing executable on PATH: {executable}")

    videos = [video.expanduser().resolve() for video in args.video]
    for video in videos:
        if not video.is_file():
            failures.append(f"video does not exist: {video}")
    if len(set(videos)) != len(videos):
        failures.append("source videos must be unique")

    subtitle = (
        config.resolve(config.transcription.subtitle_path)
        if config.transcription.subtitle_path is not None
        else None
    )
    if subtitle is not None and not subtitle.is_file():
        failures.append(f"configured subtitle file does not exist: {subtitle}")

    music_dir = config.resolve(config.paths.music_dir)
    music_files = discover_music_files(music_dir)
    if not music_files:
        supported = ", ".join(sorted(MUSIC_FILE_SUFFIXES))
        failures.append(
            f"music directory has no supported audio files ({supported}): {music_dir}"
        )

    for env_name in (config.vlm.api_key_env, config.llm.api_key_env):
        if not os.environ.get(env_name):
            failures.append(f"missing API key environment variable: {env_name}")

    subtitle_font = choose_subtitle_font(
        config.render.subtitle_font,
        config.render.subtitle_font_fallbacks,
    )
    if subtitle_font is None:
        failures.append(
            "no installed CJK subtitle font; install fonts-noto-cjk "
            "or set render.subtitle_font"
        )

    music_index = args.music_index
    if music_index is None:
        music_index = config.resolve(config.paths.artifacts_dir) / "music-index.json"
    if not music_index.is_file():
        failures.append(f"music index does not exist: {music_index.resolve()}")
    else:
        try:
            indexed = MusicIndex.model_validate_json(
                music_index.read_text(encoding="utf-8")
            )
            tracks = [
                MusicTrack(
                    path=path,
                    title=path.stem,
                    duration_s=1.0,
                )
                for path in music_files
            ]
            reasons = music_index_freshness(
                indexed,
                tracks,
                model_name=config.sound.embedding_model,
            )
        except Exception as exc:
            failures.append(f"music index is unreadable: {exc}")
        else:
            if reasons:
                failures.append(
                    "music index is stale (" + "; ".join(reasons) + "); "
                    "rerun directorx.cli.music_index --force"
                )

    for video in videos:
        print(f"VIDEO={video}")
    print(f"SUBTITLE_FONT={subtitle_font or '(none)'}")
    print(f"MUSIC_FILES={len(music_files)}")
    print(f"MUSIC_INDEX={music_index.resolve()}")
    if failures:
        print("STATUS=BLOCKED")
        for failure in failures:
            print(f"BLOCKER={failure}")
        return 1
    print("STATUS=READY")
    return 0


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(
        prog="python -m directorx.cli.check",
        description="Check prerequisites for a real DirectorX video run",
    )
    value.add_argument("--config", type=Path, default=Path("config.toml"))
    value.add_argument(
        "--video",
        action="append",
        type=Path,
        help="Source video; repeat to check several sources (not with --project)",
    )
    value.add_argument("--music-index", type=Path)
    value.add_argument(
        "--project",
        type=Path,
        help=(
            "Check a finished project directory (final video, subtitles, "
            "timeline, narration, review) instead of run prerequisites"
        ),
    )
    value.add_argument(
        "--report",
        action="store_true",
        help="With --project, also write project-report.md in the project directory",
    )
    return value


def main() -> None:
    parser_instance = parser()
    args = parser_instance.parse_args()
    if args.project is None and not args.video:
        parser_instance.error("--video is required unless --project is used")
    raise SystemExit(_check(args))


if __name__ == "__main__":
    main()


def _check_project(args: argparse.Namespace) -> int:
    project = args.project.expanduser().resolve()
    if getattr(args, "report", False):
        report_path, issues = render_project_report(project)
        print(f"REPORT={report_path}")
        issues, facts = inspect_project(project)
    else:
        issues, facts = inspect_project(project)
    blocking = [issue for issue in issues if issue.severity == "error"]
    print(f"PROJECT={project}")
    for issue in issues:
        print(f"{issue.severity.upper()}={issue.code}: {issue.message}")
    for key in ("duration_s", "review_passed", "video_bytes"):
        if key in facts:
            print(f"{key.upper()}={facts[key]}")
    if blocking:
        print("STATUS=BLOCKED")
        return 1
    print("STATUS=READY")
    return 0

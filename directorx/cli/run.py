from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from directorx.bootstrap import create_director
from directorx.config import AppConfig
from directorx.delivery import render_project_report
from directorx.media import MediaLibrary
from directorx.workflow import DirectorWorkflow


def _source_ranges(args: argparse.Namespace) -> list[dict[str, object]] | None:
    """Parse each START:END with the allowed source it follows on the CLI."""
    if not args.clip_range:
        return None
    result: list[dict[str, object]] = []
    for item in args.clip_range:
        if item.startswith("@"):
            path, raw = item[1:].split(":", 1)
            lo, hi = (float(value) for value in raw.split(":", 1))
            candidate = Path(path).expanduser().resolve()
            if not any(
                Path(source).expanduser().resolve() == candidate
                for source in args.allowed_source or []
            ):
                raise ValueError("Clip range path must be in --allowed-source")
            result.append(
                {"path": str(candidate), "start_s": lo, "end_s": hi, "using_clip": True}
            )
        else:
            lo, hi = (float(value) for value in item.split(":", 1))
            if not args.allowed_source:
                raise ValueError("Clip range needs a preceding --allowed-source")
            result.append(
                {
                    "path": str(Path(args.allowed_source[-1]).expanduser().resolve()),
                    "start_s": lo,
                    "end_s": hi,
                    "using_clip": True,
                }
            )
    return result


async def _run(args: argparse.Namespace) -> None:
    config = AppConfig.load(args.config)
    artifacts_dir = config.resolve(config.paths.artifacts_dir)
    project_id = args.project_id or args.video[0].stem
    project_artifacts_dir = artifacts_dir / project_id
    if not args.resume and args.video:
        inbound_library = config.resolve(config.paths.media_dir)
        if inbound_library.is_dir() and args.video[0].resolve().is_relative_to(
            inbound_library.resolve()
        ):
            MediaLibrary(inbound_library).scan()
    music_index = args.music_index
    if music_index is None and not args.resume:
        candidate = artifacts_dir / "music-index.json"
        music_index = candidate if candidate.is_file() else None
    director = create_director(
        config,
        coordination_dir=artifacts_dir.parent / "coordination" / project_id,
    )
    checkpoint_path = args.checkpoint or (
        artifacts_dir / "directorx-checkpoints.sqlite3"
    )
    workflow = DirectorWorkflow(
        director,
        artifacts_dir=project_artifacts_dir,
        checkpoint_path=checkpoint_path,
        max_revisions=args.max_revisions,
    )
    brief = args.brief
    if args.brief_file is not None:
        brief = args.brief_file.read_text(encoding="utf-8")
    state = await workflow.run(
        project_id=project_id,
        video_path=args.video,
        brief=brief,
        constraints=args.constraint,
        target_duration_s=args.target_duration,
        music_index_path=music_index,
        music_track=args.music_track,
        resume=args.resume,
        allowed_source_videos=args.allowed_source,
        allowed_source_ranges=_source_ranges(args),
    )
    print(f"PROJECT_ID={state['project_id']}")
    print(f"CURRENT_STAGE={state.get('current_stage', '')}")
    print(f"STATUSES={state.get('statuses', {})}")
    print(f"FINAL_VIDEO={state.get('artifacts', {}).get('rendered-video', '')}")
    if getattr(args, "project_report", False) and (
        state.get("review_passed") or state.get("artifacts", {}).get("review")
    ):
        report_path, _issues = render_project_report(project_artifacts_dir)
        print(f"PROJECT_REPORT={report_path}")
    if state.get("error"):
        raise SystemExit(state["error"])


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(
        prog="python -m directorx.cli.run",
        description="Run the DirectorX LangGraph video editing workflow",
    )
    value.add_argument("--config", type=Path, default=Path("config.toml"))
    value.add_argument(
        "--video",
        action="append",
        type=Path,
        help="Source video; repeat to combine several sources in this order",
    )
    brief = value.add_mutually_exclusive_group()
    brief.add_argument("--brief")
    brief.add_argument("--brief-file", type=Path)
    value.add_argument("--project-id")
    value.add_argument(
        "--clip-range",
        action="append",
        default=None,
        help=(
            "Apply a clip source range to the nearest preceding --allowed-source: "
            "START:END seconds. Used for project-bin clip views, without changing "
            "the original source paths."
        ),
    )
    value.add_argument(
        "--allowed-source",
        action="append",
        type=Path,
        default=None,
        help=(
            "Restrict grounding to these video files; every --video must be included. "
            "Used by project-bin runs to prevent grounding outside the chosen sources."
        ),
    )
    value.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Continue the interrupted project from its checkpoint. With "
            "--resume, omitted inputs are restored from the checkpoint."
        ),
    )
    value.add_argument("--constraint", action="append")
    value.add_argument(
        "--target-duration",
        type=float,
        default=None,
        help="Target edit duration in seconds (default: 60.0)",
    )
    value.add_argument("--music-index", type=Path)
    value.add_argument(
        "--music-track",
        help=(
            "Choose a soundtrack by title, filename, or full path from the "
            "ranked candidates; saved with the project and restored on resume"
        ),
    )
    value.add_argument(
        "--checkpoint",
        type=Path,
        help="Checkpoint path (default: <artifacts_dir>/directorx-checkpoints.sqlite3)",
    )
    value.add_argument(
        "--project-report",
        action="store_true",
        help="Write project-report.md after a run that has review output",
    )
    value.add_argument(
        "--max-revisions",
        type=int,
        default=1,
        help=(
            "Maximum review-driven revision rounds for the flagged beats "
            "(default: 1; use 0 to disable)"
        ),
    )
    return value


def _validate_arguments(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    if args.resume:
        if args.project_id is None:
            parser.error("--project-id is required with --resume")
        return
    if not args.video:
        parser.error("--video is required unless --resume is used")
    if args.brief is None and args.brief_file is None:
        parser.error("--brief or --brief-file is required unless --resume is used")


def main() -> None:
    parser_instance = parser()
    args = parser_instance.parse_args()
    _validate_arguments(parser_instance, args)
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()

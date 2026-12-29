"""Read-only, local run prerequisites for a project before launching the CLI.

These checks never call a paid API, download a model, transcribe audio, or
change the library. Passing means the local prerequisites look ready; provider
availability and the result of actual generation are verified by the run.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from directorx.config import AppConfig
from directorx.core.models import MusicIndex, MusicTrack
from directorx.media.metadata import _transcript_sidecar_paths
from directorx.rendering.fonts import choose_subtitle_font
from directorx.services.providers import MUSIC_FILE_SUFFIXES, discover_music_files
from directorx.services.sound import music_index_freshness


def _probe_video(path: Path) -> tuple[bool, float | None, str]:
    """Check that ffprobe can open the media and report a positive duration."""
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if result.returncode != 0:
            return (
                False,
                None,
                "ffprobe could not read this file. Replace the clip or run CLI doctor.",
            )
        duration = float(result.stdout.strip())
        if duration <= 0:
            return False, None, "The source has zero duration."
        return True, duration, ""
    except Exception:
        return (
            False,
            None,
            "The clip duration could not be checked. "
            "Run CLI doctor or replace the file.",
        )


def preflight_project(
    workbench: Any,
    project_id: str,
    *,
    config_path: Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Return structured blocker/warning/pass checks for one workbench project."""
    project, videos, problems = workbench.tasks._validated_project(project_id)
    config_file = (
        Path(config_path).expanduser().resolve()
        if config_path is not None
        else Path.cwd() / "config.toml"
    )
    checks: list[dict[str, Any]] = []

    def add(
        area: str, status: str, name: str, detail: str, next_step: str = ""
    ) -> None:
        checks.append(
            {
                "area": area,
                "status": status,
                "name": name,
                "detail": detail,
                "next": next_step,
            }
        )

    # Project and local source files: a missing brief, no video, or unavailable
    # media always blocks. Stills/audio in the bin are explicitly non-inputs.
    if project["brief"].strip():
        add(
            "Project",
            "pass",
            "Creative brief",
            f"Brief is present for “{project['name']}”.",
        )
    else:
        add(
            "Project",
            "blocker",
            "Creative brief",
            "The project has no creative brief.",
            "Edit the project brief, then check again.",
        )
    if videos:
        add(
            "Media",
            "pass",
            "Director video sources",
            f"{len(videos)} video source(s): "
            + ", ".join(a["title"] for a in videos)
            + ".",
        )
    else:
        add(
            "Media",
            "blocker",
            "Director video sources",
            "No video clip is in the project bin.",
            "Add at least one available video from the library.",
        )
    omitted = [item["title"] for item in project["assets"] if item["kind"] != "video"]
    if omitted:
        add(
            "Media",
            "info",
            "Not director inputs",
            ", ".join(omitted)
            + " (audio/stills) stay in the bin but are not sent as director inputs.",
        )
    bad_media: list[dict[str, Any]] = []
    missing = [
        item
        for item in videos
        if item["status"] != "available" or not Path(item["path"]).is_file()
    ]
    for item in missing:
        add(
            "Media",
            "blocker",
            f"Source · {item['title']}",
            "The source is offline or missing.",
            "Relink or restore the source file, then check again.",
        )
    bad_media.extend(missing)
    if len({item["id"] for item in videos}) != len(videos):
        add(
            "Media",
            "blocker",
            "Unique video sources",
            "The same video is listed more than once.",
            "Remove the duplicate source from the bin.",
        )
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        add(
            "Media",
            "blocker",
            "ffmpeg and ffprobe",
            "One or both media tools are missing from PATH.",
            "Install FFmpeg and reopen the workbench.",
        )
        bad_media = list(videos)
    else:
        for item in videos:
            path = Path(item["path"])
            if item in missing:
                continue
            ok, duration, reason = _probe_video(path)
            if not ok:
                add(
                    "Media",
                    "blocker",
                    f"Source · {item['title']}",
                    reason,
                    "Replace the source or choose a decodable clip.",
                )
                bad_media.append(item)
            else:
                add(
                    "Media",
                    "pass",
                    f"Source · {item['title']}",
                    f"Readable video, {duration:.1f}s. "
                    "Original file is passed without copying.",
                )
    if videos and not bad_media:
        add(
            "Media",
            "pass",
            "Source availability",
            "All listed video sources are available on disk.",
        )
    # Optional transcript readiness is a warning, not a fabricated transcription.
    if videos:
        transcript_states: list[str] = []
        for item in videos:
            sidecars = _transcript_sidecar_paths(Path(item["path"]))
            if sidecars:
                transcript_states.append(
                    f"{item['title']}: {', '.join(p.name for p in sidecars)}"
                )
        add(
            "Analysis",
            "pass" if transcript_states else "info",
            "Subtitle sidecars found",
            "; ".join(transcript_states)
            if transcript_states
            else "None next to the source. "
            "Transcription policy or ASR may still find dialogue.",
            "If using local subtitles, place a same-name SRT or VTT beside the source.",
        )

    # Config and runtime packages. Avoid importing expensive model weights;
    # importlib.util.find_spec is enough for a local dependency check.
    config: AppConfig | None = None
    if not config_file.is_file():
        add(
            "Configuration",
            "blocker",
            "Configuration file",
            f"No configuration file at {config_file}.",
            "Create config.toml or pass its path to preflight.",
        )
    else:
        try:
            config = AppConfig.load(config_file)
            add("Configuration", "pass", "Configuration file", f"Loaded {config_file}.")
        except Exception as exc:
            add(
                "Configuration",
                "blocker",
                "Configuration file",
                f"Could not load configuration: {exc}",
                "Correct config.toml and check again.",
            )

    for package, module in [
        ("openai", "openai"),
        ("edge-tts", "edge_tts"),
        ("scenedetect", "scenedetect"),
        ("sentence-transformers", "sentence_transformers"),
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("langgraph", "langgraph"),
    ]:
        if importlib.util.find_spec(module) is None:
            add(
                "Dependencies",
                "blocker",
                package,
                f"Python package {package} is not installed.",
                "Install dependencies in the Python environment that runs DirectorX.",
            )
    if config is not None:
        keys = {config.vlm.api_key_env: "VLM", config.llm.api_key_env: "LLM"}
        fallback = config.llm.screenwriter_fallback_api_key_env
        for name, role in keys.items():
            if os.environ.get(name, "").strip():
                add(
                    "Models",
                    "pass",
                    f"{role} API key",
                    f"{name} is set for this process.",
                )
            else:
                add(
                    "Models",
                    "blocker",
                    f"{role} API key",
                    f"{name} is not set in the process environment.",
                    f"Set {name} in the environment for the workbench process.",
                )
        if fallback and fallback not in keys:
            add(
                "Models",
                "info",
                "Fallback API key",
                f"{fallback} is configured as an optional fallback for screenwriting.",
            )
        add(
            "Models",
            "info",
            "Model servers",
            f"VLM: {config.vlm.model} at {config.vlm.base_url}; "
            f"LLM: {config.llm.screenwriter_model} at {config.llm.base_url}.",
            "Provider availability, quota and credentials are verified by the run.",
        )
        add(
            "Timing",
            "info",
            "Model-backed speech",
            f"TTS: {config.tts.provider}, {config.tts.language}. "
            "Speech is generated during the run and needs network access.",
            "Check network access and allow the run to finish narration.",
        )
        # Media format / output checks are local and non-destructive.
        if config.vlm.max_image_dimension <= 0 or config.render.fps <= 0:
            add(
                "Configuration",
                "blocker",
                "Valid render settings",
                "Image dimension and frame rate must be positive.",
                "Correct render/model settings in config.toml.",
            )
        # Resolution guidance only; actual aspect is decided by the renderer.
        if videos:
            add(
                "Output",
                "info",
                "Render format",
                f"{config.render.aspect}, {config.render.dimensions[0]}×"
                f"{config.render.dimensions[1]} at {config.render.fps} fps.",
                "Aspect and dimensions are set in config.toml.",
            )
        font = choose_subtitle_font(
            config.render.subtitle_font, config.render.subtitle_font_fallbacks
        )
        if font is None:
            add(
                "Output",
                "warning",
                "Subtitle font",
                "No installed CJK-capable subtitle font was found.",
                "Install a CJK font or set render.subtitle_font.",
            )
        else:
            add("Output", "pass", "Subtitle font", f"Using {font}.")
        # Check writable parent, without creating artifacts or interrupting a run.
        artifacts = config.resolve(config.paths.artifacts_dir)
        target_parent = artifacts if artifacts.is_dir() else artifacts.parent
        if target_parent.is_dir() and os.access(target_parent, os.W_OK):
            add("Output", "pass", "Artifact directory", f"{artifacts} is writable.")
        else:
            add(
                "Output",
                "blocker",
                "Artifact directory",
                f"The artifact parent is missing or not writable: {target_parent}",
                "Create the directory or grant write permission, then recheck.",
            )
        # Disc/space sanity defaults; it is only a warning because rendered size
        # varies greatly with codec, length, and bitrate.
        try:
            free = shutil.disk_usage(
                target_parent if target_parent.exists() else target_parent.parent
            ).free
            add(
                "Output",
                "pass" if free > 500 * 1024 * 1024 else "warning",
                "Free disk space",
                f"{free // (1024 * 1024)} MB free in the artifact location.",
                "Free space before rendering long videos."
                if free <= 500 * 1024 * 1024
                else "",
            )
        except OSError:
            add(
                "Output",
                "warning",
                "Free disk space",
                "Disk free space could not be checked.",
            )
        # Music: config needs one indexed local music track unless an index is
        # explicitly supplied. Keep the failure actionable and exact.
        music_dir = config.resolve(config.paths.music_dir)
        try:
            music_files = discover_music_files(music_dir)
        except Exception:
            music_files = []
        index_path = artifacts / "music-index.json"
        supported = ", ".join(sorted(MUSIC_FILE_SUFFIXES))
        if not music_files:
            add(
                "Music",
                "blocker",
                "Music library",
                f"No supported music files found in {music_dir} ({supported}).",
                f"Add licensed music under {music_dir}; build the index with: "
                f"python -m directorx.cli.music_index --config {config_file}",
            )
        elif not index_path.is_file():
            add(
                "Music",
                "blocker",
                "Music index",
                f"Music is present but {index_path} is missing.",
                "Build the index with: "
                f"python -m directorx.cli.music_index --config {config_file}",
            )
        else:
            try:
                indexed = MusicIndex.model_validate_json(
                    index_path.read_text(encoding="utf-8")
                )
                reasons = music_index_freshness(
                    indexed,
                    [
                        MusicTrack(path=p, title=p.stem, duration_s=1.0)
                        for p in music_files
                    ],
                    model_name=config.sound.embedding_model,
                )
                if reasons:
                    add(
                        "Music",
                        "blocker",
                        "Music index",
                        "Index is stale: " + "; ".join(reasons) + ".",
                        "Rebuild the index with: "
                        f"python -m directorx.cli.music_index --config {config_file} "
                        "--force",
                    )
                else:
                    add(
                        "Music",
                        "pass",
                        "Music index",
                        f"{len(indexed.entries)} tracks match directory and model.",
                    )
            except Exception as exc:
                add(
                    "Music",
                    "blocker",
                    "Music index",
                    f"Could not read music index: {exc}",
                    "Rebuild the index with: "
                    f"python -m directorx.cli.music_index --config {config_file} "
                    "--force",
                )
        # Target duration is constrained by the editor and actual source clips.
        if project["target_duration_s"] <= 0 or project["target_duration_s"] > 7200:
            add(
                "Timing",
                "blocker",
                "Project duration",
                "Target duration must be positive and no more than 7200 seconds.",
                "Edit the target duration on the project.",
            )
        elif videos and not bad_media:
            total_duration = sum(
                (_probe_video(Path(item["path"]))[1] or 0) for item in videos
            )
            if (
                total_duration > 0
                and project["target_duration_s"]
                > total_duration * config.edit.max_voice_coverage + 2
            ):
                add(
                    "Timing",
                    "warning",
                    "Target duration",
                    f"Target {project['target_duration_s']:.1f}s exceeds "
                    f"{total_duration:.1f}s of available sources.",
                    "Lower the target duration or add more source footage.",
                )
            else:
                add(
                    "Timing",
                    "pass",
                    "Target duration",
                    f"{project['target_duration_s']:.1f}s requested from "
                    f"{total_duration:.1f}s of sources.",
                )
    # Uniqueness: a completed run should not be found as an active one.
    active = [
        row
        for row in workbench.tasks.list(project_id=project_id)
        if row.get("status") in {"starting", "running"}
    ]
    if active:
        add(
            "Run",
            "warning",
            "Active run",
            f"A run is {active[0]['status']}. Launch returns that active run "
            "instead of creating a second job.",
            "Wait for it to finish or stop it first.",
        )
    # Blockers first, then warnings, then pass/informational context. The UI
    # should show the next action without requiring a scroll through green items.
    order = {"blocker": 0, "warning": 1, "info": 2, "pass": 3}
    checks.sort(key=lambda item: order[item["status"]])
    blockers = sum(item["status"] == "blocker" for item in checks)
    warnings = sum(item["status"] == "warning" for item in checks)
    return {
        "project_id": project_id,
        "status": "blocked" if blockers else "warning" if warnings else "ready",
        "summary": {
            "blockers": blockers,
            "warnings": warnings,
            "passed": sum(item["status"] == "pass" for item in checks),
        },
        "checks": checks,
        "config_path": str(config_file),
        "checked_at": (now or datetime.now(UTC)).isoformat(timespec="seconds"),
        "live": False,
        "note": "Read-only local checks. No API quota, speech or render was requested. "
        "Service access and full imports still need a real run or CLI doctor.",
    }

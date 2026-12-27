from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from directorx.core.models import (
    EditTimeline,
    GroundingManifest,
    NarrationManifest,
    ReviewReport,
    SoundPlan,
    Storyboard,
)


@dataclass(frozen=True)
class DeliveryIssue:
    severity: str
    code: str
    message: str


def inspect_project(project_dir: Path) -> tuple[list[DeliveryIssue], dict[str, Any]]:
    """Check a finished project's handoff bundle without modifying it.

    Returns deterministic issues (blocking vs warning) plus structured facts
    used by the Markdown report.
    """
    root = Path(project_dir).expanduser().resolve()
    if not root.is_dir():
        return (
            [
                DeliveryIssue(
                    "error",
                    "missing-project",
                    f"project directory does not exist: {root}",
                )
            ],
            {"project_dir": str(root)},
        )
    issues: list[DeliveryIssue] = []
    facts: dict[str, Any] = {"project_dir": str(root)}

    def require_file(name: str, *, blocking: bool = True) -> Path | None:
        path = root / name
        if not path.is_file() or path.stat().st_size == 0:
            issues.append(
                DeliveryIssue(
                    "error" if blocking else "warning",
                    "missing-artifact",
                    f"missing or empty artifact: {path.relative_to(root)}",
                )
            )
            return None
        return path

    def parse(name: str):
        path = require_file(name)
        if path is None:
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            issues.append(
                DeliveryIssue("error", "invalid-json", f"invalid {name}: {exc}")
            )
            return None

    video = require_file("final.mp4")
    subtitle = require_file("subtitles.srt")
    review_data = parse("review.json")
    timeline_data = parse("timeline.json")
    narration_data = parse("narration/narration.json")
    storyboard_data = parse("storyboard.json")
    sound_data = parse("sound-plan.json")
    grounding_data = parse("grounding.json")

    try:
        if review_data is not None:
            review = ReviewReport.model_validate(review_data)
            facts["review_passed"] = review.passed
            facts["review_summary"] = review.summary
            facts["review_issues"] = len(review.issues)
            if not review.passed:
                issues.append(
                    DeliveryIssue(
                        "error",
                        "review-not-passed",
                        f"review did not pass: {review.summary}",
                    )
                )
        if timeline_data is not None:
            timeline = EditTimeline.model_validate(timeline_data)
            facts["timeline"] = timeline
            facts["duration_s"] = timeline.duration_s
            for clip in timeline.clips:
                source = (clip.source_video or timeline.source_video).expanduser()
                if not source.is_file():
                    issues.append(
                        DeliveryIssue(
                            "warning",
                            "source-offline",
                            f"source footage unavailable: {source}",
                        )
                    )
        if narration_data is not None:
            narration = NarrationManifest.model_validate(narration_data)
            facts["narration"] = narration
            for segment in narration.segments:
                if not (root / "narration" / segment.audio_path.name).is_file():
                    issues.append(
                        DeliveryIssue(
                            "error",
                            "missing-narration-audio",
                            f"narration audio missing for {segment.beat_id}: "
                            f"{root / 'narration' / segment.audio_path.name}",
                        )
                    )
        if storyboard_data is not None:
            facts["storyboard"] = Storyboard.model_validate(storyboard_data)
        if sound_data is not None:
            sound = SoundPlan.model_validate(sound_data)
            facts["sound"] = sound
            track = sound.track.path
            if not track.is_file():
                candidates = [
                    Path(root) / "music" / track.name,
                    Path.cwd() / "media" / "music" / track.name,
                ]
                found = next((item for item in candidates if item.is_file()), None)
                if found is None:
                    issues.append(
                        DeliveryIssue(
                            "warning",
                            "music-offline",
                            f"selected music not found at {track}: "
                            "relink before next render",
                        )
                    )
                else:
                    issues.append(
                        DeliveryIssue(
                            "warning",
                            "music-path-moved",
                            f"selected music moved; plan points to {track}, "
                            f"copy available at {found}",
                        )
                    )
        if grounding_data is not None:
            grounding = GroundingManifest.model_validate(grounding_data)
            facts["grounding"] = grounding
            facts["clips"] = len(grounding.clips)
        if video is not None and facts.get("duration_s") is not None:
            # Delivery checks intentionally avoid loading heavy ML dependencies.
            # The video's presence/size is verified here; full stream checks are
            # in FFmpegVideoQualityChecker during review.
            facts["video_bytes"] = video.stat().st_size
    except Exception as exc:
        issues.append(
            DeliveryIssue("error", "invalid-model", f"invalid artifact: {exc}")
        )

    # Probe the actual deliverable when FFmpeg is available. A missing ffprobe
    # is a deploy-environment warning, never a reason to claim playable output.
    if video is not None:
        ffprobe = shutil.which("ffprobe")
        if ffprobe is None:
            issues.append(
                DeliveryIssue(
                    "warning",
                    "ffprobe-unavailable",
                    "ffprobe is unavailable; final.mp4 stream validation was skipped",
                )
            )
        else:
            try:
                result = subprocess.run(
                    [
                        ffprobe,
                        "-v",
                        "error",
                        "-show_entries",
                        "format=duration:stream=codec_type",
                        "-of",
                        "json",
                        str(video),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                probe = json.loads(result.stdout)
                streams = {
                    item.get("codec_type")
                    for item in probe.get("streams", [])
                    if isinstance(item, dict)
                }
                if "video" not in streams:
                    issues.append(
                        DeliveryIssue(
                            "error", "no-video-stream", "final.mp4 has no video stream"
                        )
                    )
                if "audio" not in streams:
                    issues.append(
                        DeliveryIssue(
                            "error", "no-audio-stream", "final.mp4 has no audio stream"
                        )
                    )
                probed_duration = float(
                    (probe.get("format") or {}).get("duration", 0.0)
                )
                facts["video_duration_s"] = probed_duration
                expected = facts.get("duration_s")
                if (
                    isinstance(expected, (int, float))
                    and probed_duration > 0
                    and abs(probed_duration - expected) > 0.5
                ):
                    issues.append(
                        DeliveryIssue(
                            "error",
                            "duration-mismatch",
                            f"final.mp4 is {probed_duration:.2f}s but timeline is "
                            f"{expected:.2f}s",
                        )
                    )
            except Exception as exc:
                issues.append(
                    DeliveryIssue(
                        "error",
                        "unreadable-video",
                        f"final.mp4 could not be probed: {exc}",
                    )
                )

    # Resolve the latest accepted revision context if present.
    revisions_dir = root / "revisions"
    revisions: list[int] = []
    if revisions_dir.is_dir():
        for item in revisions_dir.iterdir():
            if item.is_dir() and item.name.isdigit():
                revisions.append(int(item.name))
    revisions.sort()
    facts["revision_rounds"] = revisions
    facts["subtitle_bytes"] = subtitle.stat().st_size if subtitle else 0
    for revision in revisions:
        record = revisions_dir / f"{revision:02d}" / "revision.json"
        if not record.is_file():
            issues.append(
                DeliveryIssue(
                    "error",
                    "missing-revision-record",
                    f"revision {revision} has no revision.json",
                )
            )
    if review_data is None:
        issues.append(
            DeliveryIssue(
                "warning",
                "unreviewed-project",
                "review.json is unavailable; project has not been approved",
            )
        )
    if facts.get("duration_s") is not None and video is not None:
        # A checked timeline is the binding duration for delivery. Full codec
        # validation happens in FFmpegVideoQualityChecker before VLM review;
        # this lightweight inspector avoids importing heavy dependencies.
        facts["has_timeline"] = True
    return issues, facts


def render_project_report(project_dir: Path) -> tuple[Path, list[DeliveryIssue]]:
    """Write project-report.md atomically (read-only on project inputs)."""
    issues, facts = inspect_project(project_dir)
    root = Path(project_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"project directory does not exist: {root}")
    lines: list[str] = [f"# Project report — {root.name}", ""]
    if facts.get("review_passed") is True:
        lines.append("**Status:** Review passed")
    else:
        lines.append("**Status:** Review not passed / not available")
    lines.append("")
    storyboard = facts.get("storyboard")
    if storyboard is not None:
        lines.extend(
            [
                "## Story",
                "",
                f"**{storyboard.title}** — {storyboard.logline}",
                "",
                f"Narrative angle: {storyboard.narrative_angle}",
                "",
                "## Beat → source / narration",
                "",
                "| Beat | Time | Visual | Source range | Narration |",
                "|---|---|---|---|---|",
            ]
        )
        timeline = facts.get("timeline")
        clips_by_beat: dict[str, list] = {}
        if timeline is not None:
            for clip in timeline.clips:
                clips_by_beat.setdefault(clip.beat_id, []).append(clip)
        for beat in storyboard.beats:
            start = next(
                (
                    item
                    for item in getattr(timeline, "beats", [])
                    if item.beat_id == beat.id
                ),
                None,
            )
            clips = clips_by_beat.get(beat.id, [])
            source_range = (
                "; ".join(
                    f"{clip.source_range.start_s:.2f}–{clip.source_range.end_s:.2f}s"
                    + (f" ({clip.source_video})" if clip.source_video else "")
                    for clip in clips
                )
                or "—"
            )
            time_range = (
                f"{start.start_s:.2f}–{start.end_s:.2f}s" if start is not None else "—"
            )
            text = beat.narration.strip().replace("|", "\\|").replace("\n", " ")
            visual = (
                beat.visual_intent.strip().replace("|", "\\|").replace("\n", " ") or "—"
            )
            lines.append(
                f"| {beat.id} | {time_range} | {visual} | {source_range} | "
                f"{text or '(silent)'} |"
            )
        lines.append("")
    sound = facts.get("sound")
    if sound is not None:
        lines.extend(
            [
                "## Soundtrack",
                "",
                f"Selected: **{sound.track.title}** "
                f"({sound.track.duration_s:.1f}s; match {sound.match_score:.3f})",
                "",
                sound.selection_rationale,
                "",
            ]
        )
        if sound.candidates:
            lines.extend(
                [
                    "| Rank | Track | Embedding match | Mood tag score | Selected |",
                    "|---|---|---|---|---|",
                ]
            )
            for candidate in sound.candidates:
                lines.append(
                    f"| {candidate.rank} | {candidate.track.title} | "
                    f"{candidate.match_score:.3f} | {candidate.tag_score:g} | "
                    f"{'yes' if candidate.selected else 'no'} |"
                )
            lines.append("")
    review_issues = facts.get("review_issues", 0)
    lines.extend(
        [
            "## Review and revisions",
            "",
            f"Review passed: **{facts.get('review_passed', False)}**"
            + (
                f" — issues: {review_issues}; {facts.get('review_summary', '')}"
                if review_issues
                else ""
            ),
            "",
            f"Revision rounds: **{len(facts.get('revision_rounds', []))}**",
            "",
        ]
    )
    revisions_dir = root / "revisions"
    if revisions_dir.is_dir():
        for item in sorted(revisions_dir.iterdir()):
            if item.is_dir() and item.name.isdigit():
                record = item / "revision.json"
                if record.is_file():
                    try:
                        data = json.loads(record.read_text(encoding="utf-8"))
                    except Exception:
                        data = {}
                    targets = data.get(
                        "revision_targets",
                        [data.get("revision_target", "unknown")],
                    )
                    affected = data.get("affected_beat_ids", [])
                    lines.append(
                        f"- Round {item.name}: {', '.join(targets)}; "
                        f"beats: {', '.join(affected)}"
                    )
        lines.append("")
    lines.extend(
        [
            "## Deliverables",
            "",
            f"- Video: `{root / 'final.mp4'}`",
            f"- Subtitles: `{root / 'subtitles.srt'}` "
            f"({facts.get('subtitle_bytes', 0)} bytes)",
            f"- Timeline: `{root / 'timeline.json'}`",
            f"- Review: `{root / 'review.json'}`",
            "",
            "## Delivery checks",
            "",
        ]
    )
    blocking = [issue for issue in issues if issue.severity == "error"]
    warnings = [issue for issue in issues if issue.severity == "warning"]
    lines.append(f"Blocking issues: **{len(blocking)}**; warnings: **{len(warnings)}**")
    lines.append("")
    for issue in [*blocking, *warnings]:
        lines.append(f"- [{issue.severity}] {issue.code}: {issue.message}")
    if not issues:
        lines.append("- No issues found by the local delivery checker.")
    lines.append("")
    path = root / "project-report.md"
    temporary = root / ".project-report.md.tmp"
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(path)
    return path, issues

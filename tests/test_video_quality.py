from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path

import pytest

from directorx.core.models import ReviewIssue
from directorx.services.video_quality import (
    FFmpegVideoQualityChecker,
    parse_black_intervals,
    parse_silence_intervals,
)


def test_parse_black_intervals_reads_ffmpeg_detector_lines() -> None:
    stderr = (
        "[blackdetect @ 0x1] black_start:0 black_end:0.5 black_duration:0.5\n"
        "[blackdetect @ 0x1] black_start:2.25 black_end:3.0 black_duration:0.75\n"
    )

    assert parse_black_intervals(stderr) == [(0.0, 0.5), (2.25, 3.0)]


def test_parse_silence_intervals_handles_trailing_unclosed_silence() -> None:
    stderr = (
        "[silencedetect @ 0x1] silence_start: 0.0\n"
        "[silencedetect @ 0x1] silence_end: 1.25 | silence_duration: 1.25\n"
        "[silencedetect @ 0x1] silence_start: 4.0\n"
    )

    assert parse_silence_intervals(stderr) == [(0.0, 1.25)]


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="FFmpeg and ffprobe are required",
)
def test_quality_checker_reports_black_audio_and_duration_defects(
    tmp_path: Path,
) -> None:
    video = tmp_path / "bad.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x90:r=10:d=4",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=48000:cl=mono",
            "-t",
            "4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(video),
        ],
        check=True,
    )

    issues = asyncio.run(
        FFmpegVideoQualityChecker().inspect(video, expected_duration_s=6.0)
    )

    kinds = {issue.kind for issue in issues}
    assert {"visual", "narration", "timing"} <= kinds
    assert any("Black frames" in issue.description for issue in issues)
    assert any("silence" in issue.description.lower() for issue in issues)


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="FFmpeg and ffprobe are required",
)
def test_quality_checker_passes_a_clean_clip(tmp_path: Path) -> None:
    video = tmp_path / "good.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=10:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(video),
        ],
        check=True,
    )

    issues = asyncio.run(
        FFmpegVideoQualityChecker().inspect(video, expected_duration_s=2.0)
    )

    assert issues == []


def test_review_skips_the_vlm_when_deterministic_checks_report_visual_issues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from directorx.agents.review import ReviewAgent
    from directorx.coordination import (
        AgentRole,
        ArtifactRef,
        CoordinationRuntime,
        TaskContext,
    )
    from directorx.core.models import ReviewReport
    from tests.fakes import FixedReviewFrameExtractor, FixedReviewModel

    class VisualFailingChecker:
        async def inspect(self, video_path, *, expected_duration_s=None):
            return [
                ReviewIssue(
                    kind="visual",
                    timestamp_s=1.0,
                    description="Black frames detected from 1.00s to 2.00s.",
                )
            ]

    video = tmp_path / "final.mp4"
    video.write_bytes(b"video")
    monkeypatch.setattr("directorx.agents.review._probe_duration", lambda _: 10.0)
    model = FixedReviewModel()
    runtime = CoordinationRuntime(tmp_path / "coordination")
    task = TaskContext(
        task_id="review-qc",
        assignee=AgentRole.REVIEW,
        objective="Review the finished video.",
        input_artifacts=[ArtifactRef(name="rendered-video", path=video)],
        expected_output="One review report.",
        acceptance_criteria=["Report whether the video is acceptable"],
    )
    runtime.delegate(AgentRole.DIRECTOR, task)

    result = asyncio.run(
        ReviewAgent(
            model,
            FixedReviewFrameExtractor([]),
            quality_checker=VisualFailingChecker(),
        ).run_task(task, runtime, tmp_path / "artifacts")
    )

    assert result.status == "blocked"
    assert model.calls == []
    report = ReviewReport.model_validate_json(
        (tmp_path / "artifacts" / "review.json").read_text()
    )
    assert report.passed is False
    assert report.issues[0].kind == "visual"


def test_review_reports_blocked_for_narration_quality_issues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from directorx.agents.review import ReviewAgent
    from directorx.coordination import (
        AgentRole,
        ArtifactRef,
        CoordinationRuntime,
        TaskContext,
    )
    from directorx.core.models import ReviewReport
    from tests.fakes import FixedReviewFrameExtractor, FixedReviewModel

    class AudioChecker:
        async def inspect(self, video_path, *, expected_duration_s=None):
            return [
                ReviewIssue(
                    kind="narration",
                    timestamp_s=0.0,
                    description="Audio silence detected from 0.00s to 2.00s.",
                )
            ]

    video = tmp_path / "final.mp4"
    video.write_bytes(b"video")
    monkeypatch.setattr("directorx.agents.review._probe_duration", lambda _: 10.0)
    model = FixedReviewModel()
    runtime = CoordinationRuntime(tmp_path / "coordination")
    task = TaskContext(
        task_id="review-audio-qc",
        assignee=AgentRole.REVIEW,
        objective="Review the finished video.",
        input_artifacts=[ArtifactRef(name="rendered-video", path=video)],
        expected_output="One review report.",
        acceptance_criteria=["Report whether the video is acceptable"],
    )
    runtime.delegate(AgentRole.DIRECTOR, task)

    result = asyncio.run(
        ReviewAgent(
            model,
            FixedReviewFrameExtractor([]),
            quality_checker=AudioChecker(),
        ).run_task(task, runtime, tmp_path / "artifacts")
    )

    assert result.status == "blocked"
    assert model.calls == []
    report = ReviewReport.model_validate_json(
        (tmp_path / "artifacts" / "review.json").read_text()
    )
    assert report.passed is False
    assert report.issues[0].kind == "narration"

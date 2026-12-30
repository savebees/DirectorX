from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
from pathlib import Path

from directorx.coordination import (
    AgentRole,
    ArtifactRef,
    CoordinationRuntime,
    TaskContext,
    TaskResult,
)
from directorx.core.models import (
    EditTimeline,
    NarrationManifest,
    ReviewContext,
    ReviewIssue,
    ReviewReport,
    SoundPlan,
    Storyboard,
)
from directorx.core.ports import (
    ReviewFrameExtractor,
    ReviewModel,
    VideoQualityChecker,
)
from directorx.rendering.review_context import build_review_context
from directorx.services.review import _probe_duration
from directorx.services.structured_output import StructuredOutputError


class ReviewAgent:
    """Review a finished video once for obvious continuity and quality defects."""

    role = AgentRole.REVIEW

    def __init__(
        self,
        model: ReviewModel,
        frame_extractor: ReviewFrameExtractor,
        *,
        artifacts_dir: Path | None = None,
        max_frames: int = 12,
        min_voice_coverage: float = 0.65,
        max_voice_coverage: float = 0.88,
        max_freeze_per_clip_s: float = 0.3,
        max_title_duration_s: float = 8.0,
        quality_checker: VideoQualityChecker | None = None,
    ) -> None:
        if max_frames <= 0:
            raise ValueError("Review max_frames must be positive")
        self.model = model
        self.frame_extractor = frame_extractor
        self.artifacts_dir = artifacts_dir
        self.max_frames = max_frames
        self.min_voice_coverage = min_voice_coverage
        self.max_voice_coverage = max_voice_coverage
        self.max_freeze_per_clip_s = max_freeze_per_clip_s
        self.max_title_duration_s = max_title_duration_s
        self.quality_checker = quality_checker

    async def run(
        self,
        video_path: Path,
        work_dir: Path,
        *,
        context: ReviewContext | None = None,
    ) -> ReviewReport:
        duration_s = await asyncio.to_thread(_probe_duration, video_path)
        frames = await self.frame_extractor.extract(
            video_path, work_dir, max_frames=self.max_frames
        )
        if context is None:
            report = ReviewReport.model_validate(
                await self.model.inspect(duration_s, frames)
            )
        else:
            try:
                result = await self.model.inspect(duration_s, frames, context=context)
            except TypeError as exc:
                # Preserve lightweight/third-party ReviewModel implementations
                # that predate optional context. Both the call and the fallback
                # need to avoid double-counting a genuine error from inspect.
                if "context" not in str(exc):
                    raise
                result = await self.model.inspect(duration_s, frames)
            report = ReviewReport.model_validate(result)
        return report

    async def run_task(
        self,
        task: TaskContext,
        runtime: CoordinationRuntime,
        artifacts_dir: Path | None = None,
    ) -> TaskResult:
        if task.assignee != self.role:
            raise ValueError("Review can only execute its own tasks")
        staging_dir: Path | None = None
        report: ReviewReport | None = None
        previous_feedback = ""
        try:
            video_path = self._load_video(task)
            context = self._load_edit_context(task)
            expected_duration_s: float | None = None
            review_context: ReviewContext | None = None
            if context is not None:
                self._validate_edit_context(*context)
                expected_duration_s = context[2].duration_s
                review_context = build_review_context(*context)
            destination = artifacts_dir or self.artifacts_dir
            if destination is None:
                raise ValueError("Review requires a configured artifacts directory")
            diagnostic_model = callable(getattr(self.model, "inspect_structured", None))
            configured_attempts = (
                min(int(getattr(self.model, "diagnostic_retries", 0)), 2) + 1
                if getattr(self.model, "diagnostic_retries", 0) > 0
                and (diagnostic_model or review_context is not None)
                else 1
            )
            attempts = configured_attempts if diagnostic_model else 1
            for report_attempt in range(attempts):
                destination.mkdir(parents=True, exist_ok=True)
                report_path = destination / "review.json"
                if report_path.exists():
                    raise FileExistsError(report_path)
                staging_dir = Path(tempfile.mkdtemp(dir=destination, prefix=".review."))
                quality_issues: list[ReviewIssue] = []
                if self.quality_checker is not None:
                    quality_issues = await self.quality_checker.inspect(
                        video_path, expected_duration_s=expected_duration_s
                    )
                if quality_issues:
                    report = ReviewReport(
                        passed=False,
                        summary=(
                            "Deterministic video checks found "
                            f"{len(quality_issues)} issue(s)."
                        ),
                        issues=quality_issues,
                    )
                else:
                    if not diagnostic_model:
                        report = await self.run(
                            video_path, staging_dir, context=review_context
                        )
                    else:
                        frames = await self.frame_extractor.extract(
                            video_path,
                            staging_dir,
                            max_frames=self.max_frames,
                        )
                        report = ReviewReport.model_validate(
                            await self.model.inspect_structured(
                                await asyncio.to_thread(_probe_duration, video_path),
                                frames,
                                context=review_context,
                                revision_feedback=previous_feedback or None,
                            )
                        )
                if (
                    not report.passed
                    and context is not None
                    and getattr(self.model, "diagnostic_retries", 0) > 0
                    and any(
                        "minimum" in issue.description.casefold()
                        and issue.kind in {"narration", "timing"}
                        for issue in report.issues
                    )
                ):
                    if report_attempt + 1 == configured_attempts:
                        raise StructuredOutputError(
                            "Reviewer proposed impossible duration minimums after "
                            f"{attempts} attempt(s): {report.summary}"
                        )
                    if staging_dir:
                        shutil.rmtree(staging_dir, ignore_errors=True)
                    staging_dir = None
                    if diagnostic_model:
                        previous_feedback = (
                            "The reviewer proposed shrinking footage/speech below a "
                            "timeline minimum. Suggest shorter wording for an actual "
                            "rewrite, or a different verified source range; do not "
                            "shorten existing footage without grounding evidence."
                        )
                    continue
                if report_attempt + 1 < attempts:
                    # Only retry an actual review outcome when there is still a
                    # usable brief. Never retry a transport failure together
                    # with an accepted verdict, or return the earlier verdict
                    # after a later failed review.
                    break
                temporary = staging_dir / "review.json"
                temporary.write_text(
                    report.model_dump_json(indent=2) + "\n", encoding="utf-8"
                )
                os.replace(temporary, report_path)
                if not report_path.is_file():
                    raise RuntimeError(
                        "Review report did not remain at its output path"
                    )
                shutil.rmtree(staging_dir, ignore_errors=True)
                staging_dir = None
                break
            if report is not None and report_attempt + 1 < attempts and staging_dir:
                shutil.rmtree(staging_dir, ignore_errors=True)
                staging_dir = None
            if report is None:
                raise RuntimeError("Narrative review did not produce a report")
        except Exception as exc:
            if staging_dir is not None:
                shutil.rmtree(staging_dir, ignore_errors=True)
            result = TaskResult(
                task_id=task.task_id,
                agent=self.role,
                status="blocked",
                summary=f"Video review blocked: {exc}",
            )
            runtime.submit_result(self.role, result)
            return result

        result = TaskResult(
            task_id=task.task_id,
            agent=self.role,
            status="completed" if report.passed else "blocked",
            summary=report.summary,
            output_artifacts=[ArtifactRef(name="review", path=report_path)],
        )
        runtime.submit_result(self.role, result)
        return result

    @staticmethod
    def _load_video(task: TaskContext) -> Path:
        references = [
            artifact
            for artifact in task.input_artifacts
            if artifact.name == "rendered-video"
        ]
        if len(references) != 1:
            raise ValueError(
                "Review task must declare exactly one rendered-video input artifact"
            )
        path = references[0].path
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    @staticmethod
    def _load_edit_context(
        task: TaskContext,
    ) -> tuple[Storyboard, NarrationManifest, EditTimeline, SoundPlan | None] | None:
        names = {"storyboard", "narration-manifest", "edit-timeline"}
        references = {
            artifact.name: artifact.path
            for artifact in task.input_artifacts
            if artifact.name in names
        }
        if not references:
            return None
        if set(references) != names:
            raise ValueError(
                "Narrative review requires storyboard, narration, and edit timeline"
            )
        sound_paths = [
            artifact.path
            for artifact in task.input_artifacts
            if artifact.name == "sound-plan"
        ]
        if len(sound_paths) > 1:
            raise ValueError("Narrative review accepts at most one sound plan")
        return (
            Storyboard.model_validate_json(
                references["storyboard"].read_text(encoding="utf-8")
            ),
            NarrationManifest.model_validate_json(
                references["narration-manifest"].read_text(encoding="utf-8")
            ),
            EditTimeline.model_validate_json(
                references["edit-timeline"].read_text(encoding="utf-8")
            ),
            SoundPlan.model_validate_json(sound_paths[0].read_text(encoding="utf-8"))
            if sound_paths
            else None,
        )

    def _validate_edit_context(
        self,
        storyboard: Storyboard,
        narration: NarrationManifest,
        timeline: EditTimeline,
        sound: SoundPlan | None = None,
    ) -> None:
        del sound
        if not storyboard.full_narration.strip():
            raise ValueError("Narrative review requires continuous full narration")
        joined = "".join(beat.narration for beat in storyboard.beats)
        if "".join(joined.split()) != "".join(storyboard.full_narration.split()):
            raise ValueError("Narrative passages do not reconstruct full narration")
        coverage = narration.duration_s / timeline.duration_s
        if not self.min_voice_coverage <= coverage <= self.max_voice_coverage:
            raise ValueError(
                f"Narrative voice coverage {coverage:.1%} is outside "
                f"{self.min_voice_coverage:.1%}-{self.max_voice_coverage:.1%}"
            )
        freezes = [
            max(0.0, clip.target_duration_s - clip.source_range.duration_s)
            for clip in timeline.clips
        ]
        if any(value > self.max_freeze_per_clip_s + 1e-6 for value in freezes):
            raise ValueError("Timeline contains an excessive frozen frame hold")
        if abs(sum(freezes) - timeline.freeze_duration_s) > 0.01:
            raise ValueError("Timeline freeze duration is inconsistent")

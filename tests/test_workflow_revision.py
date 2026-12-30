from __future__ import annotations

import asyncio
from pathlib import Path

from directorx.coordination import (
    AgentRole,
    ArtifactRef,
    CoordinationRuntime,
    TaskResult,
)
from directorx.core.models import (
    EditTimeline,
    GroundedClip,
    GroundingManifest,
    NarrationManifest,
    NarrationSegment,
    ReviewIssue,
    ReviewReport,
    StoryBeat,
    Storyboard,
    TimelineBeat,
    TimeRange,
)
from directorx.workflow import DirectorWorkflow


def _storyboard() -> Storyboard:
    return Storyboard(
        title="Revision story",
        logline="Two beats need one repair.",
        narrative_angle="Escalation with a visual defect.",
        full_narration="First passage. Second passage.",
        beats=[
            StoryBeat(
                id="beat-1",
                purpose="Open",
                story_content="First event.",
                narration="First passage.",
                visual_intent="A calm opening shot",
                mood="calm",
                target_duration_s=4,
                source_sequence_ids=["sequence-0001"],
                evidence_scene_ids=["scene-0001"],
            ),
            StoryBeat(
                id="beat-2",
                purpose="Close",
                story_content="Second event.",
                narration="Second passage.",
                visual_intent="A decisive closing shot",
                mood="tense",
                target_duration_s=4,
                source_sequence_ids=["sequence-0002"],
                evidence_scene_ids=["scene-0002"],
            ),
        ],
        target_duration_s=8,
    )


def _narration(tmp_path: Path) -> NarrationManifest:
    segments = []
    for beat_id in ("beat-1", "beat-2"):
        audio = tmp_path / "audio" / f"{beat_id}.wav"
        audio.parent.mkdir(exist_ok=True)
        audio.write_bytes(b"wav")
        segments.append(
            NarrationSegment(
                beat_id=beat_id,
                text=("First passage." if beat_id == "beat-1" else "Second passage."),
                audio_path=audio,
                target_duration_s=4,
                duration_s=3,
            )
        )
    return NarrationManifest(segments=segments, target_duration_s=8, duration_s=6)


def _clip(beat_id: str, start_s: float, end_s: float) -> GroundedClip:
    return GroundedClip(
        shot_id=f"shot-{beat_id}",
        beat_id=beat_id,
        source_scene_ids=["scene-0001"],
        source_range=TimeRange(start_s=start_s, end_s=end_s),
        target_duration_s=4,
        confidence=0.9,
        evidence_frame_ids=["frame-0001"],
        evidence_timestamps_s=[start_s + 0.25],
        rationale="Visually verified.",
    )


def _grounding(source: Path) -> GroundingManifest:
    return GroundingManifest(
        source_video=source,
        clips=[_clip("beat-1", 0, 4), _clip("beat-2", 4, 8)],
        target_duration_s=8,
        source_duration_s=8,
    )


def _timeline(source: Path) -> EditTimeline:
    return EditTimeline(
        source_video=source,
        clips=[_clip("beat-1", 0, 4), _clip("beat-2", 4, 8)],
        beats=[
            TimelineBeat(
                beat_id="beat-1",
                clip_ids=["shot-beat-1"],
                start_s=0,
                duration_s=4,
                narration_duration_s=3,
            ),
            TimelineBeat(
                beat_id="beat-2",
                clip_ids=["shot-beat-2"],
                start_s=4,
                duration_s=4,
                narration_duration_s=3,
            ),
        ],
        target_duration_s=8,
        duration_s=8,
        voice_coverage=0.75,
        freeze_duration_s=0,
    )


class RevisionDirector:
    def __init__(self, root: Path, source: Path, tmp_path: Path) -> None:
        self.runtime = CoordinationRuntime(root)
        self.source = source
        self.storyboard = _storyboard()
        self.narration = _narration(tmp_path)
        self.artifacts_dir = tmp_path / "artifacts"
        self.calls: list[str] = []
        self.task_inputs: dict[str, list[str]] = {}
        self.review_calls = 0
        self.render_calls = 0

    def initialize_project(self, memory) -> Path:
        return self.runtime.initialize_project(AgentRole.DIRECTOR, memory)

    def update_project_memory(self, memory) -> Path:
        return self.runtime.update_project_memory(AgentRole.DIRECTOR, memory)

    def _task_input_names(self, task) -> list[str]:
        return [artifact.name for artifact in task.input_artifacts]

    async def _finish(self, stage, task, artifacts_dir: Path) -> TaskResult:
        self.calls.append(stage)
        self.task_inputs[stage] = self._task_input_names(task)
        self.runtime.delegate(AgentRole.DIRECTOR, task)
        output_artifacts: list[ArtifactRef] = []
        status = "completed"
        summary = f"{stage} completed"

        if stage == "screenwriter":
            path = artifacts_dir / "storyboard.json"
            path.write_text(self.storyboard.model_dump_json(indent=2), encoding="utf-8")
            output_artifacts = [ArtifactRef(name="storyboard", path=path)]
        elif stage == "narration":
            path = artifacts_dir / "narration.json"
            path.write_text(self.narration.model_dump_json(indent=2), encoding="utf-8")
            output_artifacts = [ArtifactRef(name="narration-manifest", path=path)]
        elif stage == "grounding":
            path = artifacts_dir / "grounding.json"
            narration_inputs = [
                artifact
                for artifact in task.input_artifacts
                if artifact.name == "narration-manifest"
            ]
            if narration_inputs:
                subset = Storyboard.model_validate_json(
                    next(
                        artifact.path
                        for artifact in task.input_artifacts
                        if artifact.name == "storyboard"
                    ).read_text(encoding="utf-8")
                )
                beat_ids = [beat.id for beat in subset.beats]
                clips = [
                    _clip(
                        beat_id,
                        12.0 if beat_id == "beat-2" else 20.0,
                        (16.0 if beat_id == "beat-2" else 24.0),
                    )
                    for beat_id in beat_ids
                ]
                manifest = GroundingManifest(
                    source_video=self.source,
                    clips=clips,
                    target_duration_s=sum(clip.target_duration_s for clip in clips),
                    source_duration_s=sum(
                        clip.source_range.duration_s for clip in clips
                    ),
                )
            else:
                manifest = _grounding(self.source)
            path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
            output_artifacts = [ArtifactRef(name="grounding-manifest", path=path)]
        elif stage == "editor":
            path = artifacts_dir / "timeline.json"
            path.write_text(
                _timeline(self.source).model_dump_json(indent=2), encoding="utf-8"
            )
            output_artifacts = [ArtifactRef(name="edit-timeline", path=path)]
        elif stage == "render":
            self.render_calls += 1
            path = artifacts_dir / "final.mp4"
            path.write_bytes(f"render-{self.render_calls}".encode())
            output_artifacts = [ArtifactRef(name="rendered-video", path=path)]
        elif stage == "review":
            self.review_calls += 1
            passed = self.review_calls > 1
            report = ReviewReport(
                passed=passed,
                summary=(
                    "Looks good after revision."
                    if passed
                    else "The second beat repeats a flawed shot."
                ),
                issues=(
                    []
                    if passed
                    else [
                        ReviewIssue(
                            timestamp_s=5.0,
                            kind="visual",
                            description="The second beat shows a broken cut.",
                        )
                    ]
                ),
            )
            path = artifacts_dir / "review.json"
            path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
            output_artifacts = [ArtifactRef(name="review", path=path)]
            status = "completed" if passed else "blocked"
            summary = report.summary
        elif stage == "sound":
            path = artifacts_dir / "sound-plan.json"
            path.write_text("{}", encoding="utf-8")
            output_artifacts = [ArtifactRef(name="sound-plan", path=path)]
        elif stage == "footage":
            for name, filename in (
                ("video-index", "index.json"),
                ("scene-search-database", "search.sqlite3"),
                ("story-summary", "story-summary.json"),
            ):
                path = artifacts_dir / filename
                path.write_text("{}", encoding="utf-8")
                output_artifacts.append(ArtifactRef(name=name, path=path))
        result = TaskResult(
            task_id=task.task_id,
            agent=task.assignee,
            status=status,
            summary=summary,
            output_artifacts=output_artifacts,
        )
        self.runtime.submit_result(task.assignee, result)
        return result

    async def run_footage_task(self, task, video_path, artifacts_dir):
        return await self._finish("footage", task, artifacts_dir)

    async def run_screenwriter_task(self, task, **kwargs):
        return await self._finish("screenwriter", task, kwargs["artifacts_dir"])

    async def run_narration_task(self, task, artifacts_dir):
        return await self._finish("narration", task, artifacts_dir)

    async def run_grounding_task(self, task, artifacts_dir):
        return await self._finish("grounding", task, artifacts_dir)

    async def run_sound_task(self, task, artifacts_dir):
        return await self._finish("sound", task, artifacts_dir)

    async def run_editor_task(self, task, artifacts_dir):
        return await self._finish("editor", task, artifacts_dir)

    async def run_render_task(self, task, artifacts_dir):
        return await self._finish("render", task, artifacts_dir)

    async def run_review_task(self, task, artifacts_dir):
        return await self._finish("review", task, artifacts_dir)


def test_narration_issue_routes_revision_to_narration_only(tmp_path: Path) -> None:
    video = tmp_path / "source.mp4"
    video.write_bytes(b"source")
    director = NarrationRevisionDirector(tmp_path / "coordination", video, tmp_path)
    artifacts = tmp_path / "artifacts"
    workflow = DirectorWorkflow(
        director,
        artifacts_dir=artifacts,
        checkpoint_path=tmp_path / "checkpoints.sqlite3",
        max_revisions=1,
    )

    state = asyncio.run(
        workflow.run(
            project_id="narration-revision-test",
            video_path=video,
            brief="Tell the two-beat story",
            target_duration_s=8,
        )
    )

    assert state["review_passed"] is True
    assert state["revision_target"] == "narration"
    assert state["revision_count"] == 1
    assert director.narration_revisions == 1
    assert director.calls.count("screenwriter") == 1
    assert director.calls.count("sound") == 1
    revision_dir = artifacts / "revisions" / "01"
    assert (revision_dir / "narration.json").is_file()
    assert not (revision_dir / "storyboard.json").exists()
    assert (artifacts / "final.mp4").read_bytes() == b"render-2"
    original = artifacts / "revisions" / "00-original"
    assert (original / "review.json").is_file()
    assert (original / "timeline.json").is_file()
    assert (original / "storyboard.json").is_file()
    assert '"passed":false' in (original / "review.json").read_text().replace(" ", "")


class NarrationRevisionDirector(RevisionDirector):
    ISSUE_KIND = "narration"
    ISSUE_SUMMARY = "The voice is cut off."
    ISSUE_DESCRIPTION = "Voice cuts out during beat one."

    def __init__(self, root: Path, source: Path, tmp_path: Path) -> None:
        super().__init__(root, source, tmp_path)
        self.narration_revisions = 0

    async def _finish(self, stage, task, artifacts_dir: Path) -> TaskResult:
        if stage == "review":
            self.calls.append(stage)
            self.review_calls += 1
            self.runtime.delegate(AgentRole.DIRECTOR, task)
            passed = self.review_calls > 1
            report = ReviewReport(
                passed=passed,
                summary=(
                    "Looks good after re-voicing." if passed else self.ISSUE_SUMMARY
                ),
                issues=(
                    []
                    if passed
                    else [
                        ReviewIssue(
                            timestamp_s=1.0,
                            kind=self.ISSUE_KIND,
                            description=self.ISSUE_DESCRIPTION,
                        )
                    ]
                ),
            )
            path = artifacts_dir / "review.json"
            path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
            self.runtime.submit_result(
                task.assignee,
                TaskResult(
                    task_id=task.task_id,
                    agent=task.assignee,
                    status="completed" if passed else "blocked",
                    summary=report.summary,
                    output_artifacts=[ArtifactRef(name="review", path=path)],
                ),
            )
            return self.runtime.read_result(AgentRole.DIRECTOR, task.task_id)
        return await super()._finish(stage, task, artifacts_dir)

    async def run_narration_task(self, task, artifacts_dir):
        if artifacts_dir.name != "artifacts":
            self.narration_revisions += 1
        return await self._finish("narration", task, artifacts_dir)


class TimingRevisionDirector(NarrationRevisionDirector):
    ISSUE_KIND = "timing"
    ISSUE_SUMMARY = "The edit is too fast at beat one."
    ISSUE_DESCRIPTION = "Beat one ends too quickly."


def test_review_failure_revises_flagged_beats_and_promotes_the_result(
    tmp_path: Path,
) -> None:
    video = tmp_path / "source.mp4"
    video.write_bytes(b"source")
    director = RevisionDirector(tmp_path / "coordination", video, tmp_path)
    artifacts = tmp_path / "artifacts"
    workflow = DirectorWorkflow(
        director,
        artifacts_dir=artifacts,
        checkpoint_path=tmp_path / "checkpoints.sqlite3",
        max_revisions=1,
    )

    state = asyncio.run(
        workflow.run(
            project_id="revision-test",
            video_path=video,
            brief="Tell the two-beat story",
            target_duration_s=8,
        )
    )

    assert state["review_passed"] is True
    assert state.get("error") is None
    assert state["revision_count"] == 1
    assert state["revision_beats"] == ["beat-2"]
    assert state["statuses"]["review"] == "completed"
    assert director.calls.count("grounding") == 2
    assert director.calls.count("editor") == 2
    assert director.calls.count("render") == 2
    assert director.calls.count("review") == 2
    assert director.calls.count("screenwriter") == 1
    assert director.calls.count("narration") == 1

    revision_dir = artifacts / "revisions" / "01"
    revised_storyboard = Storyboard.model_validate_json(
        (revision_dir / "storyboard.json").read_text()
    )
    assert [beat.id for beat in revised_storyboard.beats] == ["beat-2"]
    assert "Reviewer feedback" in revised_storyboard.beats[0].visual_intent

    revised = GroundingManifest.model_validate_json(
        (artifacts / "grounding.json").read_text()
    )
    beat2 = next(clip for clip in revised.clips if clip.beat_id == "beat-2")
    beat1 = next(clip for clip in revised.clips if clip.beat_id == "beat-1")
    assert beat2.source_range == TimeRange(start_s=12, end_s=16)
    assert beat1.source_range == TimeRange(start_s=0, end_s=4)
    assert (artifacts / "final.mp4").read_bytes() == b"render-2"
    assert (revision_dir / "final.mp4").read_bytes() == b"render-2"
    assert (artifacts / "revisions" / "00-original" / "final.mp4").read_bytes() == (
        b"render-1"
    )
    assert Path(state["artifacts"]["rendered-video"]) == artifacts / "final.mp4"


def test_zero_revision_budget_stops_after_the_first_failed_review(
    tmp_path: Path,
) -> None:
    video = tmp_path / "source.mp4"
    video.write_bytes(b"source")
    director = RevisionDirector(tmp_path / "coordination", video, tmp_path)
    artifacts = tmp_path / "artifacts"
    workflow = DirectorWorkflow(
        director,
        artifacts_dir=artifacts,
        checkpoint_path=tmp_path / "checkpoints.sqlite3",
        max_revisions=0,
    )

    state = asyncio.run(
        workflow.run(
            project_id="revision-disabled",
            video_path=video,
            brief="Tell the two-beat story",
            target_duration_s=8,
        )
    )

    assert state["review_passed"] is False
    assert state["revision_count"] == 0
    assert director.review_calls == 1
    assert director.calls.count("grounding") == 1
    assert not (artifacts / "revisions").exists()


def test_review_issue_timestamps_map_to_the_covering_beat() -> None:
    timeline = _timeline(Path("source.mp4"))
    report = ReviewReport(
        passed=False,
        summary="Two defects.",
        issues=[
            ReviewIssue(timestamp_s=5.0, description="Beat two is broken."),
            ReviewIssue(timestamp_s=0.5, description="Beat one is broken."),
        ],
    )

    assert DirectorWorkflow._affected_beat_ids(timeline, report) == [
        "beat-1",
        "beat-2",
    ]

    global_report = ReviewReport(
        passed=False,
        summary="A global issue.",
        issues=[ReviewIssue(description="The ending needs another look.")],
    )
    assert DirectorWorkflow._affected_beat_ids(timeline, global_report) == [
        "beat-1",
        "beat-2",
    ]


def test_timing_issue_routes_revision_to_editor_without_regrounding(
    tmp_path: Path,
) -> None:
    video = tmp_path / "source.mp4"
    video.write_bytes(b"source")
    director = TimingRevisionDirector(tmp_path / "coordination", video, tmp_path)
    artifacts = tmp_path / "artifacts"
    workflow = DirectorWorkflow(
        director,
        artifacts_dir=artifacts,
        checkpoint_path=tmp_path / "checkpoints.sqlite3",
        max_revisions=1,
    )

    state = asyncio.run(
        workflow.run(
            project_id="timing-revision-test",
            video_path=video,
            brief="Tell the two-beat story",
            target_duration_s=8,
        )
    )

    assert state["review_passed"] is True
    assert state["revision_target"] == "editor"
    assert director.calls.count("grounding") == 1
    assert director.calls.count("editor") == 2
    assert director.calls.count("render") == 2
    assert director.calls.count("narration") == 1
    revision_dir = artifacts / "revisions" / "01"
    assert (revision_dir / "timeline.json").is_file()
    assert not (revision_dir / "grounding.json").exists()
    assert (artifacts / "final.mp4").read_bytes() == b"render-2"


class MixedRevisionDirector(RevisionDirector):
    def __init__(self, root: Path, source: Path, tmp_path: Path) -> None:
        super().__init__(root, source, tmp_path)
        self._narrations = 0

    async def _finish(self, stage, task, artifacts_dir: Path) -> TaskResult:
        result = await super()._finish(stage, task, artifacts_dir)
        if stage == "review" and self.review_calls == 1:
            pass
        return result


def test_mixed_visual_narration_and_timing_issues_run_one_combined_revision(
    tmp_path: Path,
) -> None:
    video = tmp_path / "source.mp4"
    video.write_bytes(b"source")
    director = RevisionDirector(tmp_path / "coordination", video, tmp_path)
    artifacts = tmp_path / "artifacts"
    workflow = DirectorWorkflow(
        director,
        artifacts_dir=artifacts,
        checkpoint_path=tmp_path / "checkpoints.sqlite3",
        max_revisions=1,
    )
    # Inject a mixed report into the first Review call while retaining the
    # existing fake's successful second review.
    original_finish = director._finish

    async def mixed_finish(stage, task, artifacts_dir: Path) -> TaskResult:
        result = await original_finish(stage, task, artifacts_dir)
        if stage == "review" and director.review_calls == 1:
            report = ReviewReport(
                passed=False,
                summary="Several issues across the edit.",
                issues=[
                    ReviewIssue(
                        timestamp_s=1.0,
                        kind="visual",
                        description="Opening shot should be tighter.",
                    ),
                    ReviewIssue(
                        timestamp_s=1.0,
                        kind="narration",
                        description="The first word is clipped.",
                    ),
                    ReviewIssue(
                        timestamp_s=1.0,
                        kind="timing",
                        description="The pacing lingers on the opening.",
                    ),
                ],
            )
            (artifacts_dir / "review.json").write_text(
                report.model_dump_json(), encoding="utf-8"
            )
        return result

    director._finish = mixed_finish
    state = asyncio.run(
        workflow.run(
            project_id="mixed-revision-test",
            video_path=video,
            brief="Tell the two-beat story",
            target_duration_s=8,
        )
    )

    assert state["review_passed"] is True
    assert state["revision_count"] == 1
    assert state["revision_kinds"] == ["visual", "narration", "timing"]
    assert state["revision_targets"] == ["grounding", "narration", "editor"]
    assert director.calls.count("grounding") == 2
    assert director.calls.count("narration") == 2
    assert director.calls.count("editor") == 2
    assert director.calls.count("render") == 2
    assert director.calls.count("review") == 2
    revision_dir = artifacts / "revisions" / "01"
    assert (revision_dir / "grounding.json").is_file()
    assert (revision_dir / "narration.json").is_file()
    assert (revision_dir / "timeline.json").is_file()
    assert "revision_targets" in (revision_dir / "revision.json").read_text(
        encoding="utf-8"
    )
    assert (artifacts / "final.mp4").read_bytes() == b"render-2"


def test_unchanged_narration_stage_reuses_tts_audio_and_reports_actual_calls(
    tmp_path: Path,
) -> None:
    from directorx.agents.narration import NarrationAgent
    from directorx.coordination import TaskContext
    from directorx.services.reuse_cache import SegmentCache
    from tests.test_narration import FakeTTS

    tts = FakeTTS()
    agent = NarrationAgent(tts, min_voice_coverage=0.0, auto_voice=False)
    cache = SegmentCache(tmp_path / "segments")
    agent.segment_cache = cache
    runtime = CoordinationRuntime(tmp_path / "coordination")
    storyboard = tmp_path / "storyboard.json"
    storyboard.write_text(_storyboard().model_dump_json(), encoding="utf-8")
    for attempt in ("first", "second"):
        task = TaskContext(
            task_id=f"narration-{attempt}",
            assignee=AgentRole.NARRATION,
            objective="Narrate unchanged storyboard",
            input_artifacts=[ArtifactRef(name="storyboard", path=storyboard)],
            expected_output="narration",
            acceptance_criteria=["covered"],
        )
        runtime.delegate(AgentRole.DIRECTOR, task)
        result = asyncio.run(agent.run_task(task, runtime, tmp_path / attempt))
        assert result.status == "completed"
    assert len(tts.calls) == 2
    assert cache.hits == 2 and sorted(cache.reused_beats) == ["beat-1", "beat-2"]
    assert (tmp_path / "first/narration/narration.json").is_file()
    assert (tmp_path / "second/narration/beat-1.wav").read_bytes() == b"fake wav"

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from directorx.coordination import (
    AgentRole,
    ArtifactRef,
    CoordinationRuntime,
    TaskResult,
)
from directorx.workflow import DirectorWorkflow


class FakeDirector:
    def __init__(self, root: Path, blocked_stage: str | None = None) -> None:
        self.runtime = CoordinationRuntime(root)
        self.blocked_stage = blocked_stage
        self.calls: list[str] = []
        self.started: list[str] = []
        self.active = 0
        self.max_active = 0
        self.task_inputs: dict[str, list[str]] = {}

    def initialize_project(self, memory) -> Path:
        return self.runtime.initialize_project(AgentRole.DIRECTOR, memory)

    def update_project_memory(self, memory) -> Path:
        return self.runtime.update_project_memory(AgentRole.DIRECTOR, memory)

    async def _finish(self, stage: str, task, artifacts_dir: Path) -> TaskResult:
        self.calls.append(stage)
        self.task_inputs[stage] = [artifact.name for artifact in task.input_artifacts]
        self.started.append(stage)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.runtime.delegate(AgentRole.DIRECTOR, task)
        if stage in {"narration", "grounding"}:
            await asyncio.sleep(0.02)
        status = "blocked" if stage == self.blocked_stage else "completed"
        outputs: list[ArtifactRef] = []
        if status == "completed":
            names = {
                "footage": ("video-index", "index.json"),
                "screenwriter": ("storyboard", "storyboard.json"),
                "narration": ("narration-manifest", "narration.json"),
                "grounding": ("grounding-manifest", "grounding.json"),
                "sound": ("sound-plan", "sound-plan.json"),
                "editor": ("edit-timeline", "timeline.json"),
                "render": ("rendered-video", "final.mp4"),
                "review": ("review", "review.json"),
            }
            name, filename = names[stage]
            path = artifacts_dir / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(stage, encoding="utf-8")
            outputs = [ArtifactRef(name=name, path=path)]
            if stage == "footage":
                summary = artifacts_dir / "story-summary.json"
                database = artifacts_dir / "search.sqlite3"
                summary.write_text(stage, encoding="utf-8")
                database.write_text(stage, encoding="utf-8")
                outputs.extend(
                    [
                        ArtifactRef(name="story-summary", path=summary),
                        ArtifactRef(name="scene-search-database", path=database),
                    ]
                )
        result = TaskResult(
            task_id=task.task_id,
            agent=task.assignee,
            status=status,
            summary=f"{stage} {status}",
            output_artifacts=outputs,
        )
        self.runtime.submit_result(task.assignee, result)
        self.active -= 1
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


def test_workflow_runs_in_order_and_passes_artifacts(tmp_path: Path) -> None:
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    director = FakeDirector(tmp_path / "coordination")
    workflow = DirectorWorkflow(
        director,
        artifacts_dir=tmp_path / "artifacts",
        checkpoint_path=tmp_path / "checkpoints.sqlite3",
    )

    state = asyncio.run(
        workflow.run(
            project_id="workflow-order",
            video_path=video,
            brief="Make a concise story",
            target_duration_s=4,
        )
    )

    assert set(director.calls) == {
        "footage",
        "screenwriter",
        "narration",
        "grounding",
        "sound",
        "editor",
        "render",
        "review",
    }
    assert director.max_active >= 2
    assert "narration-manifest" not in director.task_inputs["grounding"]
    assert "narration-manifest" in director.task_inputs["sound"]
    assert director.started.index("narration") < director.started.index("sound")
    assert director.started.index("grounding") < director.started.index("render")
    assert "edit-timeline" in director.task_inputs["render"]
    assert state["review_passed"] is True
    assert state["artifacts"]["rendered-video"].endswith("final.mp4")
    assert state["statuses"]["review"] == "completed"
    memory = director.runtime.store.read_project_memory()
    assert "rendered-video" in memory.approved_artifacts


def test_workflow_stops_after_blocked_stage(tmp_path: Path) -> None:
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    director = FakeDirector(tmp_path / "coordination", blocked_stage="grounding")
    workflow = DirectorWorkflow(director, artifacts_dir=tmp_path / "artifacts")

    state = asyncio.run(
        workflow.run(
            project_id="workflow-blocked",
            video_path=video,
            brief="Make a concise story",
        )
    )

    assert set(director.calls) == {
        "footage",
        "screenwriter",
        "narration",
        "grounding",
        "sound",
    }
    assert state["current_stage"] == "media_join"
    assert state["error"] == "grounding blocked"
    assert state["statuses"]["sound"] == "completed"
    assert "render" not in state["statuses"]


def test_workflow_rejects_mismatched_project_memory(tmp_path: Path) -> None:
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    director = FakeDirector(tmp_path / "coordination")
    workflow = DirectorWorkflow(director, artifacts_dir=tmp_path / "artifacts")
    asyncio.run(workflow.run(project_id="first", video_path=video, brief="first brief"))

    with pytest.raises(ValueError, match="belongs to project"):
        asyncio.run(
            workflow.run(project_id="second", video_path=video, brief="second brief")
        )


def test_resume_continues_from_the_blocked_stage_and_skips_finished_work(
    tmp_path: Path,
) -> None:
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    director = FakeDirector(tmp_path / "coordination", blocked_stage="grounding")
    workflow = DirectorWorkflow(
        director,
        artifacts_dir=tmp_path / "artifacts",
        checkpoint_path=tmp_path / "checkpoints.sqlite3",
    )
    first = asyncio.run(
        workflow.run(
            project_id="workflow-resume",
            video_path=video,
            brief="Make a concise story",
            target_duration_s=4,
        )
    )

    assert first["statuses"]["grounding"] == "blocked"
    assert first["error"] == "grounding blocked"

    director.blocked_stage = None
    director.calls.clear()
    resumed = asyncio.run(
        workflow.run(
            project_id="workflow-resume",
            video_path=video,
            brief="Make a concise story",
            target_duration_s=4,
            resume=True,
        )
    )

    assert director.calls == ["grounding", "editor", "render", "review"]
    assert resumed["review_passed"] is True
    assert resumed["statuses"]["grounding"] == "completed"
    assert resumed["statuses"]["review"] == "completed"
    assert resumed.get("error") is None
    assert resumed["run_attempt"] == 2


def test_run_rejects_a_duplicate_project_until_resume_is_requested(
    tmp_path: Path,
) -> None:
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    workflow = DirectorWorkflow(
        FakeDirector(tmp_path / "coordination"),
        artifacts_dir=tmp_path / "artifacts",
        checkpoint_path=tmp_path / "checkpoints.sqlite3",
    )
    asyncio.run(
        workflow.run(
            project_id="workflow-duplicate",
            video_path=video,
            brief="Make a concise story",
        )
    )

    with pytest.raises(ValueError, match="resume=True"):
        asyncio.run(
            workflow.run(
                project_id="workflow-duplicate",
                video_path=video,
                brief="Make a concise story",
            )
        )


def test_resume_rejects_missing_or_finished_checkpoints(tmp_path: Path) -> None:
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    workflow = DirectorWorkflow(
        FakeDirector(tmp_path / "coordination"),
        artifacts_dir=tmp_path / "artifacts",
        checkpoint_path=tmp_path / "checkpoints.sqlite3",
    )

    with pytest.raises(ValueError, match="No checkpoint found"):
        asyncio.run(
            workflow.run(
                project_id="workflow-no-checkpoint",
                video_path=video,
                brief="Make a concise story",
                resume=True,
            )
        )

    asyncio.run(
        workflow.run(
            project_id="workflow-no-checkpoint",
            video_path=video,
            brief="Make a concise story",
        )
    )
    with pytest.raises(ValueError, match="already completed"):
        asyncio.run(
            workflow.run(
                project_id="workflow-no-checkpoint",
                video_path=video,
                brief="Make a concise story",
                resume=True,
            )
        )


def test_resume_requires_the_original_target_duration(tmp_path: Path) -> None:
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    director = FakeDirector(tmp_path / "coordination", blocked_stage="grounding")
    workflow = DirectorWorkflow(
        director,
        artifacts_dir=tmp_path / "artifacts",
        checkpoint_path=tmp_path / "checkpoints.sqlite3",
    )
    asyncio.run(
        workflow.run(
            project_id="workflow-resume-args",
            video_path=video,
            brief="Make a concise story",
            target_duration_s=4,
        )
    )

    with pytest.raises(ValueError, match="target duration"):
        asyncio.run(
            workflow.run(
                project_id="workflow-resume-args",
                video_path=video,
                brief="Make a concise story",
                target_duration_s=5,
                resume=True,
            )
        )


@pytest.mark.parametrize(
    "blocked_stage",
    ["footage", "screenwriter", "narration", "sound", "editor", "render"],
)
def test_resume_recovers_after_a_blocked_stage_with_parallel_branches(
    tmp_path: Path, blocked_stage: str
) -> None:
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    director = FakeDirector(tmp_path / "coordination", blocked_stage=blocked_stage)
    workflow = DirectorWorkflow(
        director,
        artifacts_dir=tmp_path / "artifacts",
        checkpoint_path=tmp_path / "checkpoints.sqlite3",
    )
    first = asyncio.run(
        workflow.run(
            project_id=f"resume-{blocked_stage}",
            video_path=video,
            brief="Make a concise story",
            target_duration_s=4,
        )
    )
    assert first["statuses"][blocked_stage] == "blocked"

    director.blocked_stage = None
    director.calls.clear()
    resumed = asyncio.run(
        workflow.run(
            project_id=f"resume-{blocked_stage}",
            video_path=video,
            brief="Make a concise story",
            target_duration_s=4,
            resume=True,
        )
    )

    assert blocked_stage in director.calls
    assert resumed["statuses"]["review"] == "completed"
    assert resumed["review_passed"] is True
    assert resumed.get("error") is None


def test_resume_restores_original_inputs_when_only_project_id_and_resume_are_given(
    tmp_path: Path,
) -> None:
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    director = FakeDirector(tmp_path / "coordination", blocked_stage="grounding")
    workflow = DirectorWorkflow(
        director,
        artifacts_dir=tmp_path / "artifacts",
        checkpoint_path=tmp_path / "checkpoints.sqlite3",
    )
    asyncio.run(
        workflow.run(
            project_id="resume-restore",
            video_path=video,
            brief="Make a concise story",
            constraints=["No spoilers"],
            target_duration_s=4,
        )
    )

    director.blocked_stage = None
    director.calls.clear()
    resumed = asyncio.run(workflow.run(project_id="resume-restore", resume=True))

    assert resumed["statuses"]["grounding"] == "completed"
    assert resumed["statuses"]["review"] == "completed"
    assert resumed["brief"] == "Make a concise story"
    assert resumed["constraints"] == ["No spoilers"]
    assert resumed["target_duration_s"] == 4.0
    assert director.calls == ["grounding", "editor", "render", "review"]


def test_run_accepts_several_source_videos_and_passes_all_to_footage(
    tmp_path: Path,
) -> None:
    first = tmp_path / "a.mp4"
    second = tmp_path / "b.mp4"
    first.write_bytes(b"a")
    second.write_bytes(b"b")
    seen: list[list[Path]] = []
    director = FakeDirector(tmp_path / "coordination")

    async def record_footage(task, video_path, artifacts_dir):
        seen.append(list(video_path))
        return await director._finish("footage", task, artifacts_dir)

    director.run_footage_task = record_footage  # type: ignore[method-assign]
    workflow = DirectorWorkflow(
        director,
        artifacts_dir=tmp_path / "artifacts",
        checkpoint_path=tmp_path / "checkpoints.sqlite3",
    )

    state = asyncio.run(
        workflow.run(
            project_id="multi-videos",
            video_path=[first, second],
            brief="Combine both",
            target_duration_s=4,
        )
    )

    assert state["statuses"]["review"] == "completed"
    assert seen == [[first.resolve(), second.resolve()]]


def test_workflow_sound_task_receives_music_track_override(tmp_path: Path) -> None:
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    director = FakeDirector(tmp_path / "coordination")
    workflow = DirectorWorkflow(
        director,
        artifacts_dir=tmp_path / "artifacts",
        checkpoint_path=tmp_path / "checkpoints.sqlite3",
    )

    state = asyncio.run(
        workflow.run(
            project_id="music-override",
            video_path=video,
            brief="Choose a track manually",
            music_track="Night Theme",
        )
    )

    assert state["statuses"]["sound"] == "completed"
    assert state["music_track"] == "Night Theme"
    task_path = tmp_path / "coordination" / "tasks" / "music-override-sound.json"
    task = json.loads(task_path.read_text(encoding="utf-8"))
    assert "music_track=Night Theme" in task["constraints"]
    assert "music_track=Night Theme" not in director.task_inputs["render"]


def test_workflow_resume_restores_music_track_and_rejects_changes(
    tmp_path: Path,
) -> None:
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    director = FakeDirector(tmp_path / "coordination", blocked_stage="render")
    workflow = DirectorWorkflow(
        director,
        artifacts_dir=tmp_path / "artifacts",
        checkpoint_path=tmp_path / "checkpoints.sqlite3",
    )
    first = asyncio.run(
        workflow.run(
            project_id="music-resume",
            video_path=video,
            brief="Choose a track manually",
            music_track="Dawn",
        )
    )
    assert first["statuses"]["render"] == "blocked"
    director.blocked_stage = None

    resumed = asyncio.run(
        workflow.run(
            project_id="music-resume",
            resume=True,
        )
    )
    assert resumed["statuses"]["render"] == "completed"
    assert resumed["music_track"] == "Dawn"
    resumed_task = json.loads(
        (
            tmp_path / "coordination" / "tasks" / "music-resume-render-attempt-2.json"
        ).read_text(encoding="utf-8")
    )
    assert "music_track=Dawn" not in resumed_task["constraints"]


def test_workflow_resume_rejects_changed_music_track_before_completion(
    tmp_path: Path,
) -> None:
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    director = FakeDirector(tmp_path / "coordination", blocked_stage="render")
    workflow = DirectorWorkflow(
        director,
        artifacts_dir=tmp_path / "artifacts",
        checkpoint_path=tmp_path / "checkpoints.sqlite3",
    )
    asyncio.run(
        workflow.run(
            project_id="music-resume-change",
            video_path=video,
            brief="Choose a track manually",
            music_track="Dawn",
        )
    )

    with pytest.raises(ValueError, match="music track selection"):
        asyncio.run(
            workflow.run(
                project_id="music-resume-change",
                music_track="Different",
                resume=True,
            )
        )


def test_pinned_source_policy_is_recorded_and_passed_only_to_grounding(
    tmp_path: Path,
) -> None:
    video = tmp_path / "allowed.mp4"
    alternate = tmp_path / "alternate.mp4"
    video.write_bytes(b"video")
    alternate.write_bytes(b"video")
    director = FakeDirector(tmp_path / "coordination")
    workflow = DirectorWorkflow(
        director,
        artifacts_dir=tmp_path / "artifacts",
        checkpoint_path=tmp_path / "checkpoints.sqlite3",
    )
    state = asyncio.run(
        workflow.run(
            project_id="pinned",
            video_path=[video],
            brief="Stay in the allowed clip",
            allowed_source_videos=[video, alternate],
        )
    )
    assert state["review_passed"]
    assert state["allowed_source_videos"] == [
        str(video.resolve()),
        str(alternate.resolve()),
    ]
    assert "source-policy" in director.task_inputs["grounding"]
    assert "source-policy" not in director.task_inputs["footage"]
    policy = json.loads(
        (tmp_path / "artifacts" / "source-policy.json").read_text(encoding="utf-8")
    )
    assert policy["allowed_source_videos"] == state["allowed_source_videos"]
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"video")
    separate = DirectorWorkflow(
        FakeDirector(tmp_path / "coordination-outside"),
        artifacts_dir=tmp_path / "other-artifacts",
        checkpoint_path=tmp_path / "other-checkpoint.sqlite3",
    )
    with pytest.raises(
        ValueError, match="Pinned source videos must include every run source"
    ):
        asyncio.run(
            separate.run(
                project_id="other-pinned",
                video_path=[outside],
                brief="Not in policy",
                allowed_source_videos=[video],
            )
        )


def test_resume_preserves_pinned_sources_and_rejects_changed_policy(
    tmp_path: Path,
) -> None:
    source, alternate, outsider = (
        tmp_path / name for name in ("source.mp4", "alternate.mp4", "outsider.mp4")
    )
    for path in (source, alternate, outsider):
        path.write_bytes(b"video")
    director = FakeDirector(tmp_path / "coordination", blocked_stage="grounding")
    workflow = DirectorWorkflow(
        director,
        artifacts_dir=tmp_path / "artifacts",
        checkpoint_path=tmp_path / "checkpoint.sqlite3",
    )
    first = asyncio.run(
        workflow.run(
            project_id="pin-resume",
            video_path=source,
            brief="Keep the pair",
            allowed_source_videos=[source, alternate],
        )
    )
    assert first["statuses"]["grounding"] == "blocked"
    director.blocked_stage = None
    resumed = asyncio.run(workflow.run(project_id="pin-resume", resume=True))
    assert resumed["review_passed"]
    assert resumed["allowed_source_videos"] == first["allowed_source_videos"]
    assert "source-policy" in director.task_inputs["grounding"]
    director.blocked_stage = "grounding"
    alternate_check = DirectorWorkflow(
        FakeDirector(tmp_path / "coordination-alt", blocked_stage="grounding"),
        artifacts_dir=tmp_path / "check-alt",
        checkpoint_path=tmp_path / "checkpoints-alt.sqlite3",
    )
    pending = asyncio.run(
        alternate_check.run(
            project_id="pin-check",
            video_path=source,
            brief="Keep the pair",
            allowed_source_videos=[source, alternate],
        )
    )
    assert pending["statuses"]["grounding"] == "blocked"
    with pytest.raises(ValueError, match="original allowed source videos"):
        asyncio.run(
            alternate_check.run(
                project_id="pin-check",
                resume=True,
                allowed_source_videos=[source, alternate, outsider],
            )
        )


def test_clip_ranges_are_recorded_and_restored_on_resume(tmp_path: Path) -> None:
    video = tmp_path / "full.mp4"
    video.write_bytes(b"full movie")
    ranges = [{"path": str(video), "start_s": 4.0, "end_s": 8.0}]
    director = FakeDirector(tmp_path / "coordination", blocked_stage="grounding")
    workflow = DirectorWorkflow(
        director,
        artifacts_dir=tmp_path / "artifacts",
        checkpoint_path=tmp_path / "checkpoint.sqlite3",
    )
    state = asyncio.run(
        workflow.run(
            project_id="ranged",
            video_path=[video],
            brief="Only selected window",
            allowed_source_videos=[video],
            allowed_source_ranges=ranges,
        )
    )
    assert state["statuses"]["grounding"] == "blocked"
    assert state["allowed_source_ranges"] == ranges
    policy = json.loads((tmp_path / "artifacts" / "source-policy.json").read_text())
    assert policy["allowed_source_ranges"] == ranges
    director.blocked_stage = None
    resumed = asyncio.run(workflow.run(project_id="ranged", resume=True))
    assert resumed["review_passed"] and resumed["allowed_source_ranges"] == ranges
    # Once the project has completed, re-running it is refused rather than
    # silently overwriting the original plan, including with new clip ranges.
    with pytest.raises(ValueError, match="already completed"):
        asyncio.run(
            workflow.run(
                project_id="ranged",
                resume=True,
                allowed_source_videos=[video],
                allowed_source_ranges=[
                    {"path": str(video), "start_s": 5.0, "end_s": 8.0}
                ],
            )
        )
    with pytest.raises(ValueError, match="allowed source video"):
        asyncio.run(
            workflow.run(
                project_id="unpinned",
                video_path=video,
                brief="Bad",
                allowed_source_ranges=ranges,
            )
        )


def test_policy_scopes_grounding_scenes_to_clip_window() -> None:
    import tempfile

    from directorx.agents.grounding import GroundingAgent
    from directorx.coordination import AgentRole, ArtifactRef, TaskContext
    from directorx.core.models import (
        Scene,
        StoryAct,
        StoryBeat,
        Storyboard,
        StorySequence,
        StorySummary,
        TimeRange,
        VideoIndex,
    )

    index = VideoIndex(
        video_path=Path("/movie.mp4"),
        duration_s=20,
        scenes=[
            Scene(
                id="a",
                source_range=TimeRange(start_s=0, end_s=10),
                caption="a",
                short_summary="a",
            ),
            Scene(
                id="b",
                source_range=TimeRange(start_s=10, end_s=20),
                caption="b",
                short_summary="b",
            ),
        ],
    )
    summary = StorySummary(
        title="Film",
        short_summary="Two parts",
        sequences=[
            StorySequence(
                id="one", title="All", short_summary="all", scene_ids=["a", "b"]
            )
        ],
        acts=[
            StoryAct(id="act", title="Act", short_summary="act", sequence_ids=["one"])
        ],
    )
    storyboard = Storyboard(
        title="Cut",
        logline="A short shot",
        narrative_angle="Observe",
        target_duration_s=2,
        beats=[
            StoryBeat(
                id="beat",
                purpose="Show the watch",
                story_content="A watch on the table",
                target_duration_s=2,
                narration="One",
                visual_intent="A watch",
                mood="quiet",
                source_sequence_ids=["one"],
                evidence_scene_ids=["a"],
            )
        ],
    )
    paths = {}
    for key, name, content in [
        ("index", "index.json", index.model_dump_json()),
        ("search", "search.sqlite3", "x"),
        ("summary", "story-summary.json", summary.model_dump_json()),
        ("storyboard", "storyboard.json", storyboard.model_dump_json()),
        (
            "policy",
            "policy.json",
            json.dumps(
                {
                    "allowed_source_videos": ["/movie.mp4"],
                    "allowed_source_ranges": [
                        {"path": "/movie.mp4", "start_s": 4, "end_s": 7}
                    ],
                }
            ),
        ),
    ]:
        path = Path(tempfile.mkdtemp()) / name
        path.write_text(content)
        paths[key] = path
    try:
        task = TaskContext(
            task_id="ground",
            assignee=AgentRole.GROUNDING,
            objective="Ground",
            input_artifacts=[
                ArtifactRef(name="video-index", path=paths["index"]),
                ArtifactRef(name="scene-search-database", path=paths["search"]),
                ArtifactRef(name="story-summary", path=paths["summary"]),
                ArtifactRef(name="storyboard", path=paths["storyboard"]),
                ArtifactRef(name="source-policy", path=paths["policy"]),
            ],
            expected_output="clips",
            acceptance_criteria=["scope"],
        )
        loaded, checked, _, _ = GroundingAgent._load_artifacts(task)
        assert [
            (s.id, s.source_range.start_s, s.source_range.end_s) for s in loaded.scenes
        ] == [("a", 4, 7)]
        assert checked.sequences[0].scene_ids == ["a"]
        assert (
            GroundingAgent(model=None, retriever=None, frame_extractor=None) is not None
        )
    finally:
        for path in paths.values():
            path.unlink()

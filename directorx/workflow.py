from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from directorx.agents import DirectorAgent
from directorx.coordination import (
    AgentRole,
    ArtifactRef,
    ProjectMemory,
    TaskContext,
    TaskResult,
)
from directorx.core.models import (
    EditTimeline,
    GroundingManifest,
    NarrationManifest,
    ReviewReport,
    Storyboard,
)


def _merge_dicts(
    left: dict[str, object] | None, right: dict[str, object] | None
) -> dict[str, object]:
    """Merge independent branch updates without losing sibling results."""
    return {**(left or {}), **(right or {})}


def _last_value(left, right):
    """Allow informational scalar fields to be updated by parallel nodes."""
    return right


def _merge_error(left: str | None, right: str | None) -> str | None:
    """Keep a blocked branch visible when a sibling branch completes."""
    return right if right is not None else left


class WorkflowState(TypedDict, total=False):
    """Small, serializable state shared by the Director graph."""

    project_id: str
    video_path: str
    brief: str
    constraints: list[str]
    target_duration_s: float
    music_index_path: str | None
    artifacts: Annotated[dict[str, str], _merge_dicts]
    statuses: Annotated[dict[str, str], _merge_dicts]
    task_results: Annotated[dict[str, dict], _merge_dicts]
    current_stage: Annotated[str, _last_value]
    error: Annotated[str | None, _merge_error]
    review_passed: bool
    run_attempt: int
    revision_count: int
    revision_dir: str | None
    revision_beats: list[str]


_STAGE_ARTIFACTS: dict[str, tuple[str, ...]] = {
    "footage": ("video-index", "scene-search-database", "story-summary"),
    "screenwriter": ("storyboard",),
    "narration": ("narration-manifest",),
    "grounding": ("grounding-manifest",),
    "sound": ("sound-plan",),
    "editor": ("edit-timeline",),
    "render": ("rendered-video",),
    "review": ("review",),
}


class DirectorWorkflow:
    """LangGraph supervisor for the end-to-end DirectorX editing workflow."""

    def __init__(
        self,
        director: DirectorAgent,
        *,
        artifacts_dir: Path,
        checkpoint_path: Path | None = None,
        max_revisions: int = 1,
    ) -> None:
        if max_revisions < 0:
            raise ValueError("max_revisions must be non-negative")
        self.director = director
        self.artifacts_dir = artifacts_dir
        self.checkpoint_path = checkpoint_path
        self.max_revisions = max_revisions

    def build_graph(self, checkpointer=None):
        builder = StateGraph(WorkflowState)
        builder.add_node("footage", self._footage)
        builder.add_node("screenwriter", self._screenwriter)
        builder.add_node("narration_gate", self._narration_gate)
        builder.add_node("grounding_gate", self._grounding_gate)
        builder.add_node("narration", self._narration)
        builder.add_node("grounding", self._grounding)
        builder.add_node("sound_gate", self._sound_gate)
        builder.add_node("sound", self._sound)
        builder.add_node("media_join", self._media_join)
        builder.add_node("editor", self._editor)
        builder.add_node("render", self._render)
        builder.add_node("review", self._review)
        builder.add_node("revision", self._revise)

        builder.add_edge(START, "footage")
        builder.add_conditional_edges(
            "footage",
            lambda state: self._next_stage(state, "footage"),
            {"continue": "screenwriter", "stop": END},
        )
        builder.add_edge("screenwriter", "narration_gate")
        builder.add_edge("screenwriter", "grounding_gate")
        builder.add_conditional_edges(
            "narration_gate",
            lambda state: self._stage_gate_route(state, "screenwriter"),
            {"continue": "narration", "stop": END},
        )
        builder.add_conditional_edges(
            "grounding_gate",
            lambda state: self._stage_gate_route(state, "screenwriter"),
            {"continue": "grounding", "stop": END},
        )
        builder.add_edge("narration", "sound_gate")
        builder.add_conditional_edges(
            "sound_gate",
            lambda state: self._stage_gate_route(state, "narration"),
            {"continue": "sound", "stop": "media_join"},
        )
        builder.add_edge("grounding", "media_join")
        builder.add_edge("sound", "media_join")
        builder.add_conditional_edges(
            "media_join",
            self._media_join_route,
            {"continue": "editor", "stop": END},
        )
        builder.add_conditional_edges(
            "editor",
            lambda state: self._next_stage(state, "editor"),
            {"continue": "render", "stop": END},
        )
        builder.add_conditional_edges(
            "render",
            lambda state: self._next_stage(state, "render"),
            {"continue": "review", "stop": END},
        )
        builder.add_conditional_edges(
            "review",
            self._review_route,
            {"revise": "revision", "stop": END},
        )
        builder.add_edge("revision", "grounding")
        return builder.compile(checkpointer=checkpointer)

    async def run(
        self,
        *,
        project_id: str,
        video_path: Path,
        brief: str,
        constraints: list[str] | None = None,
        target_duration_s: float = 60.0,
        music_index_path: Path | None = None,
        resume: bool = False,
    ) -> WorkflowState:
        if (
            not project_id.strip()
            or project_id in {".", ".."}
            or Path(project_id).name != project_id
        ):
            raise ValueError("project_id must be a non-empty directory-safe identifier")
        if not brief.strip():
            raise ValueError("brief cannot be empty")
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        if target_duration_s <= 0:
            raise ValueError("target_duration_s must be positive")

        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_project_memory(
            project_id,
            brief,
            constraints or [],
        )
        initial: WorkflowState = {
            "project_id": project_id,
            "video_path": str(video_path.resolve()),
            "brief": brief,
            "constraints": constraints or [],
            "target_duration_s": target_duration_s,
            "music_index_path": (
                str(music_index_path.resolve())
                if music_index_path is not None
                else None
            ),
            "artifacts": {"source-video": str(video_path.resolve())},
            "statuses": {},
            "task_results": {},
            "current_stage": "",
            "error": None,
            "review_passed": False,
            "run_attempt": 1,
            "revision_count": 0,
            "revision_dir": None,
            "revision_beats": [],
        }
        config = {"configurable": {"thread_id": project_id}}
        if self.checkpoint_path is None:
            if resume:
                raise ValueError("Resume requires a checkpoint path")
            state = await self.build_graph().ainvoke(initial, config=config)
            return self._normalize_state(state)
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        async with AsyncSqliteSaver.from_conn_string(
            str(self.checkpoint_path)
        ) as saver:
            await saver.setup()
            graph = self.build_graph(saver)
            previous = await graph.aget_state(config)
            previous_values = previous.values if previous is not None else {}
            if resume:
                if not previous_values:
                    raise ValueError(
                        f"No checkpoint found for project {project_id!r}; "
                        "run the project before resuming it"
                    )
                if self._all_stages_completed(previous_values):
                    raise ValueError(
                        f"Project {project_id!r} already completed; "
                        "start a new project id instead of resuming"
                    )
                if previous_values.get("video_path") != initial["video_path"]:
                    raise ValueError("Resume requires the original source video")
                if previous_values.get("brief") != brief:
                    raise ValueError("Resume requires the original brief")
                if list(previous_values.get("constraints", [])) != (constraints or []):
                    raise ValueError("Resume requires the original constraints")
                if float(previous_values.get("target_duration_s", 0.0)) != (
                    target_duration_s
                ):
                    raise ValueError("Resume requires the original target duration")
                initial["statuses"] = dict(previous_values.get("statuses", {}))
                initial["artifacts"] = dict(
                    previous_values.get("artifacts", initial["artifacts"])
                )
                initial["task_results"] = dict(previous_values.get("task_results", {}))
                initial["review_passed"] = bool(
                    previous_values.get("review_passed", False)
                )
                initial["run_attempt"] = int(previous_values.get("run_attempt", 1)) + 1
                initial["revision_count"] = int(
                    previous_values.get("revision_count", 0)
                )
                initial["revision_dir"] = previous_values.get("revision_dir")
                initial["revision_beats"] = list(
                    previous_values.get("revision_beats", [])
                )
                # Passing "" clears the previous blocked message via the merge
                # reducer; a newly blocked stage will replace it with its own.
                initial["error"] = ""
                state = await graph.ainvoke(initial, config=config)
                return self._normalize_state(state)
            if previous_values:
                raise ValueError(
                    f"Checkpoint already exists for project {project_id!r}; "
                    "pass resume=True (--resume) to continue it"
                )
            state = await graph.ainvoke(initial, config=config)
            return self._normalize_state(state)

    @staticmethod
    def _normalize_state(state: WorkflowState) -> WorkflowState:
        if state.get("error") == "":
            state["error"] = None
        return state

    async def _footage(self, state: WorkflowState) -> WorkflowState:
        if self._stage_completed(state, "footage"):
            return {}
        task = self._task(
            state,
            "footage",
            AgentRole.FOOTAGE_ANALYST,
            "Index the source video and build a citation-backed story hierarchy.",
            [self._ref(state, "source-video")],
            "A searchable video index and story summary.",
        )
        result = await self.director.run_footage_task(
            task,
            Path(state["video_path"]),
            self.artifacts_dir,
        )
        return self._record(state, "footage", result)

    async def _screenwriter(self, state: WorkflowState) -> WorkflowState:
        if self._stage_completed(state, "screenwriter"):
            return {}
        task = self._task(
            state,
            "screenwriter",
            AgentRole.SCREENWRITER,
            state["brief"],
            [
                self._ref(state, "video-index"),
                self._ref(state, "story-summary"),
            ],
            "A validated storyboard with beat-level narration.",
        )
        result = await self.director.run_screenwriter_task(
            task,
            target_duration_s=state["target_duration_s"],
            artifacts_dir=self.artifacts_dir,
        )
        return self._record(state, "screenwriter", result)

    async def _narration(self, state: WorkflowState) -> WorkflowState:
        if self._stage_completed(state, "narration"):
            return {}
        task = self._task(
            state,
            "narration",
            AgentRole.NARRATION,
            "Synthesize one narration audio segment for every storyboard beat.",
            [self._ref(state, "storyboard")],
            "A narration manifest and audio files.",
        )
        result = await self.director.run_narration_task(task, self.artifacts_dir)
        return self._record(state, "narration", result)

    async def _grounding(self, state: WorkflowState) -> WorkflowState:
        if self._stage_completed(state, "grounding"):
            return {}
        revision_dir = state.get("revision_dir")
        if revision_dir is not None:
            revision_path = Path(revision_dir)
            task = self._task(
                state,
                "grounding",
                AgentRole.GROUNDING,
                (
                    "Re-ground only the beats flagged by review, using the "
                    "reviewer feedback in their revised visual intent."
                ),
                [
                    self._ref(state, "video-index"),
                    self._ref(state, "scene-search-database"),
                    self._ref(state, "story-summary"),
                    ArtifactRef(
                        name="storyboard", path=revision_path / "storyboard.json"
                    ),
                    ArtifactRef(
                        name="narration-manifest",
                        path=revision_path / "narration.json",
                    ),
                ],
                "A merged grounding manifest with replacement clips for flagged beats.",
            )
            note = (
                f"Review-driven revision {state.get('revision_count', 1)} focused "
                "on beats: " + ", ".join(state.get("revision_beats", []))
            )
            task = task.model_copy(update={"constraints": [*task.constraints, note]})
            result = await self.director.run_grounding_task(task, revision_path)
            result = self._merge_revision_grounding(state, result, revision_path)
            return self._record(state, "grounding", result)
        task = self._task(
            state,
            "grounding",
            AgentRole.GROUNDING,
            "Ground every storyboard beat to an exact source-video interval.",
            [
                self._ref(state, "video-index"),
                self._ref(state, "scene-search-database"),
                self._ref(state, "story-summary"),
                self._ref(state, "storyboard"),
            ],
            "A grounding manifest with visually verified source clips.",
        )
        result = await self.director.run_grounding_task(task, self.artifacts_dir)
        return self._record(state, "grounding", result)

    def _merge_revision_grounding(
        self, state: WorkflowState, result: TaskResult, revision_dir: Path
    ) -> TaskResult:
        if result.status != "completed":
            return result
        try:
            old = GroundingManifest.model_validate_json(
                Path(state["artifacts"]["grounding-manifest"]).read_text(
                    encoding="utf-8"
                )
            )
            patch_path = revision_dir / "grounding.json"
            patch = GroundingManifest.model_validate_json(
                patch_path.read_text(encoding="utf-8")
            )
            affected = set(state.get("revision_beats", []))
            if {clip.beat_id for clip in patch.clips} != affected:
                raise ValueError(
                    "revised grounding must cover exactly the affected beats"
                )
            expected = {clip.beat_id for clip in old.clips}
            clips = [clip for clip in old.clips if clip.beat_id not in affected]
            clips.extend(patch.clips)
            clips.sort(key=lambda clip: (clip.source_range.start_s, clip.shot_id))
            if {clip.beat_id for clip in clips} != expected:
                raise ValueError(
                    "revised grounding must still cover every storyboard beat"
                )
            merged = GroundingManifest(
                source_video=old.source_video,
                clips=clips,
                target_duration_s=sum(clip.target_duration_s for clip in clips),
                source_duration_s=sum(clip.source_range.duration_s for clip in clips),
            )
            patch_path.write_text(
                merged.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
        except Exception as exc:
            return TaskResult(
                task_id=result.task_id,
                agent=result.agent,
                status="blocked",
                summary=f"Grounding revision merge blocked: {exc}",
            )
        return result

    async def _sound(self, state: WorkflowState) -> WorkflowState:
        if self._stage_completed(state, "sound"):
            return {}
        inputs = [
            self._ref(state, "storyboard"),
            self._ref(state, "narration-manifest"),
        ]
        if state.get("music_index_path") is not None:
            inputs.append(
                ArtifactRef(name="music-index", path=Path(state["music_index_path"]))
            )
        task = self._task(
            state,
            "sound",
            AgentRole.SOUND,
            "Select one background music track for the complete edit.",
            inputs,
            "A validated sound plan.",
        )
        result = await self.director.run_sound_task(task, self.artifacts_dir)
        return self._record(state, "sound", result)

    async def _render(self, state: WorkflowState) -> WorkflowState:
        if self._stage_completed(state, "render"):
            return {}
        task = self._task(
            state,
            "render",
            AgentRole.RENDER,
            "Render a playable MP4 from grounded clips, narration, and sound.",
            [
                self._ref(state, "edit-timeline"),
                self._ref(state, "narration-manifest"),
                self._ref(state, "sound-plan"),
            ],
            "A playable final.mp4 video.",
        )
        result = await self.director.run_render_task(
            task, self._stage_destination(state)
        )
        return self._record(state, "render", result)

    async def _editor(self, state: WorkflowState) -> WorkflowState:
        if self._stage_completed(state, "editor"):
            return {}
        task = self._task(
            state,
            "editor",
            AgentRole.EDITOR,
            (
                "Build the final edit timeline from narrative beats, measured "
                "narration, verified clips, and the selected sound plan."
            ),
            [
                self._ref(state, "storyboard"),
                self._ref(state, "grounding-manifest"),
                self._ref(state, "narration-manifest"),
                self._ref(state, "sound-plan"),
            ],
            "A duration-safe timeline with bounded freeze and voice coverage.",
        )
        result = await self.director.run_editor_task(
            task, self._stage_destination(state)
        )
        return self._record(state, "editor", result)

    async def _review(self, state: WorkflowState) -> WorkflowState:
        if self._stage_completed(state, "review"):
            return {}
        destination = self._stage_destination(state)
        self._archive_review_for_retry(destination, state)
        task = self._task(
            state,
            "review",
            AgentRole.REVIEW,
            "Review the rendered video for obvious visual defects.",
            [
                self._ref(state, "rendered-video"),
                self._ref(state, "storyboard"),
                self._ref(state, "narration-manifest"),
                self._ref(state, "edit-timeline"),
            ],
            "A validated visual and narrative review report.",
        )
        result = await self.director.run_review_task(task, destination)
        update = self._record(state, "review", result)
        update["review_passed"] = result.status == "completed"
        if result.status == "completed":
            if (
                int(state.get("revision_count", 0)) > 0
                and state.get("revision_dir") is not None
            ):
                update["artifacts"].update(
                    self._promote_revision(Path(state["revision_dir"]))
                )
            memory = self.director.runtime.store.read_project_memory()
            approved = {
                name: ArtifactRef(name=name, path=Path(path))
                for name, path in update["artifacts"].items()
            }
            self.director.update_project_memory(
                ProjectMemory(
                    project_id=memory.project_id,
                    brief=memory.brief,
                    constraints=memory.constraints,
                    approved_artifacts=approved,
                )
            )
        return update

    def _archive_review_for_retry(
        self, destination: Path, state: WorkflowState
    ) -> None:
        review_path = destination / "review.json"
        if not review_path.exists():
            return
        archive_dir = self.artifacts_dir / "revisions" / "recovery"
        archive_dir.mkdir(parents=True, exist_ok=True)
        target = archive_dir / f"review-attempt-{state.get('run_attempt', 1)}.json"
        review_path.replace(target)

    def _promote_revision(self, revision_dir: Path) -> dict[str, str]:
        promoted: dict[str, str] = {}
        for name, filename in (
            ("grounding-manifest", "grounding.json"),
            ("edit-timeline", "timeline.json"),
            ("rendered-video", "final.mp4"),
            ("subtitles", "subtitles.srt"),
            ("review", "review.json"),
        ):
            source = revision_dir / filename
            if source.is_file():
                target = self.artifacts_dir / filename
                shutil.copy2(source, target)
                promoted[name] = str(target)
        return promoted

    @staticmethod
    async def _media_join(state: WorkflowState) -> WorkflowState:
        return {"current_stage": "media_join"}

    @staticmethod
    def _media_join_route(state: WorkflowState) -> str:
        return (
            "continue"
            if state.get("statuses", {}).get("grounding") == "completed"
            and state.get("statuses", {}).get("sound") == "completed"
            else "stop"
        )

    def _ensure_project_memory(
        self, project_id: str, brief: str, constraints: list[str]
    ) -> None:
        path = self.director.runtime.store.root / "project-memory.json"
        memory = ProjectMemory(
            project_id=project_id,
            brief=brief,
            constraints=constraints,
        )
        if not path.exists():
            self.director.initialize_project(memory)
            return
        existing = self.director.runtime.store.read_project_memory()
        if existing.project_id != project_id:
            raise ValueError(
                "Coordination directory belongs to project "
                f"{existing.project_id!r}; choose a distinct coordination directory"
            )
        if existing.brief != brief or existing.constraints != constraints:
            raise ValueError(
                "Project memory already exists with a different brief or constraints"
            )

    @staticmethod
    def _next_stage(state: WorkflowState, stage: str) -> str:
        return (
            "continue"
            if state.get("statuses", {}).get(stage) == "completed"
            else "stop"
        )

    @staticmethod
    def _stage_gate_route(state: WorkflowState, stage: str) -> str:
        return (
            "continue"
            if state.get("statuses", {}).get(stage) == "completed"
            else "stop"
        )

    @staticmethod
    async def _narration_gate(state: WorkflowState) -> WorkflowState:
        return {"current_stage": "narration_gate"}

    @staticmethod
    async def _grounding_gate(state: WorkflowState) -> WorkflowState:
        return {"current_stage": "grounding_gate"}

    @staticmethod
    async def _sound_gate(state: WorkflowState) -> WorkflowState:
        return {"current_stage": "sound_gate"}

    def _review_route(self, state: WorkflowState) -> str:
        if state.get("review_passed"):
            return "stop"
        if state.get("statuses", {}).get("review") != "blocked":
            return "stop"
        if int(state.get("revision_count", 0)) >= self.max_revisions:
            return "stop"
        review_path = state.get("artifacts", {}).get("review")
        if review_path is None or not Path(review_path).is_file():
            return "stop"
        try:
            report = ReviewReport.model_validate_json(
                Path(review_path).read_text(encoding="utf-8")
            )
        except Exception:
            return "stop"
        if report.passed or not report.issues:
            return "stop"
        return "revise"

    async def _revise(self, state: WorkflowState) -> WorkflowState:
        artifacts = state["artifacts"]
        storyboard = Storyboard.model_validate_json(
            Path(artifacts["storyboard"]).read_text(encoding="utf-8")
        )
        narration = NarrationManifest.model_validate_json(
            Path(artifacts["narration-manifest"]).read_text(encoding="utf-8")
        )
        timeline = EditTimeline.model_validate_json(
            Path(artifacts["edit-timeline"]).read_text(encoding="utf-8")
        )
        report = ReviewReport.model_validate_json(
            Path(artifacts["review"]).read_text(encoding="utf-8")
        )
        affected = self._affected_beat_ids(timeline, report)
        if not affected:
            return {"error": "Revision blocked: review issues did not map to any beat."}
        count = int(state.get("revision_count", 0)) + 1
        revision_dir = self.artifacts_dir / "revisions" / f"{count:02d}"
        if revision_dir.exists():
            shutil.rmtree(revision_dir)
        revision_dir.mkdir(parents=True)
        if count == 1:
            self._save_original_artifacts(revision_dir.parent / "00-original")
        feedback = " ".join(issue.description.strip() for issue in report.issues)
        revised_beats = []
        for beat in storyboard.beats:
            if beat.id not in affected:
                continue
            if feedback:
                beat = beat.model_copy(
                    update={
                        "visual_intent": (
                            f"{beat.visual_intent} Reviewer feedback: {feedback}"
                        )
                    }
                )
            revised_beats.append(beat)
        revised_storyboard = storyboard.model_copy(
            update={
                "beats": revised_beats,
                "full_narration": "".join(beat.narration for beat in revised_beats),
            }
        )
        selected = set(affected)
        segments = [
            segment for segment in narration.segments if segment.beat_id in selected
        ]
        revised_narration = narration.model_copy(
            update={
                "segments": segments,
                "duration_s": sum(segment.duration_s for segment in segments),
                "target_duration_s": sum(
                    segment.target_duration_s for segment in segments
                ),
            }
        )
        (revision_dir / "storyboard.json").write_text(
            revised_storyboard.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        (revision_dir / "narration.json").write_text(
            revised_narration.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        (revision_dir / "revision.json").write_text(
            json.dumps(
                {
                    "revision": count,
                    "previous_review_summary": report.summary,
                    "issues": [
                        issue.model_dump(mode="json") for issue in report.issues
                    ],
                    "affected_beat_ids": affected,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        statuses = dict(state.get("statuses", {}))
        statuses.update(
            {
                "grounding": "pending",
                "editor": "pending",
                "render": "pending",
                "review": "pending",
            }
        )
        return {
            "revision_count": count,
            "revision_dir": str(revision_dir),
            "revision_beats": affected,
            "run_attempt": int(state.get("run_attempt", 1)) + 1,
            "statuses": statuses,
            "current_stage": "revision",
            "error": "",
        }

    @staticmethod
    def _affected_beat_ids(timeline: EditTimeline, report: ReviewReport) -> list[str]:
        mapped: set[str] = set()
        include_all = False
        for issue in report.issues:
            if issue.timestamp_s is None:
                include_all = True
                continue
            matches = [
                beat
                for beat in timeline.beats
                if beat.start_s <= issue.timestamp_s < beat.end_s
            ]
            if not matches:
                include_all = True
                continue
            mapped.add(matches[0].beat_id)
        if include_all or not mapped:
            return [beat.beat_id for beat in timeline.beats]
        return [beat.beat_id for beat in timeline.beats if beat.beat_id in mapped]

    def _save_original_artifacts(self, target: Path) -> None:
        target.mkdir(parents=True, exist_ok=True)
        for filename in (
            "grounding.json",
            "timeline.json",
            "final.mp4",
            "subtitles.srt",
            "review.json",
        ):
            source = self.artifacts_dir / filename
            destination = target / filename
            if source.is_file() and not destination.exists():
                shutil.copy2(source, destination)

    def _stage_destination(self, state: WorkflowState) -> Path:
        revision_dir = state.get("revision_dir")
        return Path(revision_dir) if revision_dir is not None else self.artifacts_dir

    def _stage_completed(self, state: WorkflowState, stage: str) -> bool:
        if state.get("statuses", {}).get(stage) != "completed":
            return False
        artifacts = state.get("artifacts", {})
        for name in _STAGE_ARTIFACTS[stage]:
            value = artifacts.get(name)
            if value is None or not Path(value).is_file():
                return False
        return True

    def _all_stages_completed(self, state: WorkflowState) -> bool:
        return all(self._stage_completed(state, stage) for stage in _STAGE_ARTIFACTS)

    def _record(
        self, state: WorkflowState, stage: str, result: TaskResult
    ) -> WorkflowState:
        artifacts = dict(state.get("artifacts", {}))
        for artifact in result.output_artifacts:
            artifacts[artifact.name] = str(artifact.path)
        statuses = dict(state.get("statuses", {}))
        statuses[stage] = result.status
        task_results = dict(state.get("task_results", {}))
        task_results[result.task_id] = result.model_dump(mode="json")
        return {
            "artifacts": artifacts,
            "statuses": statuses,
            "task_results": task_results,
            "current_stage": stage,
            "error": None if result.status == "completed" else result.summary,
        }

    @staticmethod
    def _task(
        state: WorkflowState,
        stage: str,
        assignee: AgentRole,
        objective: str,
        input_artifacts: list[ArtifactRef],
        expected_output: str,
    ) -> TaskContext:
        task_id = f"{state['project_id']}-{stage}"
        attempt = int(state.get("run_attempt", 1))
        if attempt > 1:
            task_id += f"-attempt-{attempt}"
        return TaskContext(
            task_id=task_id,
            assignee=assignee,
            objective=objective,
            constraints=state.get("constraints", []),
            input_artifacts=input_artifacts,
            expected_output=expected_output,
            acceptance_criteria=[
                "Return a validated artifact or a clear blocked result"
            ],
        )

    @staticmethod
    def _ref(state: WorkflowState, name: str) -> ArtifactRef:
        try:
            path = state["artifacts"][name]
        except KeyError as exc:
            raise ValueError(f"Required workflow artifact is missing: {name}") from exc
        return ArtifactRef(name=name, path=Path(path))

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

from directorx.coordination import (
    AgentRole,
    ArtifactRef,
    CoordinationRuntime,
    TaskContext,
    TaskResult,
)
from directorx.core.models import (
    GroundedClip,
    GroundingCandidate,
    GroundingDecision,
    GroundingFrame,
    GroundingManifest,
    NarrationManifest,
    ShotRequest,
    Storyboard,
    StorySummary,
    TimeRange,
    VideoIndex,
)
from directorx.core.ports import (
    EmbeddingProvider,
    GroundingFrameExtractor,
    GroundingModel,
)
from directorx.indexing.hierarchy import validate_story_summary
from directorx.indexing.store import SceneSearchStore


class SceneRetriever:
    """Combine Screenwriter evidence with persisted hybrid scene search."""

    def __init__(self, embedding_provider: EmbeddingProvider) -> None:
        self.embedding_provider = embedding_provider

    async def search(
        self,
        shot: ShotRequest,
        index: VideoIndex,
        story_summary: StorySummary,
        *,
        limit: int,
        padding_s: float,
    ) -> list[GroundingCandidate]:
        if index.search_db_path is None or not index.search_db_path.is_file():
            raise RuntimeError("Grounding requires a persisted scene search index")
        if limit <= 0:
            raise ValueError("Grounding candidate limit must be positive")
        if padding_s < 0:
            raise ValueError("Grounding candidate padding must be non-negative")

        scenes = {scene.id: scene for scene in index.scenes}
        sequences = {sequence.id: sequence for sequence in story_summary.sequences}
        preferred_scene_ids = list(shot.evidence_scene_ids)
        for sequence_id in shot.source_sequence_ids:
            preferred_scene_ids.extend(sequences[sequence_id].scene_ids)
        allowed_scene_ids = set(preferred_scene_ids)
        allowed_scenes = [scenes[scene_id] for scene_id in allowed_scene_ids]
        allowed_ranges: dict[Path, TimeRange] = {}
        for scene in allowed_scenes:
            source = scene.source_video or index.video_path
            source_range = allowed_ranges.get(source)
            allowed_ranges[source] = TimeRange(
                start_s=(
                    min(source_range.start_s, scene.source_range.start_s)
                    if source_range is not None
                    else scene.source_range.start_s
                ),
                end_s=(
                    max(source_range.end_s, scene.source_range.end_s)
                    if source_range is not None
                    else scene.source_range.end_s
                ),
            )

        scores: dict[str, float] = {}
        for scene_id in preferred_scene_ids:
            if scene_id not in scenes:
                raise ValueError(f"Grounding references unknown scene {scene_id}")
            score = 1.0 if scene_id in shot.evidence_scene_ids else 0.8
            scores[scene_id] = max(scores.get(scene_id, 0.0), score)

        query = " ".join(
            value
            for value in (
                shot.visual_query,
                shot.story_content,
                shot.mood,
                shot.narration_text,
            )
            if value.strip()
        )
        hits = await SceneSearchStore(
            index.search_db_path, self.embedding_provider
        ).search(query, limit=limit * 2)
        for hit in hits:
            if hit.scene_id not in allowed_scene_ids:
                continue
            scores[hit.scene_id] = max(
                scores.get(hit.scene_id, 0.0),
                0.5 + hit.score * 0.4,
            )

        ranked = sorted(
            scores,
            key=lambda scene_id: (
                -scores[scene_id],
                scenes[scene_id].source_range.start_s,
            ),
        )[:limit]
        candidates = [
            self._candidate(
                scene_id,
                scores[scene_id],
                index,
                padding_s,
                number,
                allowed_ranges[scenes[scene_id].source_video or index.video_path],
            )
            for number, scene_id in enumerate(ranked, start=1)
        ]
        if not candidates:
            raise ValueError(f"No coarse grounding candidates found for {shot.id}")
        return candidates

    @staticmethod
    def _candidate(
        scene_id: str,
        score: float,
        index: VideoIndex,
        padding_s: float,
        number: int,
        allowed_range: TimeRange,
    ) -> GroundingCandidate:
        scenes = {scene.id: scene for scene in index.scenes}
        scene = scenes[scene_id]
        source_video = scene.source_video or index.video_path
        source_range = TimeRange(
            start_s=max(
                allowed_range.start_s,
                scene.source_range.start_s - padding_s,
            ),
            end_s=min(
                allowed_range.end_s,
                scene.source_range.end_s + padding_s,
            ),
        )
        overlapping_scene_ids = [
            candidate.id
            for candidate in index.scenes
            if (candidate.source_video or index.video_path) == source_video
            and candidate.source_range.end_s > source_range.start_s
            and candidate.source_range.start_s < source_range.end_s
        ]
        return GroundingCandidate(
            id=f"candidate-{number:04d}",
            anchor_scene_id=scene_id,
            scene_ids=overlapping_scene_ids,
            source_range=source_range,
            retrieval_score=score,
            source_video=source_video,
        )


class GroundingAgent:
    """Ground approved visual intent in exact, visually verified source ranges."""

    role = AgentRole.GROUNDING

    def __init__(
        self,
        model: GroundingModel,
        retriever: SceneRetriever,
        frame_extractor: GroundingFrameExtractor,
        *,
        artifacts_dir: Path | None = None,
        candidate_limit: int = 4,
        candidate_padding_s: float = 1.0,
        coarse_fps: float = 1.0,
        refine_fps: float = 6.0,
        refine_margin_s: float = 2.0,
        max_coarse_frames: int = 24,
        max_refine_frames: int = 24,
        max_parallel: int = 2,
        breathing_room_s: float = 0.35,
        max_freeze_per_clip_s: float = 0.3,
        max_title_duration_s: float = 8.0,
    ) -> None:
        positive_values = {
            "candidate_limit": candidate_limit,
            "coarse_fps": coarse_fps,
            "refine_fps": refine_fps,
            "max_coarse_frames": max_coarse_frames,
            "max_refine_frames": max_refine_frames,
            "max_parallel": max_parallel,
        }
        for name, value in positive_values.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if candidate_padding_s < 0 or refine_margin_s < 0:
            raise ValueError("Grounding margins must be non-negative")
        if (
            breathing_room_s < 0
            or max_freeze_per_clip_s < 0
            or max_title_duration_s <= 0
        ):
            raise ValueError("Grounding edit allowances must be positive")
        self.model = model
        self.retriever = retriever
        self.frame_extractor = frame_extractor
        self.artifacts_dir = artifacts_dir
        self.candidate_limit = candidate_limit
        self.candidate_padding_s = candidate_padding_s
        self.coarse_fps = coarse_fps
        self.refine_fps = refine_fps
        self.refine_margin_s = refine_margin_s
        self.max_coarse_frames = max_coarse_frames
        self.max_refine_frames = max_refine_frames
        self.max_parallel = max_parallel
        self.breathing_room_s = breathing_room_s
        self.max_freeze_per_clip_s = max_freeze_per_clip_s
        self.max_title_duration_s = max_title_duration_s

    async def run(
        self,
        shot: ShotRequest,
        index: VideoIndex,
        story_summary: StorySummary,
        work_dir: Path,
    ) -> GroundedClip:
        # All candidate ranges were intersected with the project's source
        # windows in _load_artifacts. Search padding is clamped to the matching
        # scene (which is already clipped); no frame or model sees overhang.
        candidates = await self.retriever.search(
            shot,
            index,
            story_summary,
            limit=self.candidate_limit,
            padding_s=self.candidate_padding_s,
        )
        # Ground only as much footage as the measured narration beat needs; the
        # remaining duration belongs to the final title hold, not a source flip.
        requested_duration_s = shot.target_duration_s
        if shot.narration_duration_s is not None:
            requested_duration_s = min(requested_duration_s, shot.narration_duration_s)
        localized: list[tuple[GroundingCandidate, GroundingDecision]] = []
        for candidate in candidates:
            candidate_source = candidate.source_video or index.video_path
            frames = await self.frame_extractor.extract(
                candidate_source,
                candidate.source_range,
                work_dir / candidate.id / "coarse",
                fps=self.coarse_fps,
                max_frames=self.max_coarse_frames,
                prefix=f"{candidate.id}-coarse",
            )
            decision = GroundingDecision.model_validate(
                await self.model.locate(shot, candidate, frames)
            )
            self._validate_decision(decision, candidate, frames)
            if decision.matched:
                localized.append((candidate, decision))

        localized.sort(
            key=lambda item: (
                -item[1].confidence,
                -item[0].retrieval_score,
                item[0].source_range.start_s,
            )
        )
        for candidate, coarse_decision in localized:
            refinement_candidate = candidate.model_copy(
                update={
                    "source_range": self._refinement_range(
                        candidate.source_range,
                        coarse_decision.source_range,
                    ),
                    "proposal_range": coarse_decision.source_range,
                }
            )
            candidate_source = candidate.source_video or index.video_path
            frames = await self.frame_extractor.extract(
                candidate_source,
                refinement_candidate.source_range,
                work_dir / candidate.id / "refine",
                fps=self.refine_fps,
                max_frames=self.max_refine_frames,
                prefix=f"{candidate.id}-refine",
            )
            decision = GroundingDecision.model_validate(
                await self.model.refine(
                    shot,
                    refinement_candidate,
                    frames,
                )
            )
            self._validate_decision(decision, refinement_candidate, frames)
            if decision.matched:
                source_range = decision.source_range
                if source_range is None:
                    raise ValueError("Matched refinement has no source range")
                source_range = self._expand_verified_context(
                    source_range,
                    candidate.source_range,
                    requested_duration_s,
                )
                source_scene_ids = [
                    scene.id
                    for scene in index.scenes
                    if (scene.source_video or index.video_path) == candidate_source
                    and scene.source_range.end_s > source_range.start_s
                    and scene.source_range.start_s < source_range.end_s
                ]
                if not source_scene_ids:
                    raise ValueError("Grounded range does not overlap a source scene")
                frame_timestamps = {frame.id: frame.timestamp_s for frame in frames}
                return GroundedClip(
                    shot_id=shot.id,
                    beat_id=shot.beat_id,
                    source_scene_ids=source_scene_ids,
                    source_range=source_range,
                    source_video=candidate_source,
                    target_duration_s=min(
                        source_range.duration_s, requested_duration_s
                    ),
                    confidence=decision.confidence,
                    evidence_frame_ids=decision.evidence_frame_ids,
                    evidence_timestamps_s=[
                        frame_timestamps[frame_id]
                        for frame_id in decision.evidence_frame_ids
                    ],
                    rationale=decision.rationale,
                )
        if not localized:
            raise ValueError(f"No candidate visually matches {shot.id}")
        raise ValueError(f"No candidate boundary could be refined for {shot.id}")

    @staticmethod
    def _expand_verified_context(
        selected: TimeRange,
        verified_candidate: TimeRange,
        target_duration_s: float,
    ) -> TimeRange:
        duration_s = min(target_duration_s, verified_candidate.duration_s)
        if selected.duration_s >= duration_s:
            return selected
        start_s = max(
            verified_candidate.start_s,
            selected.start_s - (duration_s - selected.duration_s) / 2,
        )
        end_s = min(verified_candidate.end_s, start_s + duration_s)
        start_s = max(verified_candidate.start_s, end_s - duration_s)
        return TimeRange(start_s=start_s, end_s=end_s)

    @staticmethod
    def _explain_editor_refusal(
        storyboard: Storyboard,
        clips: list[GroundedClip],
        *,
        breathing_room_s: float,
        max_freeze_per_clip_s: float,
        max_title_duration_s: float,
    ) -> None:
        """Warn only when footage also leaves less than the minimum spoken window."""
        if len(clips) != len(storyboard.beats):
            return
        for index, (beat, clip) in enumerate(zip(storyboard.beats, clips, strict=True)):
            if not beat.narration.strip():
                continue
            capacity = clip.source_range.duration_s + max_freeze_per_clip_s
            if index == len(storyboard.beats) - 1:
                capacity = min(capacity, max_title_duration_s)
            audio_window = capacity - breathing_room_s
            if audio_window < 0.1:
                raise ValueError(
                    f"Final beat {beat.id} could only fit {capacity:.2f}s of footage "
                    f"under the {max_title_duration_s:.2f}s cap; its narration needs "
                    f"{breathing_room_s + 0.1:.2f}s. Use another verified sequence if "
                    "supported, or start a new project with a longer final-beat cap."
                )

    async def run_task(
        self,
        task: TaskContext,
        runtime: CoordinationRuntime,
        artifacts_dir: Path | None = None,
    ) -> TaskResult:
        """Ground only the source artifacts declared by the Director's task."""
        if task.assignee != self.role:
            raise ValueError("Grounding can only execute its own tasks")

        staging_dir: Path | None = None
        try:
            index, story_summary, storyboard, narration = self._load_artifacts(task)
            for position, beat in enumerate(storyboard.beats):
                if (
                    position == len(storyboard.beats) - 1
                    and beat.narration.strip()
                    and beat.target_duration_s > self.max_title_duration_s + 1e-6
                ):
                    raise ValueError(
                        f"Final beat {beat.id} plans {beat.target_duration_s:.2f}s; "
                        f"the last-beat title cap is {self.max_title_duration_s:.2f}s. "
                        "Shorten the final beat or adjust its configured title limit."
                    )
            shots = self._shot_requests(storyboard, story_summary, index, narration)
            destination = artifacts_dir or self.artifacts_dir
            if destination is None:
                raise ValueError("Grounding requires a configured artifacts directory")
            destination.mkdir(parents=True, exist_ok=True)
            if (destination / "grounding.json").exists():
                raise FileExistsError(destination / "grounding.json")
            staging_dir = Path(
                tempfile.mkdtemp(dir=destination, prefix=".grounding-frames.")
            )
            clips = await GroundingBatchProcessor(
                self, max_parallel=self.max_parallel
            ).run(shots, index, story_summary, staging_dir)
            # Sources keep local time coordinates. Sequence must be chronological
            # when adjacent clips share a source; switching between selected
            # source clips or non-monotonic original windows is allowed.
            last_by_source: dict[Path, float] = {}
            for clip in clips:
                source_key = (
                    (clip.source_video or index.video_path).expanduser().resolve()
                )
                start = clip.source_range.start_s
                previous = last_by_source.get(source_key)
                if previous is not None and start < previous:
                    raise ValueError(
                        "Grounded clips violate approved source chronology: "
                        + " -> ".join(
                            f"{value:.3f}s" for value in last_by_source.values()
                        )
                    )
                last_by_source[source_key] = start
            self._explain_editor_refusal(
                storyboard,
                clips,
                breathing_room_s=self.breathing_room_s,
                max_freeze_per_clip_s=self.max_freeze_per_clip_s,
                max_title_duration_s=self.max_title_duration_s,
            )
            manifest = GroundingManifest(
                source_video=index.video_path,
                clips=clips,
                target_duration_s=sum(clip.target_duration_s for clip in clips),
                source_duration_s=sum(clip.source_range.duration_s for clip in clips),
            )
            manifest_path = self._persist_manifest(manifest, destination)
        except Exception as exc:
            result = TaskResult(
                task_id=task.task_id,
                agent=self.role,
                status="blocked",
                summary=f"Grounding blocked: {exc}",
            )
            runtime.submit_result(self.role, result)
            return result
        finally:
            if staging_dir is not None:
                shutil.rmtree(staging_dir, ignore_errors=True)

        result = TaskResult(
            task_id=task.task_id,
            agent=self.role,
            status="completed",
            summary=(
                f"Grounded {len(manifest.clips)} clips to "
                f"{manifest.source_duration_s:.1f}s of visually verified footage "
                f"for {manifest.target_duration_s:.1f}s of narration."
            ),
            output_artifacts=[
                ArtifactRef(name="grounding-manifest", path=manifest_path)
            ],
        )
        runtime.submit_result(self.role, result)
        return result

    def _refinement_range(
        self,
        candidate_range: TimeRange,
        coarse_range: TimeRange | None,
    ) -> TimeRange:
        if coarse_range is None:
            raise ValueError("Matched coarse grounding has no source range")
        return TimeRange(
            start_s=max(
                candidate_range.start_s,
                coarse_range.start_s - self.refine_margin_s,
            ),
            end_s=min(
                candidate_range.end_s,
                coarse_range.end_s + self.refine_margin_s,
            ),
        )

    @staticmethod
    def _validate_decision(
        decision: GroundingDecision,
        candidate: GroundingCandidate,
        frames: list[GroundingFrame],
    ) -> None:
        if not decision.rationale.strip():
            raise ValueError("Grounding VLM returned an empty rationale")
        if len(decision.evidence_frame_ids) != len(set(decision.evidence_frame_ids)):
            raise ValueError("Grounding VLM repeated an evidence frame")
        known_frame_ids = {frame.id for frame in frames}
        unknown_frames = set(decision.evidence_frame_ids) - known_frame_ids
        if unknown_frames:
            raise ValueError(
                "Grounding VLM cited unknown frames: "
                + ", ".join(sorted(unknown_frames))
            )
        if not decision.matched:
            return
        if not decision.evidence_frame_ids:
            raise ValueError("Matched grounding decision has no visual evidence")
        source_range = decision.source_range
        if source_range is None:
            raise ValueError("Matched grounding decision has no source range")
        if (
            source_range.start_s < candidate.source_range.start_s
            or source_range.end_s > candidate.source_range.end_s
        ):
            raise ValueError("Grounding VLM returned a range outside its candidate")

    @staticmethod
    def _load_artifacts(
        task: TaskContext,
    ) -> tuple[VideoIndex, StorySummary, Storyboard, NarrationManifest | None]:
        index_path = GroundingAgent._artifact_path(task, "video-index", "index.json")
        search_path = GroundingAgent._artifact_path(
            task, "scene-search-database", "search.sqlite3"
        )
        summary_path = GroundingAgent._artifact_path(
            task, "story-summary", "story-summary.json"
        )
        storyboard_path = GroundingAgent._artifact_path(
            task, "storyboard", "storyboard.json"
        )
        narration_refs = [
            artifact
            for artifact in task.input_artifacts
            if artifact.name == "narration-manifest"
        ]
        if not search_path.is_file():
            raise FileNotFoundError(search_path)
        index = VideoIndex.model_validate_json(index_path.read_text(encoding="utf-8"))
        policy_refs = [a for a in task.input_artifacts if a.name == "source-policy"]
        if len(policy_refs) > 1:
            raise ValueError("Grounding task must declare at most one source policy")
        if policy_refs:
            policy_payload = json.loads(policy_refs[0].path.read_text(encoding="utf-8"))
            allowed = policy_payload.get("allowed_source_videos", [])
            if (
                not isinstance(allowed, list)
                or not allowed
                or any(not isinstance(x, str) for x in allowed)
            ):
                raise ValueError(
                    "Source policy must list one or more allowed source videos"
                )
            allowed_paths = {Path(x).expanduser().resolve() for x in allowed}
            index = index.model_copy(
                update={
                    "scenes": [
                        scene
                        for scene in index.scenes
                        if (scene.source_video or index.video_path)
                        .expanduser()
                        .resolve()
                        in allowed_paths
                    ]
                }
            )
            if not index.scenes:
                raise ValueError("Source policy excluded every indexed scene")
            # Enforce requested clip windows on both scene candidates and the
            # final frame-range checks; source coordinates remain absolute.
            windows = policy_payload.get("allowed_source_ranges") or []
            by_path: dict[Path, list[TimeRange]] = {}
            for item in windows:
                bounds = TimeRange(
                    start_s=float(item["start_s"]), end_s=float(item["end_s"])
                )
                if bounds.end_s <= bounds.start_s or bounds.start_s < 0:
                    raise ValueError("Source range policy has invalid bounds")
                by_path.setdefault(
                    Path(str(item["path"])).expanduser().resolve(), []
                ).append(bounds)
            if by_path:
                clipped_scenes = []
                for scene in index.scenes:
                    source = (
                        (scene.source_video or index.video_path).expanduser().resolve()
                    )
                    for bounds in by_path.get(source, []):
                        lo, hi = (
                            max(bounds.start_s, scene.source_range.start_s),
                            min(bounds.end_s, scene.source_range.end_s),
                        )
                        if hi > lo:
                            clipped_scenes.append(
                                scene.model_copy(
                                    update={
                                        "source_range": TimeRange(start_s=lo, end_s=hi)
                                    },
                                    deep=True,
                                )
                            )
                            break
                if not clipped_scenes:
                    raise ValueError("Source range policy excluded every indexed scene")
                index = index.model_copy(update={"scenes": clipped_scenes})
                # Validate the full story hierarchy first, then retain only
                # sequences/scenes intersecting this project's visible footage.
                full_index = VideoIndex.model_validate_json(
                    index_path.read_text(encoding="utf-8")
                )
                checked = validate_story_summary(
                    full_index,
                    StorySummary.model_validate_json(
                        summary_path.read_text(encoding="utf-8")
                    ),
                )
                visible = {scene.id for scene in index.scenes}
                sequences = [
                    sequence.model_copy(
                        update={
                            "scene_ids": [
                                scene_id
                                for scene_id in sequence.scene_ids
                                if scene_id in visible
                            ]
                        }
                    )
                    for sequence in checked.sequences
                    if visible.intersection(sequence.scene_ids)
                ]
                sequence_ids = {sequence.id for sequence in sequences}
                acts = [
                    act.model_copy(
                        update={
                            "sequence_ids": [
                                value
                                for value in act.sequence_ids
                                if value in sequence_ids
                            ]
                        }
                    )
                    for act in checked.acts
                    if sequence_ids.intersection(act.sequence_ids)
                ]
                trimmed = checked.model_copy(
                    update={"sequences": sequences, "acts": acts}
                )
                board = Storyboard.model_validate_json(
                    storyboard_path.read_text(encoding="utf-8")
                )
                beats = []
                for beat in board.beats:
                    evidence = [
                        value for value in beat.evidence_scene_ids if value in visible
                    ]
                    if not evidence:
                        continue
                    beats.append(
                        beat.model_copy(update={"evidence_scene_ids": evidence})
                    )
                board = board.model_copy(update={"beats": beats})
                narration = (
                    NarrationManifest.model_validate_json(
                        narration_refs[0].path.read_text(encoding="utf-8")
                    )
                    if narration_refs
                    else None
                )
                return index, trimmed, board, narration
        index.search_db_path = search_path
        summary = StorySummary.model_validate_json(
            summary_path.read_text(encoding="utf-8")
        )
        storyboard = Storyboard.model_validate_json(
            storyboard_path.read_text(encoding="utf-8")
        )
        narration = None
        if narration_refs:
            if (
                len(narration_refs) != 1
                or narration_refs[0].path.name != "narration.json"
            ):
                raise ValueError(
                    "Grounding task must declare exactly one narration-manifest "
                    "narration.json input artifact"
                )
            narration = NarrationManifest.model_validate_json(
                narration_refs[0].path.read_text(encoding="utf-8")
            )
        return index, validate_story_summary(index, summary), storyboard, narration

    @staticmethod
    def _artifact_path(task: TaskContext, name: str, filename: str) -> Path:
        references = [
            artifact for artifact in task.input_artifacts if artifact.name == name
        ]
        if len(references) != 1 or references[0].path.name != filename:
            raise ValueError(
                f"Grounding task must declare exactly one {name} {filename} "
                "input artifact"
            )
        return references[0].path

    @staticmethod
    def _shot_requests(
        storyboard: Storyboard,
        story_summary: StorySummary,
        index: VideoIndex,
        narration: NarrationManifest | None = None,
    ) -> list[ShotRequest]:
        if not storyboard.beats:
            raise ValueError("Grounding requires at least one storyboard beat")
        beat_ids = [beat.id for beat in storyboard.beats]
        if len(beat_ids) != len(set(beat_ids)):
            raise ValueError("Storyboard beat ids must be unique")
        segments = None
        if narration is not None:
            segments = {segment.beat_id: segment for segment in narration.segments}
            if len(segments) != len(narration.segments) or set(segments) != set(
                beat_ids
            ):
                raise ValueError("Narration must contain exactly one segment per beat")
        sequences = {sequence.id: sequence for sequence in story_summary.sequences}
        scene_ids = {scene.id for scene in index.scenes}
        requests = []
        for beat in storyboard.beats:
            if any(
                not value.strip()
                for value in (
                    beat.id,
                    beat.story_content,
                    beat.narration,
                    beat.visual_intent,
                    beat.mood,
                )
            ):
                raise ValueError("Storyboard contains empty grounding input")
            unknown_sequences = set(beat.source_sequence_ids) - set(sequences)
            if unknown_sequences:
                raise ValueError(
                    f"Storyboard beat {beat.id} references unknown sequences: "
                    + ", ".join(sorted(unknown_sequences))
                )
            allowed_scene_ids = {
                scene_id
                for sequence_id in beat.source_sequence_ids
                for scene_id in sequences[sequence_id].scene_ids
            }
            unknown_evidence = set(beat.evidence_scene_ids) - allowed_scene_ids
            if unknown_evidence or not set(beat.evidence_scene_ids) <= scene_ids:
                raise ValueError(
                    f"Storyboard beat {beat.id} has invalid evidence scenes"
                )
            segment = segments.get(beat.id) if segments is not None else None
            if segment is not None and segment.text != beat.narration:
                raise ValueError(
                    f"Narration text does not match storyboard beat {beat.id}"
                )
            requested_duration_s = (
                segment.duration_s if segment is not None else beat.target_duration_s
            )
            scenes = {scene.id: scene for scene in index.scenes}
            units: list[tuple[str, list[str], float]] = []
            for sequence_id in beat.source_sequence_ids:
                sequence = sequences[sequence_id]
                cited = [
                    scene_id
                    for scene_id in beat.evidence_scene_ids
                    if scene_id in sequence.scene_ids
                ]
                evidence_groups = [[scene_id] for scene_id in cited]
                if not evidence_groups:
                    evidence_groups = [list(sequence.scene_ids)]
                for evidence_group in evidence_groups:
                    units.append(
                        (
                            sequence_id,
                            evidence_group,
                            sum(
                                scenes[scene_id].source_range.duration_s
                                for scene_id in evidence_group
                            ),
                        )
                    )
            total_source_duration_s = sum(unit[2] for unit in units)
            if total_source_duration_s <= 0:
                raise ValueError(f"Storyboard beat {beat.id} has no usable footage")
            allocated_s = 0.0
            for position, (sequence_id, evidence_group, source_duration_s) in enumerate(
                units,
                start=1,
            ):
                if position == len(units):
                    target_duration_s = requested_duration_s - allocated_s
                else:
                    target_duration_s = (
                        requested_duration_s
                        * source_duration_s
                        / total_source_duration_s
                    )
                    allocated_s += target_duration_s
                sequence = sequences[sequence_id]
                shot_id = f"shot-{beat.id}"
                if len(units) > 1:
                    shot_id += f"-{position:02d}"
                evidence_summary = " ".join(
                    scenes[scene_id].short_summary or scenes[scene_id].caption
                    for scene_id in evidence_group
                )
                requests.append(
                    ShotRequest(
                        id=shot_id,
                        beat_id=beat.id,
                        narration_text=(
                            segment.text if segment is not None else beat.narration
                        ),
                        story_content=(
                            f"{beat.story_content} Sequence: "
                            f"{sequence.short_summary} Scene: {evidence_summary}"
                        ),
                        visual_query=(
                            f"{beat.visual_intent} Sequence: "
                            f"{sequence.short_summary} Scene: {evidence_summary}"
                        ),
                        mood=beat.mood,
                        target_duration_s=target_duration_s,
                        narration_duration_s=(
                            segment.duration_s if segment is not None else None
                        ),
                        source_sequence_ids=[sequence_id],
                        evidence_scene_ids=evidence_group,
                    )
                )
        return requests

    @staticmethod
    def _persist_manifest(manifest: GroundingManifest, artifacts_dir: Path) -> Path:
        path = artifacts_dir / "grounding.json"
        temporary: Path | None = None
        try:
            descriptor, raw_path = tempfile.mkstemp(
                dir=artifacts_dir, prefix=".grounding.", suffix=".tmp"
            )
            os.close(descriptor)
            temporary = Path(raw_path)
            with temporary.open("w", encoding="utf-8") as stream:
                stream.write(manifest.model_dump_json(indent=2) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            if path.exists():
                raise FileExistsError(path)
            os.replace(temporary, path)
            temporary = None
            return path
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


class GroundingBatchProcessor:
    """Ground storyboard beats concurrently without imposing duration rejection."""

    def __init__(self, agent: GroundingAgent, max_parallel: int = 2) -> None:
        if max_parallel <= 0:
            raise ValueError("max_parallel must be positive")
        self.agent = agent
        self.max_parallel = max_parallel

    async def run(
        self,
        shots: list[ShotRequest],
        index: VideoIndex,
        story_summary: StorySummary,
        work_dir: Path,
    ) -> list[GroundedClip]:
        semaphore = asyncio.Semaphore(self.max_parallel)

        async def ground(shot: ShotRequest) -> GroundedClip:
            async with semaphore:
                return await self.agent.run(
                    shot,
                    index,
                    story_summary,
                    work_dir / shot.id,
                )

        results = await asyncio.gather(
            *(ground(shot) for shot in shots),
            return_exceptions=True,
        )
        clips = [result for result in results if isinstance(result, GroundedClip)]
        successful_beats = {clip.beat_id for clip in clips}
        required_beats = {shot.beat_id for shot in shots}
        missing_beats = sorted(required_beats - successful_beats)
        if missing_beats:
            details = [
                f"{shot.id}: {result}"
                for shot, result in zip(shots, results, strict=True)
                if shot.beat_id in missing_beats and isinstance(result, Exception)
            ]
            raise ValueError(
                "No visually verified clip remains for beats "
                + ", ".join(missing_beats)
                + (f" ({'; '.join(details)})" if details else "")
            )
        beat_order = list(dict.fromkeys(shot.beat_id for shot in shots))
        clips_by_beat: dict[str, list[GroundedClip]] = defaultdict(list)
        for clip in clips:
            clips_by_beat[clip.beat_id].append(clip)
        return [
            clip
            for beat_id in beat_order
            for clip in self._merge_overlapping(clips_by_beat[beat_id])
        ]

    @staticmethod
    def _merge_overlapping(clips: list[GroundedClip]) -> list[GroundedClip]:
        merged: list[GroundedClip] = []
        for clip in sorted(clips, key=lambda item: item.source_range.start_s):
            if not merged or clip.source_range.start_s >= merged[-1].source_range.end_s:
                merged.append(clip)
                continue
            previous = merged[-1]
            evidence = list(
                dict.fromkeys(
                    zip(
                        [*previous.evidence_frame_ids, *clip.evidence_frame_ids],
                        [
                            *previous.evidence_timestamps_s,
                            *clip.evidence_timestamps_s,
                        ],
                        strict=True,
                    )
                )
            )
            merged[-1] = previous.model_copy(
                update={
                    "source_scene_ids": list(
                        dict.fromkeys(
                            [*previous.source_scene_ids, *clip.source_scene_ids]
                        )
                    ),
                    "source_range": TimeRange(
                        start_s=previous.source_range.start_s,
                        end_s=max(
                            previous.source_range.end_s,
                            clip.source_range.end_s,
                        ),
                    ),
                    "target_duration_s": (
                        previous.target_duration_s + clip.target_duration_s
                    ),
                    "confidence": min(previous.confidence, clip.confidence),
                    "evidence_frame_ids": [item[0] for item in evidence],
                    "evidence_timestamps_s": [item[1] for item in evidence],
                    "rationale": f"{previous.rationale} {clip.rationale}".strip(),
                }
            )
        return merged

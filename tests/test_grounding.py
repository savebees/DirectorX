from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from directorx.agents import (
    DirectorAgent,
    FootageAnalystAgent,
    GroundingAgent,
    GroundingBatchProcessor,
)
from directorx.agents.grounding import SceneRetriever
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
    NarrationSegment,
    Scene,
    ShotRequest,
    StoryAct,
    StoryBeat,
    Storyboard,
    StorySequence,
    StorySummary,
    TimeRange,
    VideoIndex,
)
from directorx.indexing import HashingEmbeddingProvider, SceneSearchStore
from directorx.indexing.store import scene_document
from directorx.services.grounding import (
    FFmpegGroundingFrameExtractor,
    OpenAICompatibleGroundingModel,
)
from tests.fakes import FixedGroundingModel


class UnusedIndexer:
    async def build(self, video_path: Path) -> VideoIndex:
        raise AssertionError("The footage agent is not used in this test")


class FakeFrameExtractor:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def extract(
        self,
        video_path: Path,
        source_range: TimeRange,
        output_dir: Path,
        *,
        fps: float,
        max_frames: int,
        prefix: str,
    ) -> list[GroundingFrame]:
        self.calls.append(
            {
                "video_path": video_path,
                "source_range": source_range,
                "fps": fps,
                "max_frames": max_frames,
                "prefix": prefix,
            }
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamps = [
            source_range.start_s,
            source_range.start_s + source_range.duration_s / 2,
            source_range.end_s - 0.001,
        ]
        frames = []
        for number, timestamp_s in enumerate(timestamps, start=1):
            frame_id = f"{prefix}-{number:04d}"
            path = output_dir / f"{frame_id}.jpg"
            Image.new("RGB", (24, 16), "blue").save(path, format="JPEG")
            frames.append(
                GroundingFrame(id=frame_id, timestamp_s=timestamp_s, path=path)
            )
        return frames


def _source_artifacts(tmp_path: Path) -> dict[str, Path]:
    footage_dir = tmp_path / "footage"
    footage_dir.mkdir()
    movie_path = tmp_path / "movie.mp4"
    movie_path.write_bytes(b"fake movie")
    scenes = [
        Scene(
            id="scene-0001",
            source_range=TimeRange(start_s=0, end_s=10),
            caption="A traveler enters an empty station.",
            short_summary="A traveler arrives at the station.",
            tags=["traveler", "station"],
        ),
        Scene(
            id="scene-0002",
            source_range=TimeRange(start_s=10, end_s=20),
            caption="The station lights fail around the waiting traveler.",
            short_summary="The station falls into darkness.",
            tags=["station", "blackout", "darkness"],
        ),
    ]
    provider = HashingEmbeddingProvider(dimension=64)
    index = VideoIndex(video_path=movie_path, duration_s=20, scenes=scenes)
    embeddings = asyncio.run(
        provider.embed([scene_document(scene) for scene in scenes])
    )
    search_path = footage_dir / "search.sqlite3"
    SceneSearchStore(search_path, provider).build(index, embeddings)
    index.search_db_path = search_path
    index_path = footage_dir / "index.json"
    index_path.write_text(index.model_dump_json(indent=2), encoding="utf-8")

    summary = StorySummary(
        title="The Last Train",
        short_summary="A traveler waits through an unexpected station blackout.",
        sequences=[
            StorySequence(
                id="sequence-0001",
                title="Waiting",
                short_summary="An arrival turns into an uneasy wait.",
                scene_ids=["scene-0001", "scene-0002"],
            )
        ],
        acts=[
            StoryAct(
                id="act-0001",
                title="Blackout",
                short_summary="The empty station becomes threatening.",
                sequence_ids=["sequence-0001"],
            )
        ],
    )
    summary_path = footage_dir / "story-summary.json"
    summary_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")

    storyboard = Storyboard(
        title="The Wait",
        logline="A routine wait becomes a confrontation with darkness.",
        narrative_angle="Build tension around uncertainty.",
        beats=[
            StoryBeat(
                id="beat-1",
                purpose="Escalate tension",
                story_content="The station lights fail while the traveler waits.",
                narration="Then every light went out.",
                visual_intent="A waiting traveler as the station falls into darkness",
                mood="tense",
                target_duration_s=5,
                source_sequence_ids=["sequence-0001"],
                evidence_scene_ids=["scene-0002"],
            )
        ],
        target_duration_s=5,
    )
    storyboard_path = tmp_path / "screenwriter" / "storyboard.json"
    storyboard_path.parent.mkdir()
    storyboard_path.write_text(storyboard.model_dump_json(indent=2), encoding="utf-8")

    narration = NarrationManifest(
        segments=[
            NarrationSegment(
                beat_id="beat-1",
                text="Then every light went out.",
                audio_path=tmp_path / "narration" / "beat-1.wav",
                target_duration_s=5,
                duration_s=12,
            )
        ],
        target_duration_s=5,
        duration_s=12,
    )
    narration_path = tmp_path / "narration" / "narration.json"
    narration_path.parent.mkdir()
    narration_path.write_text(narration.model_dump_json(indent=2), encoding="utf-8")
    return {
        "index": index_path,
        "search": search_path,
        "summary": summary_path,
        "storyboard": storyboard_path,
        "narration": narration_path,
    }


def _task(paths: dict[str, Path], task_id: str = "grounding-001") -> TaskContext:
    return TaskContext(
        task_id=task_id,
        assignee=AgentRole.GROUNDING,
        objective="Ground every approved visual beat in the source film.",
        input_artifacts=[
            ArtifactRef(name="video-index", path=paths["index"]),
            ArtifactRef(name="scene-search-database", path=paths["search"]),
            ArtifactRef(name="story-summary", path=paths["summary"]),
            ArtifactRef(name="storyboard", path=paths["storyboard"]),
            ArtifactRef(name="narration-manifest", path=paths["narration"]),
        ],
        expected_output="Exact visually verified source intervals.",
        acceptance_criteria=["Use the real narration duration as timing context"],
    )


def _agent(
    model: FixedGroundingModel | None = None,
    extractor: FakeFrameExtractor | None = None,
    **overrides: float,
) -> GroundingAgent:
    return GroundingAgent(
        model or FixedGroundingModel(),
        SceneRetriever(HashingEmbeddingProvider(dimension=64)),
        extractor or FakeFrameExtractor(),
        candidate_limit=4,
        candidate_padding_s=1,
        coarse_fps=1,
        refine_fps=6,
        refine_margin_s=2,
        max_coarse_frames=24,
        max_refine_frames=24,
        max_parallel=1,
        **overrides,
    )


def test_scene_retriever_combines_screenwriter_evidence_and_hybrid_search(
    tmp_path: Path,
) -> None:
    paths = _source_artifacts(tmp_path)
    index = VideoIndex.model_validate_json(paths["index"].read_text(encoding="utf-8"))
    summary = StorySummary.model_validate_json(
        paths["summary"].read_text(encoding="utf-8")
    )
    shot = ShotRequest(
        id="shot-beat-1",
        beat_id="beat-1",
        narration_text="Then every light went out.",
        story_content="The station lights fail.",
        visual_query="A station falling into darkness",
        mood="tense",
        target_duration_s=12,
        source_sequence_ids=["sequence-0001"],
        evidence_scene_ids=["scene-0002"],
    )

    candidates = asyncio.run(
        SceneRetriever(HashingEmbeddingProvider(dimension=64)).search(
            shot, index, summary, limit=4, padding_s=1
        )
    )

    assert candidates[0].anchor_scene_id == "scene-0002"
    assert candidates[0].retrieval_score == 1
    assert {candidate.anchor_scene_id for candidate in candidates} == {
        "scene-0001",
        "scene-0002",
    }


def test_grounding_batch_keeps_verified_sibling_shots(tmp_path: Path) -> None:
    shots = [
        ShotRequest(
            id=f"shot-beat-1-{index}",
            beat_id="beat-1",
            narration_text="A continuous line.",
            story_content="One story passage.",
            visual_query="A verified moment.",
            mood="tense",
            target_duration_s=4,
            source_sequence_ids=[f"sequence-{index}"],
            evidence_scene_ids=[f"scene-{index}"],
        )
        for index in range(1, 3)
    ]

    class PartialAgent:
        async def run(self, shot, index, story_summary, work_dir):
            if shot.id.endswith("-1"):
                raise ValueError("no visual match")
            return GroundedClip(
                shot_id=shot.id,
                beat_id=shot.beat_id,
                source_scene_ids=["scene-2"],
                source_range=TimeRange(start_s=4, end_s=8),
                target_duration_s=4,
                confidence=0.9,
                evidence_frame_ids=["frame-2"],
                evidence_timestamps_s=[5],
                rationale="Verified.",
            )

    clips = asyncio.run(
        GroundingBatchProcessor(PartialAgent(), max_parallel=2).run(
            shots,
            SimpleNamespace(),
            SimpleNamespace(),
            tmp_path,
        )
    )

    assert [clip.shot_id for clip in clips] == ["shot-beat-1-2"]


def test_grounding_batch_merges_overlapping_verified_shots() -> None:
    first = GroundedClip(
        shot_id="shot-1",
        beat_id="beat-1",
        source_scene_ids=["scene-1"],
        source_range=TimeRange(start_s=5, end_s=9),
        target_duration_s=4,
        confidence=0.9,
        evidence_frame_ids=["frame-1"],
        evidence_timestamps_s=[6],
        rationale="First match.",
    )
    second = first.model_copy(
        update={
            "shot_id": "shot-2",
            "source_scene_ids": ["scene-2"],
            "source_range": TimeRange(start_s=8, end_s=12),
            "confidence": 0.8,
            "evidence_frame_ids": ["frame-2"],
            "evidence_timestamps_s": [10],
            "rationale": "Second match.",
        }
    )

    merged = GroundingBatchProcessor._merge_overlapping([second, first])

    assert len(merged) == 1
    assert merged[0].source_range == TimeRange(start_s=5, end_s=12)
    assert merged[0].source_scene_ids == ["scene-1", "scene-2"]
    assert merged[0].evidence_frame_ids == ["frame-1", "frame-2"]
    assert merged[0].confidence == 0.8


def test_director_delegates_grounding_and_agent_persists_its_result(
    tmp_path: Path,
) -> None:
    paths = _source_artifacts(tmp_path)
    model = FixedGroundingModel()
    extractor = FakeFrameExtractor()
    runtime = CoordinationRuntime(tmp_path / "coordination")
    director = DirectorAgent(
        runtime,
        FootageAnalystAgent(UnusedIndexer()),
        artifacts_dir=tmp_path / "artifacts",
        grounding_agent=_agent(model, extractor),
    )

    result = asyncio.run(director.run_grounding_task(_task(paths)))

    manifest_path = tmp_path / "artifacts" / "grounding.json"
    manifest = GroundingManifest.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )
    assert result.status == "completed"
    assert result.agent == AgentRole.GROUNDING
    assert result.output_artifacts == [
        ArtifactRef(name="grounding-manifest", path=manifest_path)
    ]
    assert manifest.source_video == tmp_path / "movie.mp4"
    assert manifest.target_duration_s == 11
    assert manifest.source_duration_s == 11
    assert manifest.clips[0].source_range == TimeRange(start_s=9, end_s=20)
    assert manifest.clips[0].target_duration_s == 11
    assert manifest.clips[0].source_scene_ids == ["scene-0001", "scene-0002"]
    assert len(manifest.clips[0].evidence_timestamps_s) == 2
    assert [call[0] for call in model.calls] == ["locate", "locate", "refine"]
    assert model.calls[0][1].target_duration_s == 12
    assert model.calls[0][1].evidence_scene_ids == ["scene-0002"]
    assert [call["fps"] for call in extractor.calls] == [1, 1, 6]
    assert all(call["video_path"] == tmp_path / "movie.mp4" for call in extractor.calls)
    assert list((tmp_path / "artifacts").glob(".grounding-frames.*")) == []
    assert director.read_result("grounding-001") == result
    result_payload = json.loads(
        (tmp_path / "coordination" / "tasks" / "grounding-001.result.json").read_text(
            encoding="utf-8"
        )
    )
    assert set(result_payload) == {
        "task_id",
        "agent",
        "status",
        "summary",
        "output_artifacts",
    }


@pytest.mark.parametrize("stage", ["locate", "refine"])
def test_grounding_persists_blocked_result_when_vlm_fails(
    tmp_path: Path, stage: str
) -> None:
    paths = _source_artifacts(tmp_path)
    runtime = CoordinationRuntime(tmp_path / "coordination")
    task = _task(paths, f"grounding-{stage}-fail")
    runtime.delegate(AgentRole.DIRECTOR, task)

    result = asyncio.run(
        _agent(FixedGroundingModel(failing_stage=stage)).run_task(
            task, runtime, tmp_path / "artifacts"
        )
    )

    assert result.status == "blocked"
    assert result.agent == AgentRole.GROUNDING
    assert result.output_artifacts == []
    assert "Grounding blocked:" in result.summary
    assert not (tmp_path / "artifacts" / "grounding.json").exists()
    assert list((tmp_path / "artifacts").glob(".grounding-frames.*")) == []
    assert runtime.read_result(AgentRole.DIRECTOR, task.task_id) == result


def test_grounding_blocks_when_required_artifact_cannot_load(tmp_path: Path) -> None:
    paths = _source_artifacts(tmp_path)
    paths["narration"] = tmp_path / "missing" / "narration.json"
    runtime = CoordinationRuntime(tmp_path / "coordination")
    task = _task(paths, "grounding-load-fail")
    runtime.delegate(AgentRole.DIRECTOR, task)

    result = asyncio.run(_agent().run_task(task, runtime, tmp_path / "artifacts"))

    assert result.status == "blocked"
    assert runtime.read_result(AgentRole.DIRECTOR, task.task_id) == result


def test_grounding_can_run_without_narration_manifest_for_parallelism(
    tmp_path: Path,
) -> None:
    paths = _source_artifacts(tmp_path)
    task = _task(paths, "grounding-parallel")
    task = task.model_copy(
        update={
            "input_artifacts": [
                artifact
                for artifact in task.input_artifacts
                if artifact.name != "narration-manifest"
            ]
        }
    )
    runtime = CoordinationRuntime(tmp_path / "coordination")
    runtime.delegate(AgentRole.DIRECTOR, task)

    result = asyncio.run(_agent().run_task(task, runtime, tmp_path / "artifacts"))

    assert result.status == "completed"


def test_grounding_does_not_overwrite_existing_manifest(tmp_path: Path) -> None:
    paths = _source_artifacts(tmp_path)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    manifest_path = artifacts / "grounding.json"
    manifest_path.write_text("keep", encoding="utf-8")
    runtime = CoordinationRuntime(tmp_path / "coordination")
    task = _task(paths, "grounding-persistence-fail")
    runtime.delegate(AgentRole.DIRECTOR, task)
    model = FixedGroundingModel()

    result = asyncio.run(_agent(model).run_task(task, runtime, artifacts))

    assert result.status == "blocked"
    assert manifest_path.read_text(encoding="utf-8") == "keep"
    assert model.calls == []
    assert list(artifacts.glob(".grounding-frames.*")) == []


def test_grounding_rejects_another_agents_task(tmp_path: Path) -> None:
    runtime = CoordinationRuntime(tmp_path / "coordination")
    task = TaskContext(
        task_id="narration-boundary",
        assignee=AgentRole.NARRATION,
        objective="Synthesize narration.",
        expected_output="Narration audio.",
        acceptance_criteria=["Return audio"],
    )

    with pytest.raises(ValueError):
        asyncio.run(_agent().run_task(task, runtime, tmp_path / "artifacts"))


def test_director_cannot_submit_a_grounding_result(tmp_path: Path) -> None:
    paths = _source_artifacts(tmp_path)
    runtime = CoordinationRuntime(tmp_path / "coordination")
    task = _task(paths, "grounding-submit-boundary")
    runtime.delegate(AgentRole.DIRECTOR, task)
    result = TaskResult(
        task_id=task.task_id,
        agent=AgentRole.GROUNDING,
        status="completed",
        summary="Grounded the approved visual intent.",
    )

    with pytest.raises(PermissionError):
        runtime.submit_result(AgentRole.DIRECTOR, result)


class GroundingCompletions:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.responses = [
            GroundingDecision(
                matched=True,
                source_range=TimeRange(start_s=11, end_s=15),
                confidence=0.8,
                evidence_frame_ids=["frame-1"],
                rationale="The lights visibly fail.",
            ),
            GroundingDecision(
                matched=True,
                source_range=TimeRange(start_s=12, end_s=14),
                confidence=0.9,
                evidence_frame_ids=["frame-1"],
                rationale="Dense frames confirm the boundaries.",
            ),
        ]

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses[len(self.calls) - 1]
        message = SimpleNamespace(content=response.model_dump_json(), refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_qwen_grounding_vlm_uses_timestamped_frames_and_role_prompts(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "frame.jpg"
    Image.new("RGB", (20, 12), "black").save(image_path, format="JPEG")
    frames = [GroundingFrame(id="frame-1", timestamp_s=12, path=image_path)]
    candidate = GroundingCandidate(
        id="candidate-0001",
        anchor_scene_id="scene-0002",
        scene_ids=["scene-0002"],
        source_range=TimeRange(start_s=10, end_s=20),
        retrieval_score=1,
    )
    shot = ShotRequest(
        id="shot-beat-1",
        beat_id="beat-1",
        narration_text="Then every light went out.",
        story_content="The station falls into darkness.",
        visual_query="A station falling into darkness",
        mood="tense",
        target_duration_s=12,
        source_sequence_ids=["sequence-0001"],
        evidence_scene_ids=["scene-0002"],
    )
    completions = GroundingCompletions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    model = OpenAICompatibleGroundingModel(client=client)

    located = asyncio.run(model.locate(shot, candidate, frames))
    refined = asyncio.run(model.refine(shot, candidate, frames))

    assert located.source_range == TimeRange(start_s=11, end_s=15)
    assert refined.source_range == TimeRange(start_s=12, end_s=14)
    assert len(completions.calls) == 2
    assert all(
        call["model"] == "Qwen/Qwen3-VL-8B-Instruct" for call in completions.calls
    )
    assert completions.calls[0]["messages"][0]["content"].startswith(
        OpenAICompatibleGroundingModel.LOCATE_SYSTEM_PROMPT
    )
    assert completions.calls[1]["messages"][0]["content"].startswith(
        OpenAICompatibleGroundingModel.REFINE_SYSTEM_PROMPT
    )
    user_content = completions.calls[0]["messages"][1]["content"]
    assert "frame-1=12.000000s" in user_content[0]["text"]
    assert (
        "Preferred footage duration for this grounding call: 12.000000s"
        in (user_content[0]["text"])
    )
    assert user_content[2]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert completions.calls[0]["response_format"] == {"type": "json_object"}


def test_grounding_prefers_measured_narration_for_source_duration(
    tmp_path: Path,
) -> None:
    paths = _source_artifacts(tmp_path)
    # The beat includes a title hold; the requested footage follows narration.
    storyboard = Storyboard.model_validate_json(
        paths["storyboard"].read_text(encoding="utf-8")
    )
    storyboard.beats[0].target_duration_s = 20
    storyboard.target_duration_s = 20
    paths["storyboard"].write_text(storyboard.model_dump_json(), encoding="utf-8")
    narration = NarrationManifest(
        segments=[
            NarrationSegment(
                beat_id="beat-1",
                text="Then every light went out.",
                audio_path=tmp_path / "narration" / "beat-1.wav",
                target_duration_s=20,
                duration_s=8.5,
            )
        ],
        target_duration_s=20,
        duration_s=8.5,
    )
    paths["narration"].write_text(narration.model_dump_json(), encoding="utf-8")
    model = FixedGroundingModel()
    result = asyncio.run(
        DirectorAgent(
            CoordinationRuntime(tmp_path / "coordination"),
            FootageAnalystAgent(UnusedIndexer()),
            artifacts_dir=tmp_path / "artifacts",
            grounding_agent=_agent(
                model, FakeFrameExtractor(), max_title_duration_s=20
            ),
        ).run_grounding_task(_task(paths))
    )

    assert result.status == "completed", result.summary
    manifest = GroundingManifest.model_validate_json(
        (tmp_path / "artifacts" / "grounding.json").read_text(encoding="utf-8")
    )
    assert manifest.clips[0].target_duration_s == 8.5
    assert manifest.target_duration_s == 8.5
    assert manifest.clips[0].source_range == TimeRange(start_s=9.25, end_s=17.75)
    assert manifest.clips[0].evidence_frame_ids == [
        "candidate-0001-refine-0001",
        "candidate-0001-refine-0003",
    ]
    assert manifest.clips[0].evidence_timestamps_s == [10, 16.999]
    assert model.calls[-1][1].narration_duration_s == 8.5


def test_qwen_grounding_clamps_only_serialization_rounding_at_candidate_edges(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "frame.jpg"
    Image.new("RGB", (20, 12), "black").save(image_path, format="JPEG")
    frames = [GroundingFrame(id="frame-1", timestamp_s=10.25, path=image_path)]
    candidate = GroundingCandidate(
        id="candidate-0001",
        anchor_scene_id="scene-0002",
        scene_ids=["scene-0002"],
        source_range=TimeRange(start_s=10.0004, end_s=20.0004),
        retrieval_score=1,
    )
    shot = ShotRequest(
        id="shot-beat-1",
        beat_id="beat-1",
        narration_text="Then every light went out.",
        story_content="The station falls into darkness.",
        visual_query="A station falling into darkness",
        mood="tense",
        target_duration_s=12,
        source_sequence_ids=["sequence-0001"],
        evidence_scene_ids=["scene-0002"],
    )
    response = GroundingDecision(
        matched=True,
        source_range=TimeRange(start_s=10.0, end_s=20.001),
        confidence=0.8,
        evidence_frame_ids=["frame-1"],
        rationale="The labeled frame supports the requested moment.",
    )
    completions = SimpleNamespace(
        create=lambda **kwargs: None,
    )

    async def create(**kwargs):
        message = SimpleNamespace(content=response.model_dump_json(), refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    completions.create = create
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    decision = asyncio.run(
        OpenAICompatibleGroundingModel(client=client).locate(shot, candidate, frames)
    )

    assert decision.source_range == candidate.source_range


def test_ffmpeg_grounding_extractor_labels_exact_timestamps(
    tmp_path: Path, monkeypatch
) -> None:
    video_path = tmp_path / "movie.mp4"
    video_path.write_bytes(b"fake movie")
    calls = []

    def fake_run(arguments, **kwargs):
        calls.append((arguments, kwargs))
        Image.new("RGB", (32, 20), "red").save(arguments[-1], format="JPEG")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("directorx.services.grounding.subprocess.run", fake_run)
    extractor = FFmpegGroundingFrameExtractor(max_image_dimension=24)

    frames = asyncio.run(
        extractor.extract(
            video_path,
            TimeRange(start_s=2, end_s=4),
            tmp_path / "frames",
            fps=1,
            max_frames=10,
            prefix="candidate-0001-coarse",
        )
    )

    assert [frame.timestamp_s for frame in frames] == [2, 3]
    assert all(frame.path.is_file() for frame in frames)
    assert [call[0][call[0].index("-ss") + 1] for call in calls] == [
        "2.000000",
        "3.000000",
    ]
    with Image.open(frames[0].path) as image:
        assert max(image.size) <= 24


def test_scene_retriever_keeps_candidate_coordinates_local_to_each_source(
    tmp_path: Path,
) -> None:
    from directorx.agents.grounding import SceneRetriever

    first_source = tmp_path / "a.mp4"
    second_source = tmp_path / "b.mp4"
    first_source.write_bytes(b"a")
    second_source.write_bytes(b"b")
    scenes = [
        Scene(
            id="source-01-scene-00000",
            source_range=TimeRange(start_s=0, end_s=10),
            source_video=first_source,
            caption="city traffic opening",
            short_summary="City traffic.",
        ),
        Scene(
            id="source-02-scene-00000",
            source_range=TimeRange(start_s=35, end_s=45),
            source_video=second_source,
            caption="city traffic ending",
            short_summary="City traffic second source.",
        ),
    ]
    provider = HashingEmbeddingProvider(dimension=32)
    search_path = tmp_path / "search.sqlite3"
    index = VideoIndex(
        video_path=first_source,
        duration_s=55,
        scenes=scenes,
        search_db_path=search_path,
    )
    embeddings = asyncio.run(
        provider.embed([scene_document(scene) for scene in scenes])
    )
    SceneSearchStore(search_path, provider).build(index, embeddings)
    summary = StorySummary(
        title="City",
        short_summary="Two shots.",
        sequences=[
            StorySequence(
                id="sequence-0001",
                title="First",
                short_summary="First",
                scene_ids=[scenes[0].id],
            ),
            StorySequence(
                id="sequence-0002",
                title="Second",
                short_summary="Second",
                scene_ids=[scenes[1].id],
            ),
        ],
        acts=[
            StoryAct(
                id="act-0001",
                title="Both",
                short_summary="Both",
                sequence_ids=["sequence-0001", "sequence-0002"],
            )
        ],
    )
    shot = ShotRequest(
        id="shot-00001",
        beat_id="beat-01",
        narration_text="A city scene.",
        story_content="A city scene.",
        visual_query="city",
        mood="busy",
        target_duration_s=5,
        source_sequence_ids=["sequence-0001", "sequence-0002"],
        evidence_scene_ids=["source-01-scene-00000", "source-02-scene-00000"],
    )

    candidates = asyncio.run(
        SceneRetriever(provider).search(
            shot,
            index,
            summary,
            limit=2,
            padding_s=1.0,
        )
    )

    by_anchor = {item.anchor_scene_id: item for item in candidates}
    assert by_anchor["source-01-scene-00000"].source_range == TimeRange(
        start_s=0, end_s=10
    )
    # Padding is clamped to the allowed range of the second source itself.
    assert by_anchor["source-02-scene-00000"].source_range == TimeRange(
        start_s=35, end_s=45
    )
    assert by_anchor["source-01-scene-00000"].source_video == first_source
    assert by_anchor["source-02-scene-00000"].source_video == second_source
    assert by_anchor["source-02-scene-00000"].scene_ids == ["source-02-scene-00000"]


def test_grounding_loader_enforces_declared_source_policy(tmp_path: Path) -> None:
    import json

    from directorx.coordination import AgentRole, ArtifactRef, TaskContext

    allowed, blocked = tmp_path / "allowed.mp4", tmp_path / "blocked.mp4"
    allowed.write_bytes(b"video")
    blocked.write_bytes(b"video")
    provider = HashingEmbeddingProvider(dimension=64)
    scenes = [
        Scene(
            id="allowed-scene",
            source_video=allowed,
            source_range=TimeRange(start_s=0, end_s=4),
            caption="allowed",
        ),
        Scene(
            id="blocked-scene",
            source_video=blocked,
            source_range=TimeRange(start_s=0, end_s=4),
            caption="blocked",
        ),
    ]
    index = VideoIndex(video_path=allowed, duration_s=8, scenes=scenes)
    search = tmp_path / "search.sqlite3"
    SceneSearchStore(search, provider).build(
        index, asyncio.run(provider.embed([scene_document(s) for s in scenes]))
    )
    (tmp_path / "index.json").write_text(index.model_dump_json(), encoding="utf-8")
    summary = StorySummary(
        title="Test",
        short_summary="Short",
        sequences=[
            StorySequence(
                id="sequence-0001",
                title="Scenes",
                short_summary="Allowed only",
                scene_ids=[s.id for s in scenes],
            )
        ],
        acts=[
            StoryAct(
                id="act-1",
                title="Act",
                short_summary="All",
                sequence_ids=["sequence-0001"],
                source_scene_ids=[s.id for s in scenes],
            )
        ],
    )
    (tmp_path / "story-summary.json").write_text(
        summary.model_dump_json(), encoding="utf-8"
    )
    storyboard = Storyboard(
        title="Test",
        logline="Shot",
        narrative_angle="visual",
        target_duration_s=2,
        beats=[
            StoryBeat(
                id="beat-1",
                purpose="show",
                story_content="story",
                visual_intent="visual",
                narration="hello",
                target_duration_s=2,
                mood="calm",
                source_sequence_ids=["sequence-0001"],
                evidence_scene_ids=["allowed-scene", "blocked-scene"],
            )
        ],
    )
    (tmp_path / "storyboard.json").write_text(
        storyboard.model_dump_json(), encoding="utf-8"
    )
    task = TaskContext(
        task_id="t",
        assignee=AgentRole.GROUNDING,
        objective="ground",
        input_artifacts=[
            ArtifactRef(name="video-index", path=tmp_path / "index.json"),
            ArtifactRef(name="scene-search-database", path=search),
            ArtifactRef(name="story-summary", path=tmp_path / "story-summary.json"),
            ArtifactRef(name="storyboard", path=tmp_path / "storyboard.json"),
        ],
        expected_output="grounding",
        acceptance_criteria=["valid result"],
    )
    original, _, _, _ = GroundingAgent._load_artifacts(task)
    assert {scene.id for scene in original.scenes} == {"allowed-scene", "blocked-scene"}
    policy = tmp_path / "source-policy.json"
    policy.write_text(
        json.dumps({"allowed_source_videos": [str(allowed.resolve())]}),
        encoding="utf-8",
    )
    task.input_artifacts.append(ArtifactRef(name="source-policy", path=policy))
    # With a story hierarchy limited to the allowed clip, the index excludes
    # the blocked clip at the actual grounding boundary, preserving local coords.
    allowed_summary = summary.model_copy(
        update={
            "sequences": [
                summary.sequences[0].model_copy(update={"scene_ids": ["allowed-scene"]})
            ],
            "acts": [
                summary.acts[0].model_copy(
                    update={"source_scene_ids": ["allowed-scene"]}
                )
            ],
        }
    )
    (tmp_path / "story-summary.json").write_text(
        allowed_summary.model_dump_json(), encoding="utf-8"
    )
    allowed_story = storyboard.model_copy(
        update={
            "beats": [
                storyboard.beats[0].model_copy(
                    update={"evidence_scene_ids": ["allowed-scene"]}
                )
            ]
        }
    )
    (tmp_path / "storyboard.json").write_text(
        allowed_story.model_dump_json(), encoding="utf-8"
    )
    filtered, filtered_summary, filtered_story, _ = GroundingAgent._load_artifacts(task)
    assert [scene.id for scene in filtered.scenes] == ["allowed-scene"]
    requests = GroundingAgent._shot_requests(
        filtered_story, filtered_summary, filtered, None
    )
    assert requests[0].evidence_scene_ids == ["allowed-scene"]
    policy.write_text(
        json.dumps({"allowed_source_videos": [str(blocked.resolve())]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown scene"):
        GroundingAgent._load_artifacts(task)
    (tmp_path / "story-summary.json").write_text(
        summary.model_dump_json(), encoding="utf-8"
    )
    (tmp_path / "storyboard.json").write_text(
        storyboard.model_dump_json(), encoding="utf-8"
    )
    policy.write_text(
        json.dumps(
            {"allowed_source_videos": [str(blocked.resolve()), str(allowed.resolve())]}
        ),
        encoding="utf-8",
    )
    restored, _, _, _ = GroundingAgent._load_artifacts(task)
    assert {scene.id for scene in restored.scenes} == {"allowed-scene", "blocked-scene"}

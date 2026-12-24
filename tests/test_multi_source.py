from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path

import pytest

from directorx.agents.editor import EditorAgent
from directorx.agents.render import RenderAgent
from directorx.core.models import (
    GroundedClip,
    GroundingManifest,
    MusicTrack,
    NarrationManifest,
    NarrationSegment,
    RenderPlan,
    Scene,
    SoundPlan,
    StoryBeat,
    Storyboard,
    TimelineBeat,
    TimeRange,
    VideoIndex,
)
from directorx.indexing.indexer import merge_video_indexes
from directorx.rendering.ffmpeg import FFmpegRenderer


def test_merge_video_indexes_namespaces_scenes_and_preserves_source_paths() -> None:
    first_source = Path("/footage/a.mp4")
    second_source = Path("/footage/b.mp4")
    first = VideoIndex(
        video_path=first_source,
        duration_s=10.0,
        scenes=[
            Scene(
                id="scene-00000",
                source_range=TimeRange(start_s=0, end_s=5),
                caption="Opening",
                short_summary="Opening",
            )
        ],
    )
    second = VideoIndex(
        video_path=second_source,
        duration_s=12.0,
        scenes=[
            Scene(
                id="scene-00000",
                source_range=TimeRange(start_s=0, end_s=6),
                caption="Second source opening",
                short_summary="Second source opening",
            )
        ],
    )

    merged = merge_video_indexes([first, second])

    assert merged.video_path == first_source
    assert merged.duration_s == 22.0
    assert [scene.id for scene in merged.scenes] == [
        "source-01-scene-00000",
        "source-02-scene-00000",
    ]
    assert [scene.source_video for scene in merged.scenes] == [
        first_source,
        second_source,
    ]


def test_ffmpeg_renderer_uses_one_input_per_source_and_offsets_audio(
    tmp_path: Path,
) -> None:
    first_source = tmp_path / "a.mp4"
    second_source = tmp_path / "b.mp4"
    music = tmp_path / "music.wav"
    audio = tmp_path / "voice.wav"
    first_source.write_bytes(b"a")
    second_source.write_bytes(b"b")
    music.write_bytes(b"music")
    audio.write_bytes(b"voice")
    clips = [
        GroundedClip(
            shot_id="shot-1",
            beat_id="beat-1",
            source_scene_ids=["scene-1"],
            source_range=TimeRange(start_s=0, end_s=1),
            source_video=first_source,
            target_duration_s=1,
            confidence=1,
            evidence_frame_ids=["frame-1"],
            evidence_timestamps_s=[0.5],
            rationale="first",
        ),
        GroundedClip(
            shot_id="shot-2",
            beat_id="beat-2",
            source_scene_ids=["scene-2"],
            source_range=TimeRange(start_s=2, end_s=3),
            source_video=second_source,
            target_duration_s=1,
            confidence=1,
            evidence_frame_ids=["frame-2"],
            evidence_timestamps_s=[2.5],
            rationale="second",
        ),
    ]
    plan = RenderPlan(
        source_video=first_source,
        clips=clips,
        beats=[
            TimelineBeat(
                beat_id="beat-1",
                clip_ids=["shot-1"],
                start_s=0,
                duration_s=1,
                narration_duration_s=1,
            ),
            TimelineBeat(
                beat_id="beat-2",
                clip_ids=["shot-2"],
                start_s=1,
                duration_s=1,
                narration_duration_s=1,
            ),
        ],
        narration=[
            NarrationSegment(
                beat_id="beat-1",
                text="First",
                audio_path=audio,
                target_duration_s=1,
                duration_s=1,
            ),
            NarrationSegment(
                beat_id="beat-2",
                text="Second",
                audio_path=audio,
                target_duration_s=1,
                duration_s=1,
            ),
        ],
        sound=SoundPlan(
            track=MusicTrack(path=music, title="Music", duration_s=2),
            target_duration_s=2,
            match_score=0.5,
            selection_rationale="test",
        ),
        output_path=tmp_path / "final.mp4",
        target_duration_s=2,
    )

    command = FFmpegRenderer().command(plan)
    joined = " ".join(command)

    assert command.count(str(first_source)) == 1
    assert command.count(str(second_source)) == 1
    assert "[0:v]trim=start=0.000000" in joined
    assert "[1:v]trim=start=2.000000" in joined
    assert "[2:a]aresample=48000" in joined
    assert "[3:a]aresample=48000" in joined
    assert command.count("-stream_loop") == 1


def test_editor_keeps_multi_source_clips_and_checks_chronology_per_source(
    tmp_path: Path,
) -> None:
    first = tmp_path / "a.mp4"
    second = tmp_path / "b.mp4"
    first.write_bytes(b"a")
    second.write_bytes(b"b")
    storyboard = Storyboard(
        title="Two sources",
        logline="A and B",
        narrative_angle="Contrast",
        full_narration="First. Second.",
        beats=[
            StoryBeat(
                id="beat-1",
                purpose="First",
                story_content="First event.",
                narration="First.",
                visual_intent="First shot",
                mood="calm",
                target_duration_s=4,
                source_sequence_ids=["sequence-0001"],
                evidence_scene_ids=["scene-0001"],
            ),
            StoryBeat(
                id="beat-2",
                purpose="Second",
                story_content="Second event.",
                narration="Second.",
                visual_intent="Second shot",
                mood="tense",
                target_duration_s=4,
                source_sequence_ids=["sequence-0002"],
                evidence_scene_ids=["scene-0002"],
            ),
        ],
        target_duration_s=8,
    )
    narration = NarrationManifest(
        segments=[
            NarrationSegment(
                beat_id=beat_id,
                text=text,
                audio_path=tmp_path / f"{beat_id}.wav",
                target_duration_s=4,
                duration_s=3,
            )
            for beat_id, text in (("beat-1", "First."), ("beat-2", "Second."))
        ],
        target_duration_s=8,
        duration_s=6,
    )
    clips = [
        GroundedClip(
            shot_id="shot-1",
            beat_id="beat-1",
            source_scene_ids=["scene-1"],
            source_range=TimeRange(start_s=0, end_s=4),
            source_video=first,
            target_duration_s=4,
            confidence=1,
            evidence_frame_ids=["frame-1"],
            evidence_timestamps_s=[0.5],
            rationale="first",
        ),
        GroundedClip(
            shot_id="shot-2",
            beat_id="beat-2",
            source_scene_ids=["scene-2"],
            source_range=TimeRange(start_s=0, end_s=4),
            source_video=second,
            target_duration_s=4,
            confidence=1,
            evidence_frame_ids=["frame-2"],
            evidence_timestamps_s=[0.5],
            rationale="second",
        ),
    ]
    grounding = GroundingManifest(
        source_video=first,
        clips=clips,
        target_duration_s=8,
        source_duration_s=8,
    )
    sound = SoundPlan(
        track=MusicTrack(path=tmp_path / "music.wav", title="Music", duration_s=8),
        target_duration_s=8,
        match_score=0.5,
        selection_rationale="test",
    )
    (tmp_path / "music.wav").write_bytes(b"music")
    for beat_id in ("beat-1", "beat-2"):
        (tmp_path / f"{beat_id}.wav").write_bytes(b"wav")

    timeline = EditorAgent().run(storyboard, grounding, narration, sound)

    assert [clip.source_video for clip in timeline.clips] == [first, second]

    reverse_chronology_clips = [
        clips[0].model_copy(update={"source_range": TimeRange(start_s=4, end_s=8)}),
        clips[1],
        clips[0].model_copy(
            update={
                "shot_id": "shot-3",
                "source_range": TimeRange(start_s=0, end_s=4),
            }
        ),
    ]
    # The three clips each fit; only the first source goes backwards in time.
    with pytest.raises(ValueError, match="per source"):
        EditorAgent().run(
            storyboard,
            grounding.model_copy(update={"clips": reverse_chronology_clips}),
            narration,
            sound,
        )


def test_render_plan_requires_every_source_video(tmp_path: Path) -> None:
    first = tmp_path / "a.mp4"
    first.write_bytes(b"a")
    clip = GroundedClip(
        shot_id="shot-1",
        beat_id="beat-1",
        source_scene_ids=["scene-1"],
        source_range=TimeRange(start_s=0, end_s=1),
        source_video=tmp_path / "missing.mp4",
        target_duration_s=1,
        confidence=1,
        evidence_frame_ids=["frame-1"],
        evidence_timestamps_s=[0.5],
        rationale="first",
    )
    narration = NarrationManifest(
        segments=[
            NarrationSegment(
                beat_id="beat-1",
                text="Narration",
                audio_path=tmp_path / "voice.wav",
                target_duration_s=1,
                duration_s=1,
            )
        ],
        target_duration_s=1,
        duration_s=1,
    )
    sound = SoundPlan(
        track=MusicTrack(path=tmp_path / "music.wav", title="Music", duration_s=1),
        target_duration_s=1,
        match_score=0.5,
        selection_rationale="test",
    )
    for path in (
        tmp_path / "voice.wav",
        tmp_path / "music.wav",
    ):
        path.write_bytes(b"media")
    with pytest.raises(FileNotFoundError):
        RenderAgent._build_plan(
            GroundingManifest(
                source_video=first,
                clips=[clip],
                target_duration_s=1,
                source_duration_s=1,
            ),
            narration,
            sound,
            tmp_path / "final.mp4",
        )


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="FFmpeg and ffprobe are required",
)
def test_ffmpeg_renderer_outputs_a_valid_mp4_from_two_sources(tmp_path: Path) -> None:
    inputs = []
    for name, color in (("a.mp4", "red"), ("b.mp4", "blue")):
        path = tmp_path / name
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
                f"color=c={color}:s=160x90:r=10:d=1",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(path),
            ],
            check=True,
        )
        inputs.append(path)
    music = tmp_path / "music.wav"
    voice = tmp_path / "voice.wav"
    for path, frequency in ((music, 220), (voice, 440)):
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
                f"sine=frequency={frequency}:duration=2",
                "-c:a",
                "pcm_s16le",
                str(path),
            ],
            check=True,
        )
    clips = [
        GroundedClip(
            shot_id=f"shot-{index}",
            beat_id=f"beat-{index}",
            source_scene_ids=[f"scene-{index}"],
            source_range=TimeRange(start_s=0, end_s=1),
            source_video=source,
            target_duration_s=1,
            confidence=1,
            evidence_frame_ids=[f"frame-{index}"],
            evidence_timestamps_s=[0.2],
            rationale="test",
        )
        for index, source in enumerate(inputs, start=1)
    ]
    narration = NarrationManifest(
        segments=[
            NarrationSegment(
                beat_id=f"beat-{index}",
                text="test",
                audio_path=voice,
                target_duration_s=1,
                duration_s=1,
            )
            for index in (1, 2)
        ],
        target_duration_s=2,
        duration_s=2,
    )
    output = tmp_path / "final.mp4"
    plan = RenderPlan(
        source_video=inputs[0],
        clips=clips,
        beats=[
            TimelineBeat(
                beat_id="beat-1",
                clip_ids=["shot-1"],
                start_s=0,
                duration_s=1,
                narration_duration_s=1,
            ),
            TimelineBeat(
                beat_id="beat-2",
                clip_ids=["shot-2"],
                start_s=1,
                duration_s=1,
                narration_duration_s=1,
            ),
        ],
        narration=narration.segments,
        sound=SoundPlan(
            track=MusicTrack(path=music, title="Music", duration_s=2),
            target_duration_s=2,
            match_score=0.5,
            selection_rationale="test",
        ),
        output_path=output,
        target_duration_s=2,
    )

    rendered = asyncio.run(FFmpegRenderer(width=160, height=90, fps=10).render(plan))

    assert rendered == output
    assert output.stat().st_size > 0
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nokey=1:noprint_wrappers=1",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert float(probe.stdout.strip()) == pytest.approx(2.0, abs=0.3)


class _Captioner:
    def __init__(self) -> None:
        self.calls = 0

    async def caption_batch(self, scenes):
        self.calls += 1
        return {scene.id: f"caption {scene.id}" for scene in scenes}


class _Tagger:
    def __init__(self) -> None:
        self.calls = 0

    async def tag_batch(self, scenes):
        self.calls += 1
        from directorx.core.models import SceneTags

        return {
            scene.id: SceneTags(
                caption=f"cap {scene.id}", short_summary=f"sum {scene.id}"
            )
            for scene in scenes
        }


class _SingleShotDetector:
    async def detect(self, video_path: Path, duration_s: float):
        from directorx.core.models import Shot

        return [
            Shot(id="shot-00000", source_range=TimeRange(start_s=0, end_s=duration_s))
        ]


class _NoDialogue:
    async def transcribe(self, video_path: Path):
        return []


class _NoKeyframes:
    async def extract(self, video_path: Path, shots, output_dir: Path):
        return {}


class _GroupAll:
    async def group(self, shots):
        from directorx.core.models import Scene

        return [
            Scene(
                id="scene-00000",
                source_range=TimeRange(
                    start_s=min(shot.source_range.start_s for shot in shots),
                    end_s=max(shot.source_range.end_s for shot in shots),
                ),
                caption="seen",
            )
        ]


def test_multi_source_index_builds_namespace_search_and_reuses_cache(
    tmp_path: Path,
) -> None:
    from directorx.indexing import HashingEmbeddingProvider, HybridVideoIndexer

    first = tmp_path / "a.mp4"
    second = tmp_path / "b.mp4"
    first.write_bytes(b"first source")
    second.write_bytes(b"second source")
    captioner = _Captioner()
    tagger = _Tagger()
    indexer = HybridVideoIndexer(
        cache_dir=tmp_path / "cache",
        shot_detector=_SingleShotDetector(),
        scene_grouper=_GroupAll(),
        transcriber=_NoDialogue(),
        keyframe_extractor=_NoKeyframes(),
        captioner=captioner,
        tagger=tagger,
        embedding_provider=HashingEmbeddingProvider(dimension=32),
    )
    # The fake indexer below bypasses ffprobe by patching _probe_duration.
    import directorx.indexing.indexer as indexer_module

    original_probe = indexer_module._probe_duration
    indexer_module._probe_duration = lambda path: 4.0 if path == first else 6.0
    try:
        first_index = asyncio.run(indexer.build_many([first, second]))
        second_index = asyncio.run(indexer.build_many([first, second]))
    finally:
        indexer_module._probe_duration = original_probe

    assert [scene.id for scene in first_index.scenes] == [
        "source-01-scene-00000",
        "source-02-scene-00000",
    ]
    assert first_index.duration_s == 10.0
    assert first_index.search_db_path is not None
    assert first_index.search_db_path.is_file()
    assert second_index.search_db_path == first_index.search_db_path
    assert captioner.calls == 2
    assert tagger.calls == 2


def test_workflow_keeps_all_source_videos_through_resume(tmp_path: Path) -> None:
    from directorx.workflow import DirectorWorkflow
    from tests.test_workflow import FakeDirector

    first = tmp_path / "a.mp4"
    second = tmp_path / "b.mp4"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    director = FakeDirector(tmp_path / "coordination", blocked_stage="grounding")
    workflow = DirectorWorkflow(
        director,
        artifacts_dir=tmp_path / "artifacts",
        checkpoint_path=tmp_path / "checkpoints.sqlite3",
    )
    first_state = asyncio.run(
        workflow.run(
            project_id="multi-resume",
            video_path=[first, second],
            brief="Both sources",
            target_duration_s=4,
        )
    )

    assert first_state["video_paths"] == [
        str(first.resolve()),
        str(second.resolve()),
    ]
    assert first_state["statuses"]["grounding"] == "blocked"

    director.blocked_stage = None
    director.calls.clear()
    resumed = asyncio.run(workflow.run(project_id="multi-resume", resume=True))

    assert resumed["video_paths"] == [
        str(first.resolve()),
        str(second.resolve()),
    ]
    assert resumed["statuses"]["review"] == "completed"
    assert "footage" not in director.calls


def test_inspect_scene_keeps_neighbors_within_each_source_of_a_merged_index(
    tmp_path: Path,
) -> None:
    from directorx.indexing import (
        HashingEmbeddingProvider,
        SceneSearchStore,
        SceneSearchTools,
    )
    from directorx.indexing.store import scene_document

    first = tmp_path / "a.mp4"
    second = tmp_path / "b.mp4"
    first.write_bytes(b"a")
    second.write_bytes(b"b")
    scenes = [
        Scene(
            id="source-01-scene-00000",
            source_range=TimeRange(start_s=1, end_s=5),
            source_video=first,
            caption="first A",
            short_summary="first A",
        ),
        Scene(
            id="source-01-scene-00001",
            source_range=TimeRange(start_s=6, end_s=10),
            source_video=first,
            caption="second A",
            short_summary="second A",
        ),
        Scene(
            id="source-02-scene-00000",
            source_range=TimeRange(start_s=1, end_s=5),
            source_video=second,
            caption="first B",
            short_summary="first B",
        ),
    ]
    provider = HashingEmbeddingProvider(dimension=32)
    path = tmp_path / "search.sqlite3"
    index = VideoIndex(video_path=first, duration_s=10, scenes=scenes)
    embeddings = asyncio.run(
        provider.embed([scene_document(scene) for scene in scenes])
    )
    SceneSearchStore(path, provider).build(index, embeddings)
    tools = SceneSearchTools(SceneSearchStore(path, provider))

    middle = tools.inspect_scene("source-01-scene-00001")
    assert middle.previous_scene_id == "source-01-scene-00000"
    assert middle.next_scene_id is None
    other = tools.inspect_scene("source-02-scene-00000")
    assert other.previous_scene_id is None
    assert other.next_scene_id is None

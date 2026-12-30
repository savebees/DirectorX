from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path

import pytest

from directorx.agents import RenderAgent
from directorx.coordination import (
    AgentRole,
    ArtifactRef,
    CoordinationRuntime,
    TaskContext,
)
from directorx.core.models import (
    GroundedClip,
    GroundingManifest,
    MusicTrack,
    NarrationManifest,
    NarrationSegment,
    RenderPlan,
    SoundPlan,
    TimelineBeat,
    TimeRange,
)
from directorx.rendering.ffmpeg import FFmpegRenderer


class FakeRenderEngine:
    async def render(self, plan):
        plan.output_path.write_bytes(b"fake mp4")
        return plan.output_path


def _inputs(tmp_path: Path, beats: tuple[str, ...] = ("beat-1", "beat-2")):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    music = tmp_path / "music.wav"
    music.write_bytes(b"music")
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    segments = []
    clips = []
    for index, beat_id in enumerate(beats):
        audio = audio_dir / f"{beat_id}.wav"
        audio.write_bytes(b"wav")
        segments.append(
            NarrationSegment(
                beat_id=beat_id,
                text=f"Narration {beat_id}",
                audio_path=audio,
                target_duration_s=1,
                duration_s=1,
            )
        )
        clips.append(
            GroundedClip(
                shot_id=f"shot-{index + 1}",
                beat_id=beat_id,
                source_scene_ids=[f"scene-{index + 1}"],
                source_range=TimeRange(start_s=index, end_s=index + 1),
                target_duration_s=1,
                confidence=0.9,
                evidence_frame_ids=[f"frame-{index + 1}"],
                evidence_timestamps_s=[index + 0.5],
                rationale="test",
            )
        )
    grounding_path = tmp_path / "grounding.json"
    grounding_path.write_text(
        GroundingManifest(
            source_video=source,
            clips=clips,
            target_duration_s=len(beats),
            source_duration_s=10,
        ).model_dump_json(),
        encoding="utf-8",
    )
    narration_path = tmp_path / "narration.json"
    narration_path.write_text(
        NarrationManifest(
            segments=segments,
            target_duration_s=len(beats),
            duration_s=len(beats),
        ).model_dump_json(),
        encoding="utf-8",
    )
    sound_path = tmp_path / "sound-plan.json"
    sound_path.write_text(
        SoundPlan(
            track=MusicTrack(path=music, title="Test", duration_s=2),
            target_duration_s=len(beats),
            match_score=0.5,
            selection_rationale="test",
        ).model_dump_json(),
        encoding="utf-8",
    )
    task = TaskContext(
        task_id="render-test",
        assignee=AgentRole.RENDER,
        objective="Render the video",
        input_artifacts=[
            ArtifactRef(name="grounding-manifest", path=grounding_path),
            ArtifactRef(name="narration-manifest", path=narration_path),
            ArtifactRef(name="sound-plan", path=sound_path),
        ],
        expected_output="final.mp4",
        acceptance_criteria=["A playable video exists"],
    )
    return task, source, music, segments, clips


def test_render_agent_publishes_video_atomically(tmp_path: Path) -> None:
    task, *_ = _inputs(tmp_path)
    runtime = CoordinationRuntime(tmp_path / "coordination")
    runtime.delegate(AgentRole.DIRECTOR, task)
    output_dir = tmp_path / "artifacts"

    result = asyncio.run(
        RenderAgent(FakeRenderEngine()).run_task(task, runtime, output_dir)
    )

    assert result.status == "completed"
    assert result.output_artifacts == [
        ArtifactRef(name="rendered-video", path=output_dir / "final.mp4"),
        ArtifactRef(name="subtitles", path=output_dir / "subtitles.srt"),
    ]
    assert (output_dir / "final.mp4").read_bytes() == b"fake mp4"
    assert "Narration beat-1" in (output_dir / "subtitles.srt").read_text()
    assert not list(output_dir.glob(".render.*"))


def test_render_preserves_planned_timing_and_extends_for_long_narration(
    tmp_path: Path,
) -> None:
    task, *_ = _inputs(tmp_path, ("beat-1",))
    narration_path = task.input_artifacts[1].path
    manifest = NarrationManifest.model_validate_json(narration_path.read_text())
    manifest.segments[0].duration_s = 1.4
    manifest.duration_s = 1.4
    narration_path.write_text(manifest.model_dump_json(), encoding="utf-8")
    seen: list[float] = []

    class InspectingEngine(FakeRenderEngine):
        async def render(self, plan):
            seen.append(plan.clips[0].target_duration_s)
            return await super().render(plan)

    runtime = CoordinationRuntime(tmp_path / "coordination")
    runtime.delegate(AgentRole.DIRECTOR, task)
    result = asyncio.run(
        RenderAgent(InspectingEngine()).run_task(task, runtime, tmp_path / "artifacts")
    )

    assert result.status == "completed"
    assert seen == [1.4]


def test_render_preserves_longer_visual_target_and_pads_short_narration(
    tmp_path: Path,
) -> None:
    task, *_ = _inputs(tmp_path, ("beat-1",))
    grounding = GroundingManifest.model_validate_json(
        task.input_artifacts[0].path.read_text()
    )
    grounding.clips[0].target_duration_s = 2
    grounding.target_duration_s = 2
    task.input_artifacts[0].path.write_text(
        grounding.model_dump_json(), encoding="utf-8"
    )
    narration = NarrationManifest.model_validate_json(
        task.input_artifacts[1].path.read_text()
    )
    narration.segments[0].target_duration_s = 2
    narration.target_duration_s = 2
    task.input_artifacts[1].path.write_text(
        narration.model_dump_json(), encoding="utf-8"
    )

    plan = RenderAgent._build_plan(
        grounding,
        narration,
        SoundPlan.model_validate_json(task.input_artifacts[2].path.read_text()),
        tmp_path / "final.mp4",
    )
    command = FFmpegRenderer().command(plan)

    assert plan.duration_s == 2
    assert "apad=pad_dur=1.000000" in " ".join(command)
    assert "atrim=duration=2.000000[n0]" in " ".join(command)


def test_render_agent_blocks_mismatched_beats(tmp_path: Path) -> None:
    task, *_ = _inputs(tmp_path, ("beat-1",))
    narration_path = task.input_artifacts[1].path
    manifest = NarrationManifest.model_validate_json(narration_path.read_text())
    manifest.segments.append(
        manifest.segments[0].model_copy(update={"beat_id": "beat-2"})
    )
    manifest.duration_s = 2
    manifest.target_duration_s = 2
    narration_path.write_text(manifest.model_dump_json(), encoding="utf-8")
    runtime = CoordinationRuntime(tmp_path / "coordination")
    runtime.delegate(AgentRole.DIRECTOR, task)

    result = asyncio.run(
        RenderAgent(FakeRenderEngine()).run_task(task, runtime, tmp_path / "artifacts")
    )

    assert result.status == "blocked"
    assert "same beats" in result.summary


def test_render_agent_blocks_existing_output(tmp_path: Path) -> None:
    task, *_ = _inputs(tmp_path)
    runtime = CoordinationRuntime(tmp_path / "coordination")
    runtime.delegate(AgentRole.DIRECTOR, task)
    output_dir = tmp_path / "artifacts"
    output_dir.mkdir()
    (output_dir / "final.mp4").write_bytes(b"keep")

    result = asyncio.run(
        RenderAgent(FakeRenderEngine()).run_task(task, runtime, output_dir)
    )

    assert result.status == "blocked"
    assert (output_dir / "final.mp4").read_bytes() == b"keep"


def test_render_writes_subtitles_on_the_visual_timeline(tmp_path: Path) -> None:
    task, *_ = _inputs(tmp_path)
    grounding = GroundingManifest.model_validate_json(
        task.input_artifacts[0].path.read_text()
    )
    narration = NarrationManifest.model_validate_json(
        task.input_artifacts[1].path.read_text()
    )
    sound = SoundPlan.model_validate_json(task.input_artifacts[2].path.read_text())
    plan = RenderAgent._build_plan(grounding, narration, sound, tmp_path / "final.mp4")
    subtitle_path = tmp_path / "subtitles.srt"

    RenderAgent._write_subtitles(plan, subtitle_path)

    assert subtitle_path.read_text(encoding="utf-8") == (
        "1\n00:00:00,000 --> 00:00:01,000\nNarration beat-1\n\n"
        "2\n00:00:01,000 --> 00:00:02,000\nNarration beat-2\n"
    )


def test_render_skips_subtitles_and_inserts_silence_for_visual_only_beat(
    tmp_path: Path,
) -> None:
    task, *_ = _inputs(tmp_path)
    grounding = GroundingManifest.model_validate_json(
        task.input_artifacts[0].path.read_text()
    )
    narration = NarrationManifest.model_validate_json(
        task.input_artifacts[1].path.read_text()
    )
    sound = SoundPlan.model_validate_json(task.input_artifacts[2].path.read_text())
    plan = RenderAgent._build_plan(grounding, narration, sound, tmp_path / "final.mp4")
    plan = plan.model_copy(update={"narration": plan.narration[:1]})
    subtitle_path = tmp_path / "subtitles.srt"

    RenderAgent._write_subtitles(plan, subtitle_path)
    command = " ".join(FFmpegRenderer().command(plan))

    assert "Narration beat-1" in subtitle_path.read_text(encoding="utf-8")
    assert "Narration beat-2" not in subtitle_path.read_text(encoding="utf-8")
    assert "anullsrc=r=48000:cl=mono,atrim=duration=1.000000" in command


def test_render_agent_blocks_missing_audio(tmp_path: Path) -> None:
    task, *_ = _inputs(tmp_path, ("beat-1",))
    narration_path = task.input_artifacts[1].path
    manifest = NarrationManifest.model_validate_json(narration_path.read_text())
    manifest.segments[0].audio_path.unlink()
    narration_path.write_text(manifest.model_dump_json(), encoding="utf-8")
    runtime = CoordinationRuntime(tmp_path / "coordination")
    runtime.delegate(AgentRole.DIRECTOR, task)

    result = asyncio.run(
        RenderAgent(FakeRenderEngine()).run_task(task, runtime, tmp_path / "artifacts")
    )

    assert result.status == "blocked"
    assert "wav" in result.summary


def test_ffmpeg_command_pads_short_source_clips(tmp_path: Path) -> None:
    task, *_ = _inputs(tmp_path, ("beat-1",))
    plan = RenderAgent._build_plan(
        GroundingManifest.model_validate_json(task.input_artifacts[0].path.read_text()),
        NarrationManifest.model_validate_json(task.input_artifacts[1].path.read_text()),
        SoundPlan.model_validate_json(task.input_artifacts[2].path.read_text()),
        tmp_path / "final.mp4",
    )
    plan.clips[0].source_range = TimeRange(start_s=0, end_s=0.25)
    plan.clips[0].target_duration_s = 1
    command = FFmpegRenderer().command(plan)
    joined = " ".join(command)
    assert "tpad=stop_mode=clone" in joined
    assert "trim=duration=1.000000" in joined


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="FFmpeg and ffprobe are required",
)
def test_ffmpeg_renderer_produces_video_with_target_duration(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    music = tmp_path / "music.wav"
    audio = tmp_path / "voice.wav"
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
            "color=c=blue:s=320x240:r=10:d=0.5",
            "-c:v",
            "libx264",
            str(source),
        ],
        check=True,
    )
    for path, frequency in ((music, 220), (audio, 440)):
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
                f"sine=frequency={frequency}:duration=1",
                "-c:a",
                "pcm_s16le",
                str(path),
            ],
            check=True,
        )
    clip = GroundedClip(
        shot_id="shot-1",
        beat_id="beat-1",
        source_scene_ids=["scene-1"],
        source_range=TimeRange(start_s=0, end_s=0.5),
        target_duration_s=1,
        confidence=1,
        evidence_frame_ids=["frame-1"],
        evidence_timestamps_s=[0.25],
        rationale="test",
    )
    segment = NarrationSegment(
        beat_id="beat-1",
        text="test",
        audio_path=audio,
        target_duration_s=1,
        duration_s=1,
    )
    plan = RenderPlan(
        source_video=source,
        clips=[clip],
        beats=[
            TimelineBeat(
                beat_id="beat-1",
                clip_ids=["shot-1"],
                start_s=0,
                duration_s=1,
                narration_duration_s=1,
            )
        ],
        narration=[segment],
        sound=SoundPlan(
            track=MusicTrack(path=music, title="Test", duration_s=1),
            target_duration_s=1,
            match_score=0,
            selection_rationale="test",
        ),
        output_path=tmp_path / "final.mp4",
        target_duration_s=1,
    )
    asyncio.run(FFmpegRenderer(width=320, height=240, fps=10).render(plan))
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(plan.output_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert float(probe.stdout.strip()) == pytest.approx(1, abs=0.15)


def test_ffmpeg_renderer_uses_the_configured_subtitle_font(tmp_path: Path) -> None:
    task, *_ = _inputs(tmp_path)
    grounding = GroundingManifest.model_validate_json(
        task.input_artifacts[0].path.read_text()
    )
    narration = NarrationManifest.model_validate_json(
        task.input_artifacts[1].path.read_text()
    )
    sound = SoundPlan.model_validate_json(task.input_artifacts[2].path.read_text())
    plan = RenderAgent._build_plan(grounding, narration, sound, tmp_path / "final.mp4")
    plan = plan.model_copy(update={"subtitle_path": tmp_path / "subtitles.srt"})

    command = " ".join(FFmpegRenderer(subtitle_font="Noto Sans CJK SC").command(plan))

    assert "FontName=Noto Sans CJK SC,FontSize=22" in command
    assert "Hiragino Sans GB" not in command


def test_ffmpeg_renderer_rejects_a_font_family_with_filter_separators() -> None:
    with pytest.raises(ValueError, match="subtitle_font"):
        FFmpegRenderer(subtitle_font="Noto Sans CJK SC,FontSize=99")


def test_subtitle_style_is_orientation_aware_and_configurable(tmp_path: Path) -> None:
    task, *_ = _inputs(tmp_path)
    grounding = GroundingManifest.model_validate_json(
        task.input_artifacts[0].path.read_text()
    )
    narration = NarrationManifest.model_validate_json(
        task.input_artifacts[1].path.read_text()
    )
    sound = SoundPlan.model_validate_json(task.input_artifacts[2].path.read_text())
    plan = RenderAgent._build_plan(grounding, narration, sound, tmp_path / "final.mp4")
    plan = plan.model_copy(update={"subtitle_path": tmp_path / "subtitles.srt"})

    landscape = " ".join(FFmpegRenderer(width=1920, height=1080).command(plan))
    portrait = " ".join(FFmpegRenderer(width=1080, height=1920).command(plan))
    custom = " ".join(
        FFmpegRenderer(
            subtitle_font_size=30,
            subtitle_margin_v=80,
            subtitle_outline=3,
            subtitle_shadow=1,
            subtitle_color="#FFCC00",
            subtitle_alignment=2,
        ).command(plan)
    )

    assert "FontSize=22" in landscape and "MarginV=55" in landscape
    assert "FontSize=28" in portrait and "MarginV=100" in portrait
    assert "PrimaryColour=&H00FFCC00" in custom
    assert "FontSize=30" in custom and "Outline=3" in custom and "Shadow=1" in custom


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"subtitle_font_size": 0}, "subtitle_font_size"),
        ({"subtitle_margin_v": -1}, "subtitle_margin_v"),
        ({"subtitle_outline": -1}, "outline"),
        ({"subtitle_shadow": -1}, "shadow"),
        ({"subtitle_alignment": 13}, "subtitle_alignment"),
        ({"subtitle_color": "white"}, "subtitle_color"),
        ({"subtitle_color": "#GGGGGG"}, "subtitle_color"),
    ],
)
def test_subtitle_style_rejects_invalid_values(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        FFmpegRenderer(**kwargs)


def test_render_cache_reuses_exact_output_and_invalidates_changed_inputs(
    tmp_path: Path,
) -> None:
    import json

    from directorx.services.reuse_cache import RenderCache

    task, source, music, segments, clips = _inputs(tmp_path)
    runtime = CoordinationRuntime(tmp_path / "coordination")
    runtime.delegate(AgentRole.DIRECTOR, task)

    class CountingEngine(FakeRenderEngine):
        def __init__(self):
            self.calls = 0

        async def render(self, plan):
            self.calls += 1
            return await super().render(plan)

    def another_task(tag):
        next_task = task.model_copy(update={"task_id": f"render-{tag}"})
        runtime.delegate(AgentRole.DIRECTOR, next_task)
        return next_task

    engine = CountingEngine()
    cache = RenderCache(tmp_path / "cache")
    agent = RenderAgent(engine)
    agent.render_cache = cache
    first = asyncio.run(agent.run_task(task, runtime, tmp_path / "out1"))
    assert first.status == "completed" and engine.calls == 1
    second = asyncio.run(
        agent.run_task(another_task("second"), runtime, tmp_path / "out2")
    )
    assert second.status == "completed" and engine.calls == 1
    assert (tmp_path / "out2/final.mp4").read_bytes() == (
        tmp_path / "out1/final.mp4"
    ).read_bytes()
    assert (tmp_path / "out2/subtitles.srt").read_text() == (
        tmp_path / "out1/subtitles.srt"
    ).read_text()
    assert cache.hits == 1
    # Changing an input's bytes invalidates the exact-render key even when the
    # filename and timestamp remain unchanged.
    original = segments[0].audio_path.read_bytes()
    segments[0].audio_path.write_bytes(original + b"changed")
    third = asyncio.run(
        agent.run_task(another_task("third"), runtime, tmp_path / "out3")
    )
    assert third.status == "completed" and engine.calls == 2 and cache.hits == 1
    # Tampering with a cached artifact is detected and re-rendered, not served.
    cache_key = json.loads((tmp_path / "out3/render-cache.json").read_text())["key"]
    cached_mp4 = tmp_path / "cache" / f"{cache_key}.mp4"
    good = cached_mp4.read_bytes()
    cached_mp4.write_bytes(b"corrupt")
    fourth = asyncio.run(
        agent.run_task(another_task("fourth"), runtime, tmp_path / "out4")
    )
    assert fourth.status == "completed" and engine.calls == 3
    assert (tmp_path / "out4/final.mp4").read_bytes() == good
    # Rendering settings are part of the key.
    other_style = RenderAgent(engine, subtitle_font_size=34)
    other_style.render_cache = cache
    asyncio.run(other_style.run_task(another_task("fifth"), runtime, tmp_path / "out5"))
    assert engine.calls == 4

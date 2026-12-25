from __future__ import annotations

from pathlib import Path

import pytest

from directorx.core.models import (
    EditTimeline,
    GroundedClip,
    MusicTrack,
    NarrationManifest,
    NarrationSegment,
    ReviewContext,
    SoundPlan,
    StoryBeat,
    Storyboard,
    TimelineBeat,
    TimeRange,
)
from directorx.rendering.review_context import build_review_context


def _storyboard() -> Storyboard:
    return Storyboard(
        title="Harbor Dawn",
        logline="A quiet harbor wakes.",
        narrative_angle="A calm but hopeful morning.",
        full_narration="Fog lifts. Boats return.",
        beats=[
            StoryBeat(
                id="b1",
                purpose="Establish place",
                story_content="Fog over harbor",
                narration="Fog lifts.",
                visual_intent="Sunrise over harbor",
                mood="calm",
                target_duration_s=4.0,
                source_sequence_ids=["s1"],
                evidence_scene_ids=["e1"],
            ),
            StoryBeat(
                id="b2",
                purpose="Return",
                story_content="Boats return",
                narration="Boats return.",
                visual_intent="Boats entering harbor",
                mood="hopeful",
                target_duration_s=5.0,
                source_sequence_ids=["s2"],
                evidence_scene_ids=["e2"],
            ),
        ],
        target_duration_s=9.0,
    )


def _timeline(tmp_path: Path) -> EditTimeline:
    return EditTimeline(
        source_video=tmp_path / "source.mp4",
        clips=[
            GroundedClip(
                shot_id="clip-1",
                beat_id="b1",
                source_range=TimeRange(start_s=0, end_s=4),
                target_duration_s=4,
                source_scene_ids=["s1"],
                confidence=0.8,
                evidence_frame_ids=["f1"],
                evidence_timestamps_s=[0.0],
                rationale="matches",
            ),
            GroundedClip(
                shot_id="clip-2",
                beat_id="b2",
                source_range=TimeRange(start_s=4, end_s=9),
                target_duration_s=5,
                source_scene_ids=["s2"],
                confidence=0.8,
                evidence_frame_ids=["f2"],
                evidence_timestamps_s=[4.0],
                rationale="matches",
            ),
        ],
        beats=[
            TimelineBeat(
                beat_id="b1",
                clip_ids=["clip-1"],
                start_s=0,
                duration_s=4,
                narration_duration_s=2.5,
            ),
            TimelineBeat(
                beat_id="b2",
                clip_ids=["clip-2"],
                start_s=4,
                duration_s=5,
                narration_duration_s=0,
            ),
        ],
        target_duration_s=9,
        duration_s=9,
        voice_coverage=0.28,
        freeze_duration_s=0,
    )


def _sound(tmp_path: Path) -> SoundPlan:
    return SoundPlan(
        track=MusicTrack(
            path=tmp_path / "morning.mp3", title="Morning Light", duration_s=30
        ),
        target_duration_s=9,
        match_score=0.82,
        gain_db=-18,
        duck_under_voice_db=-9,
        selection_rationale="best candidate",
    )


def test_review_context_aligns_beat_text_sound_and_silence(tmp_path: Path) -> None:
    timeline = _timeline(tmp_path)
    narration = NarrationManifest(
        segments=[
            NarrationSegment(
                beat_id="b1",
                text="Fog lifts.",
                audio_path=tmp_path / "voice.wav",
                target_duration_s=4,
                duration_s=2.5,
            )
        ],
        target_duration_s=9,
        duration_s=2.5,
    )
    context = build_review_context(_storyboard(), narration, timeline, _sound(tmp_path))

    assert [beat.beat_id for beat in context.beats] == ["b1", "b2"]
    assert context.beats[0].start_s == 0
    assert context.beats[0].end_s == 4
    assert context.beats[0].narration == "Fog lifts."
    assert context.beats[0].sound_window == TimeRange(start_s=0, end_s=2.5)
    assert context.beats[1].narration == ""
    assert context.beats[1].sound_window is None
    assert context.silence_windows == [TimeRange(start_s=4, end_s=9)]
    assert context.music_title == "Morning Light"
    assert "Morning Light" in context.music_window_summary
    assert "ducked -9.0 dB" in context.music_window_summary
    prompt = context.to_prompt()
    assert "harbor" in prompt.lower()
    assert "Fog lifts." in prompt
    assert "Boats entering harbor" in prompt
    assert "4.00-9.00s" in prompt
    assert "silent beat" not in prompt.lower() or "b2" in prompt


def test_review_context_without_sound_is_optional_and_prompt_is_compact(
    tmp_path: Path,
) -> None:
    timeline = _timeline(tmp_path)
    narration = NarrationManifest(
        segments=[
            NarrationSegment(
                beat_id="b1",
                text="Fog lifts.",
                audio_path=tmp_path / "voice.wav",
                target_duration_s=4,
                duration_s=2.5,
            )
        ],
        target_duration_s=9,
        duration_s=2.5,
    )
    context = build_review_context(_storyboard(), narration, timeline)
    assert context.music_title is None
    assert context.music_window_summary == ""
    assert len(context.to_prompt()) < 1200
    assert ReviewContext.model_validate_json(context.model_dump_json()) == context


def test_review_context_rejects_beats_missing_from_storyboard(tmp_path: Path) -> None:
    timeline = _timeline(tmp_path)
    removed = timeline.model_copy(
        update={
            "beats": timeline.beats[:1],
            "clips": timeline.clips[:1],
        }
    )
    removed.beats.append(
        TimelineBeat(
            beat_id="missing",
            clip_ids=["clip-2"],
            start_s=4,
            duration_s=5,
            narration_duration_s=0,
        )
    )
    narration = NarrationManifest(
        segments=[
            NarrationSegment(
                beat_id="b1",
                text="Fog lifts.",
                audio_path=tmp_path / "voice.wav",
                target_duration_s=4,
                duration_s=2.5,
            )
        ],
        target_duration_s=9,
        duration_s=2.5,
    )
    with pytest.raises(ValueError, match="missing from the storyboard"):
        build_review_context(_storyboard(), narration, removed)


def test_review_model_prompt_receives_beat_context_from_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from directorx.agents.review import ReviewAgent
    from directorx.coordination import (
        AgentRole,
        ArtifactRef,
        CoordinationRuntime,
        TaskContext,
    )
    from directorx.core.models import GroundingFrame, ReviewReport

    timeline = _timeline(tmp_path)
    storyboard_path = tmp_path / "storyboard.json"
    narration_path = tmp_path / "narration.json"
    timeline_path = tmp_path / "timeline.json"
    sound_path = tmp_path / "sound-plan.json"
    video = tmp_path / "final.mp4"
    video.write_bytes(b"video")
    storyboard_path.write_text(_storyboard().model_dump_json(), encoding="utf-8")
    narration_path.write_text(
        NarrationManifest(
            segments=[
                NarrationSegment(
                    beat_id="b1",
                    text="Fog lifts.",
                    audio_path=tmp_path / "voice.wav",
                    target_duration_s=4,
                    duration_s=2.5,
                )
            ],
            target_duration_s=9,
            duration_s=2.5,
        ).model_dump_json(),
        encoding="utf-8",
    )
    timeline_path.write_text(timeline.model_dump_json(), encoding="utf-8")
    sound_path.write_text(_sound(tmp_path).model_dump_json(), encoding="utf-8")

    class RecordingModel:
        def __init__(self) -> None:
            self.contexts = []

        async def inspect(self, duration_s, frames, *, context=None):
            self.contexts.append(context)
            return ReviewReport(passed=True, summary="ok")

    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"frame")

    class FakeExtractor:
        async def extract(self, *args, **kwargs):
            return [GroundingFrame(id="review-0001", timestamp_s=2, path=frame)]

    model = RecordingModel()
    monkeypatch.setattr("directorx.agents.review._probe_duration", lambda _: 9.0)
    task = TaskContext(
        task_id="review-context",
        assignee=AgentRole.REVIEW,
        objective="Review with context",
        input_artifacts=[
            ArtifactRef(name="rendered-video", path=video),
            ArtifactRef(name="storyboard", path=storyboard_path),
            ArtifactRef(name="narration-manifest", path=narration_path),
            ArtifactRef(name="edit-timeline", path=timeline_path),
            ArtifactRef(name="sound-plan", path=sound_path),
        ],
        expected_output="Review report",
        acceptance_criteria=["report"],
    )
    runtime = CoordinationRuntime(tmp_path / "coordination")
    runtime.delegate(AgentRole.DIRECTOR, task)
    result = asyncio.run(
        ReviewAgent(
            model,
            FakeExtractor(),
            min_voice_coverage=0.2,
            max_voice_coverage=0.4,
        ).run_task(task, runtime, tmp_path / "artifacts")
    )
    assert result.status == "completed", result.summary
    assert len(model.contexts) == 1
    context = model.contexts[0]
    assert isinstance(context, ReviewContext)
    assert context.beats[0].narration == "Fog lifts."
    assert context.music_title == "Morning Light"
    assert context.silence_windows == [TimeRange(start_s=4, end_s=9)]


def test_review_provider_sends_context_text_with_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from PIL import Image

    from directorx.core.models import GroundingFrame, ReviewReport
    from directorx.services.review import OpenAICompatibleReviewModel

    frame = tmp_path / "frame.jpg"
    Image.new("RGB", (8, 8), "blue").save(frame, format="JPEG")
    captured: dict[str, object] = {}

    async def fake_request(client, **kwargs):
        captured.update(kwargs)
        return ReviewReport(passed=True, summary="ok")

    monkeypatch.setattr(
        "directorx.services.review.request_structured_output", fake_request
    )
    context = ReviewContext(
        title="Harbor Dawn",
        narrative_angle="A calm morning.",
        beats=[],
    )
    model = OpenAICompatibleReviewModel(client=object())
    result = asyncio.run(
        model.inspect(
            4.0,
            [GroundingFrame(id="f1", timestamp_s=1.0, path=frame)],
            context=context,
        )
    )
    assert result.passed
    content = captured["messages"][1]["content"]
    prompt = content[0]["text"]
    assert "Harbor Dawn" in prompt
    assert "A calm morning." in prompt
    assert any(part.get("type") == "image_url" for part in content)

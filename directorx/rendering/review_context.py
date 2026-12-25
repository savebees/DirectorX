from __future__ import annotations

from directorx.core.models import (
    EditTimeline,
    NarrationManifest,
    ReviewBeatContext,
    ReviewContext,
    SoundPlan,
    Storyboard,
    TimeRange,
)


def build_review_context(
    storyboard: Storyboard,
    narration: NarrationManifest,
    timeline: EditTimeline,
    sound: SoundPlan | None = None,
) -> ReviewContext:
    """Build a token-bounded beat-by-beat context for the visual reviewer."""
    beats = {beat.id: beat for beat in storyboard.beats}
    segments = {segment.beat_id: segment for segment in narration.segments}
    context_beats: list[ReviewBeatContext] = []
    for timeline_beat in timeline.beats:
        story = beats.get(timeline_beat.beat_id)
        if story is None:
            raise ValueError(
                "Timeline references a beat missing from the storyboard: "
                f"{timeline_beat.beat_id}"
            )
        start_s = timeline_beat.start_s
        end_s = start_s + timeline_beat.duration_s
        segment = segments.get(timeline_beat.beat_id)
        narration_end_s = None
        if segment is not None:
            narration_end_s = min(
                end_s,
                start_s + min(segment.duration_s, timeline_beat.duration_s),
            )
        context_beats.append(
            ReviewBeatContext(
                beat_id=timeline_beat.beat_id,
                start_s=start_s,
                end_s=end_s,
                story_purpose=story.purpose,
                visual_intent=story.visual_intent,
                narration=story.narration if narration_end_s is not None else "",
                sound_window=(
                    TimeRange(
                        start_s=start_s,
                        end_s=narration_end_s
                        if narration_end_s is not None
                        else start_s,
                    )
                    if segment is not None
                    else None
                ),
            )
        )
    silence_windows: list[TimeRange] = []
    for context_beat in context_beats:
        if context_beat.sound_window is not None:
            continue
        if context_beat.end_s > context_beat.start_s:
            silence_windows.append(
                TimeRange(start_s=context_beat.start_s, end_s=context_beat.end_s)
            )
    music_window_summary = ""
    music_title: str | None = None
    if sound is not None:
        music_title = sound.track.title
        duration = max((beat.end_s for beat in context_beats), default=0.0)
        if duration > 0:
            # SoundPlan ducks the complete soundtrack under the entire voice
            # track; show that as a single continuous window.
            music_window_summary = (
                f"{sound.track.title!r} plays for the full {duration:.2f}s edit, "
                f"ducked {sound.duck_under_voice_db:.1f} dB under narration; "
                f"gain {sound.gain_db:.1f} dB."
            )
    return ReviewContext(
        title=storyboard.title,
        logline=storyboard.logline,
        narrative_angle=storyboard.narrative_angle,
        beats=context_beats,
        music_title=music_title,
        music_window_summary=music_window_summary,
        silence_windows=silence_windows,
    )

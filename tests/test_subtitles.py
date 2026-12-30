from __future__ import annotations

from pathlib import Path

import pytest

from directorx.core.models import (
    NarrationSegment,
    SubtitleWordTiming,
)
from directorx.rendering.subtitles import build_subtitle_cues


def _segment(text: str, duration: float = 12.0, **extra) -> NarrationSegment:
    return NarrationSegment(
        beat_id="beat-1",
        text=text,
        audio_path=Path("narration.wav"),
        target_duration_s=duration,
        duration_s=duration,
        **extra,
    )


def test_long_english_sentence_splits_at_sentence_and_clause_boundaries() -> None:
    text = (
        "At the edge of the harbor, a lonely boat waits. "
        "Then the morning fog quietly lifts from the water, and light finally reaches "
        "the empty pier and the people who have returned."
    )
    cues = build_subtitle_cues(_segment(text, 24.0), max_chars=32, max_lines=2)

    assert len(cues) >= 3
    joined = " ".join(cue.text.replace("\n", " ") for cue in cues)
    assert " ".join(joined.split()) == text
    assert any(cue.text.endswith(",") for cue in cues)
    assert any(cue.text.endswith(".") for cue in cues)
    assert cues[0].start_s == pytest.approx(0.0)
    assert cues[-1].end_s == pytest.approx(24.0)
    for previous, current in zip(cues, cues[1:], strict=False):
        assert previous.end_s <= current.start_s + 1e-6
    for cue in cues:
        lines = cue.text.splitlines()
        assert 1 <= len(lines) <= 2
        assert all(len(line.strip()) <= max(len(line.strip()), 1) for line in lines)
        assert cue.end_s >= cue.start_s


def test_cjk_punctuation_and_visual_width_are_respected() -> None:
    text = "清晨的港口很安静，船只停在雾里。太阳升起之后，人们终于看见远方的灯塔。"
    cues = build_subtitle_cues(_segment(text, 14.0), max_chars=14, max_lines=2)

    assert len(cues) >= 2
    compact = "".join(cue.text.replace("\n", "") for cue in cues)
    assert compact.replace(" ", "") == text.replace(" ", "")
    assert any(cue.text.endswith(("，", "。")) for cue in cues)
    for cue in cues:
        for line in cue.text.splitlines():
            cjk_units = sum(
                1 if ord(char) > 0x2E7F else 0.55 for char in line if not char.isspace()
            )
            assert cjk_units <= 14.2
            assert len(cue.text.splitlines()) <= 2


def test_short_beat_remains_one_cue_and_does_not_overlap_next_beat(
    tmp_path: Path,
) -> None:
    from directorx.agents.render import RenderAgent
    from directorx.core.models import (
        GroundedClip,
        MusicTrack,
        RenderPlan,
        SoundPlan,
        TimelineBeat,
        TimeRange,
    )

    narration = NarrationSegment(
        beat_id="beat-2",
        text="Short line.",
        audio_path=tmp_path / "beat-2.wav",
        target_duration_s=3.0,
        duration_s=2.4,
    )
    plan = RenderPlan(
        source_video=tmp_path / "source.mp4",
        clips=[
            GroundedClip(
                shot_id="shot-1",
                beat_id="beat-1",
                source_range=TimeRange(start_s=0, end_s=2),
                target_duration_s=2.0,
                source_scene_ids=["scene-1"],
                confidence=0.9,
                evidence_frame_ids=["frame-1"],
                evidence_timestamps_s=[1.0],
                rationale="test",
            ),
            GroundedClip(
                shot_id="shot-2",
                beat_id="beat-2",
                source_range=TimeRange(start_s=2, end_s=4),
                target_duration_s=3.0,
                source_scene_ids=["scene-2"],
                confidence=0.9,
                evidence_frame_ids=["frame-2"],
                evidence_timestamps_s=[1.0],
                rationale="test",
            ),
        ],
        beats=[
            TimelineBeat(
                beat_id="beat-1",
                clip_ids=["shot-1"],
                start_s=0.0,
                duration_s=2.0,
                narration_duration_s=2.0,
            ),
            TimelineBeat(
                beat_id="beat-2",
                clip_ids=["shot-2"],
                start_s=2.0,
                duration_s=3.0,
                narration_duration_s=2.4,
            ),
        ],
        narration=[
            NarrationSegment(
                beat_id="beat-1",
                text="Opening line.",
                audio_path=tmp_path / "beat-1.wav",
                target_duration_s=2.0,
                duration_s=2.0,
            ),
            narration,
        ],
        sound=SoundPlan(
            track=MusicTrack(path=tmp_path / "music.mp3", title="Track", duration_s=10),
            target_duration_s=5.0,
            match_score=0.5,
            selection_rationale="test",
        ),
        output_path=tmp_path / "final.mp4",
        target_duration_s=6.1,
    )
    subtitle_path = tmp_path / "subtitles.srt"
    RenderAgent._write_subtitles(plan, subtitle_path)
    content = subtitle_path.read_text(encoding="utf-8")

    assert "Short line." in content
    assert "00:00:02,000 --> 00:00:04,400" in content
    # Beat 2's cue must end at its own narration span, not borrow clip time.
    assert "00:00:05,000" not in content

    cues = build_subtitle_cues(narration)
    assert len(cues) == 1 and cues[0].end_s <= 2.4


def test_word_timings_anchor_cue_start_and_end() -> None:
    segment = _segment(
        "First phrase arrives now, then second phrase ends clearly.",
        duration=9.0,
        word_timings=[
            SubtitleWordTiming(text="First", start_s=0.4, end_s=0.7),
            SubtitleWordTiming(text="phrase", start_s=0.7, end_s=1.2),
            SubtitleWordTiming(text="arrives", start_s=1.2, end_s=1.8),
            SubtitleWordTiming(text="now,", start_s=1.8, end_s=2.2),
            SubtitleWordTiming(text="then", start_s=2.4, end_s=2.7),
            SubtitleWordTiming(text="second", start_s=2.7, end_s=3.4),
            SubtitleWordTiming(text="phrase", start_s=3.4, end_s=4.1),
            SubtitleWordTiming(text="ends", start_s=4.1, end_s=4.7),
            SubtitleWordTiming(text="clearly.", start_s=4.7, end_s=5.6),
        ],
    )
    cues = build_subtitle_cues(segment, max_chars=30, max_lines=2, max_cps=18)

    assert len(cues) >= 1
    assert cues[0].start_s == pytest.approx(0.4)
    assert cues[-1].end_s == pytest.approx(5.6)
    assert "First phrase" in " ".join(cue.text for cue in cues)


def test_invalid_limits_raise_and_empty_text_returns_no_cues() -> None:
    with pytest.raises(ValueError):
        build_subtitle_cues(_segment("hello"), max_chars=0)
    with pytest.raises(ValueError):
        build_subtitle_cues(_segment("hello"), max_lines=0)
    assert build_subtitle_cues(_segment("   ")) == []


def test_punctuation_tail_does_not_erase_the_last_visible_cue() -> None:
    text = "First sentence. Second sentence, then more words."
    segment = _segment(
        text,
        duration=8.0,
        word_timings=[
            SubtitleWordTiming(text=word, start_s=float(i), end_s=float(i) + 0.9)
            for i, word in enumerate(text.split())
        ],
    )
    cues = build_subtitle_cues(segment, min_duration_s=0)
    assert all(cue.end_s - cue.start_s > 0 for cue in cues)
    assert all(cue.text.strip() for cue in cues)
    assert "".join("".join(cue.text.split()) for cue in cues) == "".join(text.split())


def test_unworded_voice_does_not_give_the_last_two_lines_zero_time() -> None:
    text = (
        "In warm golden light, an older man holds an ornate staff. "
        "A man with a forehead device sits, his fingers interlaced. "
        "Then, at a cluttered desk, a man with a mechanical eye patch "
        "sits while a woman stands nearby."
    )
    cues = build_subtitle_cues(_segment(text, 11.858667))
    assert len(cues) >= 6
    assert all(cue.end_s > cue.start_s for cue in cues)
    assert cues[-1].end_s == pytest.approx(11.858667)
    assert "".join("".join(cue.text.split()) for cue in cues) == "".join(text.split())

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Seconds = Annotated[float, Field(ge=0)]


class TimeRange(BaseModel):
    start_s: Seconds
    end_s: Seconds

    @model_validator(mode="after")
    def end_follows_start(self) -> TimeRange:
        if self.end_s <= self.start_s:
            raise ValueError("end_s must be greater than start_s")
        return self

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


class Keyframe(BaseModel):
    timestamp_s: Seconds
    path: Path


class DialogueWord(BaseModel):
    text: str
    start_s: Seconds
    end_s: Seconds
    probability: float | None = Field(default=None, ge=0, le=1)


class DialogueLine(BaseModel):
    text: str
    start_s: Seconds
    end_s: Seconds
    speaker: str | None = None
    language: str | None = None
    words: list[DialogueWord] = Field(default_factory=list)


class Shot(BaseModel):
    id: str
    source_range: TimeRange
    dialogue: list[DialogueLine] = Field(default_factory=list)
    keyframes: list[Keyframe] = Field(default_factory=list)


class SceneTags(BaseModel):
    caption: str
    short_summary: str
    tags: list[str] = Field(default_factory=list)
    characters: list[str] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=list)
    location: str | None = None
    objects: list[str] = Field(default_factory=list)


class Scene(BaseModel):
    id: str
    source_range: TimeRange
    source_video: Path | None = None
    caption: str
    short_summary: str = ""
    shots: list[Shot] = Field(default_factory=list)
    dense_caption: str = ""
    transcript: str = ""
    dialogue: list[DialogueLine] = Field(default_factory=list)
    keyframes: list[Keyframe] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    characters: list[str] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=list)
    location: str | None = None
    objects: list[str] = Field(default_factory=list)


class VideoIndex(BaseModel):
    video_path: Path
    source_ranges: list[dict[str, object]] = Field(default_factory=list)
    duration_s: Seconds
    scenes: list[Scene]
    index_version: int = 1
    search_db_path: Path | None = None
    source_fingerprint: str | None = None


class StorySequence(BaseModel):
    id: str
    title: str
    short_summary: str
    scene_ids: list[str]
    source_range: TimeRange | None = None


class StoryAct(BaseModel):
    id: str
    title: str
    short_summary: str
    sequence_ids: list[str]
    source_scene_ids: list[str] = Field(default_factory=list)
    source_range: TimeRange | None = None


class CharacterArc(BaseModel):
    character: str
    short_summary: str
    source_scene_ids: list[str] = Field(default_factory=list)


class MajorEvent(BaseModel):
    id: str
    short_summary: str
    source_scene_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)


class StorySummary(BaseModel):
    title: str
    short_summary: str
    sequences: list[StorySequence]
    acts: list[StoryAct]
    character_arcs: list[CharacterArc] = Field(default_factory=list)
    major_events: list[MajorEvent] = Field(default_factory=list)


class HierarchySearchHit(BaseModel):
    node_id: str
    node_type: str
    parent_id: str | None = None
    source_range: TimeRange
    score: float = Field(ge=0, le=1)
    short_summary: str


class SceneSearchHit(BaseModel):
    scene_id: str
    source_range: TimeRange
    score: float = Field(ge=0, le=1)
    caption: str
    transcript: str = ""
    matched_by: list[str] = Field(default_factory=list)
    matched_terms: list[str] = Field(default_factory=list)


class SceneInspection(BaseModel):
    scene: Scene
    previous_scene_id: str | None = None
    next_scene_id: str | None = None


class ScreenplayBeat(BaseModel):
    id: str = Field(min_length=1)
    purpose: str = Field(min_length=1)
    story_content: str = Field(min_length=1)
    visual_intent: str = Field(min_length=1)
    mood: str = Field(min_length=1)
    target_duration_s: float = Field(gt=0)
    source_sequence_ids: list[str] = Field(min_length=1, max_length=3)


class Screenplay(BaseModel):
    title: str = Field(min_length=1)
    logline: str = Field(min_length=1)
    narrative_angle: str = Field(min_length=1)
    beats: list[ScreenplayBeat] = Field(min_length=1)
    target_duration_s: float = Field(gt=0)


class BeatNarration(BaseModel):
    beat_id: str = Field(min_length=1)
    narration: str = Field(min_length=1)
    evidence_scene_ids: list[str] = Field(min_length=1)


class NarrationDraft(BaseModel):
    full_narration: str = ""
    beats: list[BeatNarration] = Field(min_length=1)


class ScreenwriterSceneEvidence(BaseModel):
    scene_id: str
    short_summary: str
    caption: str
    tags: list[str] = Field(default_factory=list)


class StoryBeat(BaseModel):
    id: str
    purpose: str
    story_content: str
    narration: str
    visual_intent: str
    mood: str
    target_duration_s: float = Field(gt=0)
    source_sequence_ids: list[str]
    evidence_scene_ids: list[str]


class Storyboard(BaseModel):
    title: str
    logline: str
    narrative_angle: str
    full_narration: str = ""
    beats: list[StoryBeat]
    target_duration_s: float = Field(gt=0)


class SubtitleWordTiming(BaseModel):
    text: str = Field(min_length=1)
    start_s: Seconds
    end_s: Seconds

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


class NarrationSegment(BaseModel):
    beat_id: str
    text: str
    audio_path: Path
    target_duration_s: float = Field(gt=0)
    duration_s: float = Field(gt=0)
    word_timings: list[SubtitleWordTiming] = Field(default_factory=list)


class VoiceProfile(BaseModel):
    voice_id: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    traits: list[str] = Field(min_length=1)
    base_rate: int = Field(gt=0)
    base_pitch_hz: int = Field(ge=-100, le=100)
    volume_percent: int = Field(default=0, ge=-100, le=100)


class NarrationDelivery(BaseModel):
    voice_id: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    rate: int = Field(gt=0)
    pitch_hz: int = Field(ge=-100, le=100)
    volume_percent: int = Field(ge=-100, le=100)
    matched_traits: list[str] = Field(default_factory=list)
    rationale: str = Field(min_length=1)


class NarrationManifest(BaseModel):
    segments: list[NarrationSegment]
    target_duration_s: float = Field(gt=0)
    duration_s: float = Field(gt=0)
    delivery: NarrationDelivery | None = None


class ShotRequest(BaseModel):
    id: str
    beat_id: str
    narration_text: str
    story_content: str
    visual_query: str
    mood: str
    target_duration_s: float = Field(gt=0)
    narration_duration_s: float | None = Field(default=None, gt=0)
    source_sequence_ids: list[str]
    evidence_scene_ids: list[str]


class GroundingCandidate(BaseModel):
    id: str
    anchor_scene_id: str
    scene_ids: list[str]
    source_range: TimeRange
    retrieval_score: float = Field(ge=0, le=1)
    proposal_range: TimeRange | None = None
    source_video: Path | None = None


class GroundingFrame(BaseModel):
    id: str
    timestamp_s: Seconds
    path: Path


class GroundingDecision(BaseModel):
    matched: bool
    source_range: TimeRange | None
    confidence: float = Field(ge=0, le=1)
    evidence_frame_ids: list[str]
    rationale: str

    @model_validator(mode="after")
    def match_has_evidence(self) -> GroundingDecision:
        if self.matched and self.source_range is None:
            raise ValueError("A matched grounding decision requires a source range")
        if not self.matched and self.source_range is not None:
            raise ValueError(
                "An unmatched grounding decision cannot have a source range"
            )
        if self.matched and not self.evidence_frame_ids:
            raise ValueError("A matched grounding decision requires frame evidence")
        if not self.matched and self.evidence_frame_ids:
            raise ValueError("An unmatched grounding decision cannot cite frames")
        return self


class GroundedClip(BaseModel):
    shot_id: str
    beat_id: str
    source_scene_ids: list[str]
    source_range: TimeRange
    source_video: Path | None = None
    target_duration_s: float = Field(gt=0)
    confidence: float = Field(ge=0, le=1)
    evidence_frame_ids: list[str]
    evidence_timestamps_s: list[Seconds]
    rationale: str


class GroundingManifest(BaseModel):
    source_video: Path
    clips: list[GroundedClip]
    target_duration_s: float = Field(gt=0)
    source_duration_s: float = Field(gt=0)


class TimelineBeat(BaseModel):
    beat_id: str = Field(min_length=1)
    clip_ids: list[str] = Field(min_length=1)
    start_s: float = Field(ge=0)
    duration_s: float = Field(gt=0)
    narration_duration_s: float = Field(ge=0)

    @property
    def end_s(self) -> float:
        return self.start_s + self.duration_s


class EditTimeline(BaseModel):
    source_video: Path
    clips: list[GroundedClip] = Field(min_length=1)
    beats: list[TimelineBeat] = Field(min_length=1)
    target_duration_s: float = Field(gt=0)
    duration_s: float = Field(gt=0)
    voice_coverage: float = Field(ge=0, le=1)
    freeze_duration_s: float = Field(ge=0)


class MusicTrack(BaseModel):
    path: Path
    title: str
    tags: list[str] = Field(default_factory=list)
    duration_s: float = Field(gt=0)


class MusicIndexEntry(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    track: MusicTrack
    embedding: list[float]
    analysis_windows: list[TimeRange]
    model_name: str


class MusicIndex(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    index_version: int = 1
    model_name: str
    embedding_dimension: int = Field(gt=0)
    entries: list[MusicIndexEntry]
    # Optional freshness provenance for libraries without version metadata.
    library_fingerprint: str | None = None
    library_file_count: int | None = Field(default=None, ge=0)


class MusicCandidate(BaseModel):
    """One ranked soundtrack option, retained so an editor can inspect or pick it."""

    rank: int = Field(ge=1)
    track: MusicTrack
    match_score: float = Field(ge=-1, le=1)
    tag_score: float = 0.0
    matched_tags: list[str] = Field(default_factory=list)
    selected: bool = False


class SoundPlan(BaseModel):
    track: MusicTrack
    target_duration_s: float = Field(gt=0)
    match_score: float = Field(ge=-1, le=1)
    gain_db: float = -23.0
    duck_under_voice_db: float = -9.0
    selection_rationale: str
    tag_score: float = 0.0
    matched_tags: list[str] = Field(default_factory=list)
    candidates: list[MusicCandidate] = Field(default_factory=list)
    manual_override: bool = False


class ReviewBeatContext(BaseModel):
    """Compact narrative/timeline context for one beat in VLM review."""

    beat_id: str
    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)
    story_purpose: str = ""
    visual_intent: str = ""
    narration: str = ""
    sound_window: TimeRange | None = None


class ReviewContext(BaseModel):
    """Time-aligned editorial context supplied to the visual reviewer.

    This is intentionally concise: per-beat text, not raw storyboards or
    subtitles, and a single selected-track window summary. It is optional and
    only produced when timeline/narrative artifacts accompany the rendered
    video, preserving direct ReviewModel calls.
    """

    title: str = ""
    logline: str = ""
    narrative_angle: str = ""
    beats: list[ReviewBeatContext] = Field(default_factory=list)
    music_title: str | None = None
    music_window_summary: str = ""
    silence_windows: list[TimeRange] = Field(default_factory=list)

    def to_prompt(self) -> str:
        lines = ["Edit context for checking narrative and timing alignment:"]
        if self.title or self.narrative_angle:
            lines.append(
                f"Title: {self.title or 'untitled'} | "
                f"Angle: {self.narrative_angle or 'n/a'}"
            )
        if self.logline:
            lines.append(f"Logline: {self.logline}")
        for beat in self.beats:
            lines.append(
                f"- {beat.beat_id} [{beat.start_s:.2f}-{beat.end_s:.2f}s] "
                f"visual: {beat.visual_intent or 'n/a'} | "
                f"narration: {beat.narration or '(silent beat)'}"
            )
            if beat.story_purpose:
                lines.append(f"  purpose: {beat.story_purpose}")
        if self.music_title:
            lines.append(f"Selected music: {self.music_title}")
        if self.music_window_summary:
            lines.append(f"Music windows: {self.music_window_summary}")
        if self.silence_windows:
            lines.append(
                "Silence windows: "
                + ", ".join(
                    f"{window.start_s:.2f}-{window.end_s:.2f}s"
                    for window in self.silence_windows
                )
            )
        lines.append(
            "Use this context only to flag clear mismatches between what is shown, "
            "spoken, and heard. Do not require every beat's text to appear in "
            "every frame."
        )
        return "\n".join(lines)


ReviewIssueKind = Literal["visual", "narration", "timing", "general"]


class ReviewIssue(BaseModel):
    timestamp_s: Seconds | None = None
    kind: ReviewIssueKind = "general"
    description: str


class ReviewReport(BaseModel):
    passed: bool
    summary: str = Field(min_length=1)
    issues: list[ReviewIssue] = Field(default_factory=list)


class RenderPlan(BaseModel):
    source_video: Path
    clips: list[GroundedClip]
    beats: list[TimelineBeat]
    narration: list[NarrationSegment]
    sound: SoundPlan
    output_path: Path
    target_duration_s: float = Field(gt=0)
    subtitle_path: Path | None = None
    subtitle_font_size: int = Field(default=22, gt=0)
    subtitle_margin_v: int = Field(default=55, ge=0)
    subtitle_outline: float = Field(default=2.0, ge=0)
    subtitle_shadow: float = Field(default=0.0, ge=0)
    subtitle_color: str = "#FFFFFF"
    subtitle_alignment: int = Field(default=2, ge=1, le=12)

    @property
    def duration_s(self) -> float:
        return sum(clip.target_duration_s for clip in self.clips)

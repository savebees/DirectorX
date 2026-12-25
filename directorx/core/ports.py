from __future__ import annotations

from pathlib import Path
from typing import Protocol

from .models import (
    DialogueLine,
    GroundingCandidate,
    GroundingDecision,
    GroundingFrame,
    Keyframe,
    MusicIndex,
    MusicTrack,
    NarrationDelivery,
    NarrationDraft,
    RenderPlan,
    ReviewContext,
    ReviewIssue,
    ReviewReport,
    Scene,
    SceneTags,
    Screenplay,
    ScreenwriterSceneEvidence,
    Shot,
    ShotRequest,
    StorySummary,
    TimeRange,
    VideoIndex,
    VoiceProfile,
)


class VideoIndexer(Protocol):
    async def build(self, video_path: Path) -> VideoIndex: ...


class ShotDetector(Protocol):
    async def detect(self, video_path: Path, duration_s: float) -> list[Shot]: ...


class Transcriber(Protocol):
    async def transcribe(self, video_path: Path) -> list[DialogueLine]: ...


class KeyframeExtractor(Protocol):
    async def extract(
        self, video_path: Path, shots: list[Shot], output_dir: Path
    ) -> dict[str, list[Keyframe]]: ...


class ShotVisualEmbedder(Protocol):
    async def embed(self, shots: list[Shot]) -> list[list[float]]: ...


class DenseCaptioner(Protocol):
    async def caption_batch(self, scenes: list[Scene]) -> dict[str, str]: ...


class SceneTagger(Protocol):
    async def tag_batch(self, scenes: list[Scene]) -> dict[str, SceneTags]: ...


class EmbeddingProvider(Protocol):
    @property
    def dimension(self) -> int: ...

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class ScreenwriterModel(Protocol):
    async def draft_screenplay(
        self,
        objective: str,
        constraints: list[str],
        story_summary: StorySummary,
        target_duration_s: float,
    ) -> Screenplay: ...

    async def draft_narration(
        self,
        objective: str,
        constraints: list[str],
        screenplay: Screenplay,
        evidence_by_beat: dict[str, list[ScreenwriterSceneEvidence]],
    ) -> NarrationDraft: ...


class StoryStructureModel(Protocol):
    async def build(self, video_index: VideoIndex) -> StorySummary: ...


class TextToSpeech(Protocol):
    def voice_profiles(self) -> list[VoiceProfile]: ...

    def configure(self, delivery: NarrationDelivery) -> TextToSpeech: ...

    async def synthesize(self, text: str, output_path: Path) -> float:
        """Write audio and return its measured duration in seconds."""
        ...

    # Optional: providers may expose take_word_timings() returning word timing
    # objects from the most recent synthesize call. Narration uses timings when
    # present and falls back to proportional timing otherwise.


class GroundingModel(Protocol):
    async def locate(
        self,
        shot: ShotRequest,
        candidate: GroundingCandidate,
        frames: list[GroundingFrame],
    ) -> GroundingDecision: ...

    async def refine(
        self,
        shot: ShotRequest,
        candidate: GroundingCandidate,
        frames: list[GroundingFrame],
    ) -> GroundingDecision: ...


class GroundingFrameExtractor(Protocol):
    async def extract(
        self,
        video_path: Path,
        source_range: TimeRange,
        output_dir: Path,
        *,
        fps: float,
        max_frames: int,
        prefix: str,
    ) -> list[GroundingFrame]: ...


class MusicLibrary(Protocol):
    async def tracks(self) -> list[MusicTrack]: ...


class AudioTextEmbeddingProvider(Protocol):
    async def embed_text(self, text: str) -> list[float]: ...

    async def embed_audio(
        self, path: Path, windows: list[TimeRange]
    ) -> list[list[float]]: ...


class MusicIndexBuilder(Protocol):
    async def build(self) -> MusicIndex: ...


class RenderEngine(Protocol):
    async def render(self, plan: RenderPlan) -> Path: ...


class ReviewFrameExtractor(Protocol):
    async def extract(
        self, video_path: Path, output_dir: Path, *, max_frames: int
    ) -> list[GroundingFrame]: ...


class ReviewModel(Protocol):
    async def inspect(
        self,
        duration_s: float,
        frames: list[GroundingFrame],
        *,
        context: ReviewContext | None = None,
    ) -> ReviewReport: ...


class VideoQualityChecker(Protocol):
    async def inspect(
        self, video_path: Path, *, expected_duration_s: float | None = None
    ) -> list[ReviewIssue]: ...

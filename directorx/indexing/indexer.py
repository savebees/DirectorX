from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from directorx.core.models import (
    DialogueLine,
    Scene,
    SceneTags,
    Shot,
    TimeRange,
    VideoIndex,
)
from directorx.core.ports import (
    DenseCaptioner,
    EmbeddingProvider,
    KeyframeExtractor,
    SceneTagger,
    ShotDetector,
    Transcriber,
)

from .cache import VideoIndexCache
from .grouping import VisualSceneGrouper
from .store import SceneSearchStore, scene_document


def _probe_duration(path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    duration = float(result.stdout.strip())
    if duration <= 0:
        raise ValueError(f"Video duration must be positive: {path}")
    return duration


def merge_video_indexes(indexes: Sequence[VideoIndex]) -> VideoIndex:
    """Merge per-source indexes into one globally unique, scene-addressable index.

    Scene and shot ids are namespaced by source order, and every scene keeps
    its source path while its time range stays local to that source.
    """

    if not indexes:
        raise ValueError("Merging video indexes requires at least one source")
    if len(indexes) == 1:
        return indexes[0]
    scenes: list[Scene] = []
    for source_number, index in enumerate(indexes, start=1):
        prefix = f"source-{source_number:02d}-"
        for scene in index.scenes:
            shots = [
                shot.model_copy(update={"id": prefix + shot.id}) for shot in scene.shots
            ]
            scenes.append(
                scene.model_copy(
                    update={
                        "id": prefix + scene.id,
                        "source_video": scene.source_video or index.video_path,
                        "shots": shots,
                    },
                    deep=True,
                )
            )
    return VideoIndex(
        video_path=indexes[0].video_path,
        duration_s=sum(index.duration_s for index in indexes),
        scenes=scenes,
        index_version=indexes[0].index_version,
        source_ranges=[item for index in indexes for item in index.source_ranges],
    )


class HybridVideoIndexer:
    """Shot detection -> visual scene grouping -> captions -> tags -> index."""

    INDEX_VERSION = 10

    def __init__(
        self,
        *,
        cache_dir: Path,
        shot_detector: ShotDetector,
        scene_grouper: VisualSceneGrouper,
        transcriber: Transcriber,
        keyframe_extractor: KeyframeExtractor,
        captioner: DenseCaptioner,
        tagger: SceneTagger,
        embedding_provider: EmbeddingProvider,
        batch_size: int = 32,
    ) -> None:
        self.cache = VideoIndexCache(cache_dir)
        self.shot_detector = shot_detector
        self.scene_grouper = scene_grouper
        self.transcriber = transcriber
        self.keyframe_extractor = keyframe_extractor
        self.captioner = captioner
        self.tagger = tagger
        self.embedding_provider = embedding_provider
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.batch_size = batch_size

    async def build(
        self, video_path: Path, *, window: dict | None = None
    ) -> VideoIndex:
        source = video_path.resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        if window is not None:
            # Range-aware index uses a project-specific index directory instead
            # of the full movie cache, and retains original source coordinates.
            start_s, end_s = float(window["start_s"]), float(window["end_s"])
            if start_s < 0 or end_s <= start_s:
                raise ValueError("Clip window must have a nonnegative start before end")
            cache = self.cache
            return await self._build_window(
                source, start_s, end_s, cache, str(window.get("fingerprint", ""))
            )
        decision = await asyncio.to_thread(self.cache.resolve, source)
        if (
            decision.cached_index is not None
            and decision.cached_index.index_version == self.INDEX_VERSION
            and decision.cached_index.source_fingerprint == decision.fingerprint
            and decision.cached_index.search_db_path is not None
            and decision.cached_index.search_db_path.exists()
        ):
            return decision.cached_index

        duration = await asyncio.to_thread(_probe_duration, source)
        detected_shots, dialogue = await asyncio.gather(
            self.shot_detector.detect(source, duration),
            self.transcriber.transcribe(source),
        )
        shots = self._normalize_shots(detected_shots, duration)
        for shot in shots:
            shot.dialogue = self._dialogue_for_range(dialogue, shot.source_range)

        if not all(shot.keyframes for shot in shots):
            frames = await self.keyframe_extractor.extract(
                source, shots, decision.index_dir / "keyframes"
            )
            for shot in shots:
                shot.keyframes = frames.get(shot.id, [])

        scenes = await self.scene_grouper.group(shots)
        for scene in scenes:
            scene.transcript = " ".join(line.text for line in scene.dialogue)

        dense_captions = await self._caption_with_checkpoint(
            scenes, decision.index_dir / "dense-captions-v1.json"
        )
        for scene in scenes:
            if scene.id not in dense_captions:
                raise ValueError(f"Dense captioner omitted {scene.id}")
            scene.dense_caption = dense_captions[scene.id]

        scene_tags = await self._tag_with_checkpoint(
            scenes, decision.index_dir / f"scene-tags-v{self.INDEX_VERSION}.json"
        )
        for scene in scenes:
            tags = scene_tags.get(scene.id)
            if tags is None:
                raise ValueError(f"Scene tagger omitted {scene.id}")
            scene.caption = tags.caption
            scene.short_summary = tags.short_summary
            scene.tags = tags.tags
            scene.characters = tags.characters
            scene.actions = tags.actions
            scene.location = tags.location
            scene.objects = tags.objects

        documents = [scene_document(scene) for scene in scenes]
        embeddings = await self.embedding_provider.embed(documents)
        if len(embeddings) != len(scenes):
            raise ValueError("Embedding provider returned the wrong number of vectors")

        search_path = decision.index_dir / "search.sqlite3"
        index = VideoIndex(
            video_path=source,
            duration_s=duration,
            scenes=scenes,
            index_version=self.INDEX_VERSION,
            search_db_path=search_path,
            source_fingerprint=decision.fingerprint,
        )
        await asyncio.to_thread(
            SceneSearchStore(search_path, self.embedding_provider).build,
            index,
            embeddings,
        )
        await asyncio.to_thread(self.cache.commit, source, index)
        return index

    async def _build_window(
        self,
        source: Path,
        start_s: float,
        end_s: float,
        cache: VideoIndexCache,
        fingerprint: str,
    ) -> VideoIndex:
        identity = json.dumps(
            [str(source), fingerprint, start_s, end_s, self.INDEX_VERSION]
        ).encode()
        work = cache.root / "clip-indexes" / hashlib.sha256(identity).hexdigest()[:32]
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True, exist_ok=True)
        index_path, search_path = work / "index.json", work / "search.sqlite3"
        if index_path.is_file() and search_path.is_file():
            cached = VideoIndex.model_validate_json(
                index_path.read_text(encoding="utf-8")
            )
            wanted_fp = fingerprint
            if not wanted_fp:
                from directorx.indexing.cache import (
                    source_fingerprint as fingerprint_file,
                )

                wanted_fp = fingerprint_file(source)
            if (
                cached.index_version == self.INDEX_VERSION
                and cached.scenes
                and cached.source_fingerprint == (wanted_fp or None)
                and bool(cached.source_ranges)
                and cached.source_ranges[0]["path"] == str(source)
                and cached.source_ranges[0]["start_s"] == start_s
                and min(end_s, cached.source_ranges[0]["end_s"] + cached.duration_s)
                <= cached.source_ranges[0]["end_s"]
            ):
                cached.search_db_path = search_path
                # Cache identity includes original source time window, not just
                # a repeated filename whose first and last scene happen inside.
                return cached.model_copy(
                    update={
                        "source_ranges": [
                            {"path": str(source), "start_s": start_s, "end_s": end_s}
                        ]
                    }
                )
        total = await asyncio.to_thread(_probe_duration, source)
        end_s = min(end_s, total)
        if end_s <= start_s:
            raise ValueError("Clip window is outside the source video")
        # Derive a clip-only analysis proxy so ASR, shot boundaries and visual
        # models cannot inspect outside the selected range. Original media and
        # original source timestamps remain authoritative for rendering/UI.
        analysis = work / "analysis.mp4"
        proxy = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{start_s:.3f}",
                "-i",
                str(source),
                "-t",
                f"{end_s - start_s:.3f}",
                "-map",
                "0:v:0",
                "-map",
                "0:a?",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "24",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                str(analysis),
            ],
            capture_output=True,
            text=True,
            timeout=240,
        )
        if proxy.returncode or not analysis.is_file() or analysis.stat().st_size == 0:
            raise ValueError("Could not create a bounded clip analysis proxy")
        detected, dialogue = await asyncio.gather(
            self.shot_detector.detect(analysis, end_s - start_s),
            self.transcriber.transcribe(analysis),
        )
        # Detector/ASR coordinates are proxy-local. Convert them once to the
        # original timeline; retain their original source paths for rendering.
        shift = start_s
        clipped = []
        for shot in detected:
            lo, hi = shot.source_range.start_s + shift, shot.source_range.end_s + shift
            lo, hi = max(start_s, lo), min(end_s, hi)
            if hi - lo <= 1e-3:
                continue
            cloned = shot.model_copy(
                update={
                    "source_range": TimeRange(start_s=lo, end_s=hi),
                    "keyframes": [
                        k.model_copy(update={"timestamp_s": k.timestamp_s + shift})
                        for k in shot.keyframes
                    ],
                },
                deep=True,
            )
            clipped.append(cloned)
        dialogue = [
            line.model_copy(
                update={"start_s": line.start_s + shift, "end_s": line.end_s + shift},
                deep=True,
            )
            for line in dialogue
        ]
        cursor = start_s
        continuous: list[TimeRange] = []
        for shot in sorted(clipped, key=lambda item: item.source_range.start_s):
            lo = max(start_s, shot.source_range.start_s)
            if cursor > start_s and lo - cursor > 1e-3:
                continuous.append(TimeRange(start_s=cursor, end_s=lo))
            hi = min(end_s, max(lo, shot.source_range.end_s))
            if hi - lo > 1e-3:
                continuous.append(TimeRange(start_s=lo, end_s=hi))
            cursor = max(cursor, hi)
        if cursor < end_s - 1e-3:
            continuous.append(TimeRange(start_s=cursor, end_s=end_s))
        if not continuous:
            continuous = [TimeRange(start_s=start_s, end_s=end_s)]
        shots: list[Shot] = []
        for number, value in enumerate(continuous, start=1):
            item = Shot(id=f"shot-{number:04d}", source_range=value)
            item.dialogue = [
                line.model_copy(
                    update={
                        "start_s": max(value.start_s, line.start_s),
                        "end_s": min(value.end_s, line.end_s),
                    }
                )
                for line in self._dialogue_for_range(dialogue, value)
            ]
            shots.append(item)
        frames = await self.keyframe_extractor.extract(
            analysis, shots, work / "keyframes"
        )

        def original_frame(frame):
            return frame.model_copy(update={"timestamp_s": frame.timestamp_s + shift})

        frames = {
            key: [original_frame(frame) for frame in values]
            for key, values in frames.items()
        }
        for shot in shots:
            shot.keyframes = frames.get(shot.id, [])
        scenes = await self.scene_grouper.group(shots)
        for scene in scenes:
            scene.transcript = " ".join(line.text for line in scene.dialogue)
            scene.keyframes = [k for shot in scene.shots for k in shot.keyframes]
        captions = await self._caption_with_checkpoint(
            scenes, work / "dense-captions-v1.json"
        )
        tags_by_id = await self._tag_with_checkpoint(
            scenes, work / f"scene-tags-v{self.INDEX_VERSION}.json"
        )
        for scene in scenes:
            scene.dense_caption = captions[scene.id]
            tags = tags_by_id[scene.id]
            scene.caption, scene.short_summary, scene.tags = (
                tags.caption,
                tags.short_summary,
                tags.tags,
            )
            scene.characters, scene.actions, scene.location, scene.objects = (
                tags.characters,
                tags.actions,
                tags.location,
                tags.objects,
            )
        docs = [scene_document(scene) for scene in scenes]
        vectors = await self.embedding_provider.embed(docs)
        index = VideoIndex(
            video_path=source,
            source_ranges=[{"path": str(source), "start_s": start_s, "end_s": end_s}],
            duration_s=end_s - start_s,
            scenes=scenes,
            index_version=self.INDEX_VERSION,
            search_db_path=search_path,
            source_fingerprint=fingerprint or None,
        )
        await asyncio.to_thread(
            SceneSearchStore(search_path, self.embedding_provider).build, index, vectors
        )
        index_path.write_text(index.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return index

    async def build_many(
        self,
        video_paths: Sequence[Path],
        *,
        windows: Sequence[dict[str, Any]] | None = None,
    ) -> VideoIndex:
        """Index sources (or exact clip ranges) into one scene set."""
        paths = list(video_paths)
        if not paths:
            raise ValueError("At least one source video is required")
        windows = list(windows or [])
        if windows:
            if len(windows) != len(paths):
                raise ValueError("Each source must have exactly one clip window")
            indexes = [
                await self.build(path, window=window if window.get("path") else None)
                for path, window in zip(paths, windows, strict=True)
            ]
        elif len(paths) == 1:
            return await self.build(paths[0])
        else:
            indexes = [await self.build(path) for path in paths]
        identity = json.dumps(
            [
                [
                    str(index.video_path.resolve()),
                    index.source_fingerprint,
                    str(index.duration_s),
                    *(
                        str([s.id, s.source_range.start_s, s.source_range.end_s])
                        for s in index.scenes
                    ),
                ]
                for index in indexes
            ],
            ensure_ascii=False,
        ).encode("utf-8")
        digest = hashlib.sha256(identity).hexdigest()[:32]
        aggregate_dir = self.cache.root / "multi" / digest
        aggregate_index_path = aggregate_dir / "index.json"
        aggregate_search_path = aggregate_dir / "search.sqlite3"
        if aggregate_index_path.is_file() and aggregate_search_path.is_file():
            cached = VideoIndex.model_validate_json(
                aggregate_index_path.read_text(encoding="utf-8")
            )
            if (
                cached.index_version == self.INDEX_VERSION
                and cached.scenes
                and all(scene.source_video for scene in cached.scenes)
            ):
                cached.search_db_path = aggregate_search_path
                return cached
        merged = merge_video_indexes(indexes)
        documents = [scene_document(scene) for scene in merged.scenes]
        embeddings = await self.embedding_provider.embed(documents)
        if len(embeddings) != len(merged.scenes):
            raise ValueError("Embedding provider returned the wrong number of vectors")
        aggregate_dir.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(
            SceneSearchStore(aggregate_search_path, self.embedding_provider).build,
            merged,
            embeddings,
        )
        merged.search_db_path = aggregate_search_path
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=aggregate_dir,
                prefix=".index.",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
                stream.write(merged.model_dump_json(indent=2) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, aggregate_index_path)
            temporary = None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return merged

    async def _caption_with_checkpoint(
        self, scenes: list[Scene], checkpoint_path: Path
    ) -> dict[str, str]:
        cached: dict[str, str] = {}
        raw: dict[str, object] = {}
        if checkpoint_path.exists():
            raw = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError(f"Expected a JSON object in {checkpoint_path}")

        pending: list[Scene] = []
        for scene in scenes:
            entry = raw.get(scene.id)
            if isinstance(entry, dict) and entry.get(
                "signature"
            ) == self._scene_signature(scene):
                caption = entry.get("dense_caption")
                if not isinstance(caption, str) or not caption.strip():
                    raise ValueError(
                        f"Invalid dense caption checkpoint entry for {scene.id}"
                    )
                cached[scene.id] = caption
                continue
            pending.append(scene)

        for offset in range(0, len(pending), self.batch_size):
            batch = pending[offset : offset + self.batch_size]
            single = getattr(self.captioner, "caption_one", None)
            for index, scene in enumerate(batch):
                if callable(single):
                    caption = await single(scene)
                else:
                    # Legacy batch fakes may identify scenes by their position
                    # in each batch. Preserve the outer batch contract.
                    captions = await self.captioner.caption_batch(batch)
                    for item in batch[index:]:
                        value = captions.get(item.id)
                        if not isinstance(value, str) or not value.strip():
                            raise ValueError(
                                f"Dense captioner omitted scene {item.id} "
                                "or returned no text"
                            )
                        cached[item.id] = value.strip()
                    self._write_caption_checkpoint(checkpoint_path, scenes, cached)
                    break
                if not isinstance(caption, str) or not caption.strip():
                    raise ValueError(
                        f"Dense captioner omitted scene {scene.id} or returned no text"
                    )
                cached[scene.id] = caption.strip()
                self._write_caption_checkpoint(checkpoint_path, scenes, cached)
        return cached

    def _write_caption_checkpoint(
        self,
        checkpoint_path: Path,
        scenes: list[Scene],
        cached: dict[str, str],
    ) -> None:
        self._write_checkpoint(
            checkpoint_path,
            {
                item.id: {
                    "signature": self._scene_signature(item),
                    "dense_caption": cached[item.id],
                }
                for item in scenes
                if item.id in cached
            },
        )

    async def _tag_with_checkpoint(
        self, scenes: list[Scene], checkpoint_path: Path
    ) -> dict[str, SceneTags]:
        cached: dict[str, SceneTags] = {}
        raw: dict[str, object] = {}
        if checkpoint_path.exists():
            raw = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError(f"Expected a JSON object in {checkpoint_path}")

        pending: list[Scene] = []
        for scene in scenes:
            entry = raw.get(scene.id)
            if isinstance(entry, dict) and entry.get(
                "signature"
            ) == self._tag_signature(scene):
                cached[scene.id] = SceneTags.model_validate(entry["tags"])
                continue
            pending.append(scene)

        for offset in range(0, len(pending), self.batch_size):
            batch = pending[offset : offset + self.batch_size]
            single = getattr(self.tagger, "tag_one", None)
            for index, scene in enumerate(batch):
                if callable(single):
                    tags = SceneTags.model_validate(await single(scene))
                else:
                    batch_tags = await self.tagger.tag_batch(batch)
                    for item in batch[index:]:
                        if item.id not in batch_tags:
                            raise ValueError(f"Scene tagger omitted scene {item.id}")
                        cached[item.id] = SceneTags.model_validate(batch_tags[item.id])
                    self._write_tag_checkpoint(checkpoint_path, scenes, cached)
                    break
                cached[scene.id] = tags
                self._write_tag_checkpoint(checkpoint_path, scenes, cached)
        return cached

    def _write_tag_checkpoint(
        self,
        checkpoint_path: Path,
        scenes: list[Scene],
        cached: dict[str, SceneTags],
    ) -> None:
        self._write_checkpoint(
            checkpoint_path,
            {
                item.id: {
                    "signature": self._tag_signature(item),
                    "tags": cached[item.id].model_dump(mode="json"),
                }
                for item in scenes
                if item.id in cached
            },
        )

    @staticmethod
    def _write_checkpoint(path: Path, payload: dict[str, object]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, raw_path = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
        )
        os.close(descriptor)
        temporary = Path(raw_path)
        try:
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def _scene_signature(scene: Scene) -> str:
        shots = ",".join(
            f"{shot.id}:{shot.source_range.start_s:.6f}:{shot.source_range.end_s:.6f}"
            for shot in scene.shots
        )
        frames = ",".join(
            f"{frame.timestamp_s:.6f}:{frame.path.name}" for frame in scene.keyframes
        )
        return (
            f"{scene.source_range.start_s:.6f}:{scene.source_range.end_s:.6f}:"
            f"{shots}:{frames}"
        )

    @classmethod
    def _tag_signature(cls, scene: Scene) -> str:
        return f"{cls._scene_signature(scene)}:{scene.transcript}:{scene.dense_caption}"

    @staticmethod
    def _dialogue_for_range(
        dialogue: list[DialogueLine], time_range: TimeRange
    ) -> list[DialogueLine]:
        return [
            line
            for line in dialogue
            if line.end_s > time_range.start_s and line.start_s < time_range.end_s
        ]

    @staticmethod
    def _normalize_shots(shots: list[Shot], duration_s: float) -> list[Shot]:
        ordered = sorted(shots, key=lambda value: value.source_range.start_s)
        # First make the timeline continuous. Detector rounding can otherwise
        # leave tiny holes that are never searchable or rendered.
        continuous: list[TimeRange] = []
        cursor = 0.0
        for shot in ordered:
            value = shot.source_range
            start = min(duration_s, max(cursor, value.start_s))
            end = min(duration_s, max(start, value.end_s))
            if end - start <= 1e-3:
                continue
            if start > cursor + 1e-3:
                continuous.append(TimeRange(start_s=cursor, end_s=start))
            continuous.append(TimeRange(start_s=start, end_s=end))
            cursor = end
        if cursor < duration_s - 1e-3:
            continuous.append(TimeRange(start_s=cursor, end_s=duration_s))
        if not continuous:
            continuous = [TimeRange(start_s=0, end_s=duration_s)]

        # Shot detectors can emit tiny tail fragments around a timestamp or
        # encoder boundary. They cannot yield a decodable representative frame,
        # so absorb them into the preceding searchable window.
        merged: list[TimeRange] = []
        for value in continuous:
            if merged and value.duration_s < 0.25:
                previous = merged.pop()
                merged.append(TimeRange(start_s=previous.start_s, end_s=value.end_s))
            else:
                merged.append(value)
        continuous = merged

        return [
            Shot(
                id=f"shot-{index:05d}",
                source_range=value,
            )
            for index, value in enumerate(continuous)
        ]

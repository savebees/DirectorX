from __future__ import annotations

import asyncio
from pathlib import Path

from directorx.core.models import RenderPlan


class FFmpegRenderer:
    """Deterministic executor for an already validated render plan."""

    def __init__(
        self,
        *,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        video_codec: str = "libx264",
        subtitle_font: str = "Hiragino Sans GB",
        subtitle_font_size: int | None = None,
        subtitle_margin_v: int | None = None,
        subtitle_outline: float = 2.0,
        subtitle_shadow: float = 0.0,
        subtitle_color: str = "#FFFFFF",
        subtitle_alignment: int = 2,
    ) -> None:
        if not subtitle_font.strip():
            raise ValueError("subtitle_font must not be empty")
        if any(character in subtitle_font for character in ",\\'\n\r"):
            raise ValueError(
                "subtitle_font must be a single font family without commas"
            )
        self.width = width
        self.height = height
        self.fps = fps
        self.video_codec = video_codec
        self.subtitle_font = subtitle_font.strip()
        portrait = height > width
        self.subtitle_font_size = (
            subtitle_font_size
            if subtitle_font_size is not None
            else (28 if portrait else 22)
        )
        self.subtitle_margin_v = (
            subtitle_margin_v
            if subtitle_margin_v is not None
            else (100 if portrait else 55)
        )
        if self.subtitle_font_size <= 0:
            raise ValueError("subtitle_font_size must be positive")
        if self.subtitle_margin_v < 0:
            raise ValueError("subtitle_margin_v must be non-negative")
        if subtitle_outline < 0 or subtitle_shadow < 0:
            raise ValueError("subtitle outline and shadow must be non-negative")
        if not 1 <= subtitle_alignment <= 12:
            raise ValueError("subtitle_alignment must be between 1 and 12")
        if not subtitle_color.startswith("#") or len(subtitle_color) not in {4, 7}:
            raise ValueError("subtitle_color must be a #RRGGBB hex color")
        try:
            int(subtitle_color[1:], 16)
        except ValueError as exc:
            raise ValueError("subtitle_color must be a hex color") from exc
        self.subtitle_outline = subtitle_outline
        self.subtitle_shadow = subtitle_shadow
        self.subtitle_color = subtitle_color[1:]
        self.subtitle_alignment = subtitle_alignment

    async def render(self, plan: RenderPlan) -> Path:
        plan.output_path.parent.mkdir(parents=True, exist_ok=True)
        command = self.command(plan)
        process = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await process.communicate()
        if process.returncode != 0:
            tail = stderr.decode("utf-8", errors="replace")[-4000:]
            raise RuntimeError(f"FFmpeg render failed:\n{tail}")
        return plan.output_path

    def command(self, plan: RenderPlan) -> list[str]:
        source_paths: list[Path] = []
        seen_sources: set[Path] = set()
        for source in [
            plan.source_video,
            *(clip.source_video for clip in plan.clips if clip.source_video),
        ]:
            key = source.resolve()
            if key not in seen_sources:
                seen_sources.add(key)
                source_paths.append(source)
        source_indexes = {
            source.resolve(): index for index, source in enumerate(source_paths)
        }
        args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
        for source in source_paths:
            args.extend(["-i", str(source)])
        for narration in plan.narration:
            args.extend(["-i", str(narration.audio_path)])

        narration_offset = len(source_paths)
        music_input = narration_offset + len(plan.narration)
        args.extend(["-stream_loop", "-1", "-i", str(plan.sound.track.path)])

        filters: list[str] = []
        video_labels: list[str] = []
        for idx, clip in enumerate(plan.clips):
            clip_source = clip.source_video or plan.source_video
            source_input = source_indexes[clip_source.resolve()]
            label = f"v{idx}"
            source_duration = clip.source_range.duration_s
            pad_duration = max(0.0, clip.target_duration_s - source_duration)
            padding = (
                f",tpad=stop_mode=clone:stop_duration={pad_duration:.6f}"
                if pad_duration > 1e-6
                else ""
            )
            filters.append(
                f"[{source_input}:v]trim=start={clip.source_range.start_s:.6f}:"
                f"end={clip.source_range.end_s:.6f},setpts=PTS-STARTPTS,"
                f"scale={self.width}:{self.height}:force_original_aspect_ratio=decrease,"
                f"pad={self.width}:{self.height}:(ow-iw)/2:(oh-ih)/2,"
                f"fps={self.fps}{padding},"
                f"trim=duration={clip.target_duration_s:.6f},setpts=PTS-STARTPTS,"
                f"format=yuv420p[{label}]"
            )
            video_labels.append(f"[{label}]")
        filters.append(
            f"{''.join(video_labels)}concat=n={len(video_labels)}:v=1:a=0[vout]"
        )
        if plan.subtitle_path is not None:
            subtitle_file = str(plan.subtitle_path.resolve()).replace("\\", "/")
            subtitle_file = subtitle_file.replace(":", "\\:").replace("'", "\\'")
            filters.append(
                "[vout]subtitles=filename='"
                + subtitle_file
                + "':force_style='FontName="
                + self.subtitle_font
                + f",FontSize={self.subtitle_font_size},"
                f"PrimaryColour=&H00{self.subtitle_color.upper()},"
                f"Outline={self.subtitle_outline:g},Shadow={self.subtitle_shadow:g},"
                f"Alignment={self.subtitle_alignment},MarginV={self.subtitle_margin_v}"
                "'[vsub]"
            )
            video_map = "[vsub]"
        else:
            video_map = "[vout]"

        narration_inputs = {
            narration.beat_id: (idx, narration)
            for idx, narration in enumerate(plan.narration, start=narration_offset)
        }
        narration_labels: list[str] = []
        for beat_index, beat in enumerate(plan.beats):
            label = f"n{beat_index}"
            item = narration_inputs.get(beat.beat_id)
            if item is None:
                filters.append(
                    f"anullsrc=r=48000:cl=mono,atrim=duration={beat.duration_s:.6f},"
                    f"asetpts=PTS-STARTPTS[{label}]"
                )
                narration_labels.append(f"[{label}]")
                continue
            input_index, narration = item
            silence_duration = max(
                0.0,
                beat.duration_s - narration.duration_s,
            )
            padding = (
                f",apad=pad_dur={silence_duration:.6f}"
                if silence_duration > 1e-6
                else ""
            )
            filters.append(
                f"[{input_index}:a]aresample=48000,"
                f"atrim=duration={narration.duration_s:.6f},"
                f"asetpts=PTS-STARTPTS{padding},"
                f"atrim=duration={beat.duration_s:.6f}[{label}]"
            )
            narration_labels.append(f"[{label}]")
        filters.append(
            f"{''.join(narration_labels)}concat=n={len(narration_labels)}:v=0:a=1[voice_raw]"
        )

        filters.append("[voice_raw]asplit=2[voice_mix][voice_key]")
        filters.append(
            f"[{music_input}:a]aresample=48000,atrim=duration={plan.duration_s:.6f},"
            f"asetpts=PTS-STARTPTS,volume={plan.sound.gain_db}dB[music]"
        )
        filters.append(
            "[music][voice_key]sidechaincompress=threshold=0.015:ratio=10:"
            "attack=20:release=500[ducked]"
        )
        filters.append(
            "[voice_mix][ducked]amix=inputs=2:duration=first:normalize=0[aout]"
        )

        args.extend(
            [
                "-filter_complex",
                ";".join(filters),
                "-map",
                video_map,
                "-map",
                "[aout]",
                "-c:v",
                self.video_codec,
                "-preset",
                "veryfast",
                "-crf",
                "21",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                "-shortest",
                str(plan.output_path),
            ]
        )
        return args

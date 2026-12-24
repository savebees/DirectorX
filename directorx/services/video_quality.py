from __future__ import annotations

import asyncio
import json
import re
import subprocess
from pathlib import Path

from directorx.core.models import ReviewIssue

_BLACK_FRAME = re.compile(
    r"black_start:\s*(?P<start>-?[0-9.]+)\s+"
    r"black_end:\s*(?P<end>[0-9.]+)\s+"
    r"black_duration:\s*(?P<duration>[0-9.]+)"
)
_SILENCE_START = re.compile(r"silence_start:\s*(?P<start>-?[0-9.]+)")
_SILENCE_END = re.compile(
    r"silence_end:\s*(?P<end>-?[0-9.]+)\s*\|\s*"
    r"silence_duration:\s*(?P<duration>[0-9.]+)"
)


def parse_black_intervals(stderr: str) -> list[tuple[float, float]]:
    return [
        (float(match.group("start")), float(match.group("end")))
        for match in _BLACK_FRAME.finditer(stderr)
    ]


def parse_silence_intervals(stderr: str) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    pending_start: float | None = None
    for line in stderr.splitlines():
        start_match = _SILENCE_START.search(line)
        if start_match:
            pending_start = max(0.0, float(start_match.group("start")))
            continue
        end_match = _SILENCE_END.search(line)
        if end_match and pending_start is not None:
            end = float(end_match.group("end"))
            if end > pending_start:
                intervals.append((pending_start, end))
            pending_start = None
    return intervals


class FFmpegVideoQualityChecker:
    """Cheap, deterministic checks that run before the VLM frame review."""

    def __init__(
        self,
        *,
        black_min_duration_s: float = 0.2,
        black_pixel_threshold: float = 0.10,
        black_picture_ratio: float = 0.98,
        silence_noise_db: float = -50.0,
        silence_min_duration_s: float = 0.35,
        duration_tolerance_s: float = 0.5,
    ) -> None:
        if black_min_duration_s <= 0:
            raise ValueError("black_min_duration_s must be positive")
        if not 0 <= black_pixel_threshold <= 1:
            raise ValueError("black_pixel_threshold must be between 0 and 1")
        if not 0 <= black_picture_ratio <= 1:
            raise ValueError("black_picture_ratio must be between 0 and 1")
        if silence_min_duration_s <= 0:
            raise ValueError("silence_min_duration_s must be positive")
        if duration_tolerance_s < 0:
            raise ValueError("duration_tolerance_s must be non-negative")
        self.black_min_duration_s = black_min_duration_s
        self.black_pixel_threshold = black_pixel_threshold
        self.black_picture_ratio = black_picture_ratio
        self.silence_noise_db = silence_noise_db
        self.silence_min_duration_s = silence_min_duration_s
        self.duration_tolerance_s = duration_tolerance_s

    async def inspect(
        self, video_path: Path, *, expected_duration_s: float | None = None
    ) -> list[ReviewIssue]:
        return await asyncio.to_thread(
            self._inspect_sync, video_path, expected_duration_s
        )

    def _inspect_sync(
        self, video_path: Path, expected_duration_s: float | None
    ) -> list[ReviewIssue]:
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        duration_s, stream_types = self._probe(video_path)
        issues: list[ReviewIssue] = []
        if "video" not in stream_types:
            issues.append(
                ReviewIssue(
                    kind="general",
                    description="Final video has no video stream.",
                )
            )
        if "audio" not in stream_types:
            issues.append(
                ReviewIssue(
                    kind="narration",
                    description="Final video has no audio stream.",
                )
            )
        if (
            expected_duration_s is not None
            and abs(duration_s - expected_duration_s) > self.duration_tolerance_s + 1e-6
        ):
            issues.append(
                ReviewIssue(
                    kind="timing",
                    description=(
                        f"Final video duration {duration_s:.2f}s differs from "
                        f"the edit timeline {expected_duration_s:.2f}s by more "
                        f"than {self.duration_tolerance_s:.2f}s."
                    ),
                )
            )
        if "video" in stream_types:
            stderr = self._run_ffmpeg(
                [
                    "-an",
                    "-vf",
                    "blackdetect="
                    f"d={self.black_min_duration_s:.6f}:"
                    f"pic_th={self.black_picture_ratio:.3f}:"
                    f"pix_th={self.black_pixel_threshold:.3f}",
                ],
                video_path,
            )
            for start, end in parse_black_intervals(stderr):
                issues.append(
                    ReviewIssue(
                        kind="visual",
                        timestamp_s=start,
                        description=(
                            f"Black frames detected from {start:.2f}s to "
                            f"{end:.2f}s ({end - start:.2f}s)."
                        ),
                    )
                )
        if "audio" in stream_types:
            stderr = self._run_ffmpeg(
                [
                    "-vn",
                    "-af",
                    "silencedetect="
                    f"noise={self.silence_noise_db:.2f}dB:"
                    f"d={self.silence_min_duration_s:.6f}",
                ],
                video_path,
            )
            for start, end in parse_silence_intervals(stderr):
                issues.append(
                    ReviewIssue(
                        kind="narration",
                        timestamp_s=start,
                        description=(
                            f"Audio silence detected from {start:.2f}s to "
                            f"{end:.2f}s ({end - start:.2f}s)."
                        ),
                    )
                )
        issues.sort(
            key=lambda issue: (
                issue.timestamp_s is None,
                issue.timestamp_s or 0.0,
                issue.kind,
                issue.description,
            )
        )
        return issues

    @staticmethod
    def _probe(video_path: Path) -> tuple[float, set[str]]:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=codec_type",
                "-of",
                "json",
                str(video_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(result.stdout)
        try:
            duration_s = float(payload["format"]["duration"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Could not read final video duration") from exc
        if duration_s <= 0:
            raise ValueError("Final video duration must be positive")
        streams = {item.get("codec_type") for item in payload.get("streams", [])}
        return duration_s, {item for item in streams if item}

    def _run_ffmpeg(self, filter_args: list[str], video_path: Path) -> str:
        result = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-nostats",
                "-i",
                str(video_path),
                *filter_args,
                "-f",
                "null",
                "-",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            tail = result.stderr[-2000:]
            raise RuntimeError(f"Deterministic video checks failed:\n{tail}")
        return result.stderr

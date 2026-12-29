"""Timestamped subtitle cues shared by catalog indexes, import and cutting."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass

_TIMING = re.compile(
    r"(?:(\d+):)?(\d{1,2}):(\d{2})(?:[.,](\d{1,3}))?\s*-->\s*"
    r"(?:(\d+):)?(\d{1,2}):(\d{2})(?:[.,](\d{1,3}))?"
)
_TAG = re.compile(r"</?[^>]+>")
_ASS = re.compile(r"\{\\[^}]+\}")


@dataclass(frozen=True)
class SubtitleCue:
    start_s: float
    end_s: float
    text: str


def timestamp_seconds(
    hours: str | None, minutes: str, seconds: str, fraction: str | None
) -> float:
    # SRT milliseconds use commas; WebVTT timestamps use dots. VTT permits hours
    # to be omitted; SRT requires hours for a stable absolute timeline.
    hours_value = int(hours) if hours is not None else 0
    minutes_value, seconds_value = int(minutes), int(seconds)
    if minutes_value >= 60 or seconds_value >= 60:
        raise ValueError("Subtitle timestamp minutes/seconds out of range")
    fractional = (fraction or "").ljust(3, "0")
    return (
        hours_value * 3600 + minutes_value * 60 + seconds_value + int(fractional) / 1000
    )


def parse_subtitle_cues(payload: str, *, vtt: bool = False) -> list[SubtitleCue]:
    """Parse ordinary SRT and WebVTT into source-time ranges, without reflow.

    Handles optional numeric cue IDs, BOM/CRLF, multi-line captions, markup and
    WebVTT timestamps without an hours field. Malformed/zero-length blocks are
    ignored. STYLE/NOTE/REGION sections are not captions and are omitted.
    """
    normalized = payload.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    cues: list[SubtitleCue] = []
    for block in re.split(r"\n[ \t]*\n+", normalized):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        timing_rows = [i for i, line in enumerate(lines) if "-->" in line]
        if not timing_rows:
            continue
        timing_index = timing_rows[0]
        match = _TIMING.match(lines[timing_index].replace("\u00a0", " "))
        if match is None:
            continue
        try:
            start = timestamp_seconds(*match.groups()[:4])
            end = timestamp_seconds(*match.groups()[4:])
        except (ValueError, TypeError):
            continue
        if start < 0 or end <= start:
            continue
        content_lines = []
        for line in lines[timing_index + 1 :]:
            if vtt and line.startswith(("NOTE", "STYLE", "REGION")):
                break
            cleaned = _TAG.sub("", _ASS.sub("", html.unescape(line))).strip()
            if cleaned:
                content_lines.append(cleaned)
        text = " ".join(content_lines).strip()
        if text:
            cues.append(SubtitleCue(start_s=start, end_s=end, text=text))
    return cues


def srt_timestamp(seconds: float) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds_value, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds_value:02d},{milliseconds:03d}"


def render_srt(cues: list[SubtitleCue]) -> str:
    if not cues:
        return ""
    blocks = [
        f"{index}\n{srt_timestamp(cue.start_s)} --> "
        f"{srt_timestamp(cue.end_s)}\n{cue.text}"
        for index, cue in enumerate(cues, 1)
    ]
    return "\n\n".join(blocks) + "\n"


def cue_text(cues: list[SubtitleCue]) -> str:
    return " ".join(cue.text for cue in cues)

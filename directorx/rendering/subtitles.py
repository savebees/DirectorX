from __future__ import annotations

import re
from dataclasses import dataclass

from directorx.core.models import NarrationSegment

_CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]")
_SENTENCE_END = "。！？!?；;…"
_CLAUSE_END = "，,、：:—"
_CLOSERS = "”’\"')）」』】]}"


@dataclass(frozen=True)
class SubtitleCue:
    start_s: float
    end_s: float
    text: str


def _is_cjk(char: str) -> bool:
    return bool(_CJK.match(char))


def _display_width(text: str) -> int:
    """Estimate character cells: CJK counts 1, Latin/digits count 0.55."""
    units = sum(1.0 if _is_cjk(c) else 0.3 if c.isspace() else 0.55 for c in text)
    return max(1, int(units + 0.999))


def _split_clauses(text: str) -> list[str]:
    clauses: list[str] = []
    start = 0
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        boundary = char in _SENTENCE_END or char in _CLAUSE_END
        if char == "." and (index == length - 1 or text[index + 1].isspace()):
            boundary = True
        if boundary:
            tail = index + 1
            while tail < length and text[tail] in _CLOSERS:
                tail += 1
            piece = text[start:tail].strip()
            if piece:
                clauses.append(piece)
            start = tail
            while start < length and text[start].isspace():
                start += 1
            index = start
            continue
        index += 1
    leftover = text[start:].strip()
    if leftover:
        clauses.append(leftover)
    return clauses


def _split_oversize(piece: str, max_chars: int, *, prefer_words: bool) -> list[str]:
    if _display_width(piece) <= max_chars:
        return [piece]
    result: list[str] = []
    while piece:
        if _display_width(piece) <= max_chars:
            result.append(piece)
            break
        upper = 1
        while upper < len(piece) and _display_width(piece[: upper + 1]) <= max_chars:
            upper += 1
        cut = upper
        if prefer_words:
            for index in range(upper, max(0, int(upper * 0.55)), -1):
                if piece[index - 1].isspace():
                    cut = index
                    break
            else:
                # If the first token itself exceeds the line width, split on
                # a hyphen before falling back to a hard character break.
                for index in range(upper, max(0, int(upper * 0.55)), -1):
                    if piece[index - 1] == "-":
                        cut = index
                        break
        head = piece[:cut].strip()
        piece = piece[cut:].strip()
        if head:
            result.append(head)
    return result


def _join(clauses: list[str]) -> str:
    """Join clauses while keeping Latin words separated and CJK compact."""
    joined = ""
    for clause in clauses:
        if not joined:
            joined = clause
        elif _is_cjk(joined[-1]) and (
            _is_cjk(clause[0]) or clause[0] in _SENTENCE_END or clause[0] in _CLAUSE_END
        ):
            joined += clause
        else:
            joined += " " + clause
    return joined


def _wrap(text: str, max_chars: int, max_lines: int) -> list[str]:
    if not text:
        return []
    words_script = bool(re.search(r"[A-Za-z]{2,}", text))
    lines = _split_oversize(text, max_chars, prefer_words=words_script)
    return [
        "\n".join(lines[i : i + max_lines]) for i in range(0, len(lines), max_lines)
    ]


def _fits(text: str, max_chars: int, max_lines: int) -> bool:
    if _display_width(text) > max_chars * max_lines:
        return False
    parts = _split_oversize(
        text, max_chars, prefer_words=bool(re.search(r"[A-Za-z]{2,}", text))
    )
    return len(parts) <= max_lines


def _group_clauses(
    clauses: list[str], max_chars: int, max_lines: int, max_cps: float, duration: float
) -> list[str]:
    """Greedily merge adjacent clauses while staying inside width and CPS."""
    groups = list(clauses)
    changed = True
    while changed and len(groups) > 1:
        changed = False
        best_index: int | None = None
        best_compact: int | None = None
        for index in range(len(groups) - 1):
            candidate = _join([groups[index], groups[index + 1]])
            if _display_width(candidate) > max_chars or not _fits(
                candidate, max_chars, max_lines
            ):
                continue
            compact = len(re.sub(r"\s+", "", candidate))
            if compact / max_cps > duration / len(groups):
                continue
            if best_compact is None or compact < best_compact:
                best_index = index
                best_compact = compact
        if best_index is not None:
            groups[best_index : best_index + 2] = [
                _join([groups[best_index], groups[best_index + 1]])
            ]
            changed = True
    return groups


def _split_for_cps(
    group: str, budget_s: float, max_cps: float, max_chars: int
) -> list[str]:
    """Split one long clause until each displayed chunk fits the CPS budget."""
    if len(re.sub(r"\s+", "", group)) / max_cps <= budget_s:
        return [group]
    # Respect natural word/CJK boundaries as far as the budget allows.
    prefer_words = bool(re.search(r"[A-Za-z]{2,}", group))
    natural = _split_oversize(group, max_chars, prefer_words=prefer_words)
    if len(natural) == 1:
        # Fit as many characters as read budget allows, then continue.
        limit_chars = max(1, int(budget_s * max_cps))
        natural = _split_oversize(group, limit_chars, prefer_words=prefer_words)
    result: list[str] = []
    for piece in natural:
        if len(result) == 0 and len(piece) / max_cps <= budget_s:
            result.append(piece)
        elif (
            len(result)
            and len(re.sub(r"\s+", "", _join([result[-1], piece]))) / max_cps
            <= budget_s
        ):
            result[-1] = _join([result[-1], piece])
        else:
            result.append(piece)
    return result


def _cue_boundaries(
    groups: list[str], duration_s: float, word_timings: list
) -> list[tuple[float, float]]:
    total_chars = sum(len(re.sub(r"\s+", "", group)) or 1 for group in groups)
    boundaries: list[tuple[float, float]] = []
    if word_timings:
        normalized_groups = [re.sub(r"\s+", "", group).casefold() for group in groups]
        normalized_words = [
            re.sub(r"\s+", "", word.text).casefold() for word in word_timings
        ]
        cursor = 0
        cursor_s = 0.0
        for group in normalized_groups:
            started = False
            start_s: float | None = None
            consumed = 0
            end_s = cursor_s
            while cursor < len(word_timings) and consumed < len(group):
                word = word_timings[cursor]
                if not started and word.text.strip():
                    start_s = word.start_s
                    started = True
                consumed += len(normalized_words[cursor])
                end_s = word.end_s
                cursor += 1
            if start_s is None:
                start_s = cursor_s
            start_s = max(cursor_s, min(duration_s, start_s))
            end_s = max(start_s, min(duration_s, end_s))
            boundaries.append((start_s, end_s))
            cursor_s = end_s
        return boundaries
    cursor_s = 0.0
    chars_left = total_chars
    for group in groups:
        chars = len(re.sub(r"\s+", "", group)) or 1
        end_s = cursor_s + duration_s * chars / max(chars_left, chars)
        end_s = min(duration_s, max(cursor_s, end_s))
        boundaries.append((cursor_s, end_s))
        cursor_s = end_s
        chars_left -= chars
    return boundaries


def build_subtitle_cues(
    segment: NarrationSegment,
    *,
    max_chars: int = 32,
    max_lines: int = 2,
    max_cps: float = 18.0,
    min_duration_s: float = 0.8,
) -> list[SubtitleCue]:
    """Split one narration beat into readable subtitle cues.

    Cues follow sentence and clause punctuation first. When a clause is longer
    than the visible width allows, it is split at word boundaries (for spaced
    languages) or by character budget (for CJK). Extra timed words from TTS are
    used when available so each cue starts/ends at the spoken words it covers.
    Timing stays inside the narration span of its beat so cues never overlap the
    following clip.
    """
    if max_chars <= 0 or max_lines <= 0 or max_cps <= 0 or min_duration_s < 0:
        raise ValueError("Subtitle limits must be positive")
    text = re.sub(r"\s+", " ", segment.text.strip())
    if not text:
        return []
    duration_s = min(segment.duration_s, segment.target_duration_s)
    clauses = _split_clauses(text)
    clause_limit = max_chars * max_lines
    oversized: list[str] = []
    for clause in clauses:
        prefer_words = bool(re.search(r"[A-Za-z]{2,}", clause))
        oversized.extend(
            _split_oversize(clause, clause_limit, prefer_words=prefer_words)
        )
    groups = _group_clauses(oversized, max_chars, max_lines, max_cps, duration_s)
    # Split any group whose reading time is too fast for its proportional time.
    if groups:
        groups = [
            part
            for group in groups
            for part in _split_for_cps(
                group,
                duration_s / len(groups) * 0.95,
                max_cps,
                clause_limit,
            )
        ]
    # Avoid unbounded cue count on very short beats: merge back anything that
    # cannot get its minimum reading duration while still matching width.
    if min_duration_s and len(groups) * min_duration_s > duration_s:
        merged = [groups[0]] if groups else []
        for group in groups[1:]:
            candidate = _join([merged[-1], group])
            if _fits(candidate, max_chars, max_lines):
                merged[-1] = candidate
            else:
                merged.append(group)
        groups = merged
    if not groups:
        return []
    boundaries = _cue_boundaries(groups, duration_s, segment.word_timings)
    if (
        not segment.word_timings
        and duration_s > 0
        and boundaries
        and sum(end > start for start, end in boundaries) > 1
    ):
        # The proportional allocator assigns a final short word 0s when a
        # punctuation-delimited cue falls over the narration audio end. That
        # line is never displayable, regardless of the minimum-duration hint.
        # Repartition by visible reading load within the exact same audio span,
        # keeping every word and the original punctuation. Do not change times
        # when trustworthy word timestamps govern the actual speech.
        weights = [len(re.sub(r"\s+", "", group)) for group in groups]
        total = sum(weights)
        if total:
            edges = [0.0]
            for weight in weights:
                edges.append(edges[-1] + duration_s * weight / total)
            boundaries = list(zip(edges[:-1], edges[1:], strict=True))
    # Whitespace is part of a spoken phrase but has no visible glyphs. Give
    # non-whitespace display time priority, including at the very end of an
    # utterance. Preserve shown text and never borrow time from a later beat.
    visible_chars = [len(re.sub(r"\s+", "", group)) for group in groups]
    if (
        visible_chars
        and visible_chars[-1] == 0
        and any(count > 0 for count in visible_chars)
        and segment.word_timings
        and boundaries[-1][1] > boundaries[-1][0]
    ):
        # A punctuation-only tail can have a zero-width TTS word event.
        # With word-timed speech, give the final visible cue the real audio
        # tail instead of emitting subtitle lines no reader can see.
        last_visible = max(index for index, count in enumerate(visible_chars) if count)
        boundaries[last_visible] = (
            boundaries[last_visible][0],
            boundaries[-1][1],
        )
        for index in range(last_visible + 1, len(boundaries)):
            boundaries[index] = (boundaries[-1][1], boundaries[-1][1])
    cues: list[SubtitleCue] = []
    previous_end = 0.0
    for (start_s, end_s), group in zip(boundaries, groups, strict=True):
        start_s = max(previous_end, start_s)
        end_s = max(start_s, end_s)
        if min_duration_s and end_s - start_s < min_duration_s:
            # At the very end of the beat this can only shorten silence before
            # the cue, never borrow time from the next beat.
            start_s = max(previous_end, end_s - min_duration_s)
        wrapped = _wrap(group, max_chars, max_lines)
        if not wrapped:
            wrapped = [group]
        span_s = end_s - start_s
        for index, piece in enumerate(wrapped):
            cue_start = start_s + span_s * index / len(wrapped)
            cue_end = start_s + span_s * (index + 1) / len(wrapped)
            cues.append(SubtitleCue(start_s=cue_start, end_s=cue_end, text=piece))
        previous_end = end_s
    return cues

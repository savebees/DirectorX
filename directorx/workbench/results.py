"""Per-beat results, main-source links and revision history for one run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from directorx.core.models import (
    EditTimeline,
    GroundingManifest,
    NarrationManifest,
    ReviewReport,
    Storyboard,
)


def _load(path: Path, model: Any) -> Any:
    if not path.is_file():
        return None
    return model.model_validate_json(path.read_text(encoding="utf-8"))


def _range(clip: Any) -> dict[str, Any]:
    source = Path(clip["source_video"]) if clip.get("source_video") else None
    return {
        "source_video": str(source) if source else None,
        "source_name": source.name if source else None,
        "source_start_s": clip["source_range"]["start_s"],
        "source_end_s": clip["source_range"]["end_s"],
    }


def _revision_view(directory: Path, *, id: str) -> dict[str, Any] | None:
    timeline = _load(directory / "timeline.json", EditTimeline)
    board = _load(directory / "storyboard.json", Storyboard)
    grounding = _load(directory / "grounding.json", GroundingManifest)
    narration = _load(directory / "narration.json", NarrationManifest)
    review = _load(directory / "review.json", ReviewReport)
    if timeline is None and board is None and grounding is None:
        return None
    meta_path = directory / "revision.json"
    try:
        meta = (
            json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path.is_file()
            else {}
        )
    except (OSError, json.JSONDecodeError):
        meta = {}
    number = meta.get("revision")
    label = (
        "Current"
        if id == "current"
        else "Original"
        if id == "00-original"
        else f"Revision {number or id.lstrip('0')}"
    )
    return {
        "id": id,
        "label": label,
        "revision": number if id != "00-original" else 0,
        "targets": meta.get("revision_targets")
        or ([meta["revision_target"]] if meta.get("revision_target") else []),
        "issue_kinds": meta.get("issue_kinds")
        or ([meta["issue_kind"]] if meta.get("issue_kind") else []),
        "affected_beat_ids": meta.get("affected_beat_ids") or [],
        "issues": meta.get("issues")
        or (review.model_dump(mode="json")["issues"] if review else []),
        "previous_review_summary": meta.get("previous_review_summary"),
        "review": review.model_dump(mode="json") if review else None,
        "timeline": timeline.model_dump(mode="json") if timeline else None,
        "storyboard": board.model_dump(mode="json") if board else None,
        "grounding": grounding.model_dump(mode="json") if grounding else None,
        "narration": narration.model_dump(mode="json") if narration else None,
    }


def _beat_links(view: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    timeline = view.get("timeline") or {}
    clips = {clip["shot_id"]: clip for clip in timeline.get("clips", [])}
    links: dict[str, list[dict[str, Any]]] = {}
    for beat in timeline.get("beats", []):
        links[beat["beat_id"]] = [
            {"clip_id": cid, **_range(clips[cid])}
            for cid in beat["clip_ids"]
            if cid in clips and clips[cid].get("source_video")
        ]
    return links


def _source_diff(
    before: dict[str, Any], after: dict[str, Any], beat_ids: list[str]
) -> dict[str, Any]:
    old = _beat_links(before)
    new = _beat_links(after)
    return {
        beat_id: {"before": old.get(beat_id, []), "after": new.get(beat_id, [])}
        for beat_id in beat_ids
        if old.get(beat_id, []) != new.get(beat_id, [])
    }


def build_run_results(record: dict[str, Any]) -> dict[str, Any]:
    """Return current and historical views without inventing intermediate video."""
    run_dir = (Path(record["artifacts_dir"]) / record["run_id"]).resolve()
    if not run_dir.is_dir():
        return {
            "run_id": record["id"],
            "status": record["status"],
            "available": False,
            "reason": "The run has not written an artifacts directory yet.",
            "beats": [],
            "revisions": [],
            "comparisons": [],
        }
    current = _revision_view(run_dir, id="current")
    if current is None:
        return {
            "run_id": record["id"],
            "status": record["status"],
            "available": False,
            "reason": (
                "No timeline or storyboard exists yet. The run may still be starting."
            ),
            "beats": [],
            "revisions": [],
            "comparisons": [],
        }
    timeline = _load(run_dir / "timeline.json", EditTimeline)
    board = _load(run_dir / "storyboard.json", Storyboard)
    review = _load(run_dir / "review.json", ReviewReport)
    boards = {b.id: b for b in (board.beats if board else [])}
    grounded: dict[str, list[dict[str, Any]]] = {}
    for clip in (
        _load(run_dir / "grounding.json", GroundingManifest).clips
        if _load(run_dir / "grounding.json", GroundingManifest)
        else []
    ):
        grounded.setdefault(clip.beat_id, []).append(
            {
                "shot_id": clip.shot_id,
                **{k: v for k, v in _clip_view(clip).items() if k != "shot_id"},
            }
        )
    by_clip = {clip.shot_id: clip for clip in (timeline.clips if timeline else [])}
    beats: list[dict[str, Any]] = []
    for beat in timeline.beats if timeline else []:
        strategy = boards.get(beat.beat_id)
        clip_views = []
        for cid in beat.clip_ids:
            if cid not in by_clip:
                continue
            clip = by_clip[cid]
            matches = [s for s in grounded.get(beat.beat_id, []) if s["shot_id"] == cid]
            if matches:
                clip_views.extend(matches)
            else:
                clip_views.append({"shot_id": cid, **_clip_view(clip)})
        beats.append(
            {
                "beat_id": beat.beat_id,
                "output_start_s": beat.start_s,
                "output_end_s": beat.end_s,
                "output_duration_s": beat.duration_s,
                "narration_duration_s": beat.narration_duration_s,
                "story_content": strategy.story_content if strategy else None,
                "visual_intent": strategy.visual_intent if strategy else None,
                "mood": strategy.mood if strategy else None,
                "narration": strategy.narration if strategy else None,
                "clips": clip_views,
            }
        )
    previous: list[dict[str, Any]] = []
    revisions_dir = run_dir / "revisions"
    if revisions_dir.is_dir():
        for directory in sorted(revisions_dir.iterdir()):
            if directory.is_dir() and directory.name != "recovery":
                view = _revision_view(directory, id=directory.name)
                if view:
                    previous.append(view)
    # Compare only historical/reviewed snapshots. A newer in-progress revision
    # can exist on disk but must not be presented as a completed final result.
    # A completed run requires review pass; failed/unfinished runs still show
    # which earlier snapshots were actually written for diagnostic purposes.
    last_promoted = max(
        (
            item["revision"]
            for item in previous
            if item["revision"] is not None
            and item["timeline"] is not None
            and item["timeline"] == current["timeline"]
        ),
        default=0,
    )
    originals = [item for item in previous if item["id"] == "00-original"]
    revisions = []
    comparisons = []
    for item in previous:
        if item["id"] == "00-original" or (item["revision"] or 0) > (
            last_promoted or 0
        ):
            continue
        before = (
            originals[0]
            if item["revision"] == 1 and originals
            else next(
                (
                    earlier
                    for earlier in previous
                    if earlier["revision"] == item["revision"] - 1
                ),
                None,
            )
        )
        after = item
        # Compare from the actual saved baseline/revision. Old libraries may
        # lack snapshots; report that gap rather than fabricate source changes.
        if before is None:
            comparison = None
        else:
            ranges_available = (
                before.get("timeline") is not None and after.get("timeline") is not None
            )
            old_ground = before.get("grounding") or {}
            new_ground = after.get("grounding") or {}
            comparison = {
                "range_comparison_available": ranges_available,
                "changed_grounded_clips": sorted(
                    clip["shot_id"]
                    for clip in old_ground.get("clips", [])
                    if clip
                    != next(
                        (
                            new
                            for new in new_ground.get("clips", [])
                            if new["shot_id"] == clip["shot_id"]
                        ),
                        None,
                    )
                )
                if old_ground and new_ground
                else [],
                "before_review_passed": (before.get("review") or {}).get("passed"),
                "after_review_passed": (after.get("review") or {}).get("passed"),
                "before_id": before["id"],
                "after_id": after["id"],
                "changed_source_ranges": _source_diff(
                    before, after, item["affected_beat_ids"]
                )
                if ranges_available
                else {},
                "before_narration": {
                    b["id"]: b.get("narration")
                    for b in ((before.get("storyboard") or {}).get("beats", []))
                },
                "after_narration": {
                    b["id"]: b.get("narration")
                    for b in ((after.get("storyboard") or {}).get("beats", []))
                },
                "note": (
                    "Recorded timeline/grounding/storyboard changes are compared. "
                    "Missing historical snapshots are not inferred."
                ),
            }
        if comparison is not None:
            comparisons.append(
                {
                    "revision": item["revision"],
                    "affected_beat_ids": item["affected_beat_ids"],
                    "targets": item["targets"],
                    "issues": item["issues"],
                    **comparison,
                }
            )
        revisions.append(item)
    return {
        "run_id": record["id"],
        "status": record["status"],
        "available": True,
        "beats": beats,
        "storyboard": board.model_dump(mode="json") if board else None,
        "review": review.model_dump(mode="json") if review else None,
        "review_passed": review.passed if review else None,
        "current": current,
        "revisions": revisions,
        "comparisons": comparisons,
        "final_video_available": (run_dir / "final.mp4").is_file(),
        "subtitles_available": (run_dir / "subtitles.srt").is_file(),
        "notice": (
            "Current is the latest saved timeline. Revision snapshots are historical, "
            "not approval. Source ranges are original-file seconds. "
            "Unpromoted revisions have no finished video preview."
        ),
    }


def _clip_view(clip: Any) -> dict[str, Any]:
    return {
        "shot_id": clip.shot_id,
        "source_video": str(clip.source_video) if clip.source_video else None,
        "source_name": Path(clip.source_video).name if clip.source_video else None,
        "source_start_s": clip.source_range.start_s,
        "source_end_s": clip.source_range.end_s,
        "source_scene_ids": list(clip.source_scene_ids),
        "confidence": clip.confidence,
        "rationale": clip.rationale,
        "evidence_timestamps_s": list(clip.evidence_timestamps_s),
    }

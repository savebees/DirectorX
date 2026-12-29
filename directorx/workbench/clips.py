"""Searchable short clips created as range views of original catalog footage."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import threading
from datetime import UTC, datetime
from typing import Any


class ClipError(ValueError):
    """A source range cannot be turned into a usable clip."""


class ClipService:
    """Explicit, fastrange extraction: source stays intact, clip is a new asset.

    Each saved range belongs to one source asset, captures a content-derived
    filename and never expands beyond the source duration. Repeated requests
    reuse a file only when its recorded source fingerprint and range are equal.
    """

    def __init__(self, workbench: Any) -> None:
        self.workbench = workbench
        self.library = workbench.library
        self.root = self.library.root / "clips"
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._initialise()

    def _db(self) -> sqlite3.Connection:
        db = self.library._connect()
        db.row_factory = sqlite3.Row
        return db

    def _initialise(self) -> None:
        with self._db() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS workbench_clips (
                    asset_id TEXT PRIMARY KEY,
                    source_asset_id TEXT NOT NULL,
                    source_fingerprint TEXT NOT NULL,
                    start_s REAL NOT NULL,
                    end_s REAL NOT NULL,
                    caption TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )"""
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_clip_source "
                "ON workbench_clips(source_asset_id)"
            )

    def _record(self, row: sqlite3.Row, asset: dict[str, Any]) -> dict[str, Any]:
        return {
            **asset,
            "clip": {
                "source_asset_id": row["source_asset_id"],
                "source_fingerprint": row["source_fingerprint"],
                "start_s": row["start_s"],
                "end_s": row["end_s"],
                "caption": row["caption"],
            },
        }

    def clip_info(self, asset_id: str) -> dict[str, Any] | None:
        with self._db() as db:
            row = db.execute(
                "SELECT * FROM workbench_clips WHERE asset_id=?", (asset_id,)
            ).fetchone()
        return dict(row) if row else None

    def annotations(self, assets: list[Any]) -> dict[str, dict[str, Any]]:
        if not assets:
            return {}
        marks = ",".join("?" for _ in assets)
        with self._db() as db:
            rows = db.execute(
                f"SELECT * FROM workbench_clips WHERE asset_id IN ({marks})",
                [a.id for a in assets],
            ).fetchall()
        return {row["asset_id"]: dict(row) for row in rows}

    def create(
        self, source_id: str, *, start_s: float, end_s: float, caption: str = ""
    ) -> dict[str, Any]:
        try:
            start_s, end_s = float(start_s), float(end_s)
        except (TypeError, ValueError) as exc:
            raise ClipError("Use numeric start and end seconds") from exc
        if start_s < 0 or end_s <= start_s:
            raise ClipError("End must be later than start")
        if end_s - start_s > 300:
            raise ClipError("This range is too long for a short clip (max 300 seconds)")
        if end_s - start_s < 0.1:
            raise ClipError("Choose at least 0.1 seconds")
        if len(caption) > 240:
            raise ClipError("Caption must be at most 240 characters")
        source = self.library.get(source_id)
        if source.kind != "video":
            raise ClipError("Only video sources can be cut into clips")
        if not source.path.is_file():
            raise ClipError("Source video is offline or missing")
        if source.duration_s and end_s > source.duration_s + 0.001:
            raise ClipError("End is beyond the source video duration")
        with self._lock:
            # Serialize extraction and record creation across workbench threads.
            with self._db() as db:
                existing = db.execute(
                    "SELECT c.asset_id FROM workbench_clips c "
                    "JOIN assets a ON a.id=c.asset_id WHERE c.source_asset_id=? "
                    "AND c.source_fingerprint=? AND c.start_s=? AND c.end_s=? "
                    "AND a.status='available'",
                    (source.id, source.fingerprint, start_s, end_s),
                ).fetchone()
            if existing and self.library.get(existing["asset_id"]).path.is_file():
                asset = self.workbench.asset_detail(existing["asset_id"])
                if caption.strip() and caption.strip() != asset["clip"]["caption"]:
                    with self._db() as db:
                        db.execute(
                            "UPDATE workbench_clips SET caption=? WHERE asset_id=?",
                            (caption.strip(), existing["asset_id"]),
                        )
                    self.library.edit(existing["asset_id"], title=caption.strip())
                    asset = self.workbench.asset_detail(existing["asset_id"])
                return asset
            parent = self.root / source.fingerprint[:16]
            parent.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S%f")
            output = parent / f"clip-{stamp}.mp4"
            temporary = parent / f".clip-{stamp}.part.mp4"
            metadata = {
                "title": caption.strip()
                or f"{source.title} · {start_s:.1f}–{end_s:.1f}s",
                "comment": (
                    f"Slip source clip from {source.id} [{start_s:.3f}s, {end_s:.3f}s]"
                ),
            }
            command = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{start_s:.3f}",
                "-i",
                str(source.path),
                "-t",
                f"{end_s - start_s:.3f}",
                "-map",
                "0:v:0",
                "-map",
                "0:a?",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "21",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                "-metadata",
                f"title={metadata['title']}",
                "-metadata",
                f"comment={metadata['comment']}",
                str(temporary),
            ]
            try:
                try:
                    run = subprocess.run(command, capture_output=True, timeout=180)
                except FileNotFoundError as exc:
                    raise ClipError("ffmpeg is required to make source clips") from exc
                except subprocess.TimeoutExpired as exc:
                    raise ClipError(
                        "Clip extraction timed out; try a shorter range"
                    ) from exc
                if (
                    run.returncode != 0
                    or not temporary.is_file()
                    or temporary.stat().st_size == 0
                ):
                    raise ClipError("ffmpeg could not extract this source range")
                os.replace(temporary, output)
                created = self.library.add(
                    output,
                    tags=["source-clip"],
                    notes=[f"Clip source: {source.id} {start_s:.3f}s–{end_s:.3f}s"],
                )
                # Recataloging performed by the normal ingest path resets title
                # to the filename. Apply the short-clip title once the asset is
                # fully indexed, before returning it to the user.
                if caption.strip():
                    self.library.edit(created.id, title=caption.strip())
                # Keep subtitles searchable on the new short clip itself. Cue
                # times are local to the extracted media, never full-film time.
                cues = []
                for cue in self.library.subtitle_cues(source.id):
                    lo, hi = (
                        max(start_s, float(cue["start_s"])),
                        min(end_s, float(cue["end_s"])),
                    )
                    if hi > lo:
                        cues.append(
                            {
                                "source": f"clip:{source.id}:{start_s:.3f}",
                                "start_s": round(lo - start_s, 3),
                                "end_s": round(hi - start_s, 3),
                                "text": cue["text"],
                                "ordinal": len(cues) + 1,
                            }
                        )
                if cues:
                    from directorx.media.cues import SubtitleCue, cue_text

                    clip_cues = [
                        SubtitleCue(
                            start_s=item["start_s"],
                            end_s=item["end_s"],
                            text=item["text"],
                        )
                        for item in cues
                    ]
                    self.library._append_transcript(
                        created.id,
                        cues[0]["source"],
                        cue_text(clip_cues),
                        [],
                        cues=clip_cues,
                    )
                if caption.strip():
                    self.library.edit(created.id, title=caption.strip())
                with self._db() as db:
                    db.execute(
                        "INSERT INTO workbench_clips(asset_id, source_asset_id, "
                        "source_fingerprint, start_s, end_s, caption, created_at) "
                        "VALUES (?,?,?,?,?,?,?)",
                        (
                            created.id,
                            source.id,
                            source.fingerprint,
                            start_s,
                            end_s,
                            caption.strip(),
                            datetime.now(UTC).isoformat(timespec="seconds"),
                        ),
                    )
            finally:
                temporary.unlink(missing_ok=True)
            return self.workbench.asset_detail(created.id)

"""On-demand, local review copies of completed workbench renders.

Exports never replace a run's original video. They are derived at most 1280x720,
retain source aspect, scale interlaced video correctly and cap output at 720p.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from directorx.services.reuse_cache import file_digest


class ExportError(ValueError):
    """An export cannot be prepared for the requested run."""


class ExportService:
    """One active conversion per run, writing outside the immutable run tree."""

    def __init__(self, workbench: Any) -> None:
        self.workbench = workbench
        self.root = workbench.state_directory / "exports"
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def _source(self, run_id: str) -> tuple[Path, str]:
        run = self.workbench.tasks.get(run_id)
        if run.get("status") != "completed" or not run.get("final_video"):
            raise ExportError("A review-passed completed run is required before export")
        source = Path(run["final_video"]).resolve()
        expected = (Path(run["artifacts_dir"]) / run["run_id"] / "final.mp4").resolve()
        review_path = expected.with_name("review.json")
        try:
            review = json.loads(review_path.read_text(encoding="utf-8"))
            passed = isinstance(review, dict) and review.get("passed") is True
        except (OSError, json.JSONDecodeError):
            passed = False
        if not passed:
            raise ExportError("The completed run's review approval is missing")
        if source != expected or not source.is_file() or source.stat().st_size == 0:
            raise ExportError("The completed run's final video is missing")
        return source, hashlib.sha256(
            f"{run_id}:{source}:{source.stat().st_size}:{source.stat().st_mtime_ns}".encode()
        ).hexdigest()

    def record(self, run_id: str) -> dict[str, Any]:
        try:
            source, fingerprint = self._source(run_id)
        except ExportError as exc:
            return {
                "run_id": run_id,
                "status": "unavailable",
                "reason": str(exc),
                "download_url": None,
            }
        with self._lock:
            job = self._jobs.get(run_id)
            if (
                job
                and job.get("fingerprint") == fingerprint
                and job.get("status") in {"queued", "running", "ready", "failed"}
            ):
                self._reconcile(job)
                if job.get("status") == "ready" and not Path(job["path"]).is_file():
                    job["status"] = "failed"
                    job["message"] = "The exported copy is no longer on disk."
                return self._public(job)
            target = self.root / f"{run_id}-{fingerprint[:12]}-720p.mp4"
            if target.is_file() and target.stat().st_size > 0:
                job = {
                    "run_id": run_id,
                    "source": str(source),
                    "source_fingerprint": file_digest(source),
                    "fingerprint": fingerprint,
                    "status": "ready",
                    "path": str(target),
                    "size_bytes": target.stat().st_size,
                    "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                    "message": "Verified local 720p copy already exists.",
                }
            else:
                job = {
                    "run_id": run_id,
                    "source": str(source),
                    "source_fingerprint": file_digest(source),
                    "fingerprint": fingerprint,
                    "status": "not_created",
                    "path": None,
                    "size_bytes": None,
                    "created_at": None,
                    "message": (
                        "Export runs only when you request it. "
                        "Original video is not changed."
                    ),
                }
            self._jobs[run_id] = job
            return self._public(job)

    def _public(self, job: dict[str, Any]) -> dict[str, Any]:
        result = {
            key: job.get(key)
            for key in (
                "run_id",
                "status",
                "message",
                "size_bytes",
                "created_at",
                "source_fingerprint",
                "fingerprint",
            )
        }
        result["download_url"] = (
            f"/api/runs/{job['run_id']}/export?download=1"
            if job.get("status") == "ready"
            else None
        )
        return result

    def _reconcile(self, job: dict[str, Any]) -> None:
        process = job.get("process")
        if process is not None and job.get("status") == "running":
            code = process.poll()
            if code is None:
                return
            job["process"] = None
            if code == 0:
                target = Path(job["target"])
                if target.is_file() and target.stat().st_size > 0:
                    os.replace(target, job["path"])
                    job.update(
                        status="ready",
                        size_bytes=Path(job["path"]).stat().st_size,
                        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
                        message=(
                            "Review copy ready (up to 720p). "
                            "Original video is unchanged."
                        ),
                    )
                else:
                    job.update(
                        status="failed", message="Export produced no usable video."
                    )
            else:
                Path(job.get("target", "")).unlink(missing_ok=True)
                job.update(
                    status="failed",
                    message=(
                        "ffmpeg could not export this video. "
                        "Check that the original runs locally and try again."
                    ),
                )
        if job.get("status") == "queued" and process is None:
            self._start(job)

    def _start(self, job: dict[str, Any]) -> None:
        run_id = job["run_id"]
        source = Path(job["source"])
        fingerprint = job["fingerprint"]
        path = self.root / f"{run_id}-{fingerprint[:12]}-720p.mp4"
        target = path.with_suffix(".part.mp4")
        target.unlink(missing_ok=True)
        fd, raw_log = tempfile.mkstemp(
            dir=self.root, prefix=f"{run_id}-", suffix=".log"
        )
        os.close(fd)
        job.update(
            target=str(target),
            log_path=raw_log,
            path=str(path),
            status="running",
            message=(
                "Converting a review copy (up to 720p) in the background. "
                "You can keep browsing."
            ),
        )
        # Fit into a 1280x720 box without upscaling and round to even
        # dimensions for H.264. Portrait and square videos keep their aspect.
        command = [
            "ffmpeg",
            "-hide_banner",
            "-nostdin",
            "-y",
            "-i",
            str(source),
            "-vf",
            "scale=w='min(1280,iw)':h='min(720,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            "-max_muxing_queue_size",
            "2048",
            str(target),
        ]
        try:
            with Path(raw_log).open("wb") as log:
                job["process"] = subprocess.Popen(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                )
        except OSError:
            job.update(
                status="failed",
                process=None,
                message="FFmpeg is unavailable. Install FFmpeg and try again.",
            )
            target.unlink(missing_ok=True)

    def start(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            record = self.record(run_id)
            if record["status"] == "unavailable":
                raise ExportError(record["reason"])
            job = self._jobs[run_id]
            self._reconcile(job)
            if job["status"] == "not_created":
                job.update(status="queued", message="Export queued.")
                if job.get("process") is None:
                    self._start(job)
            return self._public(job)

    def close(self) -> None:
        # Do not leave duplicate conversions behind when the server shuts down.
        with self._lock:
            for job in list(self._jobs.values()):
                process = job.get("process")
                if process is not None and process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()
                    Path(job["target"]).unlink(missing_ok=True)
                    job.update(
                        status="cancelled",
                        process=None,
                        message="Export cancelled when the workbench closed.",
                    )

    def path(self, run_id: str) -> Path:
        with self._lock:
            record = self.record(run_id)
            if record["status"] == "unavailable":
                raise ExportError(record.get("reason") or "The run cannot be exported")
            job = self._jobs.get(run_id, {})
            self._reconcile(job)
            if job.get("status") != "ready":
                raise ExportError("The review export is not ready yet")
            path = Path(job["path"]).resolve()
            if path.parent != self.root.resolve() or not path.is_file():
                raise ExportError("The 720p export file is missing")
            return path

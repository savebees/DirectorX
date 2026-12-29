"""Project-bin launch plans and a supervised CLI job for the local workbench."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class LaunchError(ValueError):
    pass


class ProjectTasks:
    """Small durable job registry, one CLI director process per task.

    The worker is the existing ``directorx.cli.run`` entry point, not a copy of
    the director graph. Source selections are constrained to the project bin by
    the CLI's scene validation. Status reflects the actual process, not an
    optimistic "rendering" state.
    """

    def __init__(self, workbench: Any) -> None:
        self.workbench = workbench
        self.library = workbench.library
        self.root = self.workbench.state_directory / "tasks"
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _record_path(self, task_id: str) -> Path:
        path = (self.root / f"{task_id}.json").resolve()
        if (
            not path.is_relative_to(self.root.resolve())
            or "/" in task_id
            or ".." in task_id
        ):
            raise KeyError(f"Unknown launch task: {task_id}")
        return path

    def _read(self, task_id: str) -> dict[str, Any]:
        path = self._record_path(task_id)
        if not path.is_file():
            raise KeyError(f"Unknown launch task: {task_id}")
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise LaunchError(f"Could not read launch task {task_id}") from exc

    def _write(self, record: dict[str, Any]) -> None:
        path = self._record_path(record["id"])
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(temporary, path)

    def _alive(self, record: dict[str, Any]) -> bool:
        pid = record.get("pid")
        if record["status"] not in {"starting", "running"} or not isinstance(pid, int):
            return False
        try:
            os.kill(pid, 0)
        except (OSError, ValueError):
            return False
        # PID reuse after a restart must not look like a completed job.
        if hasattr(os, "proc_pidpath") and record.get("executable"):
            try:
                return (
                    os.path.basename(os.proc_pidpath(pid))
                    == Path(record["executable"]).name
                )
            except OSError:
                return False
        return True

    def _refresh(self, record: dict[str, Any]) -> dict[str, Any]:
        if record["status"] in {"starting", "running"} and not self._alive(record):
            exit_code = record.get("exit_code")
            run_dir = Path(record.get("artifacts_dir", "")) / record.get("run_id", "")
            final_video = run_dir / "final.mp4"
            review = run_dir / "review.json"
            passed = False
            if review.is_file():
                try:
                    review_payload = json.loads(review.read_text(encoding="utf-8"))
                    passed = review_payload.get("passed") is True
                except (json.JSONDecodeError, AttributeError, OSError):
                    passed = False
            if (
                exit_code == 0
                and final_video.is_file()
                and final_video.stat().st_size > 0
                and passed
            ):
                record.update(
                    status="completed",
                    message="Director finished with a review-passed final video.",
                    final_video=str(final_video.resolve()),
                    report_path=str((run_dir / "project-report.md").resolve()),
                )
            elif record.get("cancelled"):
                record.update(status="cancelled", message="Stopped by you.")
            else:
                record.update(
                    status="failed",
                    message=(
                        "Director run exited without a review-passed final video"
                        f"{f' (code {exit_code})' if exit_code is not None else ''}."
                        " Review the log."
                    ),
                )
            self._write(record)
        return record

    def _task_record(self, record: dict[str, Any]) -> dict[str, Any]:
        record = self._refresh(record)
        hidden = {"argv"}
        public = {key: value for key, value in record.items() if key not in hidden}
        public["log_tail"] = self._log_tail(record)
        return public

    def _log_tail(self, record: dict[str, Any], limit: int = 3000) -> str:
        log_path = record.get("log_path")
        if not log_path or not Path(log_path).is_file():
            return ""
        with Path(log_path).open("rb") as stream:
            stream.seek(0, 2)
            size = stream.tell()
            stream.seek(max(0, size - limit))
            return stream.read().decode("utf-8", errors="replace")

    def result(self, task_id: str) -> dict[str, Any]:
        """Read latest completed/partial outcome artifacts for one run.

        Accept a run only within its recorded artifacts directory. Artifacts
        are parsed through strict core models so malformed or stale files do
        not masquerade as current output.
        """
        from directorx.workbench.results import build_run_results

        record = self._refresh(self._read(task_id))
        return build_run_results(record)

    def safe_artifact(self, task_id: str, relative: str) -> Path:
        """Expose only known run artifacts, never arbitrary filesystem paths."""
        record = self._read(task_id)
        run_dir = (Path(record["artifacts_dir"]) / record["run_id"]).resolve()
        allowed = {
            "final.mp4",
            "subtitles.srt",
            "review.json",
            "timeline.json",
            "grounding.json",
            "storyboard.json",
            "narration/narration.json",
        }
        if not isinstance(relative, str) or "\x00" in relative:
            raise KeyError(f"Unknown run artifact: {relative}")
        candidate = (run_dir / relative).resolve()
        if (
            relative not in allowed
            or not candidate.is_relative_to(run_dir)
            or not candidate.is_file()
            or candidate.is_symlink()
        ):
            raise KeyError(f"Unknown run artifact: {relative}")
        return candidate

    def _validated_project(
        self, project_id: str
    ) -> tuple[dict[str, Any], list[Any], list[str]]:
        project = self.workbench.project(project_id)
        assets = project["assets"]
        problems: list[str] = []
        if not assets:
            problems.append("Add at least one clip to the project bin.")
        if not project["brief"].strip():
            problems.append("Add a creative brief before running the director.")
        videos = [a for a in assets if a["kind"] == "video"]
        if not videos:
            problems.append(
                "The director requires at least one video clip "
                "(audio and stills are not sources yet)."
            )
        for asset in assets:
            if asset["status"] != "available":
                problems.append(f"Reconnect offline media: {asset['title']}.")
            elif asset["kind"] == "video" and not Path(asset["path"]).is_file():
                problems.append(f"Source video is missing: {asset['title']}.")
        return project, videos, problems

    def _pending_ranges(self, videos: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Pass range windows for original-library clip views, not already-cut files."""
        result = []
        for video in videos:
            clip = video.get("clip")
            if not clip:
                continue
            if self.library.root / "clips" in Path(video["path"]).resolve().parents:
                continue
            result.append(
                {
                    "path": video["path"],
                    "start_s": float(clip["start_s"]),
                    "end_s": float(clip["end_s"]),
                }
            )
        return result

    def _next_run_id(self, project_id: str, artifacts_root: Path) -> str:
        """Return a stable fresh id for each new launch, never a fixed slug."""
        prior = self.list(project_id=project_id)
        used = {row.get("run_id") for row in prior} | {row.get("id") for row in prior}
        for row in prior:
            if row.get("artifacts_dir") and row.get("run_id"):
                used.add(f"{row['artifacts_dir']}::{row['run_id']}")
        maximum = 0
        for row in prior:
            raw = str(row.get("run_id") or "")
            suffix = raw.rsplit("-edit-", 1)[-1] if "-edit-" in raw else ""
            if suffix.isdigit():
                maximum = max(maximum, int(suffix))
        # Real prior output directories are also reserved, so a deleted job
        # record cannot cause a new attempt to overwrite earlier artifacts.
        for directory in artifacts_root.glob(f"{project_id}-edit-*"):
            suffix = directory.name.rsplit("-edit-", 1)[-1]
            if suffix.isdigit():
                maximum = max(maximum, int(suffix))
        for plan_file in self._plan_paths(project_id).glob("*.json"):
            try:
                planned = json.loads(plan_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(planned, dict) and planned.get("project_id") == project_id:
                used.add(str(planned.get("run_id") or ""))
                raw = str(planned.get("run_id") or "")
                suffix = raw.rsplit("-edit-", 1)[-1] if "-edit-" in raw else ""
                if suffix.isdigit():
                    maximum = max(maximum, int(suffix))
        number = max(len(prior), maximum) + 1
        while True:
            candidate = f"{project_id}-edit-{number:02d}"
            if (
                candidate not in used
                and f"{artifacts_root.resolve()}::{candidate}" not in used
                and not (artifacts_root / candidate).exists()
            ):
                return candidate
            number += 1

    def _plan_paths(self, project_id: str) -> Path:
        return self.root / "plans"

    def build_plan(
        self, project_id: str, *, config_path: Path | None = None, write: bool = True
    ) -> dict[str, Any]:
        project, videos, problems = self._validated_project(project_id)
        config_file = (
            Path(config_path).expanduser().resolve()
            if config_path
            else Path.cwd() / "config.toml"
        )
        if not config_file.is_file():
            problems.append(
                f"No config.toml found at {config_file}. Pass --config or create it."
            )
        if problems:
            raise LaunchError("Cannot prepare a director run: " + " ".join(problems))
        # Do not give the director access to unlisted sources. Source ordering is
        # the order the user assembled in the project; omitted clips are named.
        source_ids = [asset["id"] for asset in videos]
        plan_id = f"plan-{datetime.now(UTC).strftime('%Y%m%d%H%M%S%f')}"
        artifacts = self.library.root / ".directorx" / "workbench-artifacts"
        brief_path = self._plan_paths(project_id) / f"{project_id}-{plan_id}.md"
        suggested_run_id = self._next_run_id(project_id, artifacts)
        command = [
            sys.executable,
            "-m",
            "directorx.cli.run",
            "--config",
            str(config_file),
            "--project-id",
            suggested_run_id,
            "--brief-file",
            str(brief_path.resolve()),
            "--target-duration",
            str(project["target_duration_s"]),
            "--project-report",
        ]
        for video in videos:
            command.extend(["--video", video["path"]])
        for video in videos:
            command.extend(["--allowed-source", video["path"]])
        # A source-clip asset is already an explicit cut of its source. The
        # video itself is pinned and passed as the run input; no need to re-cut.
        windows = self._pending_ranges(videos)
        for window in windows:
            command.extend(
                [
                    "--clip-range",
                    f"@{window['path']}:{window['start_s']}:{window['end_s']}",
                ]
            )
        plan = {
            "id": plan_id,
            "project_id": project_id,
            "project_name": project["name"],
            "brief": project["brief"],
            "target_duration_s": project["target_duration_s"],
            "source_ids": source_ids,
            "source_paths": [v["path"] for v in videos],
            "video_source_windows": windows,
            "excluded_assets": [
                {"id": a["id"], "title": a["title"], "kind": a["kind"]}
                for a in project["assets"]
                if a["kind"] != "video"
            ],
            "brief_path": str(brief_path.resolve()),
            "artifacts_dir": str(artifacts.resolve()),
            "argv": command,
            "command": shlex.join(command),
            "run_id": suggested_run_id,
            "config_path": str(command[command.index("--config") + 1]),
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        if write:
            brief_path.parent.mkdir(parents=True, exist_ok=True)
            brief_path.write_text(project["brief"].rstrip() + "\n", encoding="utf-8")
            self._plan_paths(project_id).joinpath("latest.json").write_text(
                json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        return plan

    def launch(
        self, project_id: str, *, config_path: Path | None = None
    ) -> dict[str, Any]:
        with self._lock:
            # Never start two jobs for one working project simultaneously.
            rows = self.list(project_id=project_id)
            active = next(
                (row for row in rows if row["status"] in {"starting", "running"}), None
            )
            if active:
                return active
            config_file = (
                Path(config_path).expanduser().resolve()
                if config_path is not None
                else Path.cwd() / "config.toml"
            )
            if not config_file.is_file():
                raise LaunchError(
                    f"No config.toml found at {config_file}. "
                    "Pass --config or create it."
                )
            task_id = f"run-{datetime.now(UTC).strftime('%Y%m%d%H%M%S%f')}"
            plan = self.build_plan(project_id, config_path=config_path, write=True)
            from directorx.workbench.preflight import preflight_project

            diagnostics = preflight_project(
                self.workbench, project_id, config_path=config_file
            )
            blockers = [
                item for item in diagnostics["checks"] if item["status"] == "blocker"
            ]
            if blockers:
                raise LaunchError(
                    "Preflight found blockers: "
                    + " | ".join(
                        f"{item['name']}: {item['detail']}"
                        + (f" {item['next']}" if item["next"] else "")
                        for item in blockers
                    )
                )
            # Preflight config and key availability in-process. This avoids a
            # background task that only writes no VLM key after the user leaves.
            from directorx.bootstrap import create_director
            from directorx.config import AppConfig

            try:
                configured = AppConfig.load(config_file)
                create_director(configured, coordination_dir=self.root / "preflight")
            except (OSError, ValueError, RuntimeError, ImportError) as exc:
                raise LaunchError(
                    f"Director configuration needs attention: {exc}"
                ) from exc
            if not Path(sys.executable).is_file():
                raise LaunchError("Python executable not found for the director task.")
            log_dir = self.root / "logs"
            log_dir.mkdir(exist_ok=True)
            log_path = log_dir / f"{task_id}.log"
            record = {
                "id": task_id,
                "project_id": project_id,
                "project_name": plan["project_name"],
                "status": "starting",
                "message": "Starting the DirectorX CLI workflow.",
                "pid": None,
                "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "updated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "artifacts_dir": plan["artifacts_dir"],
                "log_path": str(log_path.resolve()),
                "brief_path": plan["brief_path"],
                "source_ids": plan["source_ids"],
                "run_id": plan["run_id"],
                "config_path": plan["config_path"],
                "config_mtime_ns": Path(plan["config_path"]).stat().st_mtime_ns,
                "argv": plan["argv"],
                "exit_code": None,
                "cancelled": False,
            }
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONPATH"] = (
                str(Path(__file__).resolve().parents[2])
                + os.pathsep
                + env.get("PYTHONPATH", "")
            )
            with log_path.open("ab") as log:
                try:
                    process = subprocess.Popen(
                        plan["argv"],
                        cwd=str(Path.cwd()),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                        env=env,
                    )
                except OSError as exc:
                    raise LaunchError(f"Director could not start: {exc}") from exc
            record.update(
                pid=process.pid,
                status="running",
                executable=sys.executable,
                message=(
                    "Director is running in the background. You can keep browsing."
                ),
            )
            self._write(record)
            threading.Thread(
                target=self._monitor,
                args=(record["id"], process),
                name=task_id,
                daemon=True,
            ).start()
            return self._task_record(record)

    def _monitor(self, task_id: str, process: subprocess.Popen[bytes]) -> None:
        code = process.wait()
        with self._lock:
            try:
                record = self._read(task_id)
            except (KeyError, LaunchError):
                return
            record.update(
                exit_code=code,
                updated_at=datetime.now(UTC).isoformat(timespec="seconds"),
            )
            self._refresh(record)

    def get(self, task_id: str) -> dict[str, Any]:
        with self._lock:
            return self._task_record(self._read(task_id))

    def list(self, *, project_id: str | None = None) -> list[dict[str, Any]]:
        result = []
        with self._lock:
            for path in sorted(self.root.glob("run-*.json"), reverse=True)[:200]:
                try:
                    record = self._read(path.stem)
                except (KeyError, LaunchError):
                    continue
                if project_id is not None and record["project_id"] != project_id:
                    continue
                result.append(self._task_record(record))
        return result

    def stop(self, task_id: str) -> dict[str, Any]:
        with self._lock:
            record = self._read(task_id)
            record = self._refresh(record)
            if record.get("exit_code") is not None or record["status"] not in {
                "starting",
                "running",
            }:
                return self._task_record(record)
            # Process and its direct Python CLI must die together. SIGTERM gives
            # the workflow a chance to close; do not claim a completed render.
            try:
                os.kill(record["pid"], 15)
            except OSError:
                return self._task_record(record)
            record["cancelled"] = True
            record["updated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
            # Keep "running" until the supervisor observes process exit; never
            # report cancellation as a terminal state while the worker is alive.
            record["message"] = "Stopping the director task."
            self._write(record)
            return self._task_record(record)

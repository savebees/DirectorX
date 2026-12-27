from __future__ import annotations

import json
from pathlib import Path

import pytest

from directorx.cli import check as check_cli
from directorx.delivery import inspect_project, render_project_report


@pytest.fixture(autouse=True)
def _no_external_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    # Unit fixtures use placeholder bytes; probing is covered explicitly below.
    monkeypatch.setattr("directorx.delivery.shutil.which", lambda _name: None)


def _clip(beat: str):
    from directorx.core.models import GroundedClip, TimeRange

    return GroundedClip(
        shot_id=f"shot-{beat}",
        beat_id=beat,
        source_scene_ids=["scene-1"],
        source_range=TimeRange(start_s=0, end_s=2),
        target_duration_s=2,
        confidence=0.9,
        evidence_frame_ids=["frame-1"],
        evidence_timestamps_s=[0.0],
        rationale="ok",
    )


def _project(tmp_path: Path, *, passed: bool = True) -> Path:
    from directorx.core.models import (
        EditTimeline,
        GroundingManifest,
        MusicCandidate,
        MusicTrack,
        NarrationManifest,
        NarrationSegment,
        ReviewIssue,
        ReviewReport,
        SoundPlan,
        StoryBeat,
        Storyboard,
        TimelineBeat,
    )

    root = tmp_path / "project"
    (root / "narration").mkdir(parents=True)
    source = tmp_path / "source.mp4"
    (tmp_path / "music.wav").write_bytes(b"music")
    source.write_bytes(b"source")
    (root / "final.mp4").write_bytes(b"video")
    (root / "subtitles.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nHi\n")
    (root / "narration" / "voice.wav").write_bytes(b"wav")
    storyboard = Storyboard(
        title="Harbor",
        logline="A dawn.",
        narrative_angle="Hopeful.",
        full_narration="Morning.",
        beats=[
            StoryBeat(
                id="b1",
                purpose="Open",
                story_content="Harbor",
                narration="Morning.",
                visual_intent="Harbor sunrise",
                mood="calm",
                target_duration_s=2,
                source_sequence_ids=["s1"],
                evidence_scene_ids=["e1"],
            )
        ],
        target_duration_s=2,
    )
    (root / "storyboard.json").write_text(storyboard.model_dump_json())
    narration = NarrationManifest(
        segments=[
            NarrationSegment(
                beat_id="b1",
                text="Morning.",
                audio_path=root / "narration" / "voice.wav",
                target_duration_s=2,
                duration_s=1.5,
            )
        ],
        target_duration_s=2,
        duration_s=1.5,
    )
    (root / "narration" / "narration.json").write_text(narration.model_dump_json())
    timeline = EditTimeline(
        source_video=source,
        clips=[_clip("b1")],
        beats=[
            TimelineBeat(
                beat_id="b1",
                clip_ids=["shot-b1"],
                start_s=0,
                duration_s=2,
                narration_duration_s=1.5,
            )
        ],
        target_duration_s=2,
        duration_s=2,
        voice_coverage=0.75,
        freeze_duration_s=0,
    )
    (root / "timeline.json").write_text(timeline.model_dump_json())
    grounding = GroundingManifest(
        source_video=source,
        clips=[_clip("b1")],
        target_duration_s=2,
        source_duration_s=2,
    )
    (root / "grounding.json").write_text(grounding.model_dump_json())
    track = MusicTrack(path=tmp_path / "music.wav", title="Dawn", duration_s=10)
    sound = SoundPlan(
        track=track,
        target_duration_s=2,
        match_score=0.75,
        selection_rationale="best",
        candidates=[
            MusicCandidate(
                rank=1,
                track=track,
                match_score=0.75,
                selected=True,
            )
        ],
    )
    (root / "sound-plan.json").write_text(sound.model_dump_json())
    report = ReviewReport(
        passed=passed,
        summary="Good" if passed else "Voice clipped.",
        issues=[]
        if passed
        else [
            ReviewIssue(timestamp_s=0.5, kind="narration", description="Voice clipped.")
        ],
    )
    (root / "review.json").write_text(report.model_dump_json())
    return root


def test_delivery_check_accepts_complete_reviewed_project(tmp_path: Path) -> None:
    root = _project(tmp_path)
    issues, facts = inspect_project(root)

    assert [issue for issue in issues if issue.severity == "error"] == []
    assert facts["review_passed"] is True
    assert facts["duration_s"] == 2
    assert facts["sound"].track.title == "Dawn"


def test_delivery_check_blocks_missing_video_or_failed_review(tmp_path: Path) -> None:
    root = _project(tmp_path)
    (root / "final.mp4").unlink()
    issues, _ = inspect_project(root)
    assert any(
        issue.code == "missing-artifact" and "final.mp4" in issue.message
        for issue in issues
    )

    root2 = _project(tmp_path / "second", passed=False)
    issues2, _ = inspect_project(root2)
    assert any(issue.code == "review-not-passed" for issue in issues2)


def test_delivery_check_warns_offline_music_and_missing_narration_audio(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    root = _project(tmp_path)
    (root / "narration" / "voice.wav").unlink()
    (tmp_path / "music.wav").unlink()
    issues, _ = inspect_project(root)

    assert any(issue.code == "missing-narration-audio" for issue in issues)
    assert any(issue.code == "music-offline" for issue in issues)


def test_project_report_and_cli_modes(tmp_path: Path, capsys) -> None:
    root = _project(tmp_path)
    report, issues = render_project_report(root)
    text = report.read_text(encoding="utf-8")

    assert "Project report" in text
    assert "Beat → source / narration" in text
    assert "Harbor sunrise" in text
    assert "**Dawn**" in text
    assert "Blocking issues: **0**" in text
    assert not [issue for issue in issues if issue.severity == "error"]

    parser = check_cli.parser()
    args = parser.parse_args(["--project", str(root), "--report"])
    code = check_cli._check(args)
    output = capsys.readouterr().out
    assert code == 0
    assert "STATUS=READY" in output
    assert "REPORT=" in output
    assert (root / "project-report.md").is_file()

    missing = parser.parse_args(["--project", str(tmp_path / "none")])
    assert check_cli._check(missing) == 1
    assert "STATUS=BLOCKED" in capsys.readouterr().out


def test_delivery_probe_reports_valid_and_invalid_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    root = _project(tmp_path)
    monkeypatch.setattr("directorx.delivery.shutil.which", lambda _name: "/bin/ffprobe")
    calls: list[list[str]] = []

    def fake_probe(args, **kwargs):
        calls.append(list(args))
        if calls[0][-1].endswith("final.mp4"):
            return type(
                "Result",
                (),
                {
                    "stdout": json.dumps(
                        {
                            "format": {"duration": "2.0"},
                            "streams": [
                                {"codec_type": "video"},
                                {"codec_type": "audio"},
                            ],
                        }
                    )
                },
            )()
        raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr("directorx.delivery.subprocess.run", fake_probe)
    issues, facts = inspect_project(root)
    assert not [issue for issue in issues if issue.code == "unreadable-video"]
    assert facts["video_duration_s"] == pytest.approx(2.0)

    def bad_probe(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr("directorx.delivery.subprocess.run", bad_probe)
    issues, _ = inspect_project(root)
    assert any(issue.code == "unreadable-video" for issue in issues)


def test_delivery_probe_flags_missing_audio_and_duration_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    monkeypatch.setattr("directorx.delivery.shutil.which", lambda _name: "/bin/ffprobe")
    monkeypatch.setattr(
        "directorx.delivery.subprocess.run",
        lambda *args, **kwargs: type(
            "Result",
            (),
            {
                "stdout": json.dumps(
                    {
                        "format": {"duration": "6.0"},
                        "streams": [{"codec_type": "video"}],
                    }
                )
            },
        )(),
    )
    issues, _ = inspect_project(root)
    codes = {issue.code for issue in issues}
    assert "no-audio-stream" in codes
    assert "duration-mismatch" in codes

<h1 align="center"><img src="assets/directorx-logo.png" alt="DirectorX logo" width="64" height="64" valign="middle"> DirectorX</h1>

<p align="center"><strong>From raw footage to a story you can edit.</strong></p>

<p align="center">English | <a href="README.zh-CN.md">简体中文</a></p>

Give DirectorX your footage and a creative brief.

It builds the story, writes and voices the narration, finds the matching shots, chooses music, and renders a cut for review.

**Turn an hours-long shoot into a short story — without cutting it by hand first.**

> `media/videos/` + *“Explain how the harbor changed after the storm.”* → a 60-second narrated draft with source-linked shots, music, subtitles, and a review report.

## How it works

```mermaid
flowchart TB
  F[🎞️ Footage + brief] --> U[🔎 Understand scenes]
  U --> S[📝 Write storyboard]
  S --> N[🎙️ Narration + subtitles]
  S --> G[🎯 Match pictures]
  N --> M[🎵 Choose music]
  G --> M
  M --> R[🎬 Render]
  R --> Q[🛡️ Review]
  Q -->|Changes requested| S
  Q -->|Ready| O[📦 Deliver]
```

- **Understand** — search scenes, speech, and visual content from one index.
- **Create** — plan narration around story beats, then ground them to real source intervals.
- **Polish** — adjust music, timing, and captions without rebuilding the whole edit.
- **Deliver** — keep the storyboard, selected clips, soundtrack, video, and review together.

## Try it in four steps

**1. Install** Python 3.11+, FFmpeg, and DirectorX.

```bash
git clone https://github.com/savebees/DirectorX.git
cd DirectorX
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

**2. Set up** two OpenAI-compatible model endpoints and a music folder.

```bash
cp .env.example .env
# Add VLM_API_KEY and LLM_API_KEY to .env.
set -a; source .env; set +a
```

Place footage in `media/videos/` and at least one supported audio file in `media/music/`.

Supported: `.mp3`, `.wav`, `.m4a`, `.aac`, `.flac`, `.ogg`, `.opus`, `.wma`, `.aiff`. Subfolders work.

If you are using Whisper, install `requirements-asr.txt`.

**3. Prepare** the music index and select the subtitle source in [`config.toml`](config.toml).

Set `transcription.subtitle_path` to an existing SRT, or choose `embedded`, `whisper`, or `none`.

```bash
.venv/bin/python -m directorx.cli.music_index
.venv/bin/python -m directorx.cli.check --video media/videos/example.mp4
```

**4. Make** your first cut. Replace the brief and video path with your own.

```bash
.venv/bin/python -m directorx.cli.run \
  --video media/videos/example.mp4 \
  --brief "Explain how the harbor changed after the storm." \
  --target-duration 60
```

The finished video and supporting files are saved under `artifacts/<project>/`.

Use a new `--project-id` for each new cut. If a stage is interrupted, rerun with the same project ID and `--resume`.

The first run may download CLIP, sentence-transformers, and CLAP.

## Beyond the first cut

| Need | DirectorX gives you |
| --- | --- |
| **Find the right shot** | Search scenes across footage; each beat links to exact source intervals. |
| **Organize a large library** | Copy, move, or reference media in place; add tags, notes, sidecars, CSV metadata, and select lists. |
| **Shape the sound** | Compare ranked music candidates, specify a track, and inspect its score. |
| **Make captions comfortable to read** | Sentence-aware splitting, orientation-aware sizing, and configurable subtitle styling. |
| **Refine without starting over** | Review feedback targets picture, narration, or timing; mixed issues share one repair round. |
| **Hand off a finished edit** | Check the video and project dependencies, and generate a project report. |

Read the [English user guide](docs/guide.md) or [中文使用指南](docs/guide.zh-CN.md) for media-library workflows, music and caption controls, revision routing, configuration, and output files.

## Built for inspection, not a black box

- **Every beat has evidence**: a narration line, visual intent, and a source-backed clip.
- **Every choice is visible**: ranked music, measured narration, and review issues are persisted as JSON.
- **Recovery is a normal workflow**: checkpoints restore completed work, while revisions keep the previous cut.

Agents collaborate through a [LangGraph workflow](docs/langgraph-workflow.mmd): Director, Footage Analyst, Screenwriter, Narration, Grounding, Sound, Render, and Review.

## Develop and contribute

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m ruff format --check .
.venv/bin/python -m ruff check .
.venv/bin/python -m pytest -q
```

The project runs from the repository root. Tests use fakes for model providers and media engines; they do not need API keys or a real video. Issues and pull requests are welcome in [savebees/DirectorX](https://github.com/savebees/DirectorX/issues).

## Credits and license

Shot detection uses [PySceneDetect](https://www.scenedetect.com/). Music embeddings use [LAION larger_clap_music](https://huggingface.co/laion/larger_clap_music). Scene-index design draws on [Google Cloud Video Intelligence](https://cloud.google.com/video-intelligence) and [Azure AI Video Indexer](https://learn.microsoft.com/azure/azure-video-indexer/).

[Apache License 2.0](LICENSE) · [Configuration](config.toml) · [中文 README](README.zh-CN.md)

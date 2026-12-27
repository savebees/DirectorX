<h1 align="center"><img src="assets/directorx-logo.png" alt="DirectorX logo" width="64" height="64" valign="middle"> DirectorX</h1>

<p align="center"><em>A director-led multi-agent system for video editing.</em></p>

<p align="center">English | <a href="README.zh-CN.md"><ins>简体中文</ins></a></p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="https://langchain-ai.github.io/langgraph/"><img src="https://img.shields.io/badge/LangGraph-workflow-1C3C3C?style=flat-square&logo=python&logoColor=white" alt="LangGraph workflow"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2ea44f?style=flat-square" alt="Apache 2.0 license"></a>
</p>

DirectorX turns local footage and a creative brief into a narrated, editable video. Its agents understand the footage, shape the story, ground each beat in source video, choose music, render, and review the cut.

## ⭐ Highlights

- **Brief → storyboard → finished video** — a reproducible workflow instead of a single prompt.
- **Evidence-backed footage search** — shots, scenes, captions, transcripts, and fingerprints.
- **Multi-modal organization** — folder schemas, sidecars, CSV, notes, subtitles, tags, and selects.
- **Editable sound and visuals** — ranked soundtrack choices, useful review context, and targeted revisions.
- **Reviewable handoff** — readable artifacts, delivery checks, and a project summary report.

## Core capabilities

DirectorX helps turn raw footage into a story you can share. Give it a creative direction and it shapes the narrative, finds the moments that matter, builds the voice track, chooses a fitting soundtrack, and brings everything together into a polished cut you can review and refine.

**Find the story in your footage.** Start with a clear brief instead of a timeline full of manual searching. DirectorX understands what is happening across your video, surfaces the scenes that matter, and gives the edit a coherent beginning, middle, and end.

**Create a script with purpose.** Turn your direction into a storyboard with clear beats, meaningful narration, and a pace that keeps the audience moving through the story.

**Put the right picture behind every word.** Each beat is matched to a source moment that supports its meaning. Your own footage stays searchable, and the edit feels intentional rather than assembled from convenient clips.

**Finish with sound and a cut you can improve.** A fitting soundtrack, balanced voice and music, and a final review bring the first version together. Ask for changes to the picture, narration, or timing without starting again.

## Agent roles

| Agent | Responsibility |
| --- | --- |
| Director Agent | Brief, delegation, decisions, and approval |
| Footage Analyst Agent | Shot/scene understanding and searchable evidence |
| Screenwriter Agent | Narrative structure and narration text |
| Narration Agent | Voice synthesis and timing measurement |
| Grounding Agent | Exact source intervals for each beat |
| Sound Agent | Whole-edit music selection and mix intent |
| Render Agent | Deterministic FFmpeg assembly |
| Review Agent | Independent review of the rendered video |

## Quick start

### Requirements

- Python 3.11+, `ffmpeg`, and `ffprobe` on `PATH`.
- An OpenAI-compatible VLM endpoint and an OpenAI-compatible LLM endpoint.
- At least one audio file under `media/music/`. Supported: `.mp3`, `.wav`, `.m4a`, `.aac`, `.flac`, `.ogg`, `.opus`, `.wma`, `.aiff`.

Music folders are scanned recursively; hidden files are ignored. The first run may download CLIP, sentence-transformers, and CLAP checkpoints. Whisper is optional.

### Install

```bash
git clone https://github.com/savebees/DirectorX.git
cd DirectorX

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
# Optional: for Whisper ASR.
.venv/bin/python -m pip install -r requirements-asr.txt
```

Credentials come from environment variables; `.env` is not loaded automatically.

```bash
cp .env.example .env
set -a
source .env
set +a
```

- `VLM_API_KEY` — captioning, grounding, and review with the default Qwen3-VL provider.
- `LLM_API_KEY` — scene tags, story structure, and screenwriting with the default LLM provider.

Change provider URLs, model names, and key variable names in [`config.toml`](config.toml).

### Prepare and run

- Put source video in `media/videos/` or manage it with the [media library](docs/guide.md#media-library).
- Put music in `media/music/`; genre or artist subfolders are supported.
- In [`config.toml`](config.toml), set `transcription.subtitle_path` to a real subtitle, or choose `provider = "embedded"`, `"whisper"`, or `"none"`.

```bash
.venv/bin/python -m directorx.cli.music_index --config config.toml

.venv/bin/python -m directorx.cli.check \
  --config config.toml \
  --video media/videos/example.mp4

.venv/bin/python -m directorx.cli.run \
  --config config.toml \
  --video media/videos/example.mp4 \
  --brief "Explain the key relationship and turning point in this footage." \
  --target-duration 60
```

- `--brief-file` accepts a longer brief; repeat `--constraint` for editorial requirements.
- `--project-id` chooses the output directory. Use a fresh ID for a new render; completed IDs are not reused.
- Repeat `--video` to combine sources in the listed order. `cli.check` accepts the same input.
- `--resume` restores omitted inputs from a blocked run's checkpoint. Supplied inputs must match the original run.

## Explore the workflow

The Quick start above makes one cut. The [user guide](docs/guide.md) covers the rest in depth:

- [Music](docs/guide.md#music) — ranked candidates, a manual `--music-track` choice, and index freshness.
- [Subtitles](docs/guide.md#subtitles) — sentence-aware captions, timing, and configurable styling.
- [Review and revisions](docs/guide.md#review-and-revisions) — deterministic checks, VLM context, and combined repairs.
- [Output files](docs/guide.md#output-files) — everything saved under `artifacts/<project>/`.
- [Delivery checks](docs/guide.md#delivery-checks) — `--project` validation and a readable handoff report.
- [Media library](docs/guide.md#media-library) — managed ingest, reference bins, schemas, sidecars, CSV, notes, annotations, and selects.
- [Media workbench](docs/guide.md#media-workbench) — a local browser workspace for large libraries: browse, index, correct context, and collect clips into projects.

```bash
.venv/bin/python -m directorx.cli.workbench --config config.toml
```

## Configuration

The guide explains [configuration options](docs/guide.md#configuration), including provider settings, audio formats, subtitle styling, and local model caches.

## Standalone indexing

Warm the footage cache or inspect scene extraction without running the edit:

```bash
.venv/bin/python -m directorx.cli.index --config config.toml --video media/videos/example.mp4
```

The command prints the scene count and paths to `index.json` and `search.sqlite3`.

## Repository layout

```text
directorx/agents/         Director and specialist agents
directorx/coordination/   Contracts, permissions, and context storage
directorx/indexing/       Shot detection, captions, tags, and search
directorx/media/          Catalog, metadata, annotations, and selects
directorx/workbench/      Local browser workspace and HTTP API
directorx/rendering/      Subtitles, review context, FFmpeg execution
directorx/services/       LLM, VLM, TTS, music, and delivery adapters
directorx/cli/            Operational commands
tests/                    Contract and capability tests
```

## Development

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/ruff format --check .
.venv/bin/ruff check .
.venv/bin/python -m pytest -q
```

The repository runs from its root without a build step. Provider and media-engine tests use fakes and do not need API keys or a real video.

## Acknowledgement

Scene-index fields were informed by the visual, speech, label, object, and topic metadata in [Google Cloud Video Intelligence](https://cloud.google.com/video-intelligence) and [Azure AI Video Indexer](https://learn.microsoft.com/azure/azure-video-indexer/).

Shot detection uses [PySceneDetect](https://www.scenedetect.com/). Music embeddings use [LAION larger_clap_music](https://huggingface.co/laion/larger_clap_music).

## License

[Apache License 2.0](LICENSE)

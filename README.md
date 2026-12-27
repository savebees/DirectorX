<h1 align="center"><img src="assets/directorx-logo.png" alt="DirectorX logo" width="64" height="64" valign="middle"> DirectorX</h1>

<p align="center"><em>A director-led multi-agent system for video editing.</em></p>

<p align="center">English | <a href="README.zh-CN.md"><ins>简体中文</ins></a></p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="https://langchain-ai.github.io/langgraph/"><img src="https://img.shields.io/badge/LangGraph-workflow-1C3C3C?style=flat-square&logo=python&logoColor=white" alt="LangGraph workflow"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2ea44f?style=flat-square" alt="Apache 2.0 license"></a>
</p>

DirectorX turns local footage and a creative brief into a narrated, editable video. A director agent coordinates research, scripting, visuals, sound, and review.

## ⭐ Highlights

- **Brief → storyboard → finished video** — a reproducible workflow instead of a single prompt.
- **Evidence-backed footage search** — shots, scenes, captions, transcripts, and fingerprints.
- **Multi-modal organization** — folder schemas, sidecars, CSV, notes, subtitles, tags, and selects.
- **Editable sound and visuals** — ranked soundtrack choices, useful review context, and targeted revisions.
- **Reviewable handoff** — readable artifacts, delivery checks, and a project summary report.

## Core capabilities

- **Footage understanding**: detects shots, groups scenes, reads subtitles or speech, and builds a searchable story hierarchy. Indexes are cached by content fingerprint.
- **Story and narration**: turns a brief into a beat-based storyboard, optional voice delivery, and readable subtitles. Edge TTS can contribute word-level timing.
- **Editorial matching**: pairs each beat with an exact, visually grounded source interval across one or more source videos.
- **Sound**: scores library tracks with CLAP, shows ranked candidates and tag scores, and accepts an explicit track choice that resumes with the project.
- **Review and repair**: checks picture, sound, timing, and narrative context; routes feedback by issue type, including combined multi-kind revisions.
- **Delivery**: preserves the timeline, narration, soundtrack, subtitles, and review; ships a local project checker and Markdown handoff report.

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

- Put source video in `media/videos/` or manage it with the [media library](#media-library).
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

## Feature guide

### Music

- **Candidates** — `sound-plan.json` ranks the top 3 tracks with match score, mood-tag score, matched tags, and the selected flag.
- **Manual choice** — `--music-track "Track title"` (or filename/path) overrides automatic ranking. The choice is saved with the project and restored on resume.
- **Fresh index** — fingerprints cover music paths and file bytes. `cli.check` warns when the index is stale.
- **Rebuild** — `.venv/bin/python -m directorx.cli.music_index --force` atomically replaces the index after music or model changes.

### Subtitles

- Long beats split at sentence and clause punctuation; English wraps on word boundaries and CJK uses display width.
- Cue timings stay inside the beat's narration span. Edge TTS word timings are preserved and scaled after safe tempo fitting; without them, timing is proportional.
- Tune appearance under `[render]`: `subtitle_font_size`, `subtitle_margin_v`, `subtitle_outline`, `subtitle_shadow`, `subtitle_color`, and `subtitle_alignment`.
- Omitted size/margin defaults: landscape 22/55; portrait or square 28/100.

### Review and revisions

- Deterministic checks cover black frames, silence, missing streams, and duration drift.
- The VLM receives compact beat context: timing, narrative intent, narration or silence, and sound windows.
- Issues route to visual grounding, narration, or timeline editing as appropriate.
- **Mixed issues** — visual, narration, and timing findings share one revision round. Repairs run grounding → narration → editor before the next render and review.
- `--max-revisions` limits rounds (default 1; 0 disables). `revision.json` records targets, issues, and affected beats.

### Outputs

```text
artifacts/
  music-index.json
  example/
    story-summary.json
    storyboard.json
    narration/narration.json
    narration/*.wav
    grounding.json
    sound-plan.json
    timeline.json
    final.mp4
    subtitles.srt
    review.json
    project-report.md       # optional, see Delivery
    revisions/
```

Project artifacts live under `artifacts/<project>/`. Footage caches live under `.video-index/`; coordination records and checkpoints are stored separately.

### Delivery

```bash
.venv/bin/python -m directorx.cli.check --project artifacts/example --report
```

- Checks MP4 streams and duration, subtitles, narration audio, sound, grounding, review, and revisions.
- Reports offline source footage or music.
- `--report` writes a read-only `project-report.md`: beats, source ranges, music candidates, revision history, and blockers.
- `directorx.cli.run --project-report` generates the report when review output exists.
- Blocking issues return a non-zero exit code.

## Media library

Organize videos, audio, and images in one FTS5 catalog at `media/.directorx/media.sqlite3`.

| Method | What it gives you |
| --- | --- |
| **Managed ingest** — `ingest --mode copy\|move\|link` | Copy, move, or hard-link files into `media/`; collisions are renamed, not overwritten. |
| **Reference bin** — `ingest --mode reference` | Catalog NAS/external files in place. Offline items remain searchable; `relink` checks the fingerprint. |
| **Folder schemas** — `schema` | Batch tags, notes, and path/date templates via `schema.json`, `folder.json`, or `.directorx/folder.json`. |
| **Sidecars** — `.md`, `.json`, `.meta.json` | Per-media tags and descriptions. Matching `.srt` / `.vtt` files feed transcript search. |
| **Tables** — `import-csv` | Bulk update titles, tags, notes, and subtitles by asset ID or path; CSV or JSON rows. |
| **Notes** — `import-notes` | Import Markdown/text field notes into tag and prose search. |
| **Annotations** — `transcribe`, `scenes`, `yolo` | Attach transcripts, scene metadata, or lightweight object detections. |
| **Selects** — `selects create\|export` | Save picks by ID, query, or filters; export a folder and CSV manifest. |

```bash
.venv/bin/python -m directorx.cli.media --library media scan --apply-schema
.venv/bin/python -m directorx.cli.media --library media search sunrise
.venv/bin/python -m directorx.cli.media --library media tag asset-00001 --add "hero, sunrise"
.venv/bin/python -m directorx.cli.media --library media selects create "Morning picks" --kind selects --query sunrise
.venv/bin/python -m directorx.cli.media --library media selects export collection-0001 exports/morning-picks --csv exports/morning-picks.csv
```

- Most commands accept `--json`.
- `--library` defaults to `paths.media_dir` from `config.toml`.
- Runs using library media refresh the catalog automatically.

## Configuration

- [`config.toml`](config.toml) controls media paths, indexing, transcription, embeddings, VLM/LLM providers, TTS, grounding, sound, review, render, and editing.
- Default render: 1920×1080 at 30 FPS. Set `render.aspect` to `portrait` or `square`.
- `[tts] voice` unset selects a voice from built-in zh-CN/en-US catalogues; pin it to override.
- Burned-in subtitles choose the first installed font in `render.subtitle_font_fallbacks`; `render.subtitle_font` forces a family.
- `transcription.provider = "auto"` tries a sidecar subtitle, embedded text, then faster-whisper.
- Scene grouping uses local CLIP similarity; search combines FTS5 with dense-vector reranking.
- Music indexing samples each track once. Rebuild after changing the library. CLAP checkpoints use the normal Hugging Face cache.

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

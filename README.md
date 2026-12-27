<h1 align="center"><img src="assets/directorx-logo.png" alt="DirectorX logo" width="64" height="64" valign="middle"> DirectorX</h1>

<p align="center">
  <em>A director-led multi-agent system for video editing.</em>
</p>

<p align="center">
  English | <a href="README.zh-CN.md"><ins>简体中文</ins></a>
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+"></a> <a href="https://langchain-ai.github.io/langgraph/"><img src="https://img.shields.io/badge/LangGraph-workflow-1C3C3C?style=flat-square" alt="LangGraph workflow"></a> <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2ea44f?style=flat-square" alt="Apache 2.0 license"></a>
</p>

DirectorX is a director-led, multi-agent video editing tool for turning local footage and a creative brief into a polished, reviewable cut. It understands the footage, shapes the story, writes a storyboard and narration, matches each beat to the right source moment, selects background music, renders the video, and checks the result.

## ⭐ Highlights

- **Brief to final video**: Turn a creative brief and local footage into a structured, narrated edit.
- **Evidence-backed footage understanding**: Detect shots, group scenes, read subtitles or speech, and make source moments searchable.
- **Story-first editing**: Organize the source into a story hierarchy, then turn the selected direction into beat-level narration and visual intent.
- **Matched visuals, voice, and music**: Connect every beat to a verified source interval, measured narration, and a semantically selected music track.
- **Inspectable results**: Keep the storyboard, narration, grounding, sound plan, rendered video, and review report as readable project outputs.
- **Easy to refine**: Use the intermediate results and review feedback to iterate toward a better cut.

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

## Core capabilities

DirectorX helps turn raw footage into a story that is ready to share. Give it a creative direction and it helps shape the narrative, find the moments that matter, build the voice track, choose a fitting soundtrack, and bring everything together into a polished cut that can be reviewed and refined.

**Find the story in your footage.** Start with a clear brief instead of a timeline full of manual searching. DirectorX understands what is happening across your video, surfaces the scenes that matter, and gives the edit a coherent beginning, middle, and end.

**Create a script with purpose.** Turn your direction into a storyboard with clear beats, meaningful narration, and a pace that keeps the audience moving through the story.

**Put the right picture behind every word.** Each beat is matched with a source moment that supports its meaning, so the edit feels intentional rather than assembled from convenient clips.

**Finish with sound and a cut you can improve.** A fitting soundtrack, balanced voice and music, and a final review bring the first version together and give the next revision a concrete starting point.

Provider settings, model choices, and media paths are configured in [`config.toml`](config.toml).

## Quick start

### Requirements

Use Python 3.11 or newer and install `ffmpeg` and `ffprobe` so both commands are available on `PATH`. A real run also needs one OpenAI-compatible VLM endpoint, one OpenAI-compatible LLM endpoint, and at least one supported audio file (`.mp3`, `.wav`, `.m4a`, `.aac`, `.flac`, `.ogg`, `.opus`, `.wma`, or `.aiff`) anywhere under `media/music/` (nested genre/artist folders are scanned recursively, hidden files are ignored by both `cli.check` and the index builder). The first run may download CLIP, sentence-transformers, and CLAP checkpoints; Whisper is optional.

### Install

```bash
git clone https://github.com/savebees/DirectorX.git
cd DirectorX

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
# Optional: install this when config.toml uses Whisper ASR.
.venv/bin/python -m pip install -r requirements-asr.txt
```

DirectorX reads credentials from environment variables and does not load `.env` by itself. Copy the example file, fill in both keys, and load it into your shell:

```bash
cp .env.example .env
set -a
source .env
set +a
```

`VLM_API_KEY` is used by the default Qwen3-VL captioning, grounding, and review calls. `LLM_API_KEY` is used by the default scene tagger, story-structure, and screenwriter calls. Change the provider URLs, model names, or environment-variable names in `config.toml` when using another OpenAI-compatible service.

### Prepare and run

Put a source video in `media/videos/` (or import via the media library section below) and music files in `media/music/`; subfolders such as `music/action/` and `music/ambient/` are discovered recursively. Before the first run, adjust the transcription section in `config.toml`: the checked-in example points to a sample subtitle path, so set `subtitle_path` to an existing sidecar, choose `provider = "embedded"` or `"whisper"`, or use `provider = "none"` when no transcript is available.

Build the music index once, then run the workflow. The runner automatically discovers `artifacts/music-index.json` when `--music-index` is omitted:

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

Use `--brief-file` for a longer brief, `--constraint` more than once for editorial constraints, and `--project-id` to choose an explicit output directory. Project identifiers are immutable: use a new identifier for a new run instead of reusing a completed project.

To choose a soundtrack yourself, add `--music-track "Track title"` (or a filename/full path from the shortlist) to `directorx.cli.run`; the choice is carried on the sound task, saved in the checkpoint, and restored on `--resume`. The sound plan keeps the top 3 candidates with rank, embedding match score, tag score, matched mood tags, and a `selected` flag, so you can review runner-ups and see why tags helped or did not apply. The track choice also survives a resume; changing it on resume is rejected.

Pass `--video` more than once to combine several source videos into one edit; clips keep their own source path and final order follows the order you list the sources. `directorx.cli.check` accepts the same repeated `--video`. Footage indexes are cached by source content fingerprint, so two files with the same name (or a same-name replacement) never share stale scenes.

Generated subtitles split long beats at sentence and clause punctuation, wrap English at word boundaries and CJK by display width, and stay within each beat’s narration span; TTS word-boundary timings are stored on narration segments and reused after any safe tempo fitting so cue starts align to speech when available. Without word timings, proportional timing is used.

Subtitle appearance is configurable under `[render]`: `subtitle_font_size` and `subtitle_margin_v` default to 22/55 for landscape and 28/100 for portrait/square; override with positive values, and tune `subtitle_outline`, `subtitle_shadow`, `subtitle_color` (`#RRGGBB`), and `subtitle_alignment` (ASS alignment 1–12). Burned in captions use the same styles shown by the CLI.
 If a stage is blocked (for example by a transient provider error), rerun with `--project-id <id> --resume --checkpoint <same checkpoint>`; omitted videos, brief, constraints, target duration, and music index are restored from the checkpoint. Completed stages are skipped and retried stages record new task attempts. Reusing a project id without `--resume` is rejected; inputs supplied with `--resume` must match the original run.

Before VLM review, deterministic FFmpeg checks inspect the rendered MP4 for black frames, audio silence, missing streams, and duration drift against the edit timeline. The VLM request also receives a compact beat-aligned edit context: each beat’s start/end, narrative intent, actual narration text (or silence), and a summary of selected music windows; this lets it flag mismatches between the storyboard, narration, and picture instead of judging frames alone. No raw timelines or full subtitles are sent. Toggle and tune deterministic checks under `[review] deterministic_checks` and its thresholds. When review returns `passed=false`, DirectorX maps issue timestamps back to beats and routes by issue `kind`: `visual` re-grounds flagged beats, `narration` re-synthesizes narration, and `timing` returns directly to the editor. Control rounds with `--max-revisions` (default 1; use 0 to disable). Each round's inputs and outputs live under `artifacts/<project>/revisions/`; when a revised cut passes, its files are copied back to the canonical top-level names and the first cut is archived under `revisions/00-original/`.

When one review reports visual, narration, and timing problems together, DirectorX creates one revision round and runs the affected repairs in dependency order (grounding → narration → editor), then renders and reviews once. The round records `revision_targets` and `issue_kinds` in `revision.json`; existing single-kind behavior is unchanged.

## Outputs

For a project named `example`, the workflow writes the following durable artifacts:

```text
artifacts/
  music-index.json
  example/
    story-summary.json
    storyboard.json
    narration/
      narration.json
      *.wav
    grounding.json
    sound-plan.json
    timeline.json
    final.mp4
    subtitles.srt
    review.json
    project-report.md   # with --report / --project-report
    revisions/
```

The searchable footage cache lives under `.video-index/` and contains `index.json`, `search.sqlite3`, keyframes, and model checkpoints keyed by source content fingerprint. Coordination records and LangGraph checkpoints are stored separately so the manifests remain easy to inspect or move.

### Check a finished project and produce a handoff report

Use the delivery mode to verify a project before sharing it, without starting a new run:

```bash
.venv/bin/python -m directorx.cli.check --project artifacts/example --report
```

This checks the final MP4 with ffprobe (video/audio streams and duration drift), subtitle file, timeline, narration audio, sound plan, grounding, review status, revision records, and offline source/music warnings. `--report` writes a read-only `project-report.md` summarizing the storyboard, beat → source range and narration table, selected music and ranked candidates, revision history, deliverables, and blockers. Add `--project-report` to `directorx.cli.run` to generate it automatically when a run has review output. Exit status is non-zero for blocking problems.

## Configuration

`config.toml` is the single configuration entry point. The sections cover paths, shot detection and scene grouping, transcription, text and visual embeddings, VLM/LLM providers, Edge TTS, grounding sampling, music analysis, review frame limits, render dimensions, and target duration. The default render is 1920x1080 at 30 FPS; set `render.aspect` to `portrait` or `square` when needed.

Leave `[tts] voice` unset to let NarrationAgent pick from the built-in zh-CN and en-US voice catalogs; set `voice` (and optionally `rate`) to pin a specific Edge voice, which also works for other languages. Burned-in subtitles use the first installed family in `render.subtitle_font_fallbacks`; set `render.subtitle_font` to force one. `directorx.cli.check` reports when no usable CJK subtitle font is installed.

Transcription with `provider = "auto"` tries the configured sidecar subtitle, then an embedded text track, then faster-whisper. Scene grouping uses local CLIP similarity; semantic search combines SQLite FTS5 with dense-vector reranking. Music indexing samples each track once and records a SHA-256 library fingerprint (paths + file bytes), so `directorx.cli.check` reports stale music; rebuild explicitly and atomically with `python -m directorx.cli.music_index --force` after changing or moving songs. The CLAP checkpoint is downloaded to the normal Hugging Face cache and is not copied into the repository.

## Media library for professional editors

DirectorX includes a media-management layer designed around how editors actually find, rate, and hand off footage. Several organization styles can be used together because they all feed the same catalog (`media/.directorx/media.sqlite3`) with full-text search over titles, tags, notes, subtitle/transcript terms, and scene metadata:

- **Managed library** (`ingest --mode copy|move|link`): copies, moves, or hard-links camera media into a canonical `media/` tree. Name collisions are renamed instead of overwriting. `scan` discovers supported video, audio, and images already under the tree.
- **Media link / reference bin** (`ingest --mode reference`): catalogs media on a NAS or field drive in place, like a Resolve Media Storage bin. Offline media stays searchable and can be relinked only to a file with the same SHA-256 fingerprint (`relink`; `--move` brings it back). Replacing media archives the old working copy in `trash/`.
- **Folder schema + sidecars** (`schema`, or `scan --apply-schema`): JSON folder schema (`schema.json` / `folder.json` / `manifest.json` / `.directorx/folder.json`) adds folder-level tags, notes, and Zettelkasten-style templates such as `{"tag":"shoot/{parent}/{year}"}`. Per-media Markdown/JSON sidecars add tags/descriptions; matching `.srt`/`.vtt` files become searchable transcript metadata. Applying schemas is idempotent.
- **Spreadsheet CSV / JSON table** (`import-csv`): bulk update title, tags, notes, and subtitles using asset id, in-library path, external path, or relative path under `--folder`; no proprietary spreadsheet format is required.
- **Notes folder** (`import-notes`): editor shot notes in Markdown/text, including `harbor.md` or `Harbor | tags…` conventions, add tags and prose to search.
- **Scene/subtitle annotation API + CLI** (`transcribe`, `scenes`, `yolo`): attach subtitle transcripts, external scene/object-detection metadata, or lightweight YOLO-style detections for picky visual searches.
- **Selects / shot lists** (`selects create|export`): save picks by asset id, search query, or filters (kind/tag/folder/duration); `select:Title` tags sync back to assets; export picks as copied/hard-linked/symlinked folders plus a CSV manifest. Offline picks are reported, not silently omitted.

Quick tour:

```bash
.venv/bin/python -m directorx.cli.media --library media scan
.venv/bin/python -m directorx.cli.media --library media tag asset-00001 --add "hero, sunrise"
.venv/bin/python -m directorx.cli.media --library media search sunrise
.venv/bin/python -m directorx.cli.media --library media selects create "Morning picks" --kind selects --query sunrise
.venv/bin/python -m directorx.cli.media --library media selects export collection-0001 exports/morning-picks --csv exports/morning-picks.csv
```

Add `--json` to most commands for automation. `--library` accepts any library root; when omitted, the configured `paths.media_dir` in `config.toml` is used. A project run that points at media inside this library refreshes the catalog automatically. The library is an indexing and organization layer, independent of the per-project `.video-index/` AI analysis cache.

## Standalone indexing

The footage indexer can be run without the full workflow. This is useful for inspecting scene extraction or warming the cache:

```bash
.venv/bin/python -m directorx.cli.index \
  --config config.toml \
  --video media/videos/example.mp4
```

It prints the scene count and paths to the generated `index.json` and `search.sqlite3`.

## Repository layout

```text
directorx/agents/         Director and specialist agents
directorx/coordination/   Contracts, permissions, and context storage
directorx/indexing/       Shot detection, captions, tags, and search
directorx/rendering/      FFmpeg execution
directorx/services/       LLM, VLM, TTS, and music adapters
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

The repository runs directly from its root; it is not packaged into a `dist/` directory. Tests use fakes for providers and media engines, so a full test run does not require API keys or a real video.

## 🩷 Acknowledgement

DirectorX's scene-indexing field organization was informed by the separated visual, speech, label, object, and topic metadata exposed by:

- [Google Cloud Video Intelligence](https://cloud.google.com/video-intelligence)
- [Azure AI Video Indexer](https://learn.microsoft.com/azure/azure-video-indexer/)

Shot detection is provided by [PySceneDetect](https://www.scenedetect.com/). Music embeddings use the [LAION larger_clap_music](https://huggingface.co/laion/larger_clap_music) model.

## License

DirectorX is released under the [Apache License 2.0](LICENSE).

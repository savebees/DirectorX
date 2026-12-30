# DirectorX user guide

This guide expands the feature overview in the [English README](../README.md). Start with the README for orientation and setup; come here for media-management workflows, configuration, output files, and development details.

## Contents

- [Music](#music) · [Subtitles](#subtitles) · [Review and revisions](#review-and-revisions) · [Delivery checks](#delivery-checks)
- [Media library](#media-library) · [Configuration](#configuration) · [Standalone indexing](#standalone-indexing)
- [Repository layout](#repository-layout) · [Development](#development) · [Back to README](../README.md)

## Music

- **Candidates** — `sound-plan.json` ranks the top 3 tracks with match score, mood-tag score, matched tags, and the selected flag.
- **Manual choice** — `--music-track "Track title"` (or filename/path) overrides automatic ranking. The choice is saved with the project and restored on resume.
- **Fresh index** — fingerprints cover music paths and file bytes. `cli.check` warns when the index is stale.
- **Rebuild** — `.venv/bin/python -m directorx.cli.music_index --force` atomically replaces the index after music or model changes.

## Subtitles

- Long beats split at sentence and clause punctuation; English wraps on word boundaries and CJK uses display width.
- Cue timings stay inside the beat's narration span. Edge TTS word timings are preserved and scaled after safe tempo fitting; without them, timing is proportional.
- Tune appearance under `[render]`: `subtitle_font_size`, `subtitle_margin_v`, `subtitle_outline`, `subtitle_shadow`, `subtitle_color`, and `subtitle_alignment`.
- Omitted size/margin defaults: landscape 22/55; portrait or square 28/100.

## Review and revisions

- Deterministic checks cover black frames, silence, missing streams, and duration drift.
- The VLM receives compact beat context: timing, narrative intent, narration or silence, and sound windows.
- Issues route to visual grounding, narration, or timeline editing as appropriate.
- **Mixed issues** — visual, narration, and timing findings share one revision round. Repairs run grounding → narration → editor before the next render and review.
- **Project sources** — the workbench starts the CLI with `--allowed-source` for every video in the project bin. This restricts grounding candidates to those sources; ordinary CLI runs without the flag retain the existing all-supplied-sources behavior.
- `--max-revisions` limits rounds (default 1; 0 disables). `revision.json` records targets, issues, and affected beats. Per-run, project-local caches under `reuse/` reuse a beat's raw TTS audio only when its text and active voice configuration match and the cached audio passes checksum verification. An unchanged full render plan may reuse a checksum-verified video and subtitle pair, including after a failed render retry; a changed source clip, audio byte, subtitle, style or encoding setting misses the cache. `narration-cache.json` and `render-cache.json` report actual reuse; they do not make a failed render/review pass.

## Output files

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
    project-report.md       # optional, see Delivery checks
    revisions/
```

Project artifacts live under `artifacts/<project>/`. Footage caches live under `.video-index/`; coordination records and checkpoints are stored separately.

## Delivery checks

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

## Media workbench

A local browser workspace, built into DirectorX without a frontend build step or additional dependencies. It opens the same catalog and collections as the media CLI. The shell uses a charcoal palette with copper actions, serif editorial headings and restrained system typography around the footage itself.

```bash
.venv/bin/python -m directorx.cli.workbench --config config.toml
```

- **Browse first.** Register a folder path in place; cataloged videos, audio and images are paged from SQLite. No API key is needed to browse.
- **Index deliberately.** Queue missing clips, an explicit selection, or retry failures. The background worker reads file metadata and available sidecars, subtitles and scene notes locally. It does not run vision-model captioning or speech recognition yet. Pause or resume the queue from AI understanding.
- **Search and verify.** Search indexed titles, tags, notes, transcripts and labels from the full catalog, with page controls and evidence on each hit. Multi-word queries require the terms in one searchable field; subtitle hits require all terms in the same cue. SRT/VTT cues are indexed with source start and end times. Phrase hits appear under the matched media with a timestamp button: clicking it opens the **full source file**, paused at that cue so you can play it or inspect surrounding footage. The source media itself is not trimmed. This is lexical SQLite FTS search, not semantic embedding search. Adding media or refreshing the library reads matching SRT/VTT sidecars, rebuilds cue timing and full-text rows from the stored collection, and preserves manual titles, tags and notes. One result never combines terms across separate subtitle cues, notes or tags. Use **Make a short clip** in a video detail drawer to extract an explicit 0.1–300 second range as a separate, locally previewable library asset. Clip captions and overlapping subtitle cues become searchable on the clip with clip-local cue times; the original remains untouched. Add the short clip to a project bin and prepare a run: only that file is passed as a source, not the whole movie. Source-range policy also bounds analysis and grounding when using range views. Open a clip to preview or download the original, edit tags and notes, or record a **human observation** for context that indexing missed. Removing an observation removes only its own derived tag, note or terms; unrelated text, tags, transcripts and other observations stay. Preview an edit before saving to see tag/note changes and derived search terms that will be removed; unowned aliases stay searchable. Removing a human observation records a limited undo; it restores only when the affected tags and notes are unchanged, so later edits are never overwritten. Dialog and detail sheets close with Escape and return keyboard focus to their opener. Search, filters, pagination, current project and cross-page picks are retained in the tab's `sessionStorage`, scoped per library, and restored after refresh.
- **Collect and launch.** Select clips, save reusable selections, and assign them to projects with briefs and target durations. **Build with DirectorX** can start the configured CLI director in the background. Each run receives its own saved brief file, absolute paths for the project's video clips, and an optional source policy that limits grounding to those clips. Non-video assets remain in the bin but are not director inputs. Start is refused for missing video, offline media, a missing brief, or unavailable model configuration. The project page shows the real process state, log, and final video only after review passes; a stopped or failed task is not counted as complete. Every launch receives a fresh incrementing run ID and its own brief/artifacts path, so a second run never overwrites the first. **Beat & revision previews** maps every timeline beat to its output range and exact original source ranges with a source-file preview button. When earlier snapshots exist, it compares recorded source ranges, grounding clips, narration text and review results; it does not claim an unrendered revision has a video or extrapolate missing history. For a review-passed run, **Create review copy** starts an on-demand local MP4 export capped at 1280×720 without upscaling, preserving aspect ratio and original video. Export is never automatic; progress, actual file size and retry on failure are shown before **Download review MP4** becomes available. `Save brief file` shows the generated brief path and an equivalent terminal command without launching. The run dialog also shows a live **preflight** for the project: source availability and ffprobe readability, subtitle sidecars, config/dependencies, API-key environment variables, music files and index freshness, output permissions and disk-space warnings. Each blocker includes an action. Preflight is read-only and local; it does not test quotas, provider connectivity, speech generation or rendering. **Test model connections** is a separate opt-in action: it sends one minimal text request to the configured LLM and one text plus synthetic 64×64 image request to the VLM, only when their API-key variables are set, with up to 24 completion tokens each. Each provider is attempted once with a short timeout and no user media; results distinguish authentication, missing model/endpoint, quota/rate, network and timeout failures without echoing credentials. Even one-token probes may consume provider quota. Blocked launches never spawn a job. Model quotas, generation, and rendering remain controlled by your configured services. Session state is UI convenience only: Director progress lives on disk in the library's `.directorx/workbench/tasks/` directory and does not use the browser's task state.
- **Take your annotations with you.** **Archive** downloads a JSON snapshot of human-curated catalog metadata, observations, selections and project briefs; media bytes, thumbnails, generated transcripts and samples are not included. Its SHA-256 checksum covers the archive contents. Restore first previews how each asset matches by media fingerprint and changes nothing. If any source is missing or changed, connect or relink the original before restoring. A successful restore merges absent notes, observations, selections, and projects without discarding newer local work or overwriting same-name projects. Repeating a restore is safe. The archive is a curation backup, not a way to move the footage.
- **Large libraries.** Catalog pages, folder and tag lists come from SQLite rather than walking the source drive. Media previews use range requests; thumbnails are generated lazily for videos. Offline clips stay in the catalog and remain searchable, but cannot be previewed or launched as usable project footage.
- **Local by default.** The server binds to `127.0.0.1`, serves only cataloged media or static assets, and does not expose arbitrary folder browsing. `--library` overrides the configured media directory; `--port`, `--no-browser` and `--host 127.0.0.1` adjust startup. Stop with Ctrl+C.

Browse by kind, folder, tag or index state; open the project or selection to find its clips. Use `⌘K` / `Ctrl+K` for search. A selection bar sticks to the bottom while you collect across pages.

## Configuration

- [`config.toml`](../config.toml) controls media paths, indexing, transcription, embeddings, VLM/LLM providers, TTS, grounding, sound, review, render, and editing.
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

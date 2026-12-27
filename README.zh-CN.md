<h1 align="center"><img src="assets/directorx-logo.png" alt="DirectorX logo" width="64" height="64" valign="middle"> DirectorX</h1>

<p align="center"><em>一个由导演 Agent 主导的视频剪辑多智能体系统。</em></p>

<p align="center"><a href="README.md"><ins>English</ins></a> | 简体中文</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="https://langchain-ai.github.io/langgraph/"><img src="https://img.shields.io/badge/LangGraph-workflow-1C3C3C?style=flat-square&logo=python&logoColor=white" alt="LangGraph workflow"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2ea44f?style=flat-square" alt="Apache 2.0 license"></a>
</p>

DirectorX 把本地素材和一段创作 brief 变成带旁白、可修改的成片。导演 Agent 协调理解、编剧、画面、声音与审核。

## ⭐ 亮点

- **Brief → 分镜 → 成片** — 可复现的工作流，而不是一次性的提示词。
- **有证据的素材检索** — 镜头、场景、描述、字幕、转写和内容指纹。
- **多方式素材管理** — 文件夹规则、附属文件、CSV、备注、字幕、标签和选片。
- **可调整声音与画面** — 配乐候选、有内容的审核上下文，以及针对性的修订。
- **可交付的结果** — 可读产物、交付检查和项目速览报告。

## 核心能力

- **理解素材**：检测镜头、合并场景、读取字幕或语音，建立可检索的故事层级；索引用内容指纹缓存。
- **故事与旁白**：从 brief 生成逐 beat 分镜，支持配音和可读字幕；Edge TTS 可提供逐词时间。
- **画面匹配**：为每个 beat 找到经过画面核验的精确源区间；可合并多段源视频。
- **配乐**：CLAP 为曲库打分，显示候选与标签分；可明确指定曲目，并随项目续跑保留。
- **审核与修订**：检查画面、声音、节奏和叙事上下文；按问题类型分流，同轮多类问题一起修订。
- **交付**：保留时间线、旁白、配乐、字幕和审核结果；提供本地项目检查与 Markdown 速览。

## Agent 分工

| Agent | 负责内容 |
| --- | --- |
| Director Agent | brief、任务分派、决策和批准 |
| Footage Analyst Agent | 镜头/场景理解与可检索素材证据 |
| Screenwriter Agent | 叙事结构与旁白文案 |
| Narration Agent | 语音合成与时长测量 |
| Grounding Agent | 为每个 beat 定位精确源片段 |
| Sound Agent | 整条成片的音乐选择与混音意图 |
| Render Agent | 确定性的 FFmpeg 组装 |
| Review Agent | 独立检查渲染后的视频 |

## 快速开始

### 环境要求

- Python 3.11+，`PATH` 中有 `ffmpeg` 和 `ffprobe`。
- 一个 OpenAI 兼容的 VLM 服务和一个 OpenAI 兼容的 LLM 服务。
- `media/music/` 下至少一个受支持的音频文件：`.mp3`、`.wav`、`.m4a`、`.aac`、`.flac`、`.ogg`、`.opus`、`.wma`、`.aiff`。

音乐子目录会递归扫描，忽略隐藏文件。首次运行可能下载 CLIP、sentence-transformers 和 CLAP；Whisper 可选。

### 安装

```bash
git clone https://github.com/savebees/DirectorX.git
cd DirectorX

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
# 可选：使用 Whisper ASR 时安装。
.venv/bin/python -m pip install -r requirements-asr.txt
```

密钥从环境变量读取，不会自动加载 `.env`。

```bash
cp .env.example .env
set -a
source .env
set +a
```

- `VLM_API_KEY` — 默认 Qwen3-VL 服务的描述、画面定位和审核请求。
- `LLM_API_KEY` — 默认 LLM 服务的场景标签、故事结构和脚本请求。

服务地址、模型和环境变量名在 [`config.toml`](config.toml) 中修改。

### 准备素材并运行

- 把源视频放入 `media/videos/`，或使用[素材库](#面向专业剪辑师的素材库)管理。
- 把音乐放入 `media/music/`；可按 `action/`、`ambient/` 等子目录分类。
- 在 [`config.toml`](config.toml) 中把 `transcription.subtitle_path` 改成真实字幕路径，或将 `provider` 设为 `"embedded"`、`"whisper"` 或 `"none"`。

```bash
.venv/bin/python -m directorx.cli.music_index --config config.toml

.venv/bin/python -m directorx.cli.check \
  --config config.toml \
  --video media/videos/example.mp4

.venv/bin/python -m directorx.cli.run \
  --config config.toml \
  --video media/videos/example.mp4 \
  --brief "讲清楚这段素材中的人物关系和转折。" \
  --target-duration 60
```

- `--brief-file` 接受较长 brief；`--constraint` 可重复传入。
- `--project-id` 指定输出目录。新成片使用新 ID，已完成 ID 不会复用。
- 重复传入 `--video` 按列出顺序合并多段素材；`cli.check` 同样支持。
- `--resume` 从阻塞处检查点恢复省略的输入；续跑时重新传入的输入必须与原次一致。

## 功能指南

### 配乐

- **候选**：`sound-plan.json` 保留前 3 名，含匹配分、情绪标签分、命中标签与 `selected`。
- **手动选择**：`--music-track "曲目标题"`（或文件名/路径）覆盖自动排名，并随项目保存、续跑恢复。
- **新鲜度**：索引指纹包含曲目路径与文件内容；`cli.check` 会在过期时提示。
- **重建**：曲库或模型变化后运行 `.venv/bin/python -m directorx.cli.music_index --force`，原子替换索引。

### 字幕

- 长旁白按句号、逗号等标点拆句；英文按词边界换行，中文按显示宽度换行。
- 时间保持在 beat 的旁白范围内。Edge TTS 逐词时间会记录并在变速拟合后缩放；缺失时按比例分配。
- 在 `[render]` 调整外观：`subtitle_font_size`、`subtitle_margin_v`、`subtitle_outline`、`subtitle_shadow`、`subtitle_color`、`subtitle_alignment`。
- 字号/边距省略时默认：横屏 22/55，竖屏或方形 28/100。

### 审核与修订

- 确定性检查覆盖黑帧、静音、缺失流和时间线时长偏差。
- VLM 收到紧凑的 beat 上下文：时间、叙事意图、旁白或静音，以及配乐窗口。
- 问题分流至画面重定位、旁白重合成或时间线编辑。
- **混合问题**：画面、旁白和节奏问题共用同一修订轮，依次修复 grounding → narration → editor，再统一渲染和审核。
- `--max-revisions` 限制轮数（默认 1；0 关闭）。`revision.json` 记录目标、问题和受影响 beat。

### 输出文件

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
    project-report.md       # 可选，见交付检查
    revisions/
```

项目产物在 `artifacts/<项目>/`；素材缓存在 `.video-index/`，协调记录和检查点另行保存。

### 交付检查

```bash
.venv/bin/python -m directorx.cli.check --project artifacts/example --report
```

- 检查 MP4 音视频流与时长、字幕、旁白音频、配乐、grounding、审核与修订记录。
- 提示离线源素材或音乐。
- `--report` 生成只读 `project-report.md`：beat、源区间、配乐候选、修订历史与阻塞项。
- `directorx.cli.run --project-report` 可在有审核结果时自动生成。
- 存在阻塞项时退出码非零。

## 面向专业剪辑师的素材库

用统一的 FTS5 目录管理视频、音频和图片，数据库位于 `media/.directorx/media.sqlite3`。

| 方式 | 用途 |
| --- | --- |
| **托管入库** — `ingest --mode copy\|move\|link` | 复制、移动或硬链接到 `media/`；重名自动改名，不覆盖。 |
| **引用仓库** — `ingest --mode reference` | 原地登记 NAS/外置盘素材。离线仍可检索；`relink` 校验指纹。 |
| **文件夹规则** — `schema` | 用 `schema.json`、`folder.json` 或 `.directorx/folder.json` 批量加标签、备注与路径/日期模板。 |
| **附属文件** — `.md`、`.json`、`.meta.json` | 为单素材加标签和描述；同名 `.srt` / `.vtt` 进入转写搜索。 |
| **表格** — `import-csv` | 按素材 ID 或路径批量更新标题、标签、备注、字幕；支持 CSV、JSON 行。 |
| **备注** — `import-notes` | 导入 Markdown/文本场记，进入标签与正文搜索。 |
| **标注** — `transcribe`、`scenes`、`yolo` | 附加转写、场景元数据或轻量物体检测。 |
| **选片** — `selects create\|export` | 按 ID、搜索词或筛选保存选片；导出文件夹与 CSV 清单。 |

```bash
.venv/bin/python -m directorx.cli.media --library media scan --apply-schema
.venv/bin/python -m directorx.cli.media --library media search sunrise
.venv/bin/python -m directorx.cli.media --library media tag asset-00001 --add "hero, sunrise"
.venv/bin/python -m directorx.cli.media --library media selects create "Morning picks" --kind selects --query sunrise
.venv/bin/python -m directorx.cli.media --library media selects export collection-0001 exports/morning-picks --csv exports/morning-picks.csv
```

- 大部分命令支持 `--json`。
- `--library` 省略时使用 `config.toml` 的 `paths.media_dir`。
- 项目运行使用库内素材时会自动刷新目录。

## 配置说明

- [`config.toml`](config.toml) 控制路径、索引、转录、向量、VLM/LLM、TTS、grounding、配乐、审核、渲染和编辑。
- 默认成片为 1920×1080、30 FPS；`render.aspect` 可选 `portrait` 或 `square`。
- `[tts] voice` 不设置时从内置 zh-CN/en-US 声库选择；固定音色时填写 `voice`。
- 烧录字幕选 `render.subtitle_font_fallbacks` 中第一个已安装字体；`render.subtitle_font` 可强制指定。
- `transcription.provider = "auto"` 依次尝试外挂字幕、内嵌文本、faster-whisper。
- 场景合并使用本地 CLIP 相似度；检索结合 FTS5 与稠密向量重排。
- 音乐索引每曲采样一次。曲库变化后需刷新；CLAP 模型使用 Hugging Face 默认缓存。

## 单独建立素材索引

不运行完整剪辑也可预热缓存或查看场景切分：

```bash
.venv/bin/python -m directorx.cli.index --config config.toml --video media/videos/example.mp4
```

命令会输出场景数量以及 `index.json`、`search.sqlite3` 的路径。

## 仓库结构

```text
directorx/agents/         Director 与专业 Agent
directorx/coordination/   合同、权限与上下文存储
directorx/indexing/       镜头检测、描述、标签与搜索
directorx/media/          目录、元数据、标注与选片
directorx/rendering/      字幕、审核上下文、FFmpeg 执行
directorx/services/       LLM、VLM、TTS、音乐与交付适配器
directorx/cli/            命令行入口
tests/                    合同与能力测试
```

## 开发与测试

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/ruff format --check .
.venv/bin/ruff check .
.venv/bin/python -m pytest -q
```

仓库可直接从根目录运行，无需构建。测试用 fake 替代模型服务和媒体引擎，不需要 API 密钥或真实视频。

## Acknowledgement

素材索引字段参考了 [Google Cloud Video Intelligence](https://cloud.google.com/video-intelligence) 与 [Azure AI Video Indexer](https://learn.microsoft.com/azure/azure-video-indexer/) 的视觉、语音、标签、对象和主题分类。

镜头检测使用 [PySceneDetect](https://www.scenedetect.com/)，音乐向量使用 [LAION larger_clap_music](https://huggingface.co/laion/larger_clap_music)。

## 许可证

[Apache License 2.0](LICENSE)

<h1 align="center"><img src="assets/directorx-logo.png" alt="DirectorX logo" width="64" height="64" valign="middle"> DirectorX</h1>

<p align="center">
  <em>一个由导演 Agent 主导的视频剪辑多智能体系统。</em>
</p>

<p align="center">
  <a href="README.md"><ins>English</ins></a> | 简体中文
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+"></a> <a href="https://langchain-ai.github.io/langgraph/"><img src="https://img.shields.io/badge/LangGraph-workflow-1C3C3C?style=flat-square" alt="LangGraph workflow"></a> <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2ea44f?style=flat-square" alt="Apache 2.0 license"></a>
</p>

DirectorX 是一个“导演驱动”的多智能体视频剪辑工具：输入本地视频和一段创作 brief，系统会理解素材、梳理故事、生成 storyboard 和旁白、为每个 beat 匹配合适的源画面、选择配乐、渲染视频并检查成片。

## ⭐ Highlights

- **从 brief 到成片**：从一段创作 brief 和本地素材开始，生成结构清晰、带旁白的成片。
- **基于证据理解素材**：检测镜头、合并场景、读取字幕或语音，并让源视频中的关键时刻可检索。
- **以故事为中心剪辑**：先梳理素材的故事层级，再将选定方向转化为逐 beat 的旁白和画面意图。
- **画面、声音与配乐匹配**：为每个 beat 找到经过核验的源片段，匹配实际旁白时长，并选择语义相关的音乐。
- **结果清晰可查看**：保留 storyboard、旁白、画面定位、声音方案、成片和审核报告等项目产物。
- **支持持续完善**：结合中间结果和审核反馈，持续迭代和优化成片。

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

## 核心能力

DirectorX 帮你把原始素材整理成一条可以分享的故事。从一个创作方向出发，它会梳理叙事、找出真正重要的画面、生成旁白、选择合适的音乐，并将这些内容组合成一条可以审核和继续优化的成片。

**从素材中找到故事。** 不用先面对一条需要手动翻找的时间线。DirectorX 会理解视频中的画面和语音内容，找出值得保留的场景，并帮助故事形成清晰的起承转合。

**写出有目的的脚本。** 将你的创作方向整理成节奏清楚的 storyboard，为每个 beat 配上有意义的旁白，让观众顺着故事自然看下去。

**让每句话都有对应的画面。** 每个 beat 都会匹配能够支撑其含义的源视频时刻，让成片看起来是经过设计的表达，而不是把方便找到的片段简单拼在一起。

**用声音完成一条可以继续优化的成片。** 合适的配乐、平衡的人声与音乐，再加上最后的成片检查，让第一版有完整的观看体验，也为下一轮修改提供明确起点。

服务配置、模型选择和媒体路径统一在 [`config.toml`](config.toml) 中设置。

## 快速开始

### 环境要求

需要 Python 3.11 或更高版本，并确保 `ffmpeg`、`ffprobe` 已安装且位于 `PATH`。真实运行还需要一个 OpenAI 兼容的 VLM 服务、一个 OpenAI 兼容的 LLM 服务，以及 `media/music/` 下至少一份受支持的音频文件（`.mp3`、`.wav`、`.m4a`、`.aac`、`.flac`、`.ogg`、`.opus`、`.wma`、`.aiff`）。`music/action/`、`music/ambient/` 等子目录会被递归发现，隐藏文件忽略；`cli.check` 与索引构建使用同一发现规则。首次运行可能会下载 CLIP、sentence-transformers 和 CLAP 模型；只有使用 Whisper ASR 时才需要额外安装 Whisper 依赖。

### 安装

```bash
git clone https://github.com/savebees/DirectorX.git
cd DirectorX

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
# config.toml 使用 Whisper ASR 时再安装。
.venv/bin/python -m pip install -r requirements-asr.txt
```

DirectorX 只从环境变量读取密钥，不会自动加载 `.env`。复制示例文件、填写两个密钥，再将它加载到当前 shell：

```bash
cp .env.example .env
set -a
source .env
set +a
```

默认配置中，`VLM_API_KEY` 用于 Qwen3-VL 的描述、画面定位和审核请求；`LLM_API_KEY` 用于场景标签、故事结构和脚本请求。使用其他 OpenAI 兼容服务时，直接修改 `config.toml` 中的 URL、模型名和环境变量名即可。

### 准备素材并运行

把源视频放入 `media/videos/`，把音乐放入 `media/music/`（支持按 `action/`、`ambient/` 等子文件夹分类）。第一次运行前请先调整 `config.toml` 的转录配置：仓库内的示例指向一份示例字幕路径。你可以将 `subtitle_path` 改成真实存在的外挂字幕，选择 `provider = "embedded"` 或 `"whisper"`，没有转录时则使用 `provider = "none"`。

先建立音乐索引，再执行工作流。未传入 `--music-index` 时，运行器会自动寻找 `artifacts/music-index.json`：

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

较长的 brief 可以写入文件后使用 `--brief-file`；多个编辑要求可以重复传入 `--constraint`；用 `--project-id` 可以显式指定输出目录。项目 ID 对应不可覆盖的产物，因此重新生成时请使用新的 ID，不要复用已经完成的项目。

想手动挑配乐时，在 `directorx.cli.run` 加 `--music-track "曲目标题"`（也可填文件名或完整路径，候选列表中的曲目均可）。选择会传入 sound 任务、写入检查点并在 `--resume` 时恢复；续跑时改动配乐选择会被拒绝。sound plan 保留前 3 名候选，包含排名、向量匹配分、标签分、命中的情绪标签与 `selected` 标记，便于回看第二名及理解标签加分。

重复传入 `--video` 可以把多段源视频合并进同一条成片；片段会保留各自的源文件路径，时间线顺序按源视频的列出顺序排列。`directorx.cli.check` 同样支持重复 `--video` 预检多段源视频。素材索引按文件内容指纹缓存，因此同名文件或同名替换后的视频不会误用旧分镜结果。

长 beat 的旁白会按句号、逗号和分句标点拆成多条字幕；英文在单词边界换行，中文按显示宽度换行，每条字幕停留在对应 beat 的旁白时间范围内。Edge TTS 的逐词时间戳保存在旁白段上，并在变速拟合后按比例修正；缺少词时间戳时按旁白时长等比例分配。

字幕外观可在 `[render]` 配置：`subtitle_font_size` 与 `subtitle_margin_v` 横屏默认 22/55、竖屏/方形默认 28/100；另有 `subtitle_outline`、`subtitle_shadow`、`subtitle_color`（`#RRGGBB`）与 `subtitle_alignment`（ASS 对齐 1–12）。烧录字幕与命令行输出使用同一套样式。
如果某个阶段被阻塞（例如临时性的服务请求失败），用 `--project-id <id> --resume --checkpoint <同一次检查点>` 重新执行即可续跑；省略的源视频、brief、constraints、目标时长和音乐索引会从检查点恢复。已完成阶段会被跳过，重试阶段会记录新的任务尝试。不加 `--resume` 复用项目 ID 会被拒绝；带输入续跑时输入必须与原次一致。

VLM 审核前，确定性的 FFmpeg 检查会检测黑帧、音频静音、缺失流以及成片与时间线的时长偏差。VLM 请求同时会收到紧凑的 beat 对齐编辑上下文：每个 beat 的起止时间、叙事意图、实际旁白（或静音）、选中配乐的窗口摘要，便于发现画面、旁白与配乐错配，而不是只判断抽帧；不会发送原始时间线或完整字幕。确定性检查可在 `[review] deterministic_checks` 及各项阈值中关闭或调整。审核返回 `passed=false` 时，DirectorX 按 issue 的时间戳映射到 beat，并按 `kind` 分流修订：`visual` 只重新定位受影响的 beat，`narration` 重新合成旁白，`timing` 直接回到 editor。用 `--max-revisions` 控制轮数（默认 1，设为 0 关闭）。每轮修订的输入和输出保存在 `artifacts/<project>/revisions/`；修订版通过审核后，其产物会复制回顶层标准文件名，首版归档到 `revisions/00-original/`。

若同一次审核同时报出画面、旁白和节奏问题，DirectorX 会合并为同一修订轮，按依赖顺序（grounding → narration → editor）修复，再统一渲染和审核；`revision.json` 会记录 `revision_targets` 与 `issue_kinds`，原有单一类型行为保持不变。

## 输出文件

以 `example` 为项目 ID 时，工作流会生成以下持久化产物：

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
    project-report.md   # 使用 --report / --project-report
    revisions/
```

素材搜索缓存位于 `.video-index/`，按源文件内容指纹保存对应的 `index.json`、`search.sqlite3`、关键帧和阶段检查点。协调记录与 LangGraph 检查点单独保存，因此生成的清单可以直接查看或迁移。

### 检查已生成项目并生成交付报告

交付前可用交付模式检查已有项目，无需重新运行工作流：

```bash
.venv/bin/python -m directorx.cli.check --project artifacts/example --report
```

该模式用 ffprobe 检查最终 MP4 的音视频流与时长偏差，并核对字幕、时间线、旁白音频、配乐方案、grounding、审核状态、修订记录以及离线源素材/音乐警告。`--report` 会写出只读清单 `project-report.md`，汇总故事、beat→源区间与旁白表、选中配乐及候选排名、修订历史、交付文件和阻塞项；`directorx.cli.run --project-report` 可在有审核结果时自动生成。存在阻塞项时退出码非零。

## 配置说明

`config.toml` 是唯一配置入口，覆盖路径、镜头检测与场景合并、字幕/ASR、文本和视觉向量、VLM/LLM 服务、Edge TTS、画面定位采样、音乐分析、审核抽帧、渲染尺寸和目标时长。默认输出为 1920x1080、30 FPS；需要竖屏或方形视频时，将 `render.aspect` 改为 `portrait` 或 `square`。

不设置 `[tts] voice` 时，NarrationAgent 会从内置的 zh-CN、en-US 声库中自动选择；设置 `voice`（以及可选的 `rate`）可直接固定某个 Edge 音色，其他语言也可用这种方式。烧录字幕使用 `render.subtitle_font_fallbacks` 中第一个已安装的字体；也可以设置 `render.subtitle_font` 强制指定。`directorx.cli.check` 会在没有可用中文（CJK）字幕字体时给出提示。

`transcription.provider = "auto"` 时，系统依次尝试配置的外挂字幕、视频内嵌文本轨道和 faster-whisper。场景合并使用本地 CLIP 相似度；语义检索结合 SQLite FTS5 和稠密向量重排。音乐索引采样每个曲目一次，并记录 SHA-256 音乐库指纹（路径与文件字节）；`directorx.cli.check` 会提示过期索引，增删或移动曲目后用 `python -m directorx.cli.music_index --force` 原子刷新。CLAP 模型会下载到 Hugging Face 默认缓存目录，不会复制进仓库。

## 面向专业剪辑师的素材库

DirectorX 内置素材管理层，围绕剪辑师实际查找、标记和交付素材的方式设计。多种组织方式可以混用，因为最终都进入同一个目录数据库（`media/.directorx/media.sqlite3`），并支持在标题、标签、备注、字幕/转写词和场景元数据中全文检索：

- **托管式素材库**（`ingest --mode copy|move|link`）：把相机素材复制、移动或硬链接进统一的 `media/` 目录树，重名时自动编号而不是覆盖。`scan` 扫描目录树中已有的视频、音频和图片。
- **媒体链接 / 引用仓库**（`ingest --mode reference`）：像 Resolve 的 Media Storage 一样，原地登记 NAS 或外置盘素材而不移动。素材离线后仍可被搜索和加入 collection；`relink` 只会重新连接 SHA-256 指纹一致的素材（`--move` 可移回库内）。替换素材时，旧工作副本归档到 `trash/`。
- **文件夹 Schema + 附属文件**（`schema` 或 `scan --apply-schema`）：`schema.json` / `folder.json` / `manifest.json` / `.directorx/folder.json` 可为文件夹批量加标签、备注以及 Zettelkasten 风格模板（如 `{"tag":"shoot/{parent}/{year}"}`）。与素材同名的 Markdown/JSON 附属文件提供标签和说明；同名 `.srt`/`.vtt` 会成为可检索的转写元数据。重复执行 schema 是幂等的。
- **CSV / JSON 表批量导入**（`import-csv`）：按素材 id、库内路径、外部路径或 `--folder` 下的相对路径，批量更新标题、标签、备注和字幕，不依赖专有表格格式。
- **备注文件夹**（`import-notes`）：导入深色/场记备注（Markdown/文本），支持 `harbor.md` 或 `Harbor | 标签…` 等写法。
- **场景/字幕标注 API + CLI**（`transcribe`、`scenes`、`yolo`）：可附加字幕文本、外部场景/物体识别元数据，或轻量 YOLO 风格检测记录，用于更细的视觉检索。
- **选片/镜头清单**（`selects create|export`）：按 asset id、搜索词或类型/标签/文件夹/时长筛选保存；`select:标题` 标签同步回素材；可导出为复制、硬链接或软链接文件夹及 CSV 清单。离线素材会被报告，不会静默遗漏。

常用流程：

```bash
.venv/bin/python -m directorx.cli.media --library media scan
.venv/bin/python -m directorx.cli.media --library media tag asset-00001 --add "hero, sunrise"
.venv/bin/python -m directorx.cli.media --library media search sunrise
.venv/bin/python -m directorx.cli.media --library media selects create "Morning picks" --kind selects --query sunrise
.venv/bin/python -m directorx.cli.media --library media selects export collection-0001 exports/morning-picks --csv exports/morning-picks.csv
```

大多数命令支持 `--json`；省略 `--library` 时使用 `config.toml` 里的 `paths.media_dir`。项目运行指向该库内素材时会自动刷新目录。素材库负责索引与组织，独立于每个项目用于 AI 分析的 `.video-index/` 缓存。

## 单独建立素材索引

如果只想检查场景切分或预热缓存，可以不运行完整剪辑流程：

```bash
.venv/bin/python -m directorx.cli.index \
  --config config.toml \
  --video media/videos/example.mp4
```

命令会输出场景数量，以及生成的 `index.json` 和 `search.sqlite3` 路径。

## 仓库结构

```text
directorx/agents/         Director 与各专业 Agent
directorx/coordination/   合同、权限和上下文存储
directorx/indexing/       镜头检测、描述、标签和搜索
directorx/rendering/      FFmpeg 执行
directorx/services/       LLM、VLM、TTS 和音乐适配器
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

仓库直接从根目录运行，不会构建 `dist/` 发布目录。测试对模型服务和媒体引擎使用 fake，因此完整测试不需要 API 密钥或真实视频文件。

## 🩷 Acknowledgement

DirectorX 的素材索引字段组织参考了以下项目所呈现的视觉、语音、标签、对象和主题等分类方式：

- [Google Cloud Video Intelligence](https://cloud.google.com/video-intelligence)
- [Azure AI Video Indexer](https://learn.microsoft.com/azure/azure-video-indexer/)

镜头检测使用 [PySceneDetect](https://www.scenedetect.com/)，音乐向量使用 [LAION larger_clap_music](https://huggingface.co/laion/larger_clap_music) 模型。

## 许可证

DirectorX 使用 [Apache License 2.0](LICENSE) 发布。

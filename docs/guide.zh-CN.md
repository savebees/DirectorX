# DirectorX 使用指南

本文补充[中文 README](../README.zh-CN.md)中的功能概览。先看 README 了解项目与上手步骤；这里集中说明素材管理、配置、输出文件和开发细节。

## 目录

- [配乐](#配乐) · [字幕](#字幕) · [审核与修订](#审核与修订) · [交付检查](#交付检查)
- [素材库](#面向专业剪辑师的素材库) · [配置说明](#配置说明) · [单独建立素材索引](#单独建立素材索引)
- [仓库结构](#仓库结构) · [开发与测试](#开发与测试) · [返回 README](../README.zh-CN.md)

## 配乐

- **候选**：`sound-plan.json` 保留前 3 名，含匹配分、情绪标签分、命中标签与 `selected`。
- **手动选择**：`--music-track "曲目标题"`（或文件名/路径）覆盖自动排名，并随项目保存、续跑恢复。
- **新鲜度**：索引指纹包含曲目路径与文件内容；`cli.check` 会在过期时提示。
- **重建**：曲库或模型变化后运行 `.venv/bin/python -m directorx.cli.music_index --force`，原子替换索引。

## 字幕

- 长旁白按句号、逗号等标点拆句；英文按词边界换行，中文按显示宽度换行。
- 时间保持在 beat 的旁白范围内。Edge TTS 逐词时间会记录并在变速拟合后缩放；缺失时按比例分配。
- 在 `[render]` 调整外观：`subtitle_font_size`、`subtitle_margin_v`、`subtitle_outline`、`subtitle_shadow`、`subtitle_color`、`subtitle_alignment`。
- 字号/边距省略时默认：横屏 22/55，竖屏或方形 28/100。

## 审核与修订

- 确定性检查覆盖黑帧、静音、缺失流和时间线时长偏差。
- VLM 收到紧凑的 beat 上下文：时间、叙事意图、旁白或静音，以及配乐窗口。
- 问题分流至画面重定位、旁白重合成或时间线编辑。
- **混合问题**：画面、旁白和节奏问题共用同一修订轮，依次修复 grounding → narration → editor，再统一渲染和审核。
- **项目来源** — 工作台为项目素材箱中的每个视频传入 `--allowed-source`，限制 grounding 只在这些视频中选片段。普通 CLI 运行不传该参数，保留对全部输入视频的原有行为。
- `--max-revisions` 限制轮数（默认 1；0 关闭）。`revision.json` 记录目标、问题和受影响 beat。 每次运行在 `reuse/` 下保留局部内容缓存：旁白文案与实际生效的声线配置一致、且缓存音频通过校验时，复用该 beat 的原始 TTS 语音；完整渲染的输入完全一致时，才复用经校验的视频与字幕，失败渲染的重试也可命中。任何片源、音频内容、字幕、样式或编码设置变化都会重新渲染。`narration-cache.json` 与 `render-cache.json` 记录真实命中情况，但复用成片不会替代审核，审核失败的任务仍不算完成。

## 输出文件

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

## 交付检查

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

## 素材工作台

本地浏览器工作台内置于 DirectorX，不需要前端构建，也没有新增依赖。它与素材库命令行共享同一份素材目录和选片夹。界面以炭灰底和暖铜色关键操作组织素材，使用衬线编辑标题与克制的系统字体，让缩略图本身成为焦点。

```bash
.venv/bin/python -m directorx.cli.workbench --config config.toml
```

- **先可浏览，再逐步理解。** 在界面里输入本机文件夹路径即可原地登记素材，视频、音频和图片从 SQLite 分页读取；浏览素材不需要 API 密钥。
- **按需建立索引。** 可以排队尚未建立的索引、仅处理选中的素材，或重试失败项。后台读取文件信息，以及已有的旁注、字幕和场景备注。目前不包含 VLM 画面描述或语音识别；在“AI understanding”中可暂停、恢复队列。
- **搜索有依据。** 在完整目录上搜索已索引的标题、标签、备注、字幕与标签文字，支持翻页和命中证据；多词搜索要求同一可搜索字段包含所有词项，字幕命中也要求同一条字幕包含所有词项。SRT/VTT 字幕会保存每条字幕的原始起止时间。命中字幕会在素材卡下显示带时间的入口，点击后预览会打开**完整源文件**，暂停在对应字幕位置，方便播放核对或查看前后内容；当前打开的是原片，并未生成短片。 视频详情中的“制作短片段”可从原片提取 0.1–300 秒的独立本地素材：片段保留与原片重叠的字幕，并将时间换算为片段局部时间，可单独搜索、预览、加进项目。项目的导演分析只接收这个短片文件，而非整部影片；范围视图还会约束分析和 grounding 的时间边界，原片保持不变。库搜索与工作台搜索遵循同一套文本依据校验：不会跨两条字幕、备注或标签拼出一个命中。添加素材或刷新素材库会补齐匹配的 SRT/VTT、重建字幕时间和全文索引；旧库的备注词条与场景元数据也可据此恢复检索，同时保留手动编辑的标题、标签和备注。这是 SQLite 全文检索，尚未接入语义向量搜索。打开素材即可播放预览或下载原文件、编辑标签与备注，并记录人工观察来纠正漏检。删除观察只移除它生成的标签、备注或检索词，不影响其他文字、标签、字幕和其他观察。保存详情前可预览将要增删的标签、备注及会随之失效的派生检索词；独立来源的检索别名会保留。删除人工观察后可撤销最近一次删除，但若标签或备注之后已有新修改，撤销会被拒绝，不会覆盖新工作。弹窗与详情抽屉可按 Escape 关闭，焦点回到打开它们的位置。搜索、筛选、分页、当前项目和跨页勾选保存在当前标签页的 `sessionStorage`，按素材库隔离，刷新后恢复。
- **从素材到项目，再到运行。** 可以跨页勾选素材、保存选片夹，再加入带有创作 brief 和时长的项目。“Build with DirectorX”可在后台启动已配置的命令行导演任务。每次运行写入独立的 brief 文件，传入项目视频素材的绝对路径，并把 grounding 候选限定在这些视频内。音频和图片保留在项目素材箱，但不是导演输入。缺少视频、brief、离线素材或必要模型配置时会阻止启动。项目页显示真实任务状态、日志，以及审核通过后的成片；失败、停止或未通过审核的任务不算完成。 每次启动都会生成独立递增的 run ID，并分配各自的 brief 与产物路径，因此再次运行不会覆盖上一次结果。“Beat & revision previews” 会列出每个时间线 beat 的成片时间及其对应的原始片源区间，并可跳转到源文件预览。若存在历史修订快照，会对照实际记录的源区间、grounding 片段、旁白与审核结果；尚未渲染的修订不会被当成成片，缺失的历史也不会被推断出来。 对审核通过的任务，**创建审阅副本**会按需在本机转码：最长边不超过 1280×720、保持画面比例、不放大低清素材，也不改动原始成片。导出不会自动触发；界面显示进度、实际文件大小和失败后的重试入口，准备好后才提供下载 MP4。“Save brief file”可只查看生成的 brief 和等价终端命令，不启动。运行对话框还会显示项目的实时**运行前检查**：素材是否在线及 ffprobe 可读性、字幕旁注、配置与依赖、API 密钥环境变量、音乐文件和索引是否过期、输出目录权限及磁盘空间提醒。每个阻塞项都附带处理办法。检查本身只读且在本机完成，不验证配额、在线服务连通性、语音生成或渲染；有阻塞项时不会启动进程。单独的**测试模型连接**是用户主动点击的可选请求：仅为已配置密钥的厂商各发送一次最小推理请求（LLM 为文本，VLM 为文本加合成单像素图），不会发送用户素材，也不会自动重试。结果区分认证、请求校验、模型或接口地址、限流或额度、网络及超时问题，不显示凭据；每次最多允许生成 24 个 token，仍可能计入服务商用量。生成与渲染仍使用已配置的模型服务；界面快照只用于恢复整理现场，导演任务记录保存在素材库的 `.directorx/workbench/tasks/` 中，不依赖浏览器任务状态。
- **带走人工标注。** “Archive”可下载包含人工整理的标签、备注、观察、选片夹和项目 brief 的 JSON 快照，并附带内容 SHA-256 校验值；不包含视频、图片、音频、缩略图、生成的文字稿或模型输出。恢复会先按文件内容指纹检查匹配并显示预览，尚未改动任何数据。任何素材缺失或改动时，需先连接或重新关联原文件。匹配成功时只合并缺失的标注、观察、选片夹和项目，不丢弃本地较新的内容，也不覆盖同名项目；重复恢复是幂等的。这是标注备份，不是迁移素材文件的方式。
- **面对大库。** 素材分页、文件夹和标签列表从 SQLite 读取，不会每次浏览都扫描源盘。视频使用分段读取预览，缩略图按需生成。离线素材仍可检索，但不能播放或作为可用项目素材启动任务。
- **默认本机访问。** 服务只绑定 `127.0.0.1`，仅提供目录内的素材和静态资源，不开放任意目录浏览。可用 `--library` 指定素材库，用 `--port`、`--host`、`--no-browser` 调整启动方式；按 Ctrl+C 停止。

按类型、文件夹、标签或索引状态筛选；也可以从项目或选片夹打开其中的素材。按 `⌘K` / `Ctrl+K` 转到搜索。底部选片栏会在翻页时保留本次选择。

## 配置说明

- [`config.toml`](../config.toml) 控制路径、索引、转录、向量、VLM/LLM、TTS、grounding、配乐、审核、渲染和编辑。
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

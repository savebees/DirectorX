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
- `--max-revisions` 限制轮数（默认 1；0 关闭）。`revision.json` 记录目标、问题和受影响 beat。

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
- **搜索有依据。** 搜索标题、标签、备注、字幕与标签文字，每条命中结果展示证据。这是文本检索，尚未接入语义向量搜索。打开素材即可播放预览或下载原文件、编辑标签与备注，并记录人工观察来纠正漏检。保存的修改与观察保存在素材库中，刷新后不会丢失。弹窗与详情抽屉可按 Escape 关闭，焦点回到打开它们的位置。
- **从素材到项目。** 可以跨页勾选素材、保存选片夹，再把它们加入带有创作 brief 和时长的项目素材箱。项目素材箱用于整理和交接；成片仍由命令行运行，项目弹窗会给出示例命令。
- **面对大库。** 素材分页、文件夹和标签列表从 SQLite 读取，不会每次浏览都扫描源盘。视频使用分段读取预览，缩略图按需生成。离线素材仍留在库中，但不能播放或作为可用项目素材。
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

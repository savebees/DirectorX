<h1 align="center"><img src="assets/directorx-logo.png" alt="DirectorX logo" width="64" height="64" valign="middle"> DirectorX</h1>

<p align="center"><strong>把原始素材，变成可以继续编辑的故事。</strong></p>

<p align="center"><a href="README.md">English</a> | 简体中文</p>

把素材和一段创作 brief 交给 DirectorX。

它会搭建故事、撰写并配好旁白、寻找匹配的画面、选择音乐，并渲染一条可审核的成片。

**把拍了一整天的内容，变成一个不用从零手动剪的故事。**

> `media/videos/` + *“讲清楚暴风雨过后，这个港口发生了什么变化。”* → 60 秒带旁白的初剪，附源片段依据、配乐、字幕和审核报告。

## 它怎么工作

```mermaid
flowchart TB
  F[🎞️ 素材 + brief] --> U[🔎 理解场景]
  U --> S[📝 写分镜]
  S --> N[🎙️ 旁白 + 字幕]
  S --> G[🎯 匹配画面]
  N --> M[🎵 选择配乐]
  G --> M
  M --> R[🎬 渲染]
  R --> Q[🛡️ 审核]
  Q -->|需要修改| S
  Q -->|可以交付| O[📦 交付]
```

- **理解** — 在一个索引中检索场景、语音和画面内容。
- **创作** — 围绕故事 beat 规划旁白，再对应到源视频中的真实片段。
- **打磨** — 调整音乐、节奏与字幕，不必重新从零剪。
- **交付** — 把分镜、选中的片段、配乐、成片和审核记录一起留下。

## 四步上手

**1. 安装：准备 Python 3.11+、FFmpeg 和 DirectorX。**

```bash
git clone https://github.com/savebees/DirectorX.git
cd DirectorX
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

**2. 配置：连接两个 OpenAI 兼容的模型服务，准备一个音乐文件夹。**

```bash
cp .env.example .env
# 在 .env 中填写 VLM_API_KEY 和 LLM_API_KEY。
set -a; source .env; set +a
```

把素材放到 `media/videos/`，在 `media/music/` 中至少放一个受支持的音频文件。

支持：`.mp3`、`.wav`、`.m4a`、`.aac`、`.flac`、`.ogg`、`.opus`、`.wma`、`.aiff`；子文件夹也可。

若要用 Whisper，安装 `requirements-asr.txt`。

**3. 准备素材：建立音乐索引，在 [`config.toml`](config.toml) 中选择字幕来源。**

将 `transcription.subtitle_path` 指向现有 SRT，或将 `provider` 设为 `embedded`、`whisper` 或 `none`。

```bash
.venv/bin/python -m directorx.cli.music_index
.venv/bin/python -m directorx.cli.check --video media/videos/example.mp4
```

**4. 做成片：把下面的 brief 和素材路径换成你的。**

```bash
.venv/bin/python -m directorx.cli.run \
  --video media/videos/example.mp4 \
  --brief "讲清楚暴风雨过后，这个港口发生了什么变化。" \
  --target-duration 60
```

成片和辅助文件保存在 `artifacts/<project>/`。

新的成片使用新的 `--project-id`。若某阶段中断，用同一项目 ID 加 `--resume` 续跑。

首次运行可能下载 CLIP、sentence-transformers 和 CLAP。

## 初剪之后，还能做什么

| 你想要 | DirectorX 给你 |
| --- | --- |
| **找到对的那一镜** | 跨素材检索场景；每个 beat 都关联到精确的源区间。 |
| **管好大素材库** | 复制、移动或原地引用素材；用标签、备注、附属文件、CSV 与选片清单整理。 |
| **挑出合适的音乐** | 比较配乐候选与匹配分；可以指定曲目，并查看评分依据。 |
| **让字幕好读** | 按句拆字幕，随横竖屏调整字号边距，样式可配置。 |
| **修订但保留已完成部分** | 审核反馈分别修画面、旁白或节奏；同轮多类问题一起处理。 |
| **交付前心里有底** | 检查成片与项目依赖，生成可浏览的交付报告。 |

完整的素材管理、配乐与字幕控制、审核修订、配置项和输出说明见 [中文使用指南](docs/guide.zh-CN.md) 或 [English user guide](docs/guide.md)。

## 不只给一个看不透的结果

- **每个 beat 都有依据** — 旁白文案、画面意图和可追溯的源片段。
- **每个选择都看得见** — 配乐排名、旁白时长和审核问题都保存为 JSON。
- **中断可以续，修改有记录** — 检查点恢复已完成阶段；修订保留上一版成片。

各专业 Agent 在 [LangGraph 工作流](docs/langgraph-workflow.mmd)中协作：导演、素材分析、编剧、旁白、画面定位、声音、渲染和审核。

## 开发与参与

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m ruff format --check .
.venv/bin/python -m ruff check .
.venv/bin/python -m pytest -q
```

项目直接从仓库根目录运行。测试用 fake 替代模型服务和媒体引擎；不需要 API 密钥或真实视频。欢迎在 [savebees/DirectorX](https://github.com/savebees/DirectorX/issues) 提 issue 或贡献代码。

## 致谢与许可证

镜头检测使用 [PySceneDetect](https://www.scenedetect.com/)，音乐向量使用 [LAION larger_clap_music](https://huggingface.co/laion/larger_clap_music)。素材索引设计参考 [Google Cloud Video Intelligence](https://cloud.google.com/video-intelligence) 与 [Azure AI Video Indexer](https://learn.microsoft.com/azure/azure-video-indexer/)。

[Apache License 2.0](LICENSE) · [配置](config.toml) · [English README](README.md)

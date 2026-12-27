<h1 align="center"><img src="assets/directorx-logo.png" alt="DirectorX logo" width="64" height="64" valign="middle"> DirectorX</h1>

<p align="center"><em>一个由导演 Agent 主导的视频剪辑多智能体系统。</em></p>

<p align="center"><a href="README.md"><ins>English</ins></a> | 简体中文</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="https://langchain-ai.github.io/langgraph/"><img src="https://img.shields.io/badge/LangGraph-workflow-1C3C3C?style=flat-square&logo=python&logoColor=white" alt="LangGraph workflow"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2ea44f?style=flat-square" alt="Apache 2.0 license"></a>
</p>

DirectorX 会把本地素材和一段创作 brief 做成带旁白、可修改的成片。智能体会理解素材、组织结构、为每个 beat 找准源片段、选配乐、渲染并检查成片。

## ⭐ 亮点

- **Brief → 分镜 → 成片** — 可复现的工作流，而不是一次性的提示词。
- **有证据的素材检索** — 镜头、场景、描述、字幕、转写和内容指纹。
- **多方式素材管理** — 文件夹规则、附属文件、CSV、备注、字幕、标签和选片。
- **可调整声音与画面** — 配乐候选、有内容的审核上下文，以及针对性的修订。
- **可交付的结果** — 可读产物、交付检查和项目速览报告。

## 核心能力

DirectorX 帮你把原始素材整理成一条可以分享的故事。从一个创作方向出发，它会梳理叙事、找出真正重要的画面、生成旁白、选择合适的音乐，并将这些内容组合成一条可以审核和继续优化的成片。

**从素材中找到故事。** 不用先面对一条需要手动翻找的时间线。DirectorX 会理解视频中的画面和语音内容，找出值得保留的场景，并帮助故事形成清晰的起承转合。

**写出有目的的脚本。** 将你的创作方向整理成节奏清楚的 storyboard，为每个 beat 配上有意义的旁白，让观众顺着故事自然看下去。

**让每句话都有对应的画面。** 每个 beat 都会匹配能够支撑其含义的源视频时刻。自己的素材也能随时检索，让成片看起来是经过设计的表达，而不是把方便找到的片段简单拼在一起。

**用声音完成一条可以继续优化的成片。** 合适的配乐、平衡的人声与音乐，再加上最后的成片检查，让第一版有完整的观看体验。需要改画面、旁白或节奏时，不必从头再来。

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

- 把源视频放入 `media/videos/`，或使用[素材库](docs/guide.zh-CN.md#面向专业剪辑师的素材库)管理。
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

## 继续了解工作流

快速开始会带你做出第一条成片。[使用指南](docs/guide.zh-CN.md)进一步说明各环节：

- [配乐](docs/guide.zh-CN.md#配乐) — 比较候选、用 `--music-track` 手动选曲，了解索引何时需要更新。
- [字幕](docs/guide.zh-CN.md#字幕) — 按句拆分、逐词时间、横竖屏字号边距和样式设置。
- [审核与修订](docs/guide.zh-CN.md#审核与修订) — 确定性检查、给 VLM 的上下文，以及同轮处理多类问题。
- [输出文件](docs/guide.zh-CN.md#输出文件) — `artifacts/<project>/` 下保留了什么。
- [交付检查](docs/guide.zh-CN.md#交付检查) — 用 `--project` 核对成片，生成可读的交付报告。
- [素材库](docs/guide.zh-CN.md#面向专业剪辑师的素材库) — 托管入库、原地引用、文件夹规则、附属文件、CSV、备注、标注和选片。- [素材工作台](docs/guide.zh-CN.md#素材工作台) — 在本地浏览器中浏览、建立索引、补充观察并收集素材到项目。

```bash
.venv/bin/python -m directorx.cli.workbench --config config.toml
```

## 配置说明

服务配置、模型选择、音频格式、字幕样式和本地模型缓存详见[配置说明](docs/guide.zh-CN.md#配置说明)，所有设置集中在 [`config.toml`](config.toml) 中。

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
directorx/workbench/      本地浏览器工作台与 HTTP API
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

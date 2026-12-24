# Universal Dictation（LearnHarness 语音听写插件）

[English](README.md) · [Русский](README.ru.md) · **中文** · [Español](README.es.md)

LearnHarness 的本地听写插件。在 Apple Silicon 上运行 MLX 模型（GigaAM、Whisper MLX），在其他平台运行 GGUF 模型（whisper.cpp），模型格式由目录内容自动识别，不依赖配置开关。音频不会离开本机。

## 功能

支持两类模型，无需事先知道手里是哪一类：

- **MLX** — GigaAM、Whisper MLX，需要 Apple Silicon。
- **GGUF** — `.bin` 或 `.gguf` 格式的 whisper.cpp 模型，只要安装了相应绑定即可跨平台使用。

格式通过检查文件判断，而不是读取配置标志。指向包含 `config.json` 和 `weights.safetensors`（或 `model.safetensors`）的目录即以 MLX 加载；指向 `.bin` 或 `.gguf` 文件即以 whisper.cpp 加载。

默认开启语言自动识别；识别不准时可手动指定语言，支持 40 多种语言。

## 安装

**GitHub Releases** 中提供预构建的 `dist/`：下载最新版本的 `universal-dictation-dist.zip`，解压为 `universal-dictation/dist/`：

```bash
# 直接使用 release 资源（无需 Node/npm）
unzip universal-dictation-dist.zip -d "<插件目录>/universal-dictation/dist"
```

或从源码构建（需要 Node 20+、Python 3.13+）：

```bash
git clone https://github.com/FGJ666/universal-dictation-plugin.git
cd universal-dictation-plugin
npm install
npm run build
cp -r dist "<插件目录>/universal-dictation/dist"
```

也可以使用安装脚本：

```bash
node universal-dictation-plugin/scripts/install-plugin-local.mjs "<插件目录>"
```

重启 LearnHarness（Cmd+Q 后重新打开），进入 Settings → Community plugins，启用 Universal Dictation。

## 模型

### MLX（GigaAM、Whisper MLX）

将模型路径指向包含 `config.json`、`tokenizer.model` 和 `weights.safetensors`（或 `model.safetensors`）的目录，例如：

```
~/.lmstudio/models/aystream/GigaAM-v4-e2e-rnnt-mlx
```

需要来自 GitHub 的 `gigaam-mlx`（PyPI 上没有）和 `mlx-whisper`。

### GGUF（whisper.cpp）

指向 `.bin` 或 `.gguf` 文件，或包含该文件的目录，例如：

```
~/.lmstudio/models/OllmOne/whisper-medium-GGUF/
```

需要 `pywhispercpp` 或 whisper.cpp 的 Python 绑定；缺少绑定时，GGUF 加载会给出明确错误。

**内置模型下载：** 在 Settings → Model 下拉列表中，远程 GGUF 模型（tiny、small、medium、large-v3）显示为 “not installed”。选择后会提示从官方 `ggml-org/whisper.cpp` 仓库下载，文件保存在插件数据目录并立即可用。

## 设置

| 设置 | 作用 | 默认 |
|---|---|---|
| Replace built-in dictation | 使用 LearnHarness 自带的 Dictate 按钮而不是 Deepgram | 开 |
| Model | 下拉列表列出所有检测到的模型（本地 MLX + 远程 GGUF）；选择 “Custom…” 可手动输入路径 | — |
| Language | Auto，或指定语言代码，如 `ru`、`en` | Auto |
| Future context | 新词出现的频率：160、320 或 640 毫秒 | 320 毫秒 |
| Precision | float16 更省内存，float32 略准 | float16 |
| Preload | LearnHarness 启动时预加载模型 | 开 |
| Unload after | 空闲多少分钟后释放模型；0 表示常驻 | 30 |

默认 320 毫秒与 float16，是笔记本上速度与准确度的最佳平衡。内存充足且追求最高准确度时，可改为 640 毫秒与 float32。

## 原生听写集成

LearnHarness 0.9.3 的原生听写新增了引擎选择器，其中包含 **Custom transcription server**：它向 `{customBaseUrl}/audio/transcriptions` 发送 OpenAI 风格的 multipart 音频请求，并期望返回 `{"text":"..."}`。本插件在回环地址上提供的正是这样一个端点，因此 LearnHarness 原生的麦克风按钮可以用本插件的模型（GigaAM、Whisper MLX、whisper.cpp GGUF）进行转写。桥接只监听 127.0.0.1——音频不会离开本机。该自定义引擎无需 API 密钥，宿主超时为 300 秒。

### 设置步骤

1. 将 LearnHarness 升级到 0.9.3 或更高版本。
2. 安装并启用本插件（见[安装](#安装)）。
3. 在 LearnHarness 中打开 Settings → Dictation，将引擎设为 **Custom transcription server**。
4. 将服务器 URL 设为 `http://127.0.0.1:8770/v1`——必须与插件的桥接端口一致（默认 8770）。
5. model 字段留空，或参见下文[model 字段](#model-字段)。

桥接默认开启（`bridgeEnabled: true`）。插件设置中有 **Native dictation bridge (Custom transcription server)** 和 **Native dictation bridge port** 两项。

插件随资产一起提供锁定的 Python 环境（`uv.lock`），因此即使首次运行，worker 也能在几秒内启动，且 gigaam-mlx/whisper 依赖已固定、可复现。

### 更改端口或关闭桥接

- **更改端口：** 在插件设置中修改 **Native dictation bridge port**，然后把 LearnHarness Settings → Dictation → Custom transcription server 里的服务器 URL 改为 `http://127.0.0.1:<新端口>/v1`。
- **关闭桥接：** 在插件设置中关闭 **Native dictation bridge (Custom transcription server)**。插件自带的听写面板仍可正常使用。

### model 字段

Custom transcription server 设置中的 model 字段决定每个请求使用哪个模型：

- **留空，或与当前插件所选模型一致** → 桥接使用插件中配置的模型。
- **插件已知的任意模型名称**——从 `~/.lmstudio/models` 扫描到的模型，加上插件已下载的模型——按确切模型名不区分大小写匹配（而非子串）→ 桥接会热切换到该模型来处理请求，且不会更改插件设置。切换后的第一个请求会多花 3–6 秒加载模型。
- **同时匹配多个已知模型的名称** → 桥接返回 HTTP 400（名称有歧义），而不是猜测；请给出该模型的完整路径。
- **未知名称** → 桥接返回 HTTP 400 及明确的错误信息。

随时可以通过 `GET http://127.0.0.1:8770/health` 查看引擎状态，它会返回当前引擎和模型。

### 批量而非流式

原生引擎是批处理的：文字在停止录音后到达，没有实时部分结果。插件自带的听写面板仍提供流式部分转写——如需边说边看文字，请保留该面板。

### 为什么不直接用 LM Studio

LM Studio 没有 `/audio/transcriptions` 端点，也无法加载 `gigaam_mlx` 等非对话架构，因此指向 LM Studio 的 URL 无法工作。本桥接是使用原生麦克风按钮运行同一模型的支持路径。

### 故障排除

- **`EADDRINUSE`** —— 端口已被其他进程占用。在插件设置中更改 **Native dictation bridge port**（并同步更新 LearnHarness 中的服务器 URL）。
- **"Custom transcription failed (NNN)"** —— 状态码说明具体原因：
  - **400** —— 模型名称未知或有歧义（见[model 字段](#model-字段)），或音频有误。
  - **403** —— 外部 Host 头；桥接只服务指向 `127.0.0.1`/`localhost` 的请求。
  - **413** —— 音频超过 10 分钟上限；请录更短的片段。
  - **502** —— 引擎故障；查看 `GET /health` 的引擎状态。
  - **503** —— 听写面板会话正在进行中：桥接与流式面板共用一个模型进程。请结束或取消该会话，然后重试。
  - **504** —— 转写超出 280 秒预算；引擎可能仍会完成，直接重试即可。

## 使用

启用插件，在 Settings → Model 选择模型，按下 Dictate。说话时文字会出现在当前输入框，无需学习额外界面。

### 管理模型

- **安装远程 GGUF 模型：** 在 Settings → Model 中选择标记为 “not installed” 的模型（tiny、small、medium、large-v3），确认后插件会从 `ggml-org/whisper.cpp` 下载并保存到数据目录。
- **删除已下载模型：** 在 Installation 卡片中，当加载的是插件管理的模型时，“Restart engine” 旁会出现 **Delete model** 按钮，点击并确认即可删除文件。
- **自定义模型：** 在 Model 下拉中选择 “Custom…”，输入任意本地路径或指向 `.bin`、`.gguf`、MLX 模型目录的直接 URL。
- **动态校验：** 插件在启动和按下 Dictate 时校验模型完整性。若配置路径中没有有效模型（MLX 缺少 `config.json` 或权重，GGUF 缺少 `.bin`/`.gguf`），Installation 卡片会显示 “Model not found at configured path” 及实际路径。

## 环境要求

- Python 3.13 或更高
- `uv`（用于运行 Python worker）
- Node 20 或更高
- MLX：`gigaam-mlx`、`mlx-whisper`
- GGUF：`pywhispercpp` 或 whisper.cpp 绑定
- `numpy`

## 许可证

GNU Affero General Public License v3.0 或更高版本 — 见 [LICENSE](LICENSE)。

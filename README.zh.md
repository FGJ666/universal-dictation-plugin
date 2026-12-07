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

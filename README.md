# 漫译 Manyi · 本地日漫翻译

把日文漫画图片丢进去，自动 **识别气泡里的日文 → 翻译 → 擦掉原文 → 竖排嵌回中文**。
电脑浏览器、手机浏览器都能用；识别和排字全部在你自己的电脑上完成，翻译默认也用本地大模型，不花一分钱 API 费用。

> 本项目仅供学习和研究使用。请只翻译你有权使用的图片（自己的作品、已获授权的作品、个人学习用途），**不要传播他人作品的译图**。

![翻译前后对比](docs/before_after_page2.jpg)

<table><tr>
<td><img src="docs/pc.jpg" alt="电脑端" width="560"></td>
<td><img src="docs/phone.jpg" alt="手机端" width="220"></td>
</tr></table>

*演示漫画《屋台ねこじた》是为本项目专门制作的原创 AI 图，可随意用来测试。*

## 能做什么

- **竖排中文**：瘦长气泡按漫画习惯从右往左竖排，标点用竖排字形，“！？”并排放进一格；宽气泡自动横排。
- **字号尽量大**：擦字后在整个白色气泡里找排字空间，而不是挤在原文字的位置。
- **固定译名**：`タマ=小玉` 这样写一行，人名、店名全书统一。
- **电脑 + 手机**：电脑打开网页拖图即可；手机和电脑连同一个 Wi‑Fi，扫一下电脑页面上的二维码就能用（选相册里的截图也行）。
- **浏览器扩展**（Chrome / Edge）：看网页漫画时，在原图位置盖上中文译图，随时切回原图。
- **缓存**：同一页第二次打开是秒出。
- **翻译模型随你换**：Ollama、llama.cpp、LM Studio、vLLM，或任意兼容 OpenAI 接口的服务。

实测（RTX 5080 笔记本 + Qwen3.6‑35B‑A3B）：一页 5–6 个气泡约 3–9 秒，识别部分只用 CPU。

## 快速开始

需要：Python 3.10+，以及一个本地翻译模型（见下一节，推荐 [Ollama](https://ollama.com)）。

```bash
git clone https://github.com/lgs292519-lgtm/manyi.git
cd manyi
```

- **Windows**：双击 `start.bat`
- **macOS / Linux**：`./start.sh`

第一次运行会自动创建 Python 环境，并从官方地址下载识别模型和字体（约 420 MB，国内网络可先运行 `python download_models.py --mirror`）。之后浏览器会打开 `http://127.0.0.1:17863`。

### 翻译模型

**方式一：Ollama（最省事）**

```bash
ollama pull qwen3:8b       # 显存 8 GB 左右；显存小用 qwen3:4b
```

默认配置就是它，不用改。（作者实测用的是方式二 llama.cpp；Ollama 走的是同一套 OpenAI 兼容接口，如遇问题欢迎提 Issue。）

**方式二：llama.cpp / LM Studio / vLLM**

启动服务后，把 `config.json`（第一次运行自动生成）里的 `llm` 改成你的地址和模型名，例如：

```json
"llm": {
  "base_url": "http://127.0.0.1:8080/v1",
  "model": "qwen3.6-35b-a3b",
  "api_key": "",
  "extra_body": {"chat_template_kwargs": {"enable_thinking": false}}
}
```

`extra_body` 里的内容会原样加进请求，Qwen3 系列建议关闭思考模式，速度快很多。

**方式三：云端 API**（可选）
填上服务商的 `base_url`、`model`、`api_key` 即可。注意：这样做时**识别出来的文字**会发给该服务商（图片不会）。

## 在手机上用

```bash
start.bat --lan        # macOS / Linux: ./start.sh --lan
```

电脑页面上会出现二维码。手机连同一个 Wi‑Fi，用相机扫码就自动配对；之后点“选择漫画图片”，从相册选截图或下载的漫画页即可。手机浏览器里“添加到主屏幕”，用起来就像一个 App。

- 只接受本机和局域网地址的访问，公网地址一律拒绝。
- 配对码只会显示在电脑本机打开的页面上；局域网里的其他设备不扫码就用不了。
- Windows 第一次开 `--lan` 时防火墙会弹窗，允许“专用网络”即可。

## 浏览器扩展（电脑）

1. Chrome / Edge 打开 `chrome://extensions`，开启“开发者模式”，点“加载已解压的扩展程序”，选择本项目的 `extension` 文件夹。
2. 打开 `http://127.0.0.1:17863`，点击工具栏上的“漫译”图标（或按 `Alt+Shift+M`）自动配对。
3. 打开漫画网页，在扩展里点“启用此网站”，按提示授权图片来源。之后滚动到哪，就翻到哪。

扩展只把图片发给你本机的漫译服务，不会把配对码或网站 Cookie 发给图片服务器。

## 配置 `config.json`

| 字段 | 说明 |
| --- | --- |
| `port` | 端口，默认 17863（扩展固定连这个端口） |
| `lan` | 是否允许局域网访问，也可以用 `--lan` 临时打开 |
| `target_language` | `zh`（简体）、`zh-Hant`（繁体）、`en`（英文，自动横排） |
| `layout` | `auto` / `vertical` / `horizontal` |
| `glossary` | 固定译名，例如 `{"タマ": "小玉"}`；网页里填的会和这里合并 |
| `llm` | 翻译接口，见上文 |
| `token` | 配对码，自动生成；**不要分享或提交** |

环境变量：`MANYI_FONT` 指定字体文件；`MANYI_FONT_WEIGHT` 调整可变字体粗细（默认 650）。

## 工作原理

```
图片 ─► 文字检测 (Comic Text Detector, ONNX/CPU)
     ─► 日文识别 (Baberu OCR, ONNX/CPU)
     ─► 整页对白一起翻译 (OpenAI 兼容接口，带上下文和固定译名)
     ─► 按笔画掩膜擦字；画面上的字用修补算法补背景
     ─► 在气泡内部找最大安全区域，竖排/横排嵌字
```

代码结构：`server.py` 网页服务和接口，`vision.py` 检测/识别/擦字/排字，`translator.py` 翻译，`web/` 网页，`extension/` 浏览器扩展。

## 已知限制

- 手写字、花体拟声词、半透明气泡可能识别不到或识别错；画面上的大号拟声词有时会保留日文。
- 在复杂画面上擦字，偶尔会留下一块浅色底。
- 机器翻译可能弄错人称和语气，重要内容请人工校对。
- 浏览器扩展没有在 Firefox 上实测。

## 开发

```bash
pip install -r requirements-dev.txt
python -m pytest -q tests                 # 服务接口测试（假模型）
node extension/tests/background.test.cjs  # 扩展后台逻辑测试
```

## 许可与致谢

本项目代码以 **GPL‑3.0** 发布，见 [LICENSE](LICENSE)。模型和字体不包含在仓库里，由 `download_models.py` 从各自的官方地址下载，各自遵循原许可，详见 [THIRD_PARTY.md](THIRD_PARTY.md)：

- [comic-text-detector](https://github.com/dmMaze/comic-text-detector)（GPL‑3.0），ONNX 权重来自 [manga-image-translator](https://github.com/zyddnys/manga-image-translator) 的发布页
- [Baberu OCR](https://huggingface.co/genshiai-daichi/baberu-ocr)（Apache‑2.0）
- [Noto Sans SC](https://fonts.google.com/noto/specimen/Noto+Sans+SC)（SIL OFL 1.1）

### 免责声明

本项目是用于学习和研究图像识别、机器翻译与排版技术的开源工具，不提供、不存储、不分发任何漫画内容。使用者应遵守所在地法律和作品的版权要求，只处理自己有权使用的图片，不得把译图用于传播或商业用途。因使用者行为引起的任何纠纷，与本项目作者无关。

# 第三方组件

仓库里**不包含**任何模型权重或字体文件。`download_models.py` 从下列官方地址下载，并校验 SHA‑256。每个文件遵循它自己的许可。

| 组件 | 用途 | 来源 | 许可 |
| --- | --- | --- | --- |
| comic-text-detector（dmMaze） | 漫画文字块检测、文字掩膜 | [仓库](https://github.com/dmMaze/comic-text-detector)；ONNX 文件来自 [manga-image-translator beta-0.3 发布页](https://github.com/zyddnys/manga-image-translator/releases/tag/beta-0.3) | GPL‑3.0 |
| Baberu OCR（genshiai-daichi） | 日文漫画文字识别（ONNX，CPU） | [Hugging Face](https://huggingface.co/genshiai-daichi/baberu-ocr)，固定版本 `fdf292a15dae9f5af37dd76bb408679dc4bcdfe4`；运行时调用其官方 `onnx_infer.py` | Apache‑2.0 |
| Noto Sans SC | 中文排字字体 | [google/fonts](https://github.com/google/fonts/tree/main/ofl/notosanssc) | SIL Open Font License 1.1 |
| Manga OCR（kha-white，可选） | 备用识别引擎，需自行安装 torch/transformers 并下载 | [Hugging Face](https://huggingface.co/kha-white/manga-ocr-base) | Apache‑2.0 |

`vision.py` 中的检测适配代码是按 comic-text-detector 公开的输入输出约定独立编写的，没有复制上游实现。因为检测模型是 GPL‑3.0，本项目整体也采用 GPL‑3.0。

Python 依赖（FastAPI、Uvicorn、OpenCV、ONNX Runtime、NumPy、Pillow、Requests、qrcode）按各自的许可使用，安装时随包附带许可文件。

## 演示图片

`demo/` 和 `docs/` 中的漫画是为本项目专门用 AI 生成并手工嵌字的原创内容（故事《屋台ねこじた》），不来自任何已出版作品，可以自由用于测试和演示。

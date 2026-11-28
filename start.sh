#!/usr/bin/env bash
# 漫译一键启动（macOS / Linux）。手机也要用：./start.sh --lan
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "[漫译] 第一次运行，正在创建 Python 环境..."
  python3 -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt
fi
if [ ! -f models/baberu-ocr/onnx_infer.py ] || [ ! -f models/fonts/NotoSansSC.ttf ]; then
  .venv/bin/python download_models.py
fi
exec .venv/bin/python server.py "$@"

@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem 漫译一键启动：第一次会自动建环境、下载模型（约 420 MB）
rem 手机也要用：start.bat --lan
if not exist ".venv\Scripts\python.exe" (
  echo [漫译] 第一次运行，正在创建 Python 环境...
  py -3 -m venv .venv 2>nul || python -m venv .venv
  if not exist ".venv\Scripts\python.exe" (
    echo 没找到 Python。请先安装 Python 3.10 或更新版本：https://www.python.org/downloads/
    pause
    exit /b 1
  )
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || (pause & exit /b 1)
)
if not exist "models\baberu-ocr\onnx_infer.py" (
  ".venv\Scripts\python.exe" download_models.py || (pause & exit /b 1)
)
if not exist "models\fonts\NotoSansSC.ttf" (
  ".venv\Scripts\python.exe" download_models.py || (pause & exit /b 1)
)
".venv\Scripts\python.exe" server.py %*
pause

"""Download the model files and font from their official sources into ./models.

Nothing here is redistributed by this project; each file keeps its own license:
  - comictextdetector.pt.onnx   dmMaze/comic-text-detector, GPL-3.0
                                (ONNX export published in zyddnys/manga-image-translator releases)
  - baberu-ocr                  genshiai-daichi/baberu-ocr, Apache-2.0
  - Noto Sans SC                Google Fonts, SIL Open Font License 1.1

    python download_models.py            # try official hosts, fall back to mirrors
    python download_models.py --mirror   # prefer mirrors (useful in mainland China)
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import requests

for _stream in (sys.stdout, sys.stderr):
    try:  # Chinese-locale Windows consoles default to GBK and choke on ✓ / ↓
        _stream.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / 'models'
BABERU_REV = 'fdf292a15dae9f5af37dd76bb408679dc4bcdfe4'
HF = ['https://huggingface.co', 'https://hf-mirror.com']
GH_PROXY = ['', 'https://ghfast.top/']

FILES = [
    # (relative target, [urls], sha256 or None)
    ('comictextdetector.pt.onnx',
     [p + 'https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt.onnx'
      for p in GH_PROXY],
     '1a86ace74961413cbd650002e7bb4dcec4980ffa21b2f19b86933372071d718f'),
    *[(f'baberu-ocr/{name}', [f'{h}/genshiai-daichi/baberu-ocr/resolve/{BABERU_REV}/{name}' for h in HF], sha)
      for name, sha in [
          ('onnx/vision_fp16.onnx', '4ce333804846b23f1983376efe363c164d4624ecc6bd16f99a15a859d8423117'),
          ('onnx/decoder_prefill_int8.onnx', '91de16d4e70adaadc0c76ea536f0195b79f54b52e3279aeaac8fc06b46824c60'),
          ('onnx/decoder_step_int8.onnx', 'f6164e9daee6622891d2a52394f143faa7f0ccfdfb90e8d6443193aff36d4c2d'),
          ('tokenizer/vocab.json', '681de4eb83154a397af49e2ddae4705041b12a22e16fe00860b829e889e5f47c'),
          ('tokenizer/tokenizer_config.json', 'c6c8004b1d310bd7c56455387c25cdf4da28594bbd5713aaa3fddfd5eac8f483'),
          ('onnx_infer.py', '64d42f4c94c4b2b609c996616e8c518e4c552988a14c5237eb10e6c656093e8e'),
          ('LICENSE', None),
      ]],
    ('fonts/NotoSansSC.ttf',
     [p + 'https://raw.githubusercontent.com/google/fonts/main/ofl/notosanssc/NotoSansSC%5Bwght%5D.ttf'
      for p in GH_PROXY], None),
    ('fonts/OFL.txt',
     [p + 'https://raw.githubusercontent.com/google/fonts/main/ofl/notosanssc/OFL.txt' for p in GH_PROXY], None),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def fetch(target: Path, urls: list[str], expected: str | None) -> None:
    if target.is_file() and (expected is None or sha256(target) == expected):
        print(f'  ✓ {target.relative_to(MODELS)}（已存在）')
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + '.part')
    for url in urls:
        for attempt in range(3):
            try:
                start = part.stat().st_size if part.exists() else 0
                headers = {'Range': f'bytes={start}-'} if start else {}
                with requests.get(url, headers=headers, stream=True, timeout=(15, 60)) as r:
                    if start and r.status_code != 206:
                        part.unlink(missing_ok=True)
                        start = 0
                        continue
                    r.raise_for_status()
                    total = start + int(r.headers.get('Content-Length', 0))
                    done = start
                    last = 0.0
                    with part.open('ab' if start else 'wb') as f:
                        for chunk in r.iter_content(1 << 20):
                            f.write(chunk)
                            done += len(chunk)
                            if time.monotonic() - last > 0.5:
                                pct = f'{done * 100 // total}%' if total else f'{done >> 20} MB'
                                print(f'\r  ↓ {target.relative_to(MODELS)} {pct}   ', end='', flush=True)
                                last = time.monotonic()
                print()
                if expected and sha256(part) != expected:
                    part.unlink(missing_ok=True)
                    raise RuntimeError('SHA-256 不一致')
                os.replace(part, target)
                print(f'  ✓ {target.relative_to(MODELS)}')
                return
            except Exception as exc:
                print(f'\n  ! {url.split("/")[2]} 失败：{exc}')
                time.sleep(2 * (attempt + 1))
    raise SystemExit(f'下载失败：{target.name}。可以手动下载放到 {target}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mirror', action='store_true', help='优先使用镜像')
    args = parser.parse_args()
    print(f'下载到 {MODELS}（约 420 MB）')
    for relative, urls, expected in FILES:
        fetch(MODELS / relative, list(reversed(urls)) if args.mirror else urls, expected)
    print('\n完成。接下来准备翻译模型（见 README「翻译模型」），然后运行 start.bat / start.sh。')


if __name__ == '__main__':
    sys.exit(main())

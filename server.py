"""漫译 Manyi: local manga translation service.

    python server.py            # this computer only (http://127.0.0.1:17863)
    python server.py --lan      # also reachable from phones on the same Wi-Fi

Images are processed on this computer. The translation model is whatever
OpenAI-compatible endpoint config.json points at (a local Ollama by default).
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import hmac
import io
import ipaddress
import json
import logging
import os
import secrets
import socket
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

VERSION = '1.0.0'
ROOT = Path(__file__).resolve().parent
WEB = ROOT / 'web'
CONFIG_PATH = Path(os.environ.get('MANYI_CONFIG', ROOT / 'config.json'))
PIPELINE = 'manyi-v3'
MAX_UPLOAD = 30_000_000
Image.MAX_IMAGE_PIXELS = 32_000_000
log = logging.getLogger('manyi')

DEFAULT_CONFIG = {
    'port': 17863,
    'lan': False,
    'target_language': 'zh',
    'cache_limit_mb': 2048,
    'layout': 'auto',
    'glossary': {},
    'llm': {
        'base_url': 'http://127.0.0.1:11434/v1',
        'model': 'qwen3:8b',
        'api_key': '',
        'extra_body': {},
    },
}


def load_config() -> dict:
    if CONFIG_PATH.exists():
        config = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
    else:
        config = json.loads(json.dumps(DEFAULT_CONFIG))
    changed = False
    if not config.get('token'):
        config['token'] = secrets.token_urlsafe(24)  # pairing key, never commit config.json
        changed = True
    for key, value in DEFAULT_CONFIG.items():
        if key not in config:
            config[key] = value
            changed = True
    if changed:
        CONFIG_PATH.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    return config


CONFIG = load_config()
TOKEN: str = CONFIG['token']
CACHE = Path(os.environ.get('MANYI_CACHE', ROOT / 'cache'))
CACHE.mkdir(parents=True, exist_ok=True)
CACHE_LIMIT = int(CONFIG.get('cache_limit_mb', 2048)) * 1024 ** 2

state = {'status': 'starting', 'message': '正在启动', 'jobs': 0}
pipeline_lock = threading.Lock()
engine = {'vision': None, 'translator': None}


def initialize():
    try:
        import vision as vision_module
        from vision import MangaVision
        from translator import Translator
        layout = CONFIG.get('layout', 'auto')
        vision_module.LAYOUT = 'horizontal' if CONFIG.get('target_language') == 'en' else layout
        state.update(status='loading', message='正在载入漫画识别模型')
        vision = MangaVision(ROOT / 'models')
        vision.prepare()
        translator = Translator(CONFIG, CACHE)
        state.update(status='loading', message='正在连接翻译模型 ' + translator.model_name)
        reason = translator.wait_ready(seconds=float(os.environ.get('MANYI_LLM_WAIT', '120')))
        engine.update(vision=vision, translator=translator)
        if reason:
            state.update(status='error', message=reason + '（启动 Ollama / llama.cpp 后刷新）')
            threading.Thread(target=_retry_llm, args=(translator,), daemon=True).start()
            return
        state.update(status='ready', message='就绪', ocr=vision.ocr_engine, model=translator.model_name)
    except Exception as exc:  # shown in the web page
        log.exception('Initialization failed')
        state.update(status='error', message=str(exc))


def _retry_llm(translator):
    while state['status'] == 'error':
        time.sleep(5)
        if not translator.ping():
            state.update(status='ready', message='就绪', ocr=engine['vision'].ocr_engine,
                         model=translator.model_name)


@asynccontextmanager
async def lifespan(app):
    if os.environ.get('MANYI_SKIP_INIT') != '1':
        threading.Thread(target=initialize, daemon=True).start()
    yield


app = FastAPI(title='漫译 Manyi', version=VERSION, lifespan=lifespan, docs_url=None, redoc_url=None)
app.add_middleware(CORSMiddleware,
                   allow_origin_regex=r'^(chrome-extension|moz-extension)://[a-zA-Z0-9-]+$',
                   allow_methods=['GET', 'POST'], allow_headers=['Authorization', 'Content-Type'],
                   allow_credentials=False)


def is_loopback(request: Request) -> bool:
    host = request.client.host if request.client else ''
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == 'testclient'


def is_private(request: Request) -> bool:
    host = request.client.host if request.client else ''
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host == 'testclient'
    return address.is_loopback or address.is_private or address.is_link_local


@app.middleware('http')
async def guard(request: Request, call_next):
    # LAN mode is for your own Wi-Fi; refuse public addresses even if a port is forwarded.
    if not is_private(request):
        return JSONResponse({'detail': '只接受本机或局域网访问'}, status_code=403)
    if not CONFIG.get('lan') and not is_loopback(request):
        return JSONResponse({'detail': '局域网访问未开启，用 --lan 启动'}, status_code=403)
    # DNS rebinding: on loopback only answer to loopback host names.
    host = (request.headers.get('host') or '').rsplit(':', 1)[0].strip('[]')
    if not CONFIG.get('lan') and host not in ('127.0.0.1', 'localhost', '::1', 'testserver'):
        return JSONResponse({'detail': 'bad host'}, status_code=400)
    if request.method == 'POST':
        length = request.headers.get('content-length')
        if length and (not length.isdigit() or int(length) > MAX_UPLOAD):
            return JSONResponse({'detail': '图片太大'}, status_code=413)
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > MAX_UPLOAD:
                return JSONResponse({'detail': '图片太大'}, status_code=413)
        request._body = bytes(body)
    response = await call_next(request)
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Referrer-Policy'] = 'no-referrer'
    response.headers.setdefault('Cache-Control', 'no-store')
    return response


def require_token(request: Request):
    supplied = request.headers.get('authorization', '')
    if not hmac.compare_digest(supplied.encode(), ('Bearer ' + TOKEN).encode()):
        raise HTTPException(401, '未配对：在电脑上打开漫译页面，用手机扫码或在扩展里配对')


def lan_addresses(port: int) -> list[str]:
    found = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(('10.255.255.255', 1))  # no packet is sent; picks the default route's address
            found.append(s.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.append(info[4][0])
    except OSError:
        pass
    def rank(ip: str) -> int:
        # Home Wi-Fi ranges first; proxy/VPN TUN adapters (198.18.0.0/15, CGNAT) are not reachable from a phone.
        address = ipaddress.ip_address(ip)
        if address in ipaddress.ip_network('192.168.0.0/16'):
            return 0
        if address in ipaddress.ip_network('10.0.0.0/8') or address in ipaddress.ip_network('172.16.0.0/12'):
            return 1
        return 9
    usable = []
    for ip in dict.fromkeys(found):
        try:
            address = ipaddress.ip_address(ip)
        except ValueError:
            continue
        if (address.is_private and not address.is_loopback and not address.is_link_local
                and address not in ipaddress.ip_network('198.18.0.0/15')):
            usable.append(ip)
    return [f'http://{ip}:{port}' for ip in sorted(usable, key=rank)]


PAGE_CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data: blob:; connect-src 'self'; frame-ancestors 'none'")


@app.get('/', response_class=HTMLResponse)
@app.get('/setup', response_class=HTMLResponse)
def index(request: Request):
    page = (WEB / 'index.html').read_text(encoding='utf-8')
    # Only a page opened on this computer may carry the pairing key (the browser
    # extension reads it from here). Phones get it from the QR code instead.
    cross = request.headers.get('sec-fetch-site') == 'cross-site'
    token = TOKEN if is_loopback(request) and not cross else ''
    page = page.replace('__PAIRING_TOKEN__', token)
    return HTMLResponse(page, headers={'Content-Security-Policy': PAGE_CSP, 'X-Frame-Options': 'DENY'})


@app.get('/assets/{name}')
def asset(name: str):
    allowed = {'.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml',
               '.png': 'image/png', '.webmanifest': 'application/manifest+json'}
    path = WEB / name
    suffix = path.suffix.lower()
    if '/' in name or '\\' in name or suffix not in allowed or not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, media_type=allowed[suffix], headers={'Cache-Control': 'no-cache'})


@app.get('/manifest.webmanifest')
def manifest():
    return FileResponse(WEB / 'manifest.webmanifest', media_type='application/manifest+json')


@app.get('/api/health')
def health():
    return {k: state.get(k) for k in ('status', 'message', 'ocr', 'model')} | {'version': VERSION}


@app.get('/api/pair')
def pair(request: Request):
    """QR code for phones. Only answered on this computer itself."""
    if not is_loopback(request) or request.headers.get('sec-fetch-site') == 'cross-site':
        raise HTTPException(403, '只能在电脑本机打开')
    port = int(CONFIG.get('port', 17863))
    urls = lan_addresses(port) if CONFIG.get('lan') else []
    qr = ''
    if urls:
        import qrcode
        import qrcode.image.svg
        image = qrcode.make(f'{urls[0]}/#k={TOKEN}', image_factory=qrcode.image.svg.SvgPathImage, box_size=8)
        buffer = io.BytesIO()
        image.save(buffer)
        qr = 'data:image/svg+xml;base64,' + base64.b64encode(buffer.getvalue()).decode()
    return {'lan': bool(CONFIG.get('lan')), 'urls': urls, 'qr': qr}


class TranslationRequest(BaseModel):
    image: str = Field(min_length=20, max_length=29_000_000)
    target: Literal['zh', 'zh-Hant', 'en'] | None = None
    image_format: Literal['png', 'jpeg', 'webp'] = 'png'
    glossary: dict[str, str] | None = Field(default=None, max_length=200)
    source_url: str | None = Field(default=None, max_length=16384)


def decode_image(data: str) -> Image.Image:
    if not data.startswith(tuple(f'data:image/{k};base64,' for k in ('png', 'jpeg', 'jpg', 'webp', 'gif', 'avif', 'bmp'))):
        raise ValueError('只接受 PNG / JPEG / WebP / GIF / AVIF / BMP 图片')
    raw = base64.b64decode(data.split(',', 1)[1], validate=True)
    if len(raw) > 21_000_000:
        raise ValueError('图片文件超过 21MB')
    try:
        image = Image.open(io.BytesIO(raw))
        if image.width * image.height > 32_000_000 or max(image.size) > 32000:
            raise ValueError('图片尺寸过大')
        image.load()
        return ImageOps.exif_transpose(image).convert('RGB')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError('图片无法解码') from exc


def encode(image: Image.Image, fmt: str) -> tuple[bytes, str]:
    buffer = io.BytesIO()
    if fmt == 'jpeg':
        image.save(buffer, format='JPEG', quality=90, optimize=True)
    elif fmt == 'webp':
        image.save(buffer, format='WEBP', quality=90, method=4)
    else:
        image.save(buffer, format='PNG', compress_level=3)
    return buffer.getvalue(), 'image/' + fmt


def prune_cache(keep: Path):
    entries = sorted(((p.stat().st_mtime, p.stat().st_size, p) for p in CACHE.glob('*.png') if len(p.stem) == 64))
    total = sum(size for _, size, _ in entries)
    for _, size, path in entries:
        if total <= CACHE_LIMIT:
            break
        if path != keep:
            path.unlink(missing_ok=True)
            path.with_suffix('.json').unlink(missing_ok=True)
            total -= size


def translate_image(image: Image.Image, target: str | None, fmt: str, glossary: dict | None = None) -> dict:
    vision, translator = engine['vision'], engine['translator']
    if state['status'] != 'ready' or vision is None or translator is None:
        raise RuntimeError(state['message'])
    if target and target != translator.target:
        raise RuntimeError('目标语言在 config.json 的 target_language 里设置')
    started = time.perf_counter()
    glossary = {k[:40]: v[:40] for k, v in {**translator.glossary, **(glossary or {})}.items()}
    terms = json.dumps(sorted(glossary.items()), ensure_ascii=False)
    digest = hashlib.sha256(f'{PIPELINE}:{translator.cache_key}:{terms}:{image.size}'.encode()
                            + image.tobytes()).hexdigest()
    meta_path, img_path = CACHE / (digest + '.json'), CACHE / (digest + '.png')
    with pipeline_lock:
        if meta_path.exists() and img_path.exists():
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            img_path.touch()
            result_image = Image.open(img_path)
            meta['cached'] = True
            meta['timing'] = dict(meta['timing'], cache_seconds=round(time.perf_counter() - started, 3))
        else:
            t0 = time.perf_counter()
            regions = vision.process(image)
            t1 = time.perf_counter()
            for region, text in zip(regions, translator.translate([r['source'] for r in regions], glossary)):
                region['translation'] = text
            t2 = time.perf_counter()
            result_image = vision.erase_and_render(image, regions)
            t3 = time.perf_counter()
            meta = {'id': digest, 'width': image.width, 'height': image.height,
                    'regions': [{k: v for k, v in r.items() if not k.startswith('_')} for r in regions],
                    'timing': {'vision_seconds': round(t1 - t0, 2), 'translation_seconds': round(t2 - t1, 2),
                               'render_seconds': round(t3 - t2, 2), 'total_seconds': round(t3 - t0, 2)},
                    'cached': False, 'model': translator.model_name}
            tmp = CACHE / (digest + '.tmp.png')
            result_image.save(tmp, format='PNG', compress_level=2)
            tmp.replace(img_path)
            tmp = CACHE / (digest + '.tmp.json')
            tmp.write_text(json.dumps(meta, ensure_ascii=False), encoding='utf-8')
            tmp.replace(meta_path)
            prune_cache(img_path)
    data, mime = encode(result_image, fmt)
    return dict(meta, image=f'data:{mime};base64,' + base64.b64encode(data).decode())


@app.post('/api/translate')
async def translate(payload: TranslationRequest, request: Request):
    require_token(request)
    if state['status'] != 'ready':
        raise HTTPException(503, state['message'])
    if state['jobs'] >= 6:
        raise HTTPException(429, '排队的图片太多，请稍后再试')
    try:
        image = decode_image(payload.image)
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc
    state['jobs'] += 1
    task = asyncio.create_task(asyncio.to_thread(translate_image, image, payload.target,
                                                 payload.image_format, payload.glossary))

    def done(future):
        state['jobs'] -= 1
        if not future.cancelled():
            future.exception()
    task.add_done_callback(done)

    async def stream():
        # Whitespace keep-alives stop phone browsers and proxies timing out on slow pages.
        yield '\n'
        while not task.done():
            finished, _ = await asyncio.wait({task}, timeout=10)
            if not finished:
                yield '\n'
        try:
            result = task.result()
        except Exception as exc:
            log.exception('Translation failed')
            result = {'error': str(exc)}
        yield json.dumps(result, ensure_ascii=False)
    return StreamingResponse(stream(), media_type='application/json', headers={'X-Accel-Buffering': 'no'})


def main():
    parser = argparse.ArgumentParser(description='漫译 Manyi 本地漫画翻译服务')
    parser.add_argument('--lan', action='store_true', help='允许同一 Wi-Fi 下的手机访问')
    parser.add_argument('--port', type=int, default=None)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass
    if args.lan:
        CONFIG['lan'] = True
    if args.port:
        CONFIG['port'] = args.port
    port = int(CONFIG.get('port', 17863))
    host = '0.0.0.0' if CONFIG.get('lan') else '127.0.0.1'
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    print(f'\n  漫译 Manyi {VERSION}\n  电脑打开: http://127.0.0.1:{port}')
    if CONFIG.get('lan'):
        for url in lan_addresses(port):
            print(f'  手机打开: {url}  （在电脑页面上扫码自动配对）')
    print()
    if not args.no_browser:
        import webbrowser
        threading.Timer(1.5, lambda: webbrowser.open(f'http://127.0.0.1:{port}/')).start()
    import uvicorn
    uvicorn.run(app, host=host, port=port, log_level='warning')


if __name__ == '__main__':
    main()

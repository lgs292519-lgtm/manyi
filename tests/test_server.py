"""Service tests with fake models: auth, LAN rules, input limits, caching, output formats."""
import base64
import io
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TMP = Path(tempfile.mkdtemp())
os.environ['MANYI_SKIP_INIT'] = '1'
os.environ['MANYI_CONFIG'] = str(TMP / 'config.json')
os.environ['MANYI_CACHE'] = str(TMP / 'cache')

import server  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


class FakeVision:
    ocr_engine = 'fake'
    calls = 0

    def process(self, image):
        FakeVision.calls += 1
        return [{'bbox': [1, 1, 10, 10], 'source': 'こんにちは', 'confidence': 0.9, '_mask': np.ones((9, 9), np.uint8)}]

    def erase_and_render(self, image, regions):
        return image


class FakeTranslator:
    model_name = 'fake'
    target = 'zh'
    cache_key = 'fake:zh'
    glossary = {}

    def translate(self, texts, glossary=None):
        return ['你好' for _ in texts]


@pytest.fixture()
def client():
    server.engine.update(vision=FakeVision(), translator=FakeTranslator())
    server.state.update(status='ready', message='就绪')
    server.CONFIG['lan'] = False
    return TestClient(server.app)


def png(color=(255, 255, 255), size=(32, 32)):
    buffer = io.BytesIO()
    Image.new('RGB', size, color).save(buffer, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()


def auth():
    return {'Authorization': 'Bearer ' + server.TOKEN}


def result(response):
    return json.loads(response.text.strip())


def test_config_created_with_token():
    data = json.loads((TMP / 'config.json').read_text(encoding='utf-8'))
    assert len(data['token']) >= 24 and data['llm']['base_url'].startswith('http://127.0.0.1')


def test_health_hides_secrets(client):
    body = client.get('/api/health').json()
    assert body['status'] == 'ready' and server.TOKEN not in json.dumps(body)


def test_page_carries_token_only_locally(client):
    page = client.get('/').text
    assert server.TOKEN in page
    cross = client.get('/', headers={'sec-fetch-site': 'cross-site'}).text
    assert server.TOKEN not in cross


def test_translate_requires_token(client):
    assert client.post('/api/translate', json={'image': png()}).status_code == 401
    assert client.post('/api/translate', json={'image': png()}, headers={'Authorization': 'Bearer nope'}).status_code == 401


def test_translate_and_cache(client):
    FakeVision.calls = 0
    first = result(client.post('/api/translate', json={'image': png((250, 250, 250))}, headers=auth()))
    assert first['regions'][0]['translation'] == '你好' and first['cached'] is False
    assert first['image'].startswith('data:image/png;base64,')
    second = result(client.post('/api/translate', json={'image': png((250, 250, 250)), 'image_format': 'jpeg'}, headers=auth()))
    assert second['cached'] is True and second['image'].startswith('data:image/jpeg;base64,')
    assert FakeVision.calls == 1
    assert '_mask' not in json.dumps(first)


def test_rejects_bad_input(client):
    assert client.post('/api/translate', json={'image': 'data:text/html;base64,PGgxPg=='}, headers=auth()).status_code in (400, 422)
    assert client.post('/api/translate', json={'image': 'data:image/png;base64,AAAAAAAAAAAAAAAA'}, headers=auth()).status_code == 400
    big = client.post('/api/translate', content=b'x' * 10, headers=dict(auth(), **{'content-length': str(40_000_000)}))
    assert big.status_code == 413


def test_not_ready(client):
    server.state.update(status='loading', message='载入中')
    assert client.post('/api/translate', json={'image': png()}, headers=auth()).status_code == 503


def test_bad_host_rejected_without_lan(client):
    assert client.get('/api/health', headers={'host': 'evil.example'}).status_code == 400


def test_pair_without_lan_has_no_qr(client):
    body = client.get('/api/pair').json()
    assert body == {'lan': False, 'urls': [], 'qr': ''}


def test_assets_are_whitelisted(client):
    assert client.get('/assets/app.js').status_code == 200
    assert client.get('/assets/..%5Cserver.py').status_code == 404
    assert client.get('/assets/config.json').status_code == 404


def test_parse_handles_think_and_fences():
    from translator import Translator
    content = '<think>hmm</think>```json\n{"translations":[{"id":0,"text":"你好"},{"id":1,"text":"再见"}]}\n```'
    assert Translator._parse(content, 2) == {0: '你好', 1: '再见'}
    with pytest.raises(Exception):
        Translator._parse('{"translations":[{"id":0,"text":"你好"}]}', 2)

'use strict';
const $ = (id) => document.getElementById(id);
const KEY_STORE = 'manyi.key';

// Pairing key: the page served on this computer carries it; phones receive it once via the QR hash.
let key = document.querySelector('meta[name="manga-translator-token"]').content;
if (key === '__PAIRING_TOKEN__') key = '';
function readHashKey() {
  const k = new URLSearchParams(location.hash.slice(1)).get('k');
  if (!k) return false;
  localStorage.setItem(KEY_STORE, k);
  history.replaceState(null, '', location.pathname);
  return true;
}
readHashKey();
if (!key) key = localStorage.getItem(KEY_STORE) || '';
// Scanning the QR code again while the page is already open only changes the hash.
addEventListener('hashchange', () => {
  if (readHashKey()) { key = localStorage.getItem(KEY_STORE) || ''; $('needKey').hidden = true; pump(); }
});
const local = ['127.0.0.1', 'localhost', '[::1]'].includes(location.hostname);

let ready = false;
const pages = [];
const queue = [];
let running = 0;
const PARALLEL = 1; // the server works one page at a time; more only adds waiting

// ---------- service status ----------
async function health() {
  try {
    const h = await (await fetch('/api/health', { cache: 'no-store' })).json();
    ready = h.status === 'ready';
    $('health').className = 'status ' + (ready ? 'ok' : h.status === 'error' ? 'bad' : '');
    $('health').lastElementChild.textContent = ready ? `就绪 · ${h.model || ''}` : h.message;
    if (ready) pump();
  } catch (e) {
    ready = false;
    $('health').className = 'status bad';
    $('health').lastElementChild.textContent = '连不上电脑上的漫译服务';
  }
}
setInterval(health, 3000);
health();

async function setupPair() {
  if (!local) {
    $('needKey').hidden = !!key;
    return;
  }
  try {
    const p = await (await fetch('/api/pair')).json();
    if (p.qr) {
      $('qr').src = p.qr;
      $('pairUrl').textContent = p.urls[0];
      $('pair').hidden = false;
    } else {
      $('pair').hidden = false;
      $('qr').hidden = true;
      $('pairText').innerHTML = '想在手机上用？关掉后用 <code>start --lan</code>（或 <code>python server.py --lan</code>）重新启动，这里会出现二维码。';
    }
  } catch (e) { /* not fatal */ }
}
setupPair();

// ---------- fixed names ----------
const TERMS_STORE = 'manyi.terms';
$('terms').value = localStorage.getItem(TERMS_STORE) || '';
if ($('terms').value) $('termsBox').open = true;
$('terms').addEventListener('input', () => localStorage.setItem(TERMS_STORE, $('terms').value));
function glossary() {
  const out = {};
  for (const line of $('terms').value.split(/\r?\n/)) {
    const m = line.split(/[=＝→]/);
    if (m.length >= 2 && m[0].trim() && m[1].trim()) out[m[0].trim().slice(0, 40)] = m[1].trim().slice(0, 40);
  }
  return out;
}

// ---------- adding images ----------
const drop = $('drop');
drop.addEventListener('click', () => $('file').click());
drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') $('file').click(); });
$('file').addEventListener('change', () => { addFiles($('file').files); $('file').value = ''; });
['dragenter', 'dragover'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', (e) => addFiles(e.dataTransfer.files));
document.addEventListener('dragover', (e) => e.preventDefault());
document.addEventListener('drop', (e) => { e.preventDefault(); if (e.target.closest && !e.target.closest('#drop')) addFiles(e.dataTransfer.files); });
document.addEventListener('paste', (e) => {
  const files = [...(e.clipboardData?.items || [])].filter((i) => i.type.startsWith('image/')).map((i) => i.getAsFile());
  if (files.length) addFiles(files);
});

function natural(a, b) { return a.name.localeCompare(b.name, undefined, { numeric: true }); }

function addFiles(list) {
  const files = [...list].filter((f) => f && f.type.startsWith('image/')).sort(natural);
  for (const file of files) {
    const page = makePage(file);
    pages.push(page);
    queue.push(page);
  }
  refreshBar();
  pump();
  if (files.length) pages[pages.length - files.length].el.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function makePage(file) {
  const el = $('tpl').content.firstElementChild.cloneNode(true);
  const page = { file, el, name: file.name || '粘贴的图片', original: URL.createObjectURL(file), result: null, showZh: false };
  el.querySelector('.name').textContent = page.name + ' · 排队中';
  el.querySelector('.img').src = page.original;
  el.querySelector('.badge').textContent = '原图';
  el.querySelector('.img').addEventListener('click', () => flip(page));
  el.querySelector('.t-flip').addEventListener('click', () => flip(page));
  el.querySelector('.t-save').addEventListener('click', () => save(page));
  el.querySelector('.t-text').addEventListener('click', () => { const l = el.querySelector('.lines'); l.hidden = !l.hidden; });
  el.querySelector('.t-retry').addEventListener('click', () => { el.classList.remove('err'); el.querySelector('.t-retry').hidden = true; queue.push(page); pump(); });
  ['.t-flip', '.t-text', '.t-save'].forEach((s) => (el.querySelector(s).disabled = true));
  $('pages').append(el);
  return page;
}

function refreshBar() {
  $('bar').hidden = pages.length === 0;
  const done = pages.filter((p) => p.result).length;
  $('count').textContent = `${done} / ${pages.length} 页已翻译`;
  $('hero').hidden = pages.length > 0 && innerWidth < 640;
}

// ---------- translating ----------
async function pump() {
  if (!key) { $('needKey').hidden = local; return; }
  while (ready && running < PARALLEL && queue.length) {
    const page = queue.shift();
    running++;
    translate(page).finally(() => { running--; refreshBar(); pump(); });
  }
}

// Shrink very large photos before upload (server limit 32 MP / 21 MB), keep everything else untouched.
async function prepare(file) {
  const bitmap = await createImageBitmap(file).catch(() => null);
  const tooBig = file.size > 15e6 || (bitmap && bitmap.width * bitmap.height > 30e6);
  if (!bitmap || !tooBig) return readData(file);
  const scale = Math.sqrt(24e6 / (bitmap.width * bitmap.height));
  const c = document.createElement('canvas');
  c.width = Math.round(bitmap.width * Math.min(1, scale));
  c.height = Math.round(bitmap.height * Math.min(1, scale));
  c.getContext('2d').drawImage(bitmap, 0, 0, c.width, c.height);
  return c.toDataURL('image/jpeg', 0.92);
}
function readData(blob) {
  return new Promise((res, rej) => { const r = new FileReader(); r.onload = () => res(r.result); r.onerror = rej; r.readAsDataURL(blob); });
}

async function translate(page) {
  const el = page.el;
  const name = el.querySelector('.name');
  el.classList.add('busy');
  const t0 = Date.now();
  const tick = setInterval(() => (name.textContent = `${page.name} · 识别翻译中 ${Math.round((Date.now() - t0) / 1000)}s`), 500);
  try {
    const image = await prepare(page.file);
    const r = await fetch('/api/translate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + key },
      body: JSON.stringify({ image, image_format: image.length > 4e6 ? 'jpeg' : 'png', glossary: glossary() }),
    });
    const text = await r.text();
    let data;
    try { data = JSON.parse(text.trim()); } catch (e) { throw new Error(`HTTP ${r.status}`); }
    if (r.status === 401) { localStorage.removeItem(KEY_STORE); key = ''; }
    if (!r.ok || data.error) throw new Error(data.error || data.detail || `HTTP ${r.status}`);
    page.result = data;
    page.showZh = true;
    show(page);
    const s = data.cached ? '缓存' : `${data.timing.total_seconds}s`;
    name.textContent = `${page.name} · ${data.regions.length} 处对白 · ${s}`;
    const lines = el.querySelector('.lines');
    lines.replaceChildren(...data.regions.map((g) => {
      const li = document.createElement('li');
      const ja = document.createElement('span'); ja.className = 'ja'; ja.textContent = g.source;
      li.append(ja, document.createTextNode(g.translation || ''));
      return li;
    }));
    ['.t-flip', '.t-text', '.t-save'].forEach((q) => (el.querySelector(q).disabled = false));
  } catch (e) {
    el.classList.add('err');
    name.textContent = `${page.name} · 失败：${e.message}`;
    el.querySelector('.t-retry').hidden = false;
  } finally {
    clearInterval(tick);
    el.classList.remove('busy');
  }
}

function show(page) {
  const el = page.el;
  el.querySelector('.img').src = page.showZh && page.result ? page.result.image : page.original;
  const badge = el.querySelector('.badge');
  badge.textContent = page.showZh ? '中文' : '原图';
  badge.classList.toggle('zh', page.showZh);
  el.querySelector('.t-flip').textContent = page.showZh ? '看原图' : '看中文';
}
function flip(page) { if (!page.result) return; page.showZh = !page.showZh; show(page); }

function save(page) {
  if (!page.result) return;
  const a = document.createElement('a');
  const ext = page.result.image.startsWith('data:image/jpeg') ? 'jpg' : 'png';
  a.href = page.result.image;
  a.download = page.name.replace(/\.[^.]+$/, '') + '-中文.' + ext;
  document.body.append(a); a.click(); a.remove();
}

$('flipAll').addEventListener('click', () => {
  const done = pages.filter((p) => p.result);
  const target = !done.every((p) => p.showZh);
  done.forEach((p) => { p.showZh = target; show(p); });
});
$('saveAll').addEventListener('click', async () => {
  for (const p of pages.filter((x) => x.result)) { save(p); await new Promise((r) => setTimeout(r, 350)); }
});
$('clear').addEventListener('click', () => {
  queue.length = 0;
  pages.splice(0).forEach((p) => { URL.revokeObjectURL(p.original); p.el.remove(); });
  refreshBar();
});

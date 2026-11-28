// Run with: node extension/tests/background.test.cjs
// These exercise the real broker in a VM with controlled browser/network boundaries.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { webcrypto } = require('node:crypto');
const png = 'data:image/png;base64,iVBORw0KGgo=';

function fixture(options = {}) {
  const stored = { token: 'local-test-secret', backend: 'http://127.0.0.1:17863', enabledOrigins: [] };
  const calls = [];
  const tabMessages = [];
  const grants = new Set(['https://images.example/*', 'https://reader.example/*']);
  let backendResult = { image: png, regions: [{ source: '猫', translation: '猫' }], cached: false };
  let handler;
  const chrome = {
    runtime: {
      getURL: value => `${options.firefox ? 'moz-extension' : 'chrome-extension'}://test/${value}`,
      getPlatformInfo: async () => ({ os: 'win' }),
      onMessage: { addListener: callback => { handler = callback; } },
      onInstalled: { addListener() {} },
    },
    storage: { local: {
      get: async () => ({ ...stored }),
      set: async value => Object.assign(stored, value),
    } },
    permissions: { contains: async ({ origins }) => origins.every(origin => grants.has(origin)) },
    contextMenus: { onClicked: { addListener() {} } },
    tabs: {
      onUpdated: { addListener() {} }, query: async () => [],
      get: async id => ({id,active:true,windowId:1,url:'https://reader.example/chapter/1'}),
      sendMessage: async (_id, message) => {
        tabMessages.push(message.type);
        return message.type === 'MANGA_CAPTURE_RESULT' ? options.captureApplied !== false : true;
      },
      captureVisibleTab: async () => {
        if (options.captureDenied) throw new Error('activeTab not granted');
        return png;
      },
    },
  };
  const fetch = async (url, options = {}) => {
    calls.push({ url, options });
    if (url.startsWith('http://127.0.0.1:17863/')) return new Response(JSON.stringify(backendResult), { headers: { 'Content-Type': 'application/json' } });
    return new Response(new Uint8Array([137, 80, 78, 71]), { headers: { 'Content-Type': 'image/png' } });
  };
  const context = vm.createContext({
    chrome, fetch, URL, Headers, Response, AbortController, Uint8Array, TextEncoder,
    crypto: webcrypto, btoa, setTimeout, clearTimeout, setInterval, clearInterval,
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname, '..', 'background.js'), 'utf8'), context);
  return {
    calls, stored, grants, tabMessages,
    result: value => { backendResult = value; },
    send: (message, sender = { tab: { id: 10, url: 'https://reader.example/chapter/1' }, url: 'https://reader.example/chapter/1' }) => new Promise(resolve => handler(message, sender, resolve)),
  };
}

(async () => {
  const ui = { url: 'chrome-extension://test/popup.html' };
  const app = fixture();
  const denied = await app.send({ type: 'GET_SETTINGS' });
  assert.equal(denied.ok, false);
  assert.equal(denied.error.code, 'FORBIDDEN');

  const invalid = await app.send({ type: 'SAVE_SETTINGS', backend: 'https://external.example', token: 'secret' }, ui);
  assert.equal(invalid.error.code, 'INVALID_BACKEND');
  assert.equal(app.stored.backend, 'http://127.0.0.1:17863');

  const first = await app.send({ type: 'TRANSLATE_IMAGE', imageUrl: 'https://images.example/page.png' });
  assert.equal(first.ok, true);
  assert.equal(app.calls.length, 2);
  assert.equal(app.calls[0].options.credentials, 'omit');
  assert.equal(app.calls[0].options.referrerPolicy, 'no-referrer');
  assert.equal(app.calls[0].options.headers, undefined, 'Original-image request must never get the local token');
  const api = app.calls[1];
  assert.equal(api.options.headers.get('Authorization'), 'Bearer local-test-secret');
  assert.equal(api.options.credentials, 'omit');
  assert.equal(api.options.redirect, 'error');
  assert.equal(JSON.parse(api.options.body).source_url, 'https://reader.example/chapter/1');

  const repeat = await app.send({ type: 'TRANSLATE_IMAGE', imageUrl: 'https://images.example/page.png' });
  assert.equal(repeat.data.cached, true);
  assert.equal(app.calls.length, 2, 'A repeated image must reuse the finished translation');

  const missing = await app.send({ type: 'TRANSLATE_IMAGE', imageUrl: 'https://new-cdn.example/page.png' });
  assert.equal(missing.error.code, 'IMAGE_PERMISSION_REQUIRED');
  assert.equal(missing.error.origin, 'https://new-cdn.example/*');
  assert.equal(app.calls.length, 2, 'Unapproved image domains must not be fetched');

  app.result({ error: 'The local model is still loading' });
  const streamedError = await app.send({ type: 'TRANSLATE_IMAGE', imageUrl: 'https://images.example/error.png' });
  assert.equal(streamedError.error.code, 'BACKEND_ERROR');
  assert.equal(streamedError.error.message, 'The local model is still loading');
  app.result({ image: png, regions: [] });
  const retry = await app.send({ type: 'TRANSLATE_IMAGE', imageUrl: 'https://images.example/error.png' });
  assert.equal(retry.ok, true, 'An error response must never enter the completed cache');

  const fresh = fixture();
  const [a, b] = await Promise.all([
    fresh.send({ type: 'TRANSLATE_IMAGE', imageUrl: 'https://images.example/same.png' }),
    fresh.send({ type: 'TRANSLATE_IMAGE', imageUrl: 'https://images.example/same.png' }),
  ]);
  assert.equal(a.ok && b.ok, true);
  assert.equal(fresh.calls.length, 2, 'Concurrent requests for one image must share the download and translation');
  await fresh.send({ type: 'SAVE_SETTINGS', backend: 'http://127.0.0.1:17863', token: '' }, ui);
  const unpaired = await fresh.send({ type: 'TRANSLATE_IMAGE', imageUrl: 'https://images.example/same.png' });
  assert.equal(unpaired.error.code, 'PAIRING_REQUIRED');
  const chromePort = await fixture().send({ type: 'TRANSLATE_IMAGE', imageUrl: 'https://images.example:8443/page.png' });
  assert.equal(chromePort.error.origin, 'https://images.example:8443/*');
  const firefoxPort = await fixture({ firefox: true }).send({ type: 'TRANSLATE_IMAGE', imageUrl: 'https://images.example:8443/page.png' });
  assert.equal(firefoxPort.ok, true, 'Firefox host patterns must omit unsupported port syntax');
  const capture = fixture();
  assert.equal((await capture.send({type:'CAPTURE_TAB',tabId:10},ui)).ok, true);
  assert.ok(capture.tabMessages.indexOf('MANGA_FINISH_CAPTURE') < capture.tabMessages.indexOf('MANGA_CAPTURE_RESULT'), 'Capture UI is restored before translated result is applied');
  const captureDenied = fixture({captureDenied:true});
  assert.equal((await captureDenied.send({type:'CAPTURE_TAB',tabId:10},ui)).error.code, 'CAPTURE_FAILED');
  assert.ok(captureDenied.tabMessages.includes('MANGA_FINISH_CAPTURE'), 'Permission denial must restore the hidden UI');
  assert.equal(captureDenied.calls.length, 0, 'No screenshot is submitted when browser capture is denied');
  const staleCapture = fixture({captureApplied:false});
  assert.equal((await staleCapture.send({type:'CAPTURE_TAB',tabId:10},ui)).error.code, 'STALE_CAPTURE', 'A discarded screenshot must not report translation completed');
  staleCapture.result({image:png,regions:[]});
  assert.equal((await staleCapture.send({type:'CAPTURE_TAB',tabId:10},ui)).data.regions, 0, 'No detected text is not a stale-page error');
  console.log('PASS: token isolation, loopback restriction, permission gate, cache, in-flight deduplication, streamed errors, pairing reset, browser-specific port patterns, capture restoration and stale-result handling');
})().catch(error => { console.error(error); process.exitCode = 1; });

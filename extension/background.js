/* Local-only broker: the page never receives the pairing token. */
"use strict";

const ALLOWED_BACKENDS = new Set(["http://127.0.0.1:17863", "http://localhost:17863"]);
const DEFAULT_BACKEND = "http://127.0.0.1:17863";
const MAX_IMAGE_BYTES = 18 * 1024 * 1024;
const CACHE_LIMIT = 64 * 1024 * 1024;
const completed = new Map();
const pending = new Map();
let cacheSize = 0;

function failure(message, code = "ERROR", extra = {}) {
  const error = new Error(message);
  error.code = code;
  Object.assign(error, extra);
  return error;
}

async function settings() {
  const stored = await chrome.storage.local.get(["backend", "token", "enabledOrigins"]);
  return {
    backend: ALLOWED_BACKENDS.has(stored.backend) ? stored.backend : DEFAULT_BACKEND,
    token: typeof stored.token === "string" ? stored.token : "",
    enabledOrigins: Array.isArray(stored.enabledOrigins) ? stored.enabledOrigins : [],
  };
}

function httpOrigin(url) {
  try {
    const parsed = new URL(url);
    return ["http:", "https:"].includes(parsed.protocol) ? parsed.origin : null;
  } catch { return null; }
}

function permissionPattern(url) {
  const parsed = new URL(url);
  return chrome.runtime.getURL("").startsWith("moz-extension://") ? `${parsed.protocol}//${parsed.hostname}/*` : `${parsed.origin}/*`;
}

function uiOnly(sender) {
  if (!sender.url?.startsWith(chrome.runtime.getURL("")) || sender.tab) {
    throw failure("该操作只能从扩展面板执行。", "FORBIDDEN");
  }
}

function contentOnly(sender) {
  if (!Number.isInteger(sender.tab?.id)) throw failure("找不到当前网页。", "FORBIDDEN");
}

async function ensureContent(tabId) {
  try { await chrome.tabs.sendMessage(tabId, { type: "MANGA_PING" }); }
  catch { await chrome.scripting.executeScript({ target: { tabId }, files: ["content.js"] }); }
}

async function disableOrigin(origin) {
  const config = await settings();
  await chrome.storage.local.set({ enabledOrigins: config.enabledOrigins.filter(x => x !== origin) });
  const tabs = await chrome.tabs.query({});
  await Promise.allSettled(tabs.filter(tab => httpOrigin(tab.url) === origin).map(tab => chrome.tabs.sendMessage(tab.id, { type: "MANGA_STOP" })));
  return true;
}

async function apiFetch(path, options = {}) {
  const config = await settings();
  if (path !== "/api/health" && !config.token) {
    throw failure("请先打开本机服务的 /setup 页面，点击扩展完成配对。", "PAIRING_REQUIRED");
  }
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), path === "/api/health" ? 5000 : 600000);
  // The backend starts a JSON stream immediately for lengthy first-run inference.
  // A harmless extension API call keeps MV3 alive while that stream is consumed.
  const keepAlive = path === "/api/health" ? null : setInterval(() => {
    chrome.runtime.getPlatformInfo().catch(() => {});
  }, 20000);
  try {
    const headers = new Headers(options.headers);
    if (config.token) headers.set("Authorization", `Bearer ${config.token}`);
    const response = await fetch(config.backend + path, {
      ...options, headers, signal: controller.signal, credentials: "omit", redirect: "error",
    });
    if (!response.ok) {
      let detail = "";
      try {
        const body = await response.json();
        detail = typeof body.detail === "string" ? body.detail : (body.error || body.message || "");
      } catch { /* The HTTP status remains useful for non-JSON failures. */ }
      if (response.status === 401 || response.status === 403) {
        throw failure("配对口令无效或已更新，请在 /setup 页面重新配对。", "PAIRING_REQUIRED");
      }
      throw failure(detail ? String(detail).slice(0, 400) : `本机翻译服务返回 HTTP ${response.status}。`, "BACKEND_ERROR");
    }
    const result = await response.json();
    if (result?.error) throw failure(String(result.error).slice(0, 400), "BACKEND_ERROR");
    return result;
  } catch (error) {
    if (error.code) throw error;
    if (error.name === "AbortError") throw failure("翻译服务响应超时。首次运行需要加载模型，请稍后重试。", "TIMEOUT");
    throw failure("无法连接本机翻译服务，请确认已启动，地址为 127.0.0.1:17863。", "OFFLINE");
  } finally { clearTimeout(timeout); if (keepAlive) clearInterval(keepAlive); }
}

function bytesToDataUrl(bytes, mime) {
  let binary = "";
  for (let i = 0; i < bytes.length; i += 32768) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 32768));
  }
  return `data:${mime};base64,${btoa(binary)}`;
}

function validateImageData(data) {
  if (typeof data !== "string" || !/^data:image\/(?:png|jpe?g|webp|gif|bmp|avif);base64,/i.test(data)) {
    throw failure("仅支持 PNG、JPEG、WebP、GIF、BMP 或 AVIF 图片。", "UNSUPPORTED_IMAGE");
  }
  if (data.length > MAX_IMAGE_BYTES * 1.4) throw failure("图片超过 18 MB，请使用视口截图翻译。", "IMAGE_TOO_LARGE");
  return data;
}

async function downloadImage(url) {
  if (url?.startsWith("data:")) return validateImageData(url);
  const origin = httpOrigin(url);
  if (!origin) throw failure("无法读取此图片地址，请使用视口截图翻译。", "UNSUPPORTED_IMAGE");
  const pattern = permissionPattern(url);
  if (!await chrome.permissions.contains({ origins: [pattern] })) {
    throw failure("图片来自尚未授权的域名。打开扩展，点击“授权图片来源”后重试。", "IMAGE_PERMISSION_REQUIRED", { origin: pattern });
  }
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 25000);
  try {
    // The pairing token and website cookies are never attached to image downloads.
    const response = await fetch(url, {
      credentials: "omit", referrerPolicy: "no-referrer", signal: controller.signal,
    });
    if (!response.ok) throw failure(`图片网站返回 HTTP ${response.status}，可改用视口截图。`, "IMAGE_FETCH_FAILED");
    if (Number(response.headers.get("content-length")) > MAX_IMAGE_BYTES) {
      throw failure("图片超过 18 MB，请使用视口截图翻译。", "IMAGE_TOO_LARGE");
    }
    const mime = (response.headers.get("content-type") || "image/png").split(";")[0].trim().toLowerCase();
    if (!/^image\/(png|jpe?g|webp|gif|bmp|avif)$/.test(mime)) {
      throw failure("图片来源没有返回支持的图片格式，可改用视口截图。", "UNSUPPORTED_IMAGE");
    }
    // Read incrementally so an unbounded/chunked response cannot consume unlimited memory.
    const reader = response.body.getReader();
    const chunks = [];
    let size = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > MAX_IMAGE_BYTES) {
        await reader.cancel();
        throw failure("图片超过 18 MB，请使用视口截图翻译。", "IMAGE_TOO_LARGE");
      }
      chunks.push(value);
    }
    const bytes = new Uint8Array(size);
    let offset = 0;
    for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.length; }
    return bytesToDataUrl(bytes, mime);
  } catch (error) {
    if (error.code) throw error;
    throw failure("无法下载原图（可能需要登录或网站拒绝外部读取），可改用视口截图。", "IMAGE_FETCH_FAILED");
  } finally { clearTimeout(timeout); }
}

function remember(key, result) {
  const size = result.image?.length || 0;
  if (size > CACHE_LIMIT / 2) return;
  if (completed.has(key)) { cacheSize -= completed.get(key).size; completed.delete(key); }
  while (cacheSize + size > CACHE_LIMIT && completed.size) {
    const oldest = completed.keys().next().value;
    cacheSize -= completed.get(oldest).size;
    completed.delete(oldest);
  }
  completed.set(key, { size, result });
  cacheSize += size;
}

async function translate(message, sender) {
  contentOnly(sender);
  const config = await settings();
  if (!config.token) throw failure("请先打开本机 /setup 页面配对。", "PAIRING_REQUIRED");
  const raw = message.imageData || message.imageUrl;
  if (typeof raw !== "string") throw failure("未找到图片。", "NO_IMAGE");
  const hash = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(raw));
  const fingerprint = [...new Uint8Array(hash)].map(value => value.toString(16).padStart(2, "0")).join("");
  const key = `${config.backend}|${fingerprint}`;
  if (!message.fresh && completed.has(key)) {
    const item = completed.get(key);
    completed.delete(key);
    completed.set(key, item);
    return { ...item.result, cached: true };
  }
  if (pending.has(key)) return await pending.get(key);
  const task = (async () => {
    const image = message.imageData ? validateImageData(message.imageData) : await downloadImage(message.imageUrl);
    const result = await apiFetch("/api/translate", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image, target: "zh", source_url: sender.tab.url || "" }),
    });
    if (!result || !/^data:image\/png;base64,/i.test(result.image || "")) {
      throw failure("翻译服务未返回有效译图。", "INVALID_RESPONSE");
    }
    remember(key, result);
    return result;
  })();
  pending.set(key, task);
  try { return await task; } finally { pending.delete(key); }
}

async function capture(tabId) {
  const tab = await chrome.tabs.get(tabId);
  if (!tab.active) throw failure("请先切换到需要截图的标签页。", "TAB_NOT_ACTIVE");
  await ensureContent(tabId);
  const before = await chrome.tabs.sendMessage(tabId, { type: "MANGA_PREPARE_CAPTURE" });
  let data;
  try {
    data = await chrome.tabs.captureVisibleTab(tab.windowId, { format: "png" });
  } catch {
    throw failure("浏览器未授予截图权限。请点击工具栏中的漫译扩展，再点击“翻译当前视口”。", "CAPTURE_FAILED");
  } finally {
    await chrome.tabs.sendMessage(tabId, { type: "MANGA_FINISH_CAPTURE" }).catch(() => {});
  }
  const result = await apiFetch("/api/translate", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image: data, target: "zh", source_url: tab.url || "" }),
  });
  if (!/^data:image\/png;base64,/i.test(result.image || "")) throw failure("翻译服务未返回有效译图。", "INVALID_RESPONSE");
  const applied = await chrome.tabs.sendMessage(tabId, { type: "MANGA_CAPTURE_RESULT", result, before });
  if (!applied && result.regions?.length) {
    throw failure("翻译期间网页状态已改变，译图没有覆盖。请停留在目标位置后重试。", "STALE_CAPTURE");
  }
  return { regions: result.regions?.length || 0 };
}

async function route(message, sender) {
  switch (message.type) {
    case "GET_SETTINGS": uiOnly(sender); return await settings();
    case "SAVE_SETTINGS": {
      uiOnly(sender);
      if (!ALLOWED_BACKENDS.has(message.backend)) throw failure("仅允许连接本机 17863 端口。", "INVALID_BACKEND");
      const token = String(message.token || "").trim();
      if (token.length > 512 || /[\r\n]/.test(token)) throw failure("配对口令格式不正确。", "INVALID_TOKEN");
      await chrome.storage.local.set({ backend: message.backend, token });
      completed.clear(); cacheSize = 0;
      return true;
    }
    case "HEALTH": uiOnly(sender); return await apiFetch("/api/health");
    case "START_TAB": {
      uiOnly(sender);
      const tab = await chrome.tabs.get(message.tabId);
      const origin = httpOrigin(tab.url);
      if (!origin) throw failure("请在普通 HTTP 或 HTTPS 漫画网页中使用。", "UNSUPPORTED_PAGE");
      if (!await chrome.permissions.contains({ origins: [permissionPattern(tab.url)] })) throw failure("尚未获得此网站授权。", "SITE_PERMISSION_REQUIRED");
      const config = await settings();
      if (!config.token) throw failure("请先完成本机服务配对。", "PAIRING_REQUIRED");
      await chrome.storage.local.set({ enabledOrigins: [...new Set([...config.enabledOrigins, origin])] });
      await ensureContent(tab.id);
      return await chrome.tabs.sendMessage(tab.id, { type: "MANGA_START" });
    }
    case "STOP_TAB": {
      uiOnly(sender);
      const tab = await chrome.tabs.get(message.tabId);
      return await disableOrigin(httpOrigin(tab.url));
    }
    case "TRANSLATE_IMAGE": return await translate(message, sender);
    case "CAPTURE_TAB": {
      if (sender.tab) { contentOnly(sender); return await capture(sender.tab.id); }
      uiOnly(sender); return await capture(message.tabId);
    }
    case "DISABLE_SITE": {
      contentOnly(sender);
      return await disableOrigin(httpOrigin(sender.tab.url));
    }
    default: throw failure("未知操作。", "UNKNOWN_MESSAGE");
  }
}

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  route(message, sender).then(
    data => sendResponse({ ok: true, data }),
    error => sendResponse({ ok: false, error: { message: error.message || "操作失败。", code: error.code || "ERROR", origin: error.origin } }),
  );
  return true;
});

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({ id: "manga-live-image", title: "漫译：翻译这张图片", contexts: ["image"] });
  });
});

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  if (info.menuItemId !== "manga-live-image" || !tab?.id || !info.srcUrl) return;
  try {
    const origin = httpOrigin(info.srcUrl);
    if (origin && !await chrome.permissions.contains({ origins: [permissionPattern(info.srcUrl)] })) {
      // A context menu click is a user gesture. Browsers that disallow this show guidance below.
      const granted = await chrome.permissions.request({ origins: [permissionPattern(info.srcUrl)] }).catch(() => false);
      if (!granted) {
        await ensureContent(tab.id);
        await chrome.tabs.sendMessage(tab.id, { type: "MANGA_NOTICE", text: "请点击漫译扩展，授权当前网站的图片来源后重试。" });
        return;
      }
    }
    await ensureContent(tab.id);
    await chrome.tabs.sendMessage(tab.id, { type: "MANGA_SINGLE", src: info.srcUrl });
  } catch (error) {
    try { await chrome.tabs.sendMessage(tab.id, { type: "MANGA_NOTICE", text: error.message || "无法翻译此图片。" }); } catch { /* Restricted browser pages cannot be injected. */ }
  }
});

chrome.tabs.onUpdated.addListener(async (tabId, changeInfo, tab) => {
  if (changeInfo.status !== "complete" || !httpOrigin(tab.url)) return;
  const config = await settings();
  if (!config.token || !config.enabledOrigins.includes(httpOrigin(tab.url))) return;
  if (!await chrome.permissions.contains({ origins: [permissionPattern(tab.url)] })) return;
  try {
    await ensureContent(tabId);
    await chrome.tabs.sendMessage(tabId, { type: "MANGA_START" });
  } catch { /* Browser-protected pages and tabs closed during loading are skipped. */ }
});

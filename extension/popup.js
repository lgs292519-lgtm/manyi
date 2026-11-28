"use strict";

const $ = id => document.getElementById(id);
let tab, config, pageInfo, pageState, missingOrigins = [], busy = false;

async function request(message) {
  const reply = await chrome.runtime.sendMessage(message);
  if (!reply?.ok) throw new Error(reply?.error?.message || "扩展操作失败。");
  return reply.data;
}

function notify(message) { $("notice").textContent = message || ""; }
function usable() { return !!pageInfo && !pageInfo.setup && /^https?:/.test(tab?.url || ""); }

function render() {
  const active = !!pageState?.enabled;
  $("enable").textContent = active ? "关闭此网站的翻译" : "启用此网站";
  $("enable").classList.toggle("active", active);
  $("enable").disabled = busy || !usable() || !config?.token;
  $("capture").disabled = busy || !usable() || !config?.token;
  $("toggle").disabled = busy || !active;
  $("retry").disabled = busy || !active;
  $("toggle").textContent = pageState?.visible === false ? "显示译文" : "查看原图";
  $("grant").hidden = !missingOrigins.length || !usable();
  $("grant").disabled = busy;
  if (active) {
    const parts = [`已翻译 ${pageState.done || 0} 张`];
    if (pageState.running) parts.push(`处理中 ${pageState.running}`);
    if (pageState.queued) parts.push(`等待 ${pageState.queued}`);
    if (pageState.failed) parts.push(`失败 ${pageState.failed}`);
    if (pageState.empty) parts.push(`${pageState.empty} 张未识别到日文`);
    $("site-state").textContent = parts.join(" · ");
  } else if (pageInfo?.setup) {
    $("site-state").textContent = "配对后，打开漫画网站，再点击“启用此网站”。";
  } else if (!usable()) {
    $("site-state").textContent = "请打开普通 HTTP 或 HTTPS 漫画网页，浏览器设置页和商店页不支持注入。";
  } else {
    $("site-state").textContent = "启用后，靠近视口的漫画图片会自动排队翻译。";
  }
}

async function inspectPage() {
  try {
    const result = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      args: [chrome.runtime.getURL("").startsWith("moz-extension://")],
      func: (firefox) => {
        const origins = new Set();
        function add(value) {
          try {
            const url = new URL(value, location.href);
            if (["http:", "https:"].includes(url.protocol)) origins.add(firefox ? `${url.protocol}//${url.hostname}/*` : `${url.origin}/*`);
          } catch { /* Unloaded/invalid image URLs are ignored. */ }
        }
        add(location.href);
        for (const img of document.images) {
          if ((img.naturalWidth || img.width) >= 180 && (img.naturalHeight || img.height) >= 180) add(img.currentSrc || img.src);
        }
        const setup = ["http://127.0.0.1:17863", "http://localhost:17863"].includes(location.origin) && /^(?:\/|\/setup\/?)$/.test(location.pathname);
        return {
          origins: [...origins], setup, backend: setup ? location.origin : null,
          // No page outside the exact loopback setup URL may supply a token.
          token: setup ? document.querySelector('meta[name="manga-translator-token"]')?.content || "" : "",
        };
      },
    });
    pageInfo = result[0]?.result;
  } catch { pageInfo = null; }
}

async function refresh() {
  if (!tab?.id) return;
  try { pageState = await chrome.tabs.sendMessage(tab.id, { type: "MANGA_STATE" }); }
  catch { pageState = null; }
  const candidates = [...new Set([...(pageInfo?.origins || []), ...(pageState?.requiredOrigins || [])])];
  missingOrigins = [];
  for (const origin of candidates) {
    if (!await chrome.permissions.contains({ origins: [origin] })) missingOrigins.push(origin);
  }
  render();
}

async function health() {
  $("light").className = "light";
  $("connection-title").textContent = "正在连接本机服务…";
  try {
    const result = await request({ type: "HEALTH" });
    if (["starting", "loading", "error"].includes(result.status)) {
      $("light").className = "light error";
      $("connection-title").textContent = result.status === "error" ? "本机服务已连接 · 模型未就绪" : "本机服务正在加载模型";
      $("connection-detail").textContent = String(result.message || "请等待本机模型载入后再开启翻译。").slice(0, 260);
      return;
    }
    $("light").className = "light ready";
    $("connection-title").textContent = config.token ? "本机服务已连接 · 已配对" : "本机服务已连接 · 等待配对";
    const model = result.translation_model || result.model_name || (typeof result.model === "string" ? result.model : "");
    $("connection-detail").textContent = model ? String(model).slice(0, 100) : config.backend.replace("http://", "");
  } catch (error) {
    $("light").className = "light error";
    $("connection-title").textContent = "本机服务暂不可用";
    $("connection-detail").textContent = error.message;
  }
}

async function act(operation) {
  busy = true; render();
  try { await operation(); }
  catch (error) { notify(error.message); }
  finally { busy = false; await refresh(); }
}

$("enable").addEventListener("click", () => {
  if (pageState?.enabled) {
    act(async () => { await request({ type: "STOP_TAB", tabId: tab.id }); notify("已关闭此网站的自动翻译，并移除所有译图。"); });
    return;
  }
  // Request directly in the click handler, before awaiting other work, to retain the user gesture.
  const permission = missingOrigins.length ? chrome.permissions.request({ origins: missingOrigins }) : Promise.resolve(true);
  act(async () => {
    if (!await permission) throw new Error("网站权限未授予。你仍可用“翻译当前视口”手动翻译。");
    await request({ type: "START_TAB", tabId: tab.id });
    notify("已开启。首次加载模型可能需要几分钟，译图完成后会自动覆盖原图。");
  });
});

$("grant").addEventListener("click", () => {
  const permission = chrome.permissions.request({ origins: missingOrigins });
  act(async () => {
    if (!await permission) throw new Error("图片来源权限未授予。可使用视口截图翻译。");
    if (pageState?.enabled) await chrome.tabs.sendMessage(tab.id, { type: "MANGA_RETRY" });
    notify("已授权当前网页所使用的图片来源，失败图片会重新排队。");
  });
});

$("toggle").addEventListener("click", () => act(async () => {
  await chrome.tabs.sendMessage(tab.id, { type: "MANGA_TOGGLE" });
}));

$("retry").addEventListener("click", () => act(async () => {
  await chrome.tabs.sendMessage(tab.id, { type: "MANGA_RETRY" });
  notify("已重新排队失败或未识别到日文的图片。");
}));

$("capture").addEventListener("click", () => act(async () => {
  notify("正在翻译当前视口。可关闭面板，但请保持网页位置不变。");
  const result = await request({ type: "CAPTURE_TAB", tabId: tab.id });
  notify(result.regions ? "视口翻译完成。滚动后会恢复网页。" : "当前视口未识别到可翻译的日文。");
}));

$("save").addEventListener("click", () => act(async () => {
  const update = { backend: $("backend").value, token: $("token").value.trim() };
  await request({ type: "SAVE_SETTINGS", ...update });
  config = { ...config, ...update };
  notify("配对设置已保存。");
  await health();
}));

$("setup").addEventListener("click", () => {
  const backend = ["http://127.0.0.1:17863", "http://localhost:17863"].includes($("backend").value) ? $("backend").value : "http://127.0.0.1:17863";
  chrome.tabs.create({ url: `${backend}/setup` });
});

async function init() {
  [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  config = await request({ type: "GET_SETTINGS" });
  $("backend").value = config.backend;
  $("token").value = config.token;
  $("settings").open = !config.token;
  try { $("site-name").textContent = new URL(tab?.url).hostname || "当前页面"; }
  catch { $("site-name").textContent = "当前页面"; }
  if (tab?.id) await inspectPage();
  if (pageInfo?.setup && pageInfo.token) {
    await request({ type: "SAVE_SETTINGS", backend: pageInfo.backend, token: pageInfo.token });
    config = { ...config, backend: pageInfo.backend, token: pageInfo.token };
    $("backend").value = config.backend;
    $("token").value = config.token;
    $("settings").open = false;
    notify("已从本机设置页自动配对。现在可以打开漫画网站使用。");
  }
  await refresh();
  await health();
  setInterval(() => { if (!busy) refresh().catch(() => {}); }, 1800);
}

init().catch(error => { notify(error.message); render(); });

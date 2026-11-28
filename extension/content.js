(() => {
  "use strict";
  if (globalThis.__MANYI_CONTENT__) return;
  globalThis.__MANYI_CONTENT__ = true;

  const records = new Map();
  const requiredOrigins = new Set();
  let enabled = false, automatic = false, visible = true, generation = 0, running = 0;
  let host, shadow, layer, toolbar, statusLabel, detailLabel, toggleButton;
  let intersection, mutations, resizeObserver, scanTimer, paintFrame;
  let lastError = "", screenshot, scrollRevision = 0, captureHidden = false;

  function source(img) { return img.currentSrc || img.src || ""; }
  function signature(img) { return `${source(img)}|${img.naturalWidth}x${img.naturalHeight}`; }
  function isCandidate(img) {
    return img instanceof HTMLImageElement && img.complete && img.naturalWidth >= 180 &&
      img.naturalHeight >= 180 && img.naturalWidth * img.naturalHeight >= 70000 &&
      Math.max(img.naturalWidth, img.naturalHeight) >= 300 && !!source(img);
  }

  async function request(message) {
    const reply = await chrome.runtime.sendMessage(message);
    if (!reply?.ok) {
      const error = new Error(reply?.error?.message || "扩展连接已断开，请刷新网页后重试。");
      Object.assign(error, reply?.error || {});
      throw error;
    }
    return reply.data;
  }

  function createUI() {
    if (host?.isConnected) return;
    host = document.createElement("div");
    host.id = "manga-live-extension-root";
    host.style.cssText = "all:initial!important;position:fixed!important;inset:0!important;width:0!important;height:0!important;z-index:2147483000!important;pointer-events:none!important;transform:none!important;";
    shadow = host.attachShadow({ mode: "closed" });
    shadow.innerHTML = `
      <style>
        :host { color-scheme:dark; }
        * { box-sizing:border-box; }
        .layer { pointer-events:none; }
        .translated { position:fixed; display:none; pointer-events:none; margin:0; max-width:none; max-height:none; border:0; }
        .capture { position:fixed; inset:0; width:100vw; height:100vh; object-fit:fill; pointer-events:none; }
        .toolbar { position:fixed; right:16px; bottom:16px; width:354px; max-width:calc(100vw - 32px); border:1px solid #46505c; border-radius:14px; background:#17202df5; color:#f1f5f9; padding:13px; box-shadow:0 8px 36px #0005; font:13px/1.5 system-ui,-apple-system,"Microsoft YaHei",sans-serif; pointer-events:auto; text-align:left; }
        .top { display:flex; align-items:center; gap:8px; margin-bottom:5px; }
        .dot { width:7px; height:7px; border-radius:50%; background:#91e7bd; }
        strong { font-size:14px; font-weight:650; }
        .local { margin-left:auto; color:#9aaec3; font-size:11px; }
        button { font:inherit; cursor:pointer; border:1px solid #485568; border-radius:7px; background:#253246; color:#eff6ff; padding:5px 9px; }
        button:hover { background:#374862; }
        button:focus-visible { outline:2px solid #91e7bd; outline-offset:2px; }
        button:disabled { opacity:.5; cursor:wait; }
        .close { font-size:18px; line-height:18px; padding:1px 5px; border:0; background:transparent; }
        .status { font-size:12px; color:#c7d6e5; }
        .detail { color:#f9cd8c; font-size:12px; margin-top:5px; max-height:66px; overflow:auto; white-space:normal; overflow-wrap:anywhere; }
        .detail:empty { display:none; }
        .buttons { display:flex; gap:6px; margin-top:10px; flex-wrap:wrap; }
      </style>
      <div class="layer"></div>
      <aside class="toolbar" aria-label="漫译控制条">
        <div class="top"><span class="dot"></span><strong>漫译</strong><span class="local">本机处理 · 日 → 中</span><button class="close" title="关闭当前网站的翻译" aria-label="关闭当前网站的翻译">×</button></div>
        <div class="status" role="status" aria-live="polite"></div>
        <div class="detail"></div>
        <div class="buttons"><button class="toggle">查看原图</button><button class="retry">重试失败</button><button class="capture-button" title="只翻译当前视口；滚动后会恢复网页">翻译当前视口</button></div>
      </aside>`;
    layer = shadow.querySelector(".layer");
    toolbar = shadow.querySelector(".toolbar");
    statusLabel = shadow.querySelector(".status");
    detailLabel = shadow.querySelector(".detail");
    toggleButton = shadow.querySelector(".toggle");
    toggleButton.addEventListener("click", toggle);
    shadow.querySelector(".retry").addEventListener("click", retry);
    shadow.querySelector(".close").addEventListener("click", () => {
      request({ type: "DISABLE_SITE" }).catch(() => {});
      stop();
    });
    shadow.querySelector(".capture-button").addEventListener("click", async (event) => {
      const button = event.currentTarget;
      button.disabled = true;
      notice("正在翻译当前视口，请暂时不要滚动。首次运行可能需要加载模型。");
      try { await request({ type: "CAPTURE_TAB" }); }
      catch (error) { notice(error.message); }
      finally { button.disabled = false; }
    });
    (document.documentElement || document.body).append(host);
    updateStatus();
  }

  function notice(text) { lastError = text; createUI(); updateStatus(); }

  function counts() {
    const values = [...records.values()];
    return {
      done: values.filter(x => x.status === "done").length,
      empty: values.filter(x => x.status === "empty").length,
      failed: values.filter(x => x.status === "failed").length,
      queued: values.filter(x => x.status === "queued" && x.inRange).length,
      running,
    };
  }

  function updateStatus() {
    if (!statusLabel) return;
    const count = counts();
    const parts = [];
    if (count.done) parts.push(`已翻译 ${count.done} 张`);
    if (count.running) parts.push(`处理中 ${count.running}`);
    if (count.queued) parts.push(`等待 ${count.queued}`);
    if (count.failed) parts.push(`失败 ${count.failed}`);
    if (count.empty) parts.push(`${count.empty} 张未识别到日文`);
    statusLabel.textContent = parts.join(" · ") || (automatic ? "等待漫画图片 · 滚动时自动翻译" : "就绪 · 可翻译单图或当前视口");
    detailLabel.textContent = lastError;
    toggleButton.textContent = visible ? "查看原图" : "显示译文";
  }

  function removeOverlay(record) { record.overlay?.remove(); record.overlay = null; }
  function dispose(img, record) {
    removeOverlay(record);
    intersection?.unobserve(img);
    resizeObserver?.unobserve(img);
    records.delete(img);
  }

  function register(img, force = false) {
    if (!force && !isCandidate(img)) return;
    if (!img.isConnected || !source(img)) return;
    const sig = signature(img);
    let record = records.get(img);
    if (record && record.signature === sig) {
      if (force) { record.inRange = true; record.forced = true; }
      return record;
    }
    // A virtualized reader can replace src while retaining the same visible <img>.
    // observe() does not send a new entry for an already observed element, so keep its range state.
    const inRange = force || !!record?.inRange;
    const forced = force || !!record?.forced;
    if (record) removeOverlay(record);
    record = { img, signature: sig, url: source(img), status: "queued", inRange, forced, overlay: null, result: null };
    records.set(img, record);
    intersection?.observe(img);
    resizeObserver?.observe(img);
    return record;
  }

  function scan() {
    scanTimer = null;
    if (!enabled) return;
    for (const [img, record] of records) {
      if (!img.isConnected) dispose(img, record);
      else if (signature(img) !== record.signature) {
        if (automatic || record.forced) register(img, record.forced);
        else dispose(img, record);
      }
    }
    if (automatic) document.querySelectorAll("img").forEach(img => register(img));
    schedulePaint();
    pump();
  }

  function scheduleScan() { if (!scanTimer) scanTimer = setTimeout(scan, 160); }
  function onLoad(event) { if (enabled && event.target instanceof HTMLImageElement) scheduleScan(); }

  function distance(record) {
    const rect = record.img.getBoundingClientRect();
    if (rect.bottom > 0 && rect.top < innerHeight && rect.right > 0 && rect.left < innerWidth) return 0;
    return Math.min(Math.abs(rect.top), Math.abs(rect.bottom - innerHeight)) + 100;
  }

  async function blobData(url) {
    const response = await fetch(url, { credentials: "omit" });
    const blob = await response.blob();
    if (blob.size > 18 * 1024 * 1024) throw new Error("图片超过 18 MB，请使用视口截图。");
    return await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(new Error("无法读取这张图片，请使用视口截图。"));
      reader.readAsDataURL(blob);
    });
  }

  function pump() {
    if (!enabled || running >= 1) { updateStatus(); return; }
    const next = [...records.values()].filter(x => x.status === "queued" && x.inRange && x.img.isConnected).sort((a, b) => distance(a) - distance(b))[0];
    if (!next) { updateStatus(); return; }
    translateRecord(next);
  }

  async function translateRecord(record) {
    record.status = "running";
    running++;
    const session = generation;
    updateStatus();
    try {
      const message = { type: "TRANSLATE_IMAGE", imageUrl: record.url, fresh: !!record.fresh };
      if (record.url.startsWith("blob:")) message.imageData = await blobData(record.url);
      const result = await request(message);
      if (!enabled || session !== generation || records.get(record.img) !== record || signature(record.img) !== record.signature) return;
      if (!result.regions?.length) { record.status = "empty"; return; }
      record.status = "done";
      record.result = result;
      record.overlay = document.createElement("img");
      record.overlay.className = "translated";
      record.overlay.alt = "漫画中文译图";
      record.overlay.setAttribute("aria-hidden", "true");
      record.overlay.src = result.image;
      record.overlay.addEventListener("load", schedulePaint, { once: true });
      layer.append(record.overlay);
      schedulePaint();
      trimDistantResults();
    } catch (error) {
      if (!enabled || session !== generation || records.get(record.img) !== record) return;
      record.status = "failed";
      record.error = error.message;
      if (error.origin) requiredOrigins.add(error.origin);
      lastError = error.message;
    } finally {
      if (session === generation) {
        running = Math.max(0, running - 1);
        updateStatus();
        pump();
      }
    }
  }

  function trimDistantResults() {
    const finished = [...records.values()].filter(x => x.status === "done");
    if (finished.length <= 24) return;
    for (const record of finished.sort((a, b) => distance(b) - distance(a))) {
      if (finished.length <= 24 || record.inRange) break;
      removeOverlay(record);
      record.result = null;
      record.status = "queued";
      finished.pop();
    }
  }

  function clipBounds(img, rect) {
    const bounds = { left: 0, top: 0, right: innerWidth, bottom: innerHeight };
    let parent = img.parentElement, depth = 0;
    while (parent && parent !== document.documentElement && depth++ < 25) {
      const style = getComputedStyle(parent);
      if (/(hidden|clip|auto|scroll)/.test(style.overflowX) || /(hidden|clip|auto|scroll)/.test(style.overflowY)) {
        const box = parent.getBoundingClientRect();
        if (/(hidden|clip|auto|scroll)/.test(style.overflowX)) {
          bounds.left = Math.max(bounds.left, box.left + parent.clientLeft);
          bounds.right = Math.min(bounds.right, box.left + parent.clientLeft + parent.clientWidth);
        }
        if (/(hidden|clip|auto|scroll)/.test(style.overflowY)) {
          bounds.top = Math.max(bounds.top, box.top + parent.clientTop);
          bounds.bottom = Math.min(bounds.bottom, box.top + parent.clientTop + parent.clientHeight);
        }
      }
      parent = parent.parentElement;
    }
    return `inset(${Math.max(0, bounds.top - rect.top)}px ${Math.max(0, rect.right - bounds.right)}px ${Math.max(0, rect.bottom - bounds.bottom)}px ${Math.max(0, bounds.left - rect.left)}px)`;
  }

  function paint() {
    paintFrame = null;
    for (const [img, record] of records) {
      if (!img.isConnected) { dispose(img, record); continue; }
      const overlay = record.overlay;
      if (!overlay) continue;
      if (!visible || captureHidden || signature(img) !== record.signature) { overlay.style.display = "none"; continue; }
      const rect = img.getBoundingClientRect();
      if (!rect.width || !rect.height || rect.bottom <= 0 || rect.top >= innerHeight || rect.right <= 0 || rect.left >= innerWidth) { overlay.style.display = "none"; continue; }
      const css = getComputedStyle(img);
      if (css.visibility === "hidden" || css.display === "none" || Number(css.opacity) === 0) { overlay.style.display = "none"; continue; }
      Object.assign(overlay.style, {
        display: "block", left: `${rect.left}px`, top: `${rect.top}px`, width: `${rect.width}px`, height: `${rect.height}px`,
        objectFit: css.objectFit, objectPosition: css.objectPosition, borderRadius: css.borderRadius,
        padding: css.padding, border: css.border, boxSizing: "border-box", opacity: css.opacity, filter: css.filter,
        clipPath: clipBounds(img, rect),
      });
    }
    if (screenshot) screenshot.style.display = visible && !captureHidden ? "block" : "none";
  }

  function schedulePaint() { if (!paintFrame) paintFrame = requestAnimationFrame(paint); }
  function clearScreenshot(reason) {
    if (!screenshot) return;
    screenshot.remove(); screenshot = null;
    if (reason) notice(reason);
  }
  function onScroll() {
    scrollRevision++;
    clearScreenshot("页面已滚动，视口译图已收起。需要时再次点击“翻译当前视口”。");
    schedulePaint();
  }
  function onResize() {
    scrollRevision++;
    clearScreenshot("窗口大小已改变，请重新翻译当前视口。");
    schedulePaint();
    scheduleScan();
  }

  function start(auto = true) {
    createUI();
    if (enabled) {
      automatic = automatic || auto;
      if (automatic) scan();
      return state();
    }
    enabled = true; automatic = auto; visible = true; generation++; running = 0; lastError = "";
    intersection = new IntersectionObserver(entries => {
      for (const entry of entries) {
        const record = records.get(entry.target);
        if (record) record.inRange = entry.isIntersecting;
      }
      pump(); schedulePaint();
    }, { rootMargin: "100% 0px", threshold: 0 });
    resizeObserver = new ResizeObserver(() => { schedulePaint(); });
    if (document.body) resizeObserver.observe(document.body);
    mutations = new MutationObserver(changes => {
      let imagesChanged = false;
      for (const change of changes) {
        if (change.type === "attributes") {
          if (change.target instanceof HTMLImageElement || change.target.tagName === "SOURCE") imagesChanged = true;
        } else if ([...change.addedNodes, ...change.removedNodes].some(node => node.nodeType === 1 && (node.matches?.("img,picture,source") || node.querySelector?.("img")))) {
          imagesChanged = true;
        }
      }
      if (imagesChanged) scheduleScan();
      schedulePaint();
    });
    mutations.observe(document.documentElement, { subtree: true, childList: true, attributes: true, attributeFilter: ["src", "srcset", "sizes", "style", "class", "hidden"] });
    document.addEventListener("load", onLoad, true);
    window.addEventListener("scroll", onScroll, true);
    window.addEventListener("resize", onResize);
    window.visualViewport?.addEventListener("resize", onResize);
    scan();
    return state();
  }

  function stop() {
    enabled = false; automatic = false; generation++; running = 0;
    intersection?.disconnect(); mutations?.disconnect(); resizeObserver?.disconnect();
    intersection = mutations = resizeObserver = null;
    document.removeEventListener("load", onLoad, true);
    window.removeEventListener("scroll", onScroll, true);
    window.removeEventListener("resize", onResize);
    window.visualViewport?.removeEventListener("resize", onResize);
    clearTimeout(scanTimer); scanTimer = null;
    cancelAnimationFrame(paintFrame); paintFrame = null;
    for (const record of records.values()) removeOverlay(record);
    records.clear(); requiredOrigins.clear();
    screenshot = null; captureHidden = false;
    host?.remove(); host = shadow = layer = toolbar = statusLabel = detailLabel = toggleButton = null;
    lastError = "";
    return state();
  }

  function toggle() { visible = !visible; schedulePaint(); updateStatus(); return state(); }
  function retry() {
    for (const record of records.values()) {
      if (record.status === "failed" || record.status === "empty") { record.status = "queued"; record.fresh = true; }
    }
    requiredOrigins.clear(); lastError = ""; pump();
    return state();
  }
  function state() { return { enabled, automatic, visible, ...counts(), error: lastError, requiredOrigins: [...requiredOrigins] }; }

  async function handle(message) {
    switch (message.type) {
      case "MANGA_PING": return true;
      case "MANGA_STATE": return state();
      case "MANGA_START": return start(true);
      case "MANGA_STOP": return stop();
      case "MANGA_TOGGLE": return toggle();
      case "MANGA_RETRY": return retry();
      case "MANGA_NOTICE": notice(message.text); return true;
      case "MANGA_SINGLE": {
        const img = [...document.images].find(image => image.currentSrc === message.src || image.src === message.src);
        if (!img) { notice("未在网页中找到这张图片。如果图片在内嵌框架或画布中，请翻译当前视口。"); return false; }
        start(false);
        const record = register(img, true);
        if (record) {
          removeOverlay(record); record.status = "queued"; record.fresh = true; record.inRange = true;
          pump();
        }
        return state();
      }
      case "MANGA_PREPARE_CAPTURE": {
        if (!enabled) start(false);
        clearScreenshot();
        captureHidden = true;
        host.style.setProperty("visibility", "hidden", "important");
        // Wait for a compositor frame so our controls and prior translations are not captured.
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        return { x: scrollX, y: scrollY, width: innerWidth, height: innerHeight, revision: scrollRevision, url: location.href, generation };
      }
      case "MANGA_FINISH_CAPTURE": {
        captureHidden = false;
        host?.style.removeProperty("visibility");
        schedulePaint(); return true;
      }
      case "MANGA_CAPTURE_RESULT": {
        const before = message.before;
        if (!enabled || before?.generation !== generation) return false;
        if (before?.revision !== scrollRevision || before?.url !== location.href || before?.width !== innerWidth || before?.height !== innerHeight || before?.x !== scrollX || before?.y !== scrollY) {
          notice("翻译期间页面位置已改变，译图没有覆盖。请停留在目标位置后重试。"); return false;
        }
        if (!message.result?.regions?.length) { notice("当前视口未识别到可翻译的日文。"); return false; }
        clearScreenshot();
        screenshot = document.createElement("img");
        screenshot.className = "capture";
        screenshot.alt = "当前视口中文译图";
        screenshot.src = message.result.image;
        layer.append(screenshot);
        visible = true;
        notice("当前视口已翻译。滚动会自动收起译图；普通漫画图片会持续自动翻译。");
        schedulePaint(); return true;
      }
      default: return undefined;
    }
  }

  chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
    if (!message.type?.startsWith("MANGA_")) return;
    handle(message).then(sendResponse, error => sendResponse({ error: error.message }));
    return true;
  });
})();

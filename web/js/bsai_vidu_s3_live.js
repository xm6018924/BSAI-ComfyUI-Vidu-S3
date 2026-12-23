// BSAI Vidu S3 实时数字人：把实时面板直接嵌进节点里
// 节点执行完会返回 ui.live_url，这里拿到地址后在节点内挂 iframe，
// 上面固定一行可点地址（iframe 挂不出来也不会"没反应"）。
// 面板自己的"关闭"按钮会 postMessage('vidus3:close')，收到就把 iframe 清空。

import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const NODE_TYPE = "BSAI_ViduS3_Live";
const WIDGET = "bsai_live_panel";
const TAG = "[BSAI-ViduS3-Live]";
document.documentElement.dataset.bsaiLiveJs = '1';

function findWidget(node) {
  return (node.widgets || []).find((w) => w.name === WIDGET);
}

function buildBox(url) {
  const box = document.createElement("div");
  box.style.cssText =
    "display:flex;flex-direction:column;width:100%;height:100%;background:#0d0d0f;overflow:hidden";

  const bar = document.createElement("div");
  bar.style.cssText =
    "flex:0 0 auto;padding:6px 8px;font:12px/1.4 system-ui,sans-serif;background:#17181c;" +
    "border-bottom:1px solid #2a2c33;display:flex;gap:8px;align-items:center";

  const label = document.createElement("span");
  label.textContent = "实时面板：";
  label.style.cssText = "color:#9aa0a6;flex:0 0 auto";

  const link = document.createElement("a");
  link.href = url || "#";
  link.target = "_blank";
  link.rel = "noreferrer";
  link.textContent = url ? "点这里打开" : "执行队列后出现地址";
  link.style.cssText = "color:#6ea8fe;text-decoration:none;flex:1 1 auto";

  const openBtn = document.createElement("button");
  openBtn.textContent = "新窗口打开";
  openBtn.disabled = !url;
  openBtn.style.cssText =
    "flex:0 0 auto;padding:3px 8px;font-size:12px;cursor:pointer;" +
    "background:#2b6cb0;color:#fff;border:0;border-radius:4px";
  openBtn.onclick = (e) => {
    e.stopPropagation();
    if (url) window.open(url, "_blank", "noopener");
  };

  bar.appendChild(label);
  bar.appendChild(link);
  bar.appendChild(openBtn);

  const frame = document.createElement("iframe");
  frame.src = url || "about:blank";
  frame.style.cssText = "flex:1 1 auto;width:100%;border:0;display:block;background:#000";
  frame.setAttribute(
    "allow",
    "microphone; camera; autoplay; clipboard-read; clipboard-write; fullscreen"
  );
  frame.setAttribute("referrerpolicy", "no-referrer");

  box.appendChild(bar);
  box.appendChild(frame);
  return { box, frame, link, openBtn };
}

function ensureWidget(node, url) {
  let dw = findWidget(node);
  if (dw) return dw;
  if (typeof node.addDOMWidget !== "function") return null;
  const { box, frame, link, openBtn } = buildBox(url);
  try {
    // 0.48 里 type 必须用 "html"，并且需要 getValue/setValue（见 Contextual-Series 的写法）
    dw = node.addDOMWidget(WIDGET, "html", box, {
      serialize: false,
      hideOnZoom: false,
      getValue: () => "",
      setValue: () => {},
    });
  } catch (err) {
    console.warn(TAG, "addDOMWidget 失败", err);
    return null;
  }
  if (dw) {
    dw.bsaiFrame = frame;
    dw.bsaiLink = link;
    dw.bsaiOpenBtn = openBtn;
    dw.computeSize = () => [480, 520];
  }
  return dw;
}

function mount(node, url) {
  const already = findWidget(node);
  const dw = already || ensureWidget(node, url);
  if (!dw) {
    node.title = `实时数字人 · 面板已开（${url}）`;
    app.graph.setDirtyCanvas(true, true);
    try {
      window.open(url, "_blank", "noopener");
    } catch (err) {
      console.warn(TAG, "新窗口被拦截，请手动打开：", url);
    }
    return;
  }

  dw.bsaiUrl = url;
  if (dw.bsaiFrame) dw.bsaiFrame.src = url;
  if (dw.bsaiLink) {
    dw.bsaiLink.href = url;
    dw.bsaiLink.textContent = "点这里打开";
  }
  if (dw.bsaiOpenBtn) dw.bsaiOpenBtn.disabled = false;

  const size = node.size || [420, 320];
  if (size[1] < 700) node.setSize?.([Math.max(size[0], 520), 780]);
  app.graph.setDirtyCanvas(true, true);
}

// 节点一创建就挂一个空面板，这样"有没有反应"一眼可见
function attachOnCreate(node) {
  const dw = ensureWidget(node, null);
  if (dw) {
    const size = node.size || [420, 320];
    if (size[1] < 700) node.setSize?.([Math.max(size[0], 520), 780]);
    app.graph.setDirtyCanvas(true, true);
  } else {
    console.warn(TAG, "无法挂面板 widget，执行后改为新窗口打开");
  }
}

function clearFrame() {
  for (const node of app.graph?._nodes || []) {
    const widget = findWidget(node);
    if (widget && widget.bsaiFrame) widget.bsaiFrame.src = "about:blank";
  }
  app.graph?.setDirtyCanvas(true, true);
}

app.registerExtension({
  name: "BSAI.ViduS3.Live.Panel",
  // 新建节点
  nodeCreated(node) {
    if (node?.type !== NODE_TYPE) return;
    requestAnimationFrame(() => attachOnCreate(node));
  },
  // 载入已有工作流（含刷新后恢复）
  loadedGraphNode(node) {
    if (node?.type !== NODE_TYPE) return;
    requestAnimationFrame(() => {
      if (!findWidget(node)) attachOnCreate(node);
    });
  },
  async setup() {
    api.addEventListener("executed", (event) => {
      const detail = event?.detail || {};
      const url = detail?.output?.live_url?.[0];
      if (typeof url !== "string" || !url.startsWith("http")) return;
      const idNum = Number(detail.node);
      const node =
        (Number.isFinite(idNum) && app.graph?.getNodeById?.(idNum)) ||
        app.graph?._nodes_by_id?.[idNum] ||
        app.graph?._nodes_by_id?.[String(detail.node)] ||
        (app.graph?._nodes || []).find((n) => String(n.id) === String(detail.node));
      if (!node || node.type !== NODE_TYPE) {
        console.warn(TAG, "收到面板地址但没找到对应节点", detail.node);
        return;
      }
      mount(node, url);
    });

    window.addEventListener("message", (event) => {
      if (event?.data?.type === "vidus3:close") clearFrame();
    });
  },
});
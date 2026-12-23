"""BSAI × Vidu S3 —— 实时数字人会话（Live）
===========================================

离线链路（Avatar/Editing）是"给一段音频算一段视频"，实时链路是另一套东西：
浏览器采集麦克风 → 逐块推给引擎 → 引擎逐帧吐 JPEG 回来，延迟要压在几百毫秒。

原生插件里这套东西已经写好（``vidus3.live.LiveHub`` + ``panel/index.html``），
所以我们不重写算法，只做两件事：

1. **换宿主**：把 LiveHub 这个 ASGI 应用挂到 ComfyUI 自己的 aiohttp 路由上，
   地址形如 ``/bsai_vidu_s3_live/<ticket>/``，浏览器直接开就能用；
2. **换入口**：BSAI 的引擎节点（``backend=comfyui``）决定权重根、模型、精度，
   LiveHub 只负责跑。

为什么要挂在 ComfyUI 里而不是另起一个 uvicorn：端口复用、生命周期跟着进程走、
和离线节点共用同一份已加载的 ``vidus3`` 包，不会出现"两个引擎抢显存"。

浏览器侧能力（面板自带，无需额外配置）：
  * 麦克风实时对话（24kHz，本地回环，不上云）
  * 参考图上传，Avatar 最多 3 张、Editing 最多 2 张，提示词里用 ``<Image1>`` 指代
  * 摄像头快照、首帧选择、分辨率与停止按钮

设计约束：
  1. 只有 engine 的 backend = comfyui 才允许开实时（其它后端没有进程内 runtime）；
  2. 会话用 ticket 隔离，陌生 ticket 一律 410；
  3. 空闲 1 小时自动回收，最多同时留 8 个，超了淘汰最久没动静的那个；
  4. 参考图在提示词里占 ``<ImageN>`` 名额，预置图 + 面板上传合计不能超过模型上限。
"""

from __future__ import annotations

import asyncio
import atexit
import base64
import io
import threading
import time
from pathlib import Path

from aiohttp import WSMsgType, web

HUBS: dict[str, object] = {}
LOCK = threading.RLock()
HOST = None
MAX_HUBS = 8
ROUTE_PREFIX = "/bsai_vidu_s3_live"
_IDLE_SECONDS = 3600

_PATCHED = False


# --------------------------------------------------------------------------
# 原生包与补丁
# --------------------------------------------------------------------------

def _live_module():
    from .bsai_comfyui_bridge import _submodule

    return _submodule("live")


def _install_preset_patch(live_mod) -> None:
    """让 LiveHub 在首个 start 消息里带上节点预置的参考图。

    原生 ``local()`` 只认浏览器发来的 ``images``，节点上传的图没有入口。
    补丁打在 **``prepare_settings``** 上，位置必须这么早：``local()`` 是先调
    ``prepare_settings`` 再调 ``apply_inputs``，而 ``prepare_settings`` 里的
    ``check_labels`` 会校验"提示词写了 ``<Image1>`` 就必须有对应参考图"，
    等 apply_inputs 才补图已经晚了（实测报 "0 秒的 <Image1> 没有对应参考图"）。

    runtime 上挂了 ``bsai_preset_refs`` 才生效，原生插件自己的会话不受影响。
    """
    global _PATCHED
    if _PATCHED or getattr(live_mod, "_bsai_preset_patch", False):
        return
    original = live_mod.prepare_settings

    def prepare_settings(runtime, message, initial):
        preset = getattr(runtime, "bsai_preset_refs", None)
        preset_prompt = getattr(runtime, "bsai_preset_prompt", None)
        if isinstance(message, dict) and initial:
            need = (preset and message.get("images") is not None) or (preset_prompt and not str(message.get("prompt") or "").strip())
            if need:
                merged = dict(message)
                if preset:
                    merged["images"] = list(preset) + list(message.get("images") or ())
                if preset_prompt and not str(merged.get("prompt") or "").strip():
                    merged["prompt"] = preset_prompt
                message = merged
        return original(runtime, message, initial)

    live_mod.prepare_settings = prepare_settings
    live_mod._bsai_preset_patch = True
    _PATCHED = True


def tensor_to_data_urls(images, limit: int = 1024, quality: int = 90) -> list[str]:
    """IMAGE 批次 -> data URL 列表（面板认的格式）。"""
    import numpy as np
    from PIL import Image

    arr = images.detach().cpu().float().numpy() if hasattr(images, "detach") else np.asarray(images)
    if arr.ndim == 3:
        arr = arr[None, ...]
    out: list[str] = []
    for i in range(arr.shape[0]):
        frame = np.clip(arr[i] * 255.0, 0, 255).astype(np.uint8)
        im = Image.fromarray(frame).convert("RGB")
        im.thumbnail((limit, limit))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=quality)
        out.append("data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode())
    return out


def paths_to_data_urls(paths, limit: int = 1024, quality: int = 90) -> list[str]:
    """磁盘图片路径列表 -> data URL 列表（资产库 BSAI Asset Library 那条路用）。"""
    from PIL import Image

    out: list[str] = []
    for p in paths:
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                im.thumbnail((limit, limit))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=quality)
            out.append("data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode())
        except Exception as exc:  # noqa: BLE001
            print(f"[ViduS3] 资产库图片读取失败，跳过 {p}：{exc}")
    return out


class _Hub:
    """给 LiveHub 打两个 BSAI 专属小补丁：预置参考图、可回收标记。"""

    @staticmethod
    def build(job, preset_refs=(), preset_prompt=""):
        live_mod = _live_module()
        _install_preset_patch(live_mod)

        class BSAILiveHub(live_mod.LiveHub):
            def __init__(self, job, preset_refs=(), preset_prompt="", **kwargs):
                super().__init__(job, **kwargs)
                self.preset_refs = tuple(preset_refs)
                self.preset_prompt = preset_prompt or ""

            def runtime(self):
                runtime = super().runtime()
                if self.preset_refs:
                    runtime.bsai_preset_refs = self.preset_refs
                if self.preset_prompt:
                    runtime.bsai_preset_prompt = self.preset_prompt
                return runtime

        return BSAILiveHub(job, preset_refs=preset_refs, preset_prompt=preset_prompt, allow_model=False)


# --------------------------------------------------------------------------
# 会话管理
# --------------------------------------------------------------------------

def _live_output() -> Path:
    try:
        import folder_paths  # type: ignore

        base = Path(folder_paths.get_output_directory()) / "vidu_s3"
    except Exception:  # noqa: BLE001
        base = Path(__file__).resolve().parent / "outputs"
    base.mkdir(parents=True, exist_ok=True)
    return base / "live.mp4"


def issue(
    *,
    model_root: str | Path,
    model: str,
    resolution: str = "384",
    seed: int = 42,
    placement: str = "auto",
    attention: str = "auto",
    precision: str = "quantized",
    text_device: str = "auto",
    preset_refs=(),
    preset_prompt: str = "",
):
    """开一个会话，返回 ``(ticket, hub)``。"""
    from .bsai_comfyui_bridge import _submodule

    request_mod = _submodule("request")
    job = request_mod.Request(
        model=model,
        root=Path(model_root),
        output=_live_output(),
        prompt="",
        seed=int(seed),
        resolution=str(resolution),
        placement=placement,
        attention=attention,
        precision=precision,
        text_device=text_device,
    )
    hub = _Hub.build(job, preset_refs=preset_refs, preset_prompt=preset_prompt)
    with LOCK:
        _evict_one()
        HUBS[hub.urlkey] = hub
    register()
    return hub.urlkey, hub


def _evict_one() -> None:
    if len(HUBS) < MAX_HUBS:
        return
    idle = [k for k, h in HUBS.items() if not getattr(h, "busy", False)
            and not getattr(h, "sockets", 0) and not getattr(h, "network", False)]
    if not idle:
        raise RuntimeError("实时会话已满，请先结束其它会话再执行")
    key = min(idle, key=lambda k: getattr(HUBS[k], "last_seen", 0.0))
    old = HUBS.pop(key)
    _schedule_close(old)


def _schedule_close(hub) -> None:
    closing = hub.close()
    if HOST is not None and not HOST.loop.is_closed():
        try:
            asyncio.run_coroutine_threadsafe(closing, HOST.loop)
            return
        except RuntimeError:
            pass
    closing.close()


def close_all() -> int:
    with LOCK:
        hubs = list(HUBS.values())
        HUBS.clear()
    for hub in hubs:
        try:
            _schedule_close(hub)
        except Exception:  # noqa: BLE001
            pass
    return len(hubs)


def status(ticket: str) -> dict:
    with LOCK:
        hub = HUBS.get(ticket)
    if hub is None:
        return {"alive": False}
    job = hub.job
    return {
        "alive": True,
        "model": job.model,
        "resolution": job.resolution,
        "precision": job.precision,
        "busy": bool(getattr(hub, "busy", False)),
        "sockets": getattr(hub, "sockets", 0),
        "preset_refs": len(getattr(hub, "preset_refs", ())),
    }


def base_url(ticket: str, host: str = "127.0.0.1", port: int | None = None) -> str:
    return f"http://{host}:{port}{ROUTE_PREFIX}/{ticket}/"


# --------------------------------------------------------------------------
# aiohttp <-> ASGI 桥（挂在 ComfyUI 自己的路由表上）
# --------------------------------------------------------------------------

_PANEL_INJECT = """
<script>
(function(){
  var q; try { q = new URLSearchParams(location.search); } catch (e) { return; }
  var b = q.get('pp'); if (!b) return;
  var txt = '';
  try {
    var s = atob(b.replace(/-/g, '+').replace(/_/g, '/'));
    var bin = Uint8Array.from(s, function (c) { return c.charCodeAt(0); });
    txt = new TextDecoder('utf-8').decode(bin);
  } catch (e) { return; }
  function apply() {
    var ta = document.getElementById('prompt');
    if (!ta) return false;
    if (ta.value.trim() && ta.dataset.bsaiFilled === '1') return true;
    ta.value = txt;
    ta.dataset.bsaiFilled = '1';
    ta.dispatchEvent(new Event('input', { bubbles: true }));
    return true;
  }
  if (!apply()) {
    setTimeout(apply, 150); setTimeout(apply, 600); setTimeout(apply, 1500);
  }
})();
</script>
"""


def _panel_html() -> str:
    """原生面板 HTML，尾部注入一段脚本：用 ``?pp=`` 把节点里的提示词填进提示词框。"""
    base = Path(_live_module().__file__).resolve().parent
    html = (base / "panel" / "index.html").read_text(encoding="utf8")
    if "</body>" in html:
        return html.replace("</body>", _PANEL_INJECT + "</body>", 1)
    return html + _PANEL_INJECT


async def handler(request):
    ticket = request.match_info["ticket"]
    with LOCK:
        hub = HUBS.get(ticket)
    if hub is None:
        raise web.HTTPGone(text="会话已过期，请重新执行 BSAI Vidu S3 实时节点")

    tail = request.match_info["tail"]
    if request.method == "GET" and tail in ("", "index.html"):
        try:
            hub.last_seen = time.monotonic()
        except Exception:  # noqa: BLE001
            pass
        return web.Response(
            text=_panel_html(),
            content_type="text/html",
            headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
                     "X-Frame-Options": "SAMEORIGIN"},
        )
    prefix = request.path[: len(request.path) - len(tail)].rstrip("/")
    if request.method == "POST":
        origin = request.headers.get("Origin", "")
        if origin not in ("http://" + request.host, "https://" + request.host):
            raise web.HTTPForbidden()

    upgrade = request.headers.get("Upgrade", "").lower() == "websocket"
    scope = {
        "type": "websocket" if upgrade else "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "scheme": request.scheme,
        "method": request.method,
        "root_path": prefix,
        "path": request.path,
        "raw_path": request.path.encode(),
        "query_string": request.query_string.encode(),
        "headers": [(k.lower(), v) for k, v in request.raw_headers],
        "client": (request.remote or "127.0.0.1", 0),
        "server": (request.url.host, request.url.port or 80),
    }

    if upgrade:
        scope["scheme"] = "wss" if request.secure else "ws"
        scope["subprotocols"] = []
        socket = web.WebSocketResponse(max_msg_size=32 * 1024 ** 2, heartbeat=30)
        connected = False

        async def receive():
            nonlocal connected
            if not connected:
                connected = True
                return {"type": "websocket.connect"}
            message = await socket.receive()
            if message.type == WSMsgType.TEXT:
                return {"type": "websocket.receive", "text": message.data}
            if message.type == WSMsgType.BINARY:
                return {"type": "websocket.receive", "bytes": message.data}
            return {"type": "websocket.disconnect", "code": socket.close_code or 1000}

        async def send(message):
            if message["type"] == "websocket.accept":
                await socket.prepare(request)
            elif message["type"] == "websocket.close":
                if not socket.prepared:
                    raise web.HTTPForbidden()
                await socket.close(code=message.get("code", 1000))
            elif message.get("bytes") is not None:
                await socket.send_bytes(message["bytes"])
            else:
                await socket.send_str(message["text"])

        try:
            await hub(scope, receive, send)
        finally:
            if socket.prepared and not socket.closed:
                await socket.close()
        return socket

    result = None
    sent = False

    async def receive():
        nonlocal sent
        if sent:
            while request.transport and not request.transport.is_closing():
                await asyncio.sleep(0.2)
            return {"type": "http.disconnect"}
        sent = True
        return {"type": "http.request", "body": await request.read(), "more_body": False}

    async def send(message):
        nonlocal result
        if message["type"] == "http.response.start":
            result = web.StreamResponse(status=message["status"])
            for k, v in message.get("headers", []):
                result.headers.add(k.decode("latin1"), v.decode("latin1"))
            result.headers["Cache-Control"] = "no-store"
            result.headers["Referrer-Policy"] = "no-referrer"
            result.headers["X-Frame-Options"] = "SAMEORIGIN"
            await result.prepare(request)
        elif message["type"] == "http.response.body":
            await result.write(message.get("body", b""))
            if not message.get("more_body"):
                await result.write_eof()

    await hub(scope, receive, send)
    return result


async def _sweep():
    try:
        while True:
            await asyncio.sleep(180)
            with LOCK:
                stale = [HUBS.pop(k) for k, h in list(HUBS.items())
                         if not getattr(h, "busy", False) and not getattr(h, "sockets", 0)
                         and time.monotonic() - getattr(h, "last_seen", 0.0) > _IDLE_SECONDS]
            for hub in stale:
                try:
                    await hub.close()
                except Exception:  # noqa: BLE001
                    pass
    except asyncio.CancelledError:
        pass


def register() -> bool:
    """把路由挂到 ComfyUI 的 PromptServer 上（只挂一次）。

    注意：不能往 ``host.app.cleanup_ctx`` 里 append —— aiohttp 启动后那个 list 已经
    frozen，追加会直接 RuntimeError（实测踩过）。所以回收任务改成惰性 create_task，
    进程退出交给 atexit。
    """
    global HOST
    try:
        from server import PromptServer  # type: ignore

        host = PromptServer.instance
    except Exception:  # noqa: BLE001
        host = None
    if host is None:
        return False
    HOST = host
    if getattr(host, "bsai_live_registered", False):
        _ensure_sweeper()
        return False

    pattern = ROUTE_PREFIX + "/{ticket}/{tail:.*}"
    if not _router_has(host, ROUTE_PREFIX):
        # 顺序 1：挂 RouteTableDef —— ComfyUI 启动时会统一 add_routes，import 阶段最稳
        try:
            host.routes.get(pattern)(handler)
            host.routes.post(pattern)(handler)
        except Exception:  # noqa: BLE001
            pass
        # 顺序 2：宿主已经启动、路由表早被消费掉了，就直接往运行中的 router 挂；
        # 这时 router 若已 frozen 会抛错，那就只能等下一次重启（重启后走顺序 1）
        if not _router_has(host, ROUTE_PREFIX):
            try:
                host.app.router.add_route("GET", pattern, handler)
                host.app.router.add_route("POST", pattern, handler)
            except Exception:  # noqa: BLE001
                pass
    host.bsai_live_registered = True
    _ensure_sweeper()
    atexit.register(close_all)
    return _router_has(host, ROUTE_PREFIX)


def _router_has(host, prefix: str) -> bool:
    try:
        for resource in host.app.router.resources():
            if prefix in str(resource.canonical):
                return True
    except Exception:  # noqa: BLE001
        return False
    return False


_SWEEP_TASK = None


def _ensure_sweeper() -> None:
    global _SWEEP_TASK
    if _SWEEP_TASK is not None:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return  # 没有事件循环（比如纯 CLI 调用），回收交给进程退出
    _SWEEP_TASK = loop.create_task(_sweep())
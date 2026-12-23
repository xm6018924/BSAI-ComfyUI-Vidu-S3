"""BSAI × Vidu S3 —— ComfyUI 进程内后端桥接
==========================================

BSAI 的三条工作流要继续可用，但又想拿到原生节点的速度，卡点不在算法：实测
``/mnt/g``（WSL 的 9p 映射）顺序读只有 62 MB/s，一次 3s 出片要搬 71GB 权重，
光 I/O 就 18 分钟；而 ComfyUI 进程内直接读 NTFS 有 400 MB/s 且能吃页缓存。

所以这里不改推理，只换执行位置：把 BSAI 节点收到的入参翻译成
``Comfyui-Vidu-S3`` 原生插件的 ``vidus3.Request``，在 ComfyUI 进程内跑
``vidus3.inference.run``。节点名、接口、工作流全部沿用 BSAI 的那一套，
只有 engine 节点的 ``backend`` 填 ``comfyui`` 时才走这条快路。

设计约束：
  1. 只在真正调用时才 import 原生插件，插件不在也不影响 BSAI 节点注册；
  2. 优先复用 ComfyUI 已经加载的那份 ``vidus3`` 包，不重复初始化引擎状态；
  3. 插件目录按"含 vidus3/inference.py"这一特征自动发现，不写死目录名；
  4. 参数一律显式传递，缺省不猜，报错带可执行的修复提示。
"""

from __future__ import annotations

import importlib
import sys
import time
import uuid
from pathlib import Path

_pkg = None


def _candidate_roots() -> list[Path]:
    """原生插件可能的所在目录：同级的 custom_nodes，以及 folder_paths 认的那一个。"""
    roots: list[Path] = []
    here = Path(__file__).resolve().parent
    if here.parent.is_dir():
        roots.append(here.parent)  # <ComfyUI>/custom_nodes
    try:
        import folder_paths  # type: ignore

        roots.append(Path(folder_paths.__file__).resolve().parent / "custom_nodes")
    except Exception:  # noqa: BLE001
        pass
    seen: list[Path] = []
    for r in roots:
        if all(str(r).lower() != str(s).lower() for s in seen):
            seen.append(r)
    return seen


def _find_plugin_dir() -> Path | None:
    """在 custom_nodes 里找带 vidus3 引擎的原生插件目录（不依赖具体目录名）。"""
    for root in _candidate_roots():
        try:
            children = sorted(p for p in root.iterdir() if p.is_dir())
        except OSError:
            continue
        for child in children:
            if (child / "vidus3" / "inference.py").is_file():
                return child
    return None


def comfyui_package():
    """拿到已加载或新导入的 ``vidus3`` 包对象。"""
    global _pkg
    if _pkg is not None:
        return _pkg
    # 1) 复用原生节点自己加载的那份（模块名可能是 vidus3，也可能是 <插件目录名>.vidus3）
    for name, mod in list(sys.modules.items()):
        if name.split(".")[-1] == "vidus3" and hasattr(mod, "UPSTREAM_REVISION"):
            _pkg = mod
            return _pkg
    # 2) 自己从插件目录导入
    plugin = _find_plugin_dir()
    if plugin is not None:
        text = str(plugin)
        if text not in sys.path:
            sys.path.insert(0, text)
        _pkg = importlib.import_module("vidus3")
        importlib.import_module("vidus3.inference")
        return _pkg
    raise RuntimeError(
        f"在 {_candidate_roots()[0]} 下找不到带 vidus3 引擎的 Vidu S3 原生插件："
        f"请先装好该插件，或把 engine 节点的 backend 改回 wsl。"
    )


def available() -> tuple[bool, str]:
    try:
        pkg = comfyui_package()
        plugin = _find_plugin_dir()
        return True, (f"ComfyUI 原生引擎 v{getattr(pkg, '__version__', '?')} / "
                      f"upstream {str(getattr(pkg, 'UPSTREAM_REVISION', '?'))[:7]} / "
                      f"目录 {plugin.name if plugin else '?'}")
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def _submodule(name: str):
    pkg = comfyui_package()
    return importlib.import_module(f"{pkg.__name__}.{name}")


def describe_models(model_root: str | Path) -> str:
    """列出模型根里四套权重各自是否齐备（不加载任何张量）。"""
    root = Path(model_root)
    lines = [f"模型根：{root}"]
    for model in ("avatar-mini", "editing-mini", "avatar-pro", "editing-pro"):
        base = root / model / "backbone"
        dirs = [d.name for d in base.glob("*") if (d / "export_manifest.json").is_file()] if base.is_dir() else []
        lines.append(f"  {model:<14} backbone: {', '.join(dirs) if dirs else '缺件'}")
    for task in ("avatar", "editing"):
        ref = root / "refiner" / task / "quantized" / "export_manifest.json"
        lines.append(f"  refiner/{task:<6} {'就绪' if ref.is_file() else '缺件'}")
    return "\n".join(lines)


def run_job(
    *,
    task: str,
    variant: str,
    model_root: str | Path,
    out_path: str | Path,
    prompt: str,
    image=None,
    audio=None,
    video=None,
    references=(),
    reference_start: float = 0.0,
    duration=None,
    resolution: str = "512",
    seed: int = 42,
    placement: str = "auto",
    attention: str = "auto",
    precision: str = "quantized",
    text_device: str = "auto",
    on_line=None,
    check=None,
):
    """在 ComfyUI 进程内跑一次推理。

    返回 ``(mp4 路径, 报告 dict)``；报告里 ``seconds`` 是引擎自报总耗时，
    ``ranks[0].stages`` 是分阶段明细，与原生节点写出的 sidecar JSON 一致。
    """
    log = on_line or (lambda _m: None)
    request_mod = _submodule("request")
    inference = _submodule("inference")
    timeline_mod = _submodule("engine.timeline")

    out = Path(out_path)
    if out.suffix.lower() != ".mp4":
        out = out.with_suffix(".mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() or out.with_suffix(".json").exists():
        out = out.with_name(f"{out.stem}-{uuid.uuid4().hex[:6]}{out.suffix}")

    events = ()
    if task == "avatar" and references:
        events = (timeline_mod.AvatarReferenceChange(float(reference_start),
                                                     tuple(Path(p) for p in references)),)

    job = request_mod.Request(
        model=f"{task}-{variant}",
        root=Path(model_root),
        output=out,
        prompt=prompt,
        image=Path(image) if image else None,
        audio=Path(audio) if audio else None,
        video=Path(video) if video else None,
        references=tuple(Path(p) for p in (references if task == "editing" else ())),
        events=events,
        duration=duration,
        resolution=str(resolution),
        seed=int(seed),
        placement=placement,
        attention=attention,
        precision=precision,
        text_device=text_device,
    )

    log(f"ComfyUI 进程内推理：{job.model} res={resolution} dur={duration or '整段'} "
        f"placement={placement} attn={attention} precision={precision} seed={seed}")
    started = time.monotonic()
    summary = inference.run(
        job,
        check=check or (lambda: None),
        progress=lambda stage, done, total: log(f"  [{stage}] {done}/{total}"),
    )
    wall = time.monotonic() - started
    report = dict(summary or {})
    if isinstance(report, dict) and "seconds" not in report:
        report["seconds"] = round(wall, 1)
    stages = []
    for rank in (report.get("ranks") or []):
        stages.extend(f"{s.get('name')}={s.get('seconds'):.1f}s"
                      for s in (rank.get("stages") or []) if isinstance(s.get("seconds"), (int, float)))
    if stages:
        log("  阶段：" + " / ".join(stages))
    log(f"  总耗时 {report.get('seconds', round(wall, 1))}s -> {out.name}")
    return out, report
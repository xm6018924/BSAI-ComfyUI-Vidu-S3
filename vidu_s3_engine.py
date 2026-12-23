"""
Vidu S3 引擎后端适配层
======================

把官方仓库 https://github.com/shengshu-ai/Vidu-S3 的离线推理 CLI
``python -m engine.apps.offline_inference {avatar|editing}`` 包装成
ComfyUI 可调用的执行后端。

三种执行后端：
  * ``local`` : ComfyUI 本身就跑在 Linux GPU 机上（同机直接起进程）
  * ``wsl``   : Windows 上的 ComfyUI，通过 WSL2 发行版跑引擎（本机单卡试验用）
  * ``ssh``   : 远程多卡 Linux 服务器（官方推荐形态：CLI 4 卡 / Studio 8 卡）

设计原则：
  1. 只做编排，不重写推理。命令、参数、时长语义与官方 CLI 完全一致。
  2. 产物统一写到 <engine_dir>/outputs/bsai/，再按后端把二进制拉回本地，
     不依赖共享盘 / 盘符映射。
  3. 任何一步失败都给出可执行的排错提示，不吞异常。
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent
CONFIG_PATH = PLUGIN_DIR / "vidu_s3_config.json"

TASKS = ("avatar", "editing")
VARIANTS = ("pro", "mini")

DEFAULTS = {
    "backend": "wsl",
    "engine_dir": "/home/xm204/Vidu-S3",
    "wsl_distro": "Ubuntu",
    "ssh_host": "",
    "ssh_port": 22,
    "python": "/home/xm204/Vidu-S3/.venv/bin/python",
    "model_root": "/home/xm204/Vidu-S3/models",
    "timeout": 14400,
    "nproc": 1,
    "text_encoder_device": "cpu",
    "gpu_blocks": 16,
}

# 权重整树搬到 ComfyUI 模型库后，只需要保证 <ComfyUI>/models 下有下面任一名字的目录，
# 插件自己会扫出来（配置里写 "vidu_s3" 这种相对名即可，换机/换盘不用改代码）。
_MODEL_DIR_NAMES = ("vidu_s3", "Vidu-S3", "ViduS3", "vidu-s3", "vidus3")
# 判断"这个目录真的是 Vidu S3 权重根"的探针文件（相对 model_root）
_MODEL_MARKERS = (
    "avatar-mini/backbone/quantized/export_manifest.json",
    "local/text_encoder/config.json",
)

_ENV_MAP = {
    "VIDU_S3_BACKEND": "backend",
    "VIDU_S3_ENGINE_DIR": "engine_dir",
    "VIDU_S3_WSL_DISTRO": "wsl_distro",
    "VIDU_S3_SSH_HOST": "ssh_host",
    "VIDU_S3_SSH_PORT": "ssh_port",
    "VIDU_S3_PYTHON": "python",
    "VIDU_S3_MODEL_ROOT": "model_root",
    "VIDU_S3_TIMEOUT": "timeout",
    "VIDU_S3_NPROC": "nproc",
    "VIDU_S3_TEXT_ENCODER_DEVICE": "text_encoder_device",
    "VIDU_S3_GPU_BLOCKS": "gpu_blocks",
}

_INT_KEYS = ("ssh_port", "timeout", "nproc", "gpu_blocks")

# Windows 绝对路径：C:\a\b 或 C:/a/b（避开 UNC，UNC 需要额外规则）
_WIN_PATH_RE = re.compile(r"^([A-Za-z]):[\\/](.*)$")


def to_backend_path(path: str, backend: str) -> str:
    """把 Windows 侧路径翻译成后端能读的路径。

    ComfyUI 跑在 Windows 上时，temp 里的 png/wav 是 ``C:\\...``，直接塞进
    WSL 的 bash 命令里是读不到的，必须转成 ``/mnt/c/...``。ssh 后端假设对端
    是 Linux 但共享同一份素材（通常走挂载盘），不做转换。
    """
    if not path:
        return path
    if backend == "wsl":
        m = _WIN_PATH_RE.match(path)
        if m:
            drive, rest = m.group(1).lower(), m.group(2).replace("\\", "/")
            return f"/mnt/{drive}/{rest}"
        if path.startswith("\\\\wsl.localhost\\") or path.startswith("\\\\wsl$\\"):
            # \\wsl.localhost\Ubuntu\home\x -> /home/x
            parts = re.split(r"[\\/]+", path)
            # ['', '', 'wsl.localhost', 'Ubuntu', 'home', ...]
            return "/" + "/".join(parts[4:])
    return path


_PATH_FLAGS = ("--image", "--audio", "--video", "--prompt-file", "--reference-timeline",
               "--reference-image", "--model-root", "--output")


_GEMM_BACKEND = {"bf16": "bf16", "int4": "w4a8"}


def gemm_backend_args(precision: str) -> list[str]:
    """把节点的 precision 翻成引擎的 ``--backbone-gemm-backend``。

    ``quantized`` 就是引擎默认（pro→w4a8 / mini→int8），不传参；
    ``int6`` 只在 comfyui 后端做内存内 MLP 压缩，这条路没有对应实现，直接报错而不是静默降级。
    """
    value = (precision or "").strip().lower()
    if value in ("", "quantized", "auto"):
        return []
    backend = _GEMM_BACKEND.get(value)
    if backend is None:
        raise ValueError(
            f"precision={precision} 没有对应的引擎后端：int6 只在 comfyui 后端做内存内 MLP 压缩，"
            "wsl/ssh/local 请用 quantized / int4 / bf16"
        )
    return ["--backbone-gemm-backend", backend]


def translate_args(args: list[str], backend: str) -> list[str]:
    """只翻译路径类开关后面的值，提示词/纯文本原样保留。"""
    if backend != "wsl":
        return [str(a) for a in args]
    out: list[str] = []
    expect_path = False
    for arg in args:
        text = str(arg)
        if expect_path:
            out.append(to_backend_path(text, backend))
            expect_path = False
            continue
        out.append(text)
        expect_path = text in _PATH_FLAGS
    return out


def _models_roots() -> list[Path]:
    """候选模型库根目录（Windows 视角）：环境变量 -> ComfyUI/models -> folder_paths -> 已知共享库。"""
    roots: list[Path] = []

    def add(p) -> None:
        if not p:
            return
        path = Path(str(p))
        if all(str(path).lower() != str(r).lower() for r in roots):
            roots.append(path)

    add(os.environ.get("VIDU_S3_MODELS_DIR"))
    try:
        add(PLUGIN_DIR.parents[1] / "models")  # <ComfyUI>/models
    except IndexError:
        pass
    try:
        import folder_paths  # type: ignore

        add(getattr(folder_paths, "models_dir", ""))
        for p in folder_paths.get_folder_paths("checkpoints") or []:
            add(Path(p).parent)
    except Exception:  # noqa: BLE001
        pass
    # 本机共享模型库（v44 的 models/* 都是指向这里的 junction）
    add("G:/BSAI-ComfyUI-intel-XPU-GPU-NPU-aki/ComfyUI/models")
    return roots


def _is_model_root(path: Path) -> bool:
    try:
        return path.is_dir() and any((path / m).exists() for m in _MODEL_MARKERS)
    except OSError:
        return False


def scan_model_root(name: str = "") -> Path | None:
    """在各模型库里找 Vidu S3 权重根。

    name 为空 -> 自动挑（先看库根自己，再看 vidu_s3 / Vidu-S3 之类的子目录）；
    name 为相对名 -> 只找该名字；绝对路径 -> 先验证再用，失败回落自动扫。
    """
    roots = _models_roots()
    if name:
        cands: list[Path] = []
        p = Path(name)
        if p.is_absolute():
            cands.append(p)
        else:
            cands += [r / name for r in roots]
            cands += [r.parent / name for r in roots]
        for c in cands:
            if _is_model_root(c):
                return c
        return None
    for r in roots:
        if _is_model_root(r):
            return r
        for dn in _MODEL_DIR_NAMES:
            if _is_model_root(r / dn):
                return r / dn
    return None


def resolve_model_root(model_root: str, backend: str) -> tuple[str, str]:
    """返回 (Windows 侧绝对路径, 后端侧可用路径)。

    配置里写相对名（如 ``vidu_s3``）或留空，就会去 ComfyUI 模型库里扫；
    扫不到才退回配置原值，不静默改语义。
    """
    text = (model_root or "").strip()
    found: Path | None = None
    if not text:
        found = scan_model_root()
    elif text.startswith("/") or text.startswith("\\\\"):
        found = None  # 后端本地绝对路径（如 WSL 里的 /home/...），原样交出去
    elif _WIN_PATH_RE.match(text):
        found = Path(text) if _is_model_root(Path(text)) else scan_model_root(Path(text).name)
    else:
        found = scan_model_root(text)

    if found is None:
        return (text, to_backend_path(text, backend))
    try:  # C: 下的 junction 直接解析到真实库（G 盘），少走一层重定向
        found = found.resolve()
    except OSError:
        pass
    win = str(found)
    return (win, to_backend_path(win, backend))


def load_config() -> dict:
    """默认值 <- vidu_s3_config.json <- 环境变量，后者覆盖前者。"""
    cfg = dict(DEFAULTS)
    if CONFIG_PATH.is_file():
        try:
            cfg.update(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
        except Exception as exc:  # noqa: BLE001
            print(f"[ViduS3] 配置读取失败，使用默认值: {exc}")
    for env_key, key in _ENV_MAP.items():
        val = os.environ.get(env_key)
        if val is None or val == "":
            continue
        cfg[key] = int(val) if key in _INT_KEYS else val
    return cfg


def make_engine(**kwargs) -> dict:
    """节点侧构造 engine 配置对象（纯 dict，可跨节点传递）。"""
    cfg = load_config()
    for key, val in kwargs.items():
        if val is None:
            continue
        if isinstance(val, str) and val.strip() == "":
            continue
        cfg[key] = int(val) if key in _INT_KEYS else val
    # 权重目录支持相对名/留空自动扫描，再按后端翻译成可用路径
    win_root, be_root = resolve_model_root(cfg.get("model_root", ""), cfg.get("backend", "wsl"))
    cfg["model_root"] = win_root
    cfg["model_root_backend"] = be_root
    return cfg


# --------------------------------------------------------------------------
# 后端执行
# --------------------------------------------------------------------------

def _backend_prefix(engine: dict) -> list[str]:
    backend = engine.get("backend", "wsl")
    if backend == "local":
        bash = shutil.which("bash")
        if not bash:
            raise RuntimeError(
                "后端选了 local，但当前系统没有 bash。Windows 上的 ComfyUI 请改用 "
                "wsl 后端（需装 WSL2），或 ssh 后端连多卡服务器。"
            )
        return [bash, "-lc"]
    if backend == "wsl":
        distro = engine.get("wsl_distro") or DEFAULTS["wsl_distro"]
        # wsl.exe 在 PATH 上偶发解析失败，退回系统绝对路径
        exe = shutil.which("wsl.exe") or shutil.which("wsl")
        if not exe:
            fallback = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "wsl.exe"
            exe = str(fallback) if fallback.is_file() else "wsl.exe"
        return [exe, "-d", distro, "--", "bash", "-lc"]
    if backend == "ssh":
        host = (engine.get("ssh_host") or "").strip()
        if not host:
            raise RuntimeError("后端选了 ssh，但 ssh_host 为空。格式：user@1.2.3.4")
        port = str(engine.get("ssh_port") or 22)
        return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-p", port, host, "bash -lc"]
    raise RuntimeError(f"未知后端: {backend}（可选 local / wsl / ssh）")


def exec_shell(engine: dict, script: str, timeout: int | None = None,
               stream: bool = False, on_line=None) -> tuple[int, str]:
    """在目标后端执行一段 bash 脚本，返回 (exit_code, 合并输出)。"""
    prefix = _backend_prefix(engine)
    cmd = prefix + [script]
    timeout = timeout or int(engine.get("timeout") or 7200)

    if not stream:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout)
        return proc.returncode, (proc.stdout or "") + (proc.stderr or "")

    lines: list[str] = []
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", bufsize=1)
    start = time.time()
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip("\n")
            lines.append(line)
            if on_line:
                on_line(line)
            if time.time() - start > timeout:
                proc.kill()
                raise TimeoutError(f"引擎执行超时（>{timeout}s），已终止。")
        proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
    return proc.returncode, "\n".join(lines)


def _remote_paths(engine: dict) -> tuple[str, str]:
    root = str(engine.get("engine_dir") or "").rstrip("/")
    if not root:
        raise RuntimeError("engine_dir 未配置（官方仓库在目标机上的克隆路径）")
    return root, f"{root}/outputs/bsai"


def build_engine_cmd(engine: dict, task: str, args: list[str]) -> str:
    """拼出远端完整命令串（env + cd + mkdir + python -m ...）。"""
    if task not in TASKS:
        raise ValueError(f"task 必须是 {TASKS}")
    root, outdir = _remote_paths(engine)
    py = engine.get("python") or "python3"
    body = " ".join(shlex.quote(str(a)) for a in args)

    # 2026-12-09 FIX: --output 若是绝对路径（run_offline 统一给绝对路径），
    # mkdir 必须跟着它走；否则 cd 进 repo 后相对路径会多套一层 Vidu-S3/Vidu-S3。
    mkdir_target = outdir
    if "--output" in args:
        _i = args.index("--output")
        if _i + 1 < len(args):
            _out_parent = os.path.dirname(str(args[_i + 1]))
            if _out_parent:
                mkdir_target = _out_parent

    # 单卡/多卡由 VIDU_S3_NPROC 决定（需先打 single_gpu/bsai_s3_single_patch.py）
    nproc = int(engine.get("nproc") or 4)
    env = [
        f"export VIDU_S3_NPROC={nproc}",
        "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "export HF_ENDPOINT=https://hf-mirror.com",
        "export TOKENIZERS_PARALLELISM=false",
    ]
    gpu_blocks = int(engine.get("gpu_blocks") or 0)
    if gpu_blocks:
        env.append(f"export VIDU_S3_GPU_BLOCKS={gpu_blocks}")
    te_dev = (engine.get("text_encoder_device") or "").strip()
    if te_dev:
        env.append(f"export VIDU_S3_TEXT_ENCODER_DEVICE={shlex.quote(te_dev)}")

    return (
        "; ".join(env) + "; "
        f"mkdir -p {shlex.quote(str(mkdir_target).replace(chr(92), '/'))} && cd {shlex.quote(root)} && "
        f"{shlex.quote(py)} -m engine.apps.offline_inference {task} {body}"
    )


def run_offline(engine: dict, task: str, args: list[str], job_name: str,
                local_out: Path, on_line=None) -> Path:
    """
    跑一次官方离线推理，把成片拉回 local_out。

    args 里不要自带 --output，由这里统一指向 outputs/bsai/<job_name>.mp4。
    """
    backend = engine.get("backend", "wsl")
    _, outdir = _remote_paths(engine)
    remote_out = f"{outdir}/{job_name}.mp4"
    # 2026-12-09 FIX: 引擎命令会 cd 进 repo，相对 --output 会写到 <repo>/<repo>/outputs。
    # 统一转成绝对路径，回传和落盘才指向同一份文件。
    if not os.path.isabs(remote_out):
        remote_out = str((Path(os.getcwd()) / remote_out).resolve())
    if backend == "wsl":
        remote_out = to_backend_path(remote_out, backend)
    remote_out = str(remote_out).replace("\\", "/")
    args = translate_args(list(args), backend)
    full_args = args + ["--output", remote_out]

    variant = "?"
    for i, a in enumerate(full_args):
        if a == "--variant" and i + 1 < len(full_args):
            variant = full_args[i + 1]

    # pro 是 MoE 骨干（133B/125B，W4A8 量化后 82.8/76.1 GB），
    # moe_backbone 是整模型 self.to(device)，没有块级换入换出，单卡放不下。
    if variant == "pro":
        nproc = int(engine.get("nproc") or 4)
        if nproc == 1 and not os.environ.get("VIDU_S3_ALLOW_PRO_SINGLEGPU"):
            raise ValueError(
                "pro 变体是 MoE 骨干，W4A8 量化后约 82.8GB（avatar）/76.1GB（editing），"
                "引擎对 pro 是整模型上卡，没有块级离线换入，24GB 单卡必 OOM。"
                "要么把引擎节点 nproc 改成 4 走 TP4（≥4×24GB），要么改用 mini；"
                "只做探测时可设环境变量 VIDU_S3_ALLOW_PRO_SINGLEGPU=1 强行放行。"
            )

    script = build_engine_cmd(engine, task, full_args)
    print(f"[ViduS3] backend={engine.get('backend')} task={task} variant={variant}")
    print(f"[ViduS3] cmd: {script}")

    code, output = exec_shell(engine, script, stream=True, on_line=on_line)
    if code != 0:
        tail = "\n".join(output.splitlines()[-40:])
        low = output.lower()
        if "out of memory" in low or "outofmemory" in low:
            hint = (
                "显存不足：Mini backbone 全驻留是 24 块≈24.4GiB，24GB 卡必炸。"
                "把引擎节点的 gpu_blocks 调到 12~16（块级换入换出，数值不变）后重跑，"
                "并确认同时没有别的进程占卡。"
            )
        else:
            hint = (
                "常见原因：GPU 数量不足 4 张 / 权重未 hf auth login / T5Gemma 条款未接受 / "
                "torch 与 cu130 不匹配。"
            )
        raise RuntimeError(
            f"Vidu S3 {task} 推理失败（exit={code}）。末尾日志：\n{tail}\n{hint}"
        )

    return fetch_artifact(engine, remote_out, local_out)


def fetch_artifact(engine: dict, remote_path: str, local_path: Path) -> Path:
    """把远端产物二进制拉回本地（cat 重定向，跨 WSL/SSH 都适用）。"""
    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)

    backend = engine.get("backend", "wsl")
    if backend == "local":
        src = Path(remote_path)
        if not src.is_file():
            raise FileNotFoundError(f"引擎未产出文件: {src}")
        if src.resolve() != local_path.resolve():
            shutil.copy2(src, local_path)
        return local_path

    if backend == "wsl":
        distro = engine.get("wsl_distro") or DEFAULTS["wsl_distro"]
        cmd = ["wsl.exe", "-d", distro, "--", "cat", remote_path]
    else:
        port = str(engine.get("ssh_port") or 22)
        cmd = ["ssh", "-o", "BatchMode=yes", "-p", port, engine["ssh_host"],
               "cat " + shlex.quote(remote_path)]

    with open(local_path, "wb") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        err = (proc.stderr or b"").decode("utf-8", "replace")
        raise RuntimeError(f"产物回传失败（{remote_path}）：{err.strip()[:400]}")
    if local_path.stat().st_size == 0:
        raise RuntimeError(f"产物回传为空文件：{remote_path}")
    return local_path


# --------------------------------------------------------------------------
# 环境自检
# --------------------------------------------------------------------------

def probe(engine: dict, variant: str = "mini") -> str:
    """一次性把能挡住 Vidu S3 的硬指标全查了。"""
    root, _ = _remote_paths(engine)
    py = engine.get("python") or "python3"
    backend = engine.get("backend", "wsl")
    mr = engine.get("model_root_backend") or to_backend_path(str(engine.get("model_root") or ""), backend)
    script = (
        f"echo '== engine dir =='; test -d {shlex.quote(root)} && "
        f"(cd {shlex.quote(root)} && git log -1 --format='commit %h %ad %s' 2>/dev/null || echo 'git 不可用') || echo 'MISSING';\n"
        f"echo '== python =='; {shlex.quote(py)} -V 2>&1;\n"
        f"echo '== torch =='; {shlex.quote(py)} -c "
        f"\"import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())\" 2>&1;\n"
        "echo '== gpus =='; nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>&1;\n"
        "echo '== disk =='; df -h . 2>/dev/null | tail -2;\n"
        "echo '== hf token =='; test -f ~/.cache/huggingface/token && echo 'token 已登录' || echo 'token 未登录';\n"
        "echo '== hf cache =='; du -sh ~/.cache/huggingface 2>/dev/null | tail -1;\n"
        f"echo '== attention wheels =='; {shlex.quote(py)} -c "
        "\"import importlib;"
        "print('sageattention', bool(importlib.util.find_spec('sageattention')));"
        "print('flash_attn', bool(importlib.util.find_spec('flash_attn')))\" 2>&1;"
        f"\necho '== model root =='; echo {shlex.quote(mr)}; "
        f"test -f {shlex.quote(mr)}/avatar-mini/backbone/quantized/export_manifest.json "
        "&& echo 'backbone ok' || echo 'backbone MISSING'; "
        f"test -f {shlex.quote(mr)}/refiner/avatar/quantized/export_manifest.json "
        "&& echo 'refiner ok' || echo 'refiner MISSING'; "
        f"test -f {shlex.quote(mr)}/local/text_encoder/config.json "
        "&& echo 'text_encoder ok' || echo 'text_encoder MISSING'; "
        f"du -sh {shlex.quote(mr)} 2>/dev/null | tail -1"
    )
    try:
        code, out = exec_shell(engine, script, timeout=120)
    except Exception as exc:  # noqa: BLE001
        return f"自检失败：{exc}"

    verdict = []
    low = out.lower()
    if "missing" in low:
        verdict.append("❌ engine_dir 不存在或路径不对")
    if "torch.cuda.is_available" in out and "False" in out:
        verdict.append("❌ torch 看不到 CUDA")
    gpu_lines = [l for l in out.splitlines() if l[:2] in ("0,", "1,", "2,", "3,", "4,", "5,", "6,", "7,")]
    need = int(engine.get("nproc") or 4)
    if len(gpu_lines) < need:
        verdict.append(f"⚠️ 当前要 {need} 张卡，机器上只看到 {len(gpu_lines)} 张")
        if need == 1:
            verdict.append("   单卡模式：Mini 权重约 19.2GB（INT8）+1.2GB scale，务必把文本编码器设成 cpu")
    if need == 1:
        verdict.append("ℹ️ 已开单卡模式：VIDU_S3_NPROC=1，backbone/refiner 不再切分")
    if "token 未登录" in out:
        verdict.append("⚠️ 未 hf auth login，权重下载会被拒")
    for tag, label in (("backbone MISSING", "backbone"), ("refiner MISSING", "refiner"),
                       ("text_encoder MISSING", "text_encoder")):
        if tag in out:
            verdict.append(f"❌ 权重根里没有 {label}：{mr}（把模型放到 ComfyUI/models/vidu_s3 下，"
                           "或把 model_root 填成相对名 vidu_s3 让插件自动扫）")

    head = f"Vidu S3 环境自检（backend={engine.get('backend')}, variant={variant}）"
    body = "\n".join(verdict) if verdict else "✅ 关键指标通过"
    return f"{head}\n权重根：{mr}\n{body}\n\n---- 原始输出 ----\n{out.strip()}"
"""
BSAI × Vidu S3 ComfyUI 节点
===========================

节点链：
    BSAI Vidu S3 引擎   ->   环境自检 / 提示词时间轴   ->   Avatar / Editing

设计取向：ComfyUI 只负责编排、素材转换与产物归档；真正的推理交给目标机上的
官方 S3-Engine（``engine.apps.offline_inference``）。这样 ComfyUI 不必吃下 133B
MoE 的依赖，也不会和本机 torch/cu130 版本互相打架。
"""

from __future__ import annotations

import json
import importlib.util
import math
import os
import shutil
import sys
import time
from pathlib import Path

from .vidu_s3_engine import VARIANTS, gemm_backend_args, make_engine, probe, run_offline
from .vidu_s3_media import (
    audio_duration,
    audio_to_wav,
    frames_to_mp4,
    mp4_to_frames,
    tensor_to_png,
)

NODE_CATEGORY = "BSAI/ViduS3"

# comfyui 后端专用下拉项，与原生 Vidu S3 插件的 Request 校验保持一致
_COMFYUI_RESOLUTIONS = ("512", "384", "768", "360p", "480p", "540p", "720p", "1080p")
_COMFYUI_PLACEMENTS = ("auto", "stream", "resident", "compat")
_COMFYUI_ATTENTION = ("auto", "sage_triton", "sdpa", "cudnn", "official")
_COMFYUI_PRECISION = ("quantized", "bf16", "int6", "int4")


def _frames_or_placeholder(out: Path):
    frames = mp4_to_frames(out)
    if frames is None:
        import torch

        frames = torch.zeros((1, 64, 64, 3))
        _log("提示：成片无法解码为帧（缺 av），仅返回路径")
    return frames

try:  # ComfyUI 内运行时才有
    import folder_paths

    OUTPUT_ROOT = Path(folder_paths.get_output_directory()) / "vidu_s3"
    # 素材工作目录放在 output 下，不放 ComfyUI 的 temp/：
    # 别的插件的缓存清理会清 temp/，跑完 5 分钟回来发现 portrait.png 没了
    # （实测踩过：refiner 跑完算 inputs_sha256 时 FileNotFoundError）。
    TEMP_ROOT = OUTPUT_ROOT / "_work"
except Exception:  # noqa: BLE001
    OUTPUT_ROOT = Path(__file__).resolve().parent / "outputs"
    TEMP_ROOT = Path(__file__).resolve().parent / "temp"


def _job_name(task: str, variant: str) -> str:
    return f"{task}-{variant}-{time.strftime('%Y%m%d-%H%M%S')}"

def _job_temp(name: str) -> Path:
    d = TEMP_ROOT / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _log(line: str) -> None:
    print(f"[ViduS3] {line}")


def _path_anchors() -> list[Path]:
    """相对路径的锚点，按优先级：ComfyUI 根 → 其上一级（本整合包根）→ 插件目录 → 工作目录。

    这样 widget 里填 ``Vidu-S3`` 或 ``python/python.exe`` 都能找到，
    整个 ComfyUI 目录改名/搬家也不用重填。
    """
    ans: list[Path] = []
    try:
        import folder_paths  # ComfyUI 自带
        ans.append(Path(folder_paths.base_path))
    except Exception:
        pass
    here = Path(__file__).resolve().parent
    ans += [here.parent.parent, here.parent.parent.parent, here, Path.cwd()]
    out: list[Path] = []
    for a in ans:
        try:
            a = a.resolve()
        except Exception:
            pass
        if a not in out:
            out.append(a)
    return out


LIGHTING_OFF = "关（自定义提示词）"
_LIGHTING_MODULE = None
_LIGHTING_TRIED = False


def lighting_module():
    """按文件加载 ``Vidu-S3/director/lighting_looks.py``。

    只取那份纯数据模块，不 import 整个 Director 依赖栈（pydantic/fastapi 那套
    在原生插件环境里不一定齐）。找不到就退化成只有“关”一档，不影响原有用法。
    """
    global _LIGHTING_MODULE, _LIGHTING_TRIED
    if _LIGHTING_TRIED:
        return _LIGHTING_MODULE
    _LIGHTING_TRIED = True
    for anchor in _path_anchors():
        for rel in (("Vidu-S3", "director", "lighting_looks.py"), ("director", "lighting_looks.py")):
            path = anchor.joinpath(*rel)
            if not path.is_file():
                continue
            try:
                spec = importlib.util.spec_from_file_location("bsai_vidu_s3_lighting_looks", path)
                module = importlib.util.module_from_spec(spec)
                # dataclass 要靠 sys.modules 解析字符串注解，先登记再执行
                sys.modules["bsai_vidu_s3_lighting_looks"] = module
                spec.loader.exec_module(module)
            except Exception as exc:  # noqa: BLE001
                _log(f"光影档模块加载失败：{path}（{exc}）")
                continue
            _LIGHTING_MODULE = module
            return module
    _log("没找到 Vidu-S3/director/lighting_looks.py，光影档下拉只保留“关”")
    return None


def _lighting_choices() -> list[str]:
    module = lighting_module()
    return list(module.combos()) if module is not None else [LIGHTING_OFF]


def _resolve_local_path(text: str, kind: str = "dir", extra: list[Path] | None = None) -> str:
    """把 widget 里的路径解析成真实绝对路径。

    绝对路径原样返回（wsl/ssh 的 /home/... 也不动）；相对路径按 _path_anchors()
    依次拼接，命中第一个存在的就返回。一个都不存在时返回首选锚点下的位置，
    便于报错时看到它到底去哪儿找了。
    """
    t = str(text or "").strip().strip('"').strip("'")
    if not t:
        return ""
    t = os.path.expandvars(os.path.expanduser(t))
    if t.startswith("/"):
        return t  # POSIX 绝对路径（wsl/ssh 用），原样保留，不要被 Windows 侧改写
    p = Path(t)
    if p.is_absolute():
        return os.path.normpath(str(p))
    anchors = list(extra or []) + _path_anchors()
    cands = [a / p for a in anchors]
    hit = Path.is_dir if kind == "dir" else Path.is_file
    for c in cands:
        try:
            if hit(c):
                return os.path.normpath(str(c))
        except Exception:
            continue
    for c in cands:
        if c.exists():
            return os.path.normpath(str(c))
    return os.path.normpath(str(cands[0]))


def _normalize_duration(value: float, audio_seconds: float = 0.0) -> float:
    """官方要求：>=1s，按 0.5s 步进。向下取整，避免超出驱动音频长度。"""
    d = max(1.0, float(value))
    d = max(1.0, math.floor(d * 2) / 2.0)
    if audio_seconds and d > audio_seconds + 1e-6:
        _log(f"警告：目标时长 {d}s 超过驱动音频 {audio_seconds:.1f}s，尾部会缺语音")
    return d


# --------------------------------------------------------------------------
# 1. 引擎配置
# --------------------------------------------------------------------------

class BSAI_ViduS3_Engine:
    """选定 Vidu S3 引擎跑在哪台机器上。后续节点都吃它的输出。"""

    @classmethod
    def INPUT_TYPES(cls):
        cfg = make_engine()
        return {
            "required": {
                "backend": (["wsl", "ssh", "local", "comfyui"], {"default": cfg["backend"],
                                                             "tooltip": "comfyui = 在 ComfyUI 进程内直接调原生 Vidu S3 引擎（最快，无 WSL/9p 开销）"}),
                "engine_dir": ("STRING", {"default": cfg["engine_dir"],
                                          "tooltip": "官方仓库路径。可以填相对路径（相对 ComfyUI 根或其上一级），会按实际位置解析成绝对路径。仅 wsl/ssh 后端使用；backend=comfyui 时忽略（引擎直接跑在 ComfyUI 自己的 python 进程里）"}),
                "python": ("STRING", {"default": cfg["python"],
                                      "tooltip": "跑引擎的解释器。同样支持相对路径。仅 wsl/ssh 后端使用；comfyui 后端用的是 ComfyUI 自带的 python.exe"}),
            },
            "optional": {
                "wsl_distro": ("STRING", {"default": cfg["wsl_distro"]}),
                "ssh_host": ("STRING", {"default": cfg["ssh_host"]}),
                "ssh_port": ("INT", {"default": int(cfg["ssh_port"]), "min": 1, "max": 65535}),
                "model_root": ("STRING", {"default": cfg["model_root"]}),
                "nproc": ("INT", {"default": int(cfg["nproc"]), "min": 1, "max": 8,
                                  "tooltip": "1 = 单卡模式（需先打 single_gpu 补丁）；4 = 官方多卡"}),
                "text_encoder_device": (["cuda", "cpu"], {"default": cfg["text_encoder_device"],
                                                          "tooltip": "单卡时把 9B T5Gemma 放 cpu，省 18GB 显存"}),
                "timeout_sec": ("INT", {"default": int(cfg["timeout"]), "min": 60, "max": 86400}),
                "gpu_blocks": ("INT", {"default": int(cfg.get("gpu_blocks", 0)), "min": 0, "max": 64,
                                       "tooltip": "0 = 全驻留；显存紧就填 12~16（块级卸载，权重换入换出，数值不变）"}),
            },
        }

    RETURN_TYPES = ("VIDU_S3_ENGINE",)
    RETURN_NAMES = ("engine",)
    FUNCTION = "build"
    CATEGORY = NODE_CATEGORY

    def build(self, backend, engine_dir, python, wsl_distro="", ssh_host="",
              ssh_port=22, model_root="", nproc=4, text_encoder_device="cuda", timeout_sec=7200,
              gpu_blocks=0):
        raw_dir, raw_py = engine_dir.strip(), python.strip()
        engine_dir = _resolve_local_path(raw_dir, "dir")
        python = _resolve_local_path(raw_py, "file")
        if raw_dir and raw_dir != engine_dir:
            _log(f"engine_dir 相对路径解析：{raw_dir} -> {engine_dir}")
        if raw_py and raw_py != python:
            _log(f"python 相对路径解析：{raw_py} -> {python}")
        engine = make_engine(
            backend=backend,
            engine_dir=engine_dir.strip(),
            python=python.strip(),
            wsl_distro=wsl_distro.strip(),
            ssh_host=ssh_host.strip(),
            ssh_port=int(ssh_port),
            model_root=model_root.strip(),
            nproc=int(nproc),
            text_encoder_device=text_encoder_device,
            timeout=int(timeout_sec),
            gpu_blocks=int(gpu_blocks),
        )
        mode = "单卡" if engine["nproc"] == 1 else f"{engine['nproc']} 卡"
        blocks = "全驻留" if not engine.get("gpu_blocks") else f"常驻 {engine['gpu_blocks']} 块"
        if engine["backend"] == "comfyui":
            from .bsai_comfyui_bridge import available, describe_models

            ok, detail = available()
            _log(f"引擎后端 = comfyui（ComfyUI 进程内）· {detail}")
            _log(f"实际解释器 = {sys.executable}")
            _log(f"仓库目录 = {engine.get('engine_dir') or '未填'}（comfyui 后端只作参考，真正被 import 的是上面这个解释器里的 vidus3 包）")
            _log("注意：comfyui 后端只读本机 NTFS 权重，engine_dir / python / nproc / gpu_blocks / text_encoder_device 这五项不生效")
            _log(describe_models(engine.get("model_root") or ""))
            if not ok:
                _log("comfyui 后端不可用，Avatar/Editing 会直接报错；把 backend 改回 wsl 可退回旧链路")
        else:
            _log(f"引擎后端 = {engine['backend']} @ {engine['engine_dir']}（{mode}，{blocks}，"
                 f"文本编码器 {engine['text_encoder_device']}）")
            _log(f"权重根 = {engine.get('model_root_backend') or engine.get('model_root')}")
        return (engine,)


# --------------------------------------------------------------------------
# 2. 环境自检
# --------------------------------------------------------------------------

class BSAI_ViduS3_Probe:
    """开跑前先查：卡数 / 显存 / torch.cuda / 权重登录 / 磁盘。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "engine": ("VIDU_S3_ENGINE",),
                "variant": (list(VARIANTS), {"default": "mini"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "run"
    CATEGORY = NODE_CATEGORY
    OUTPUT_NODE = True

    def run(self, engine, variant):
        if engine.get("backend") == "comfyui":
            from .bsai_comfyui_bridge import available, describe_models

            ok, detail = available()
            head = f"Vidu S3 环境自检（backend=comfyui 进程内, variant={variant}）"
            body = ("✅ ComfyUI 原生引擎可用：" + detail) if ok else ("❌ " + detail)
            report = f"{head}\n{body}\n\n" + describe_models(engine.get("model_root") or "")
            print(report)
            return {"ui": {"text": [report]}, "result": (report,)}

        report = probe(engine, variant)
        print(report)
        return {"ui": {"text": [report]}, "result": (report,)}


# --------------------------------------------------------------------------
# 3. 提示词时间轴
# --------------------------------------------------------------------------

class BSAI_ViduS3_PromptTimeline:
    """
    把分段描述编译成官方引擎认的 timeline JSON。

    每行一段，写法：``起始-结束 | 描述``
        0-5 | 角色微笑着抬头，镜头缓缓推近
        5-10 | 拿起红色折扇展开，镜头固定
    留空结束时间会顺延到总时长。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "segments": ("STRING", {"multiline": True, "default": "0-5 | 角色正面看向镜头，自然微笑，轻微点头\n5-10 | 抬手展示手中道具，镜头轻微右移"}),
                "duration": ("FLOAT", {"default": 10.0, "min": 1.0, "max": 300.0, "step": 0.5}),
            },
            "optional": {
                "style": ("STRING", {"multiline": True, "default": ""}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt_timeline",)
    FUNCTION = "compile"
    CATEGORY = NODE_CATEGORY

    def compile(self, segments, duration, style=""):
        segs = []
        for raw in (segments or "").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "|" not in line:
                raise ValueError(f"分段缺少 '|'：{line}")
            rng, text = line.split("|", 1)
            rng, text = rng.strip(), text.strip()
            if "-" in rng:
                a, b = rng.split("-", 1)
                start, end = float(a), float(b)
            else:
                start, end = float(rng), float(duration)
            if end <= start:
                raise ValueError(f"分段结束时间必须大于起始：{line}")
            segs.append((start, end, text))

        if not segs:
            raise ValueError("时间轴为空")
        segs.sort(key=lambda s: s[0])
        for i in range(1, len(segs)):
            if segs[i][0] < segs[i - 1][1] - 1e-6:
                raise ValueError(f"分段重叠：{segs[i - 1][1]}s 与 {segs[i][0]}s")

        if style.strip():
            segs = [(s, e, f"{t}，{style.strip()}") for s, e, t in segs]

        payload = [{"start": s, "end": e, "prompt": t} for s, e, t in segs]
        out = json.dumps(payload, ensure_ascii=False, indent=2)
        _log(f"时间轴 {len(payload)} 段 / {duration}s")
        return (out,)


# --------------------------------------------------------------------------
# 4. Avatar：一张肖像 + 驱动音频 -> 数字人视频
# --------------------------------------------------------------------------

class BSAI_ViduS3_Avatar:
    """Vidu S3-Avatar 离线推理：肖像 + 语音 + 提示词时间轴 -> mp4。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "engine": ("VIDU_S3_ENGINE",),
                "image": ("IMAGE",),
                "audio": ("AUDIO",),
                "prompt": ("STRING", {"multiline": True, "default": "角色正面看向镜头，自然说话，手势配合语义"}),
                "variant": (list(VARIANTS), {"default": "mini"}),
                "duration": ("FLOAT", {"default": 10.0, "min": 1.0, "max": 300.0, "step": 0.5}),
            },
            "optional": {
                "reference_image": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "vidu_s3_avatar"}),
                "resolution": (list(_COMFYUI_RESOLUTIONS), {"default": "512",
                                                       "tooltip": "仅 comfyui 后端：384 = 快档，512 = 正片"}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0x7FFFFFFF, "tooltip": "仅 comfyui 后端"}),
                "placement": (list(_COMFYUI_PLACEMENTS), {"default": "auto", "tooltip": "仅 comfyui 后端：auto 让引擎按显存动态铺"}),
                "attention": (list(_COMFYUI_ATTENTION), {"default": "auto", "tooltip": "仅 comfyui 后端：auto 在本机命中 sage_triton"}),
                "precision": (list(_COMFYUI_PRECISION), {"default": "quantized", "tooltip": "quantized=原生默认（pro 自动 W4A8、mini 走 INT8）；bf16=全精度；int4=W4A8 INT4（pro 权重，任意后端都生效）；int6 仅 comfyui 单卡 mini 的内存内压缩"}),
            },
        }

    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("video_path", "frames")
    FUNCTION = "run"
    CATEGORY = NODE_CATEGORY

    def run(self, engine, image, audio, prompt, variant, duration,
            reference_image=None, filename_prefix="vidu_s3_avatar",
            resolution="512", seed=42, placement="auto", attention="auto", precision="quantized"):
        name = _job_name("avatar", variant)
        work = _job_temp(name)

        img_path = tensor_to_png(image, work / "portrait.png")
        wav_path = audio_to_wav(audio, work / "speech.wav")
        dur = _normalize_duration(duration, audio_duration(audio))

        prompt_text = (prompt or "").strip()
        if not prompt_text:
            raise ValueError("Avatar 需要 prompt 或 prompt 时间轴，不能为空")

        if engine.get("backend") == "comfyui":
            return self._run_comfyui(engine, variant, prompt_text, img_path, wav_path, dur,
                                work, reference_image, filename_prefix,
                                resolution, seed, placement, attention, precision)

        args = ["--variant", variant, "--image", str(img_path),
                "--audio", str(wav_path), "--duration", str(dur)]
        args += gemm_backend_args(precision)
        if prompt_text.lstrip().startswith("["):
            pf = work / "prompt.json"
            pf.write_text(prompt_text, encoding="utf-8")
            json.loads(prompt_text)  # 提前校验，坏 JSON 不要浪费一次多卡启动
            args += ["--prompt-file", str(pf)]
        else:
            args += ["--prompt", prompt_text]

        if reference_image is not None:
            ref = tensor_to_png(reference_image, work / "reference.png")
            refs = work / "references.json"
            refs.write_text(json.dumps([{"start": 0, "images": [ref.name]}], ensure_ascii=False),
                            encoding="utf-8")
            args += ["--reference-timeline", str(refs)]

        if engine.get("model_root"):
            args += ["--model-root", engine["model_root"]]

        local_out = OUTPUT_ROOT / f"{filename_prefix}_{name}.mp4"
        out = run_offline(engine, "avatar", args, name, local_out, on_line=_log)
        _log(f"成片 -> {out}")
        return (str(out), _frames_or_placeholder(out))

    def _run_comfyui(self, engine, variant, prompt_text, img_path, wav_path, dur, work,
                reference_image, filename_prefix, resolution, seed,
                placement, attention, precision):
        """走 comfyui 进程内引擎：同一套推理，但不再经 WSL 子进程和 /mnt/g 读权重。"""
        from .bsai_comfyui_bridge import run_job

        refs = []
        if reference_image is not None:
            refs.append(str(tensor_to_png(reference_image, work / "reference.png")))
            _log("参考图按原生规则挂在 0s；提示词里用 <Image1> 指代它")

        out_path = OUTPUT_ROOT / f"{filename_prefix}_{_job_name('avatar', variant)}.mp4"
        out, _report = run_job(
            task="avatar",
            variant=variant,
            model_root=engine.get("model_root") or "",
            out_path=out_path,
            prompt=prompt_text,
            image=img_path,
            audio=wav_path,
            references=refs,
            duration=dur,
            resolution=resolution,
            seed=seed,
            placement=placement,
            attention=attention,
            precision=precision,
            text_device="cuda" if engine.get("text_encoder_device") == "cuda" else "auto",
            on_line=_log,
        )
        return (str(out), _frames_or_placeholder(out))


# --------------------------------------------------------------------------
# 5. Editing：源视频 + 指令（+ 最多 2 张参考）-> 改后的视频
# --------------------------------------------------------------------------

class BSAI_ViduS3_Editing:
    """Vidu S3-Editing 离线推理：源片 + 编辑指令 -> 保持原运动的改写视频。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "engine": ("VIDU_S3_ENGINE",),
                "prompt": ("STRING", {"multiline": True, "default": "把人物外套换成图中的米色西装，麦克风换成一支向日葵"}),
                "variant": (list(VARIANTS), {"default": "mini"}),
            },
            "optional": {
                "source_frames": ("IMAGE",),
                "source_video_path": ("STRING", {"default": "",
                                                 "tooltip": "源视频。只写文件名（如 vidu_edit_source.mp4）会先去 ComfyUI input 目录找；也可写相对/绝对路径"}),
                "fps": ("FLOAT", {"default": 25.0, "min": 1.0, "max": 120.0, "step": 1.0}),
                "duration": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 300.0, "step": 0.5,
                                       "tooltip": "0 = 处理整段源视频"}),
                "reference_image_1": ("IMAGE",),
                "reference_image_2": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "vidu_s3_editing"}),
                "resolution": (list(_COMFYUI_RESOLUTIONS), {"default": "512",
                                                       "tooltip": "仅 comfyui 后端：384 = 快档，512 = 正片"}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0x7FFFFFFF, "tooltip": "仅 comfyui 后端"}),
                "placement": (list(_COMFYUI_PLACEMENTS), {"default": "auto", "tooltip": "仅 comfyui 后端"}),
                "attention": (list(_COMFYUI_ATTENTION), {"default": "auto", "tooltip": "仅 comfyui 后端"}),
                "precision": (list(_COMFYUI_PRECISION), {"default": "quantized", "tooltip": "quantized=原生默认（pro 自动 W4A8、mini 走 INT8）；bf16=全精度；int4=W4A8 INT4（pro 权重，任意后端都生效）；int6 仅 comfyui 单卡 mini"}),
                "lighting_look": (list(_lighting_choices()), {
                    "default": LIGHTING_OFF,
                    "tooltip": "电影光影档：命中后直接用该档的六段式 caption 打光，"
                               "只改光照不改场景/身份/机位；纯打光档不能和参考图同时使用"}),
            },
        }

    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("video_path", "frames")
    FUNCTION = "run"
    CATEGORY = NODE_CATEGORY

    def run(self, engine, prompt, variant, source_frames=None,
            source_video_path="", fps=25.0, duration=0.0,
            reference_image_1=None, reference_image_2=None,
            filename_prefix="vidu_s3_editing",
            resolution="512", seed=42, placement="auto", attention="auto", precision="quantized",
            lighting_look=LIGHTING_OFF):
        name = _job_name("editing", variant)
        work = _job_temp(name)

        src_path = (source_video_path or "").strip()
        if src_path:
            # 允许只写文件名（默认先去 ComfyUI input 目录找），也允许写相对路径
            extra: list[Path] = []
            try:
                import folder_paths
                extra.append(Path(folder_paths.get_input_directory()))
            except Exception:
                pass
            src_path = _resolve_local_path(src_path, "file", extra)
            if not Path(src_path).is_file():
                raise FileNotFoundError(f"source_video_path 不存在：{src_path}")
            video_arg = src_path
        elif source_frames is not None:
            video_arg = str(frames_to_mp4(source_frames, work / "source.mp4", fps=fps))
        else:
            raise ValueError("Editing 需要 source_frames 或 source_video_path 其中之一")

        refs = [img for img in (reference_image_1, reference_image_2) if img is not None]

        module = lighting_module()
        try:
            look = module.get(lighting_look) if module is not None else None
        except KeyError:
            raise ValueError(f"未知光影档：{lighting_look}") from None
        if look is not None:
            if refs:
                raise ValueError(
                    f"光影档「{look.label}」是纯打光指令，不与参考图同跑：先清空两张参考图，"
                    "或改用文字提示词描述换装/换景"
                )
            prompt_text = look.caption
            _log(f"光影档「{look.label}」→ 六段式 caption（{len(prompt_text)} 字符），widget 里的提示词不参与")
        else:
            prompt_text = (prompt or "").strip()
        if not prompt_text:
            raise ValueError("Editing 需要一条静态编辑指令，或选一档电影光影")

        pf = work / "edit.txt"
        pf.write_text(prompt_text, encoding="utf-8")

        if engine.get("backend") == "comfyui":
            from .bsai_comfyui_bridge import run_job

            ref_paths = [str(tensor_to_png(ref, work / f"reference_{i}.png"))
                         for i, ref in enumerate(refs, start=1)]
            if ref_paths:
                _log(f"{len(ref_paths)} 张参考图按顺序对应提示词里的 <Image1>/<Image2>")
            out_path = OUTPUT_ROOT / f"{filename_prefix}_{_job_name('editing', variant)}.mp4"
            out, _report = run_job(
                task="editing",
                variant=variant,
                model_root=engine.get("model_root") or "",
                out_path=out_path,
                prompt=prompt_text,
                video=video_arg,
                references=ref_paths,
                duration=(_normalize_duration(duration) if duration and duration > 0 else None),
                resolution=resolution,
                seed=seed,
                placement=placement,
                attention=attention,
                precision=precision,
                text_device="cuda" if engine.get("text_encoder_device") == "cuda" else "auto",
                on_line=_log,
            )
            return (str(out), _frames_or_placeholder(out))

        args = ["--variant", variant, "--video", str(video_arg), "--prompt-file", str(pf)]
        args += gemm_backend_args(precision)

        for i, ref in enumerate(refs, start=1):
            args += ["--reference-image", str(tensor_to_png(ref, work / f"reference_{i}.png"))]

        if duration and duration > 0:
            args += ["--duration", str(_normalize_duration(duration))]

        if engine.get("model_root"):
            args += ["--model-root", engine["model_root"]]

        local_out = OUTPUT_ROOT / f"{filename_prefix}_{name}.mp4"
        out = run_offline(engine, "editing", args, name, local_out, on_line=_log)
        _log(f"成片 -> {out}")
        return (str(out), _frames_or_placeholder(out))


class BSAI_ViduS3_VideoOut:
    """把 Vidu S3 成片当成**视频**输出，而不是一格格预览帧。

    Avatar 产出的 mp4 本身就带 AAC 音轨（口型驱动声），Editing 产出的 mp4 继承
    源片音轨。所以这里不做任何重编码，只做两件事：

    1. 确保文件落在 ``output/vidu_s3/``（ComfyUI 的静态目录，前端能取到）；
    2. 按 ComfyUI 的 ``PreviewVideo`` 结构返回 UI，前端会用带播放条的 ``<video>``
       渲染，声音直接能放。

    `frames` 那条 IMAGE 输出仍然保留在 Avatar/Editing 节点上，想接 VideoHelperSuite
    或逐帧处理随时可以接，但默认出口是能播的视频文件。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_path": ("STRING", {"forceInput": True}),
                "filename_prefix": ("STRING", {"default": "vidu_s3_final"}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("video_path",)
    FUNCTION = "export"
    CATEGORY = NODE_CATEGORY
    OUTPUT_NODE = True

    def export(self, video_path, filename_prefix="vidu_s3_final"):
        src = Path(str(video_path).strip())
        if not src.is_file():
            raise FileNotFoundError(f"成片不存在：{src}")

        target_dir = OUTPUT_ROOT
        target_dir.mkdir(parents=True, exist_ok=True)
        try:
            already = src.resolve().parent == target_dir.resolve()
        except OSError:
            already = False

        if already:
            final = src
        else:
            prefix = (filename_prefix or "vidu_s3_final").strip() or "vidu_s3_final"
            final = target_dir / f"{prefix}_{time.strftime('%Y%m%d-%H%M%S')}{src.suffix or '.mp4'}"
            shutil.copy2(src, final)
            _log(f"成片归档 -> {final}")

        size_mb = final.stat().st_size / 1024 / 1024
        _log(f"输出视频（含音轨，{size_mb:.2f} MB）：{final.name}")

        return {
            "ui": {
                "images": [{"filename": final.name, "subfolder": "vidu_s3", "type": "output"}],
                "animated": (True,),
            },
            "result": (str(final),),
        }


class BSAI_ViduS3_Live:
    """实时数字人：麦克风说话 → 引擎逐帧回画面（直播带货那一套）。

    和 Avatar 节点的区别：Avatar 是"一段音频进、一段 mp4 出"；这里是**会话**——
    执行一次节点就开一个网页面板，面板里选首帧、传参考图、开麦克风，说完一句
    画面就跟一句。会话活到 ComfyUI 重启或你点"结束会话"为止。

    参考图就是带货的商品图：Avatar 会话最多 3 张，提示词里写 ``<Image1>``、
    ``<Image2>`` 指代；面板里还能继续补传，合计不超过 3 张。节点这里接
    ``reference_images`` 是为了让"商品图从工作流来"——存好图、连上就带进会话，
    不用每次手点上传。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "engine": ("VIDU_S3_ENGINE",),
                "variant": (list(VARIANTS), {"default": "mini",
                                             "tooltip": "实时必须 backend=comfyui；pro 更稳但更吃显存"}),
                "resolution": (["384", "512", "768"], {"default": "384",
                                                       "tooltip": "384 = 实时首选（延迟最低），512 = 画质优先"}),
            },
            "optional": {
                "seed": ("INT", {"default": 42, "min": 0, "max": 0x7FFFFFFF}),
                "placement": (list(_COMFYUI_PLACEMENTS), {"default": "auto"}),
                "attention": (list(_COMFYUI_ATTENTION), {"default": "auto"}),
                "precision": (list(_COMFYUI_PRECISION), {"default": "quantized"}),
                "reference_images": ("IMAGE", {"tooltip": "商品/角色参考图，最多 3 张；也可在面板里上传"}),
                "asset_library": ("ASSET_LIBRARY", {"tooltip": "接 BSAI Asset Library Input 的输出：库里的图片按顺序当作参考图（最多 3 张），省掉 LoadImage+ImageBatch"}),
                "prompt": ("STRING", {"default": "", "multiline": True,
                                      "tooltip": "剧本/带货话术。执行后会自动填进面板的提示词框（用 <Image1>…<Image3> 指代资产库里的图）；留空就用面板里的默认文案。也可以从别的节点连线进来"}),
                "open_host": ("STRING", {"default": "127.0.0.1",
                                         "tooltip": "面板地址里的主机名，局域网给同事看就填本机 LAN IP；执行完会自动用默认浏览器弹出面板，填 none 则不自动弹窗"}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("session_url", "status")
    FUNCTION = "run"
    CATEGORY = NODE_CATEGORY
    OUTPUT_NODE = True

    def run(self, engine, variant, resolution="384", seed=42, placement="auto",
            attention="auto", precision="quantized", reference_images=None,
            asset_library=None, prompt="", open_host="127.0.0.1"):
        if engine.get("backend") != "comfyui":
            raise ValueError(
                "实时会话只支持 backend=comfyui：它要在 ComfyUI 进程内直接跑引擎。"
                "把引擎节点的 backend 改成 comfyui 再执行（wsl/ssh 后端是子进程，没法逐帧回传）。"
            )

        from .bsai_comfyui_live import base_url, issue, status as _status

        model = f"avatar-{variant}"
        refs = []
        # 参考图两个入口，按“资产库优先、再 IMAGE 批次”的顺序排，合计上限 3 张
        lib_imgs = []
        if isinstance(asset_library, dict):
            for item in asset_library.get("images") or []:
                p = item.get("path") if isinstance(item, dict) else item
                if p:
                    lib_imgs.append(str(p))
        elif isinstance(asset_library, (list, tuple)):
            lib_imgs = [str(item.get("path") if isinstance(item, dict) else item) for item in asset_library]
        lib_imgs = [p for p in lib_imgs if p]
        lib_missing = 0
        if lib_imgs:
            from .bsai_comfyui_live import paths_to_data_urls

            want = lib_imgs[:3]
            got = paths_to_data_urls(want)
            lib_missing = len(want) - len(got)
            refs.extend(got)
            _log(f"资产库带入 {len(got)} 张参考图" + ("（超出 3 张，只取前 3）" if len(lib_imgs) > 3 else ""))
            if lib_missing:
                _log(f"资产库里有 {lib_missing} 张图在磁盘上找不到，已跳过：检查 input/bsai_assets/images/ 是否还有这些文件")
        if reference_images is not None and len(refs) < 3:
            from .bsai_comfyui_live import tensor_to_data_urls

            more = tensor_to_data_urls(reference_images)
            room = 3 - len(refs)
            if len(more) > room:
                _log(f"参考图合计上限 3 张：资产库已占 {len(refs)} 张，IMAGE 批次只取前 {room} 张")
                more = more[:room]
            refs.extend(more)
        if len(refs) > 3:
            refs = refs[:3]

        ticket, hub = issue(
            model_root=engine.get("model_root") or "",
            model=model,
            resolution=resolution,
            seed=seed,
            placement=placement,
            attention=attention,
            precision=precision,
            text_device="cuda" if engine.get("text_encoder_device") == "cuda" else "auto",
            preset_refs=refs,
            preset_prompt=(prompt or "").strip(),
        )

        port = 8181
        try:
            from server import PromptServer  # type: ignore

            port = getattr(PromptServer.instance, "port", port) or port
        except Exception:  # noqa: BLE001
            pass
        url = base_url(ticket, host=(open_host or "127.0.0.1").strip(), port=port)
        preset_prompt = (prompt or "").strip()
        if preset_prompt:
            # 把话术塞进地址里，面板加载时自动填进提示词框（?pp=base64url）
            import base64

            token = base64.urlsafe_b64encode(preset_prompt.encode("utf-8")).decode().rstrip("=")
            url = f"{url}{'&' if '?' in url else '?'}pp={token}"
            if len(url) > 7000:
                _log(f"提示词太长（{len(preset_prompt)} 字），地址可能被浏览器截断；建议压到 2000 字以内")

        # 面板弹窗：不依赖前端 JS，直接让系统默认浏览器打开（open_host 填 none 可关闭）
        _host = (open_host or "").strip()
        if _host and _host.lower() not in ("none", "off", "0", "no"):
            try:
                import threading
                import webbrowser

                threading.Timer(
                    0.6, lambda u=url: webbrowser.open(u, new=2)
                ).start()
            except Exception as exc:  # noqa: BLE001
                _log(f"自动打开实时面板失败：{exc}")

        head = f"实时会话已开：{model} @ {resolution} · 精度 {precision}"
        tips = [
            "在浏览器打开上面的地址（或点节点里的面板），允许麦克风和摄像头。",
            "面板里选首帧 → 开麦克风说话（提示词框已按工作流填好）。",
            "结束请在面板点“结束会话”，或重新执行本节点开新会话。",
        ]
        if preset_prompt:
            tips.insert(1, f"提示词已从工作流带入（{len(preset_prompt)} 字），面板打开即填好，可直接改。")
        if refs:
            tips.insert(1, f"已从工作流带入 {len(refs)} 张参考图，提示词里用 <Image1>…<Image{len(refs)}> 指代。")
        if lib_missing:
            tips.insert(1, f"⚠ 资产库有 {lib_missing} 张图找不到文件（已被跳过），检查 input/bsai_assets/images/。")
        status = "\n".join([head, f"状态：{_status(ticket)}"] + tips)
        print(status)
        return {"ui": {"live_url": [url], "text": [status]}, "result": (url, status)}


# 实时面板的路由必须在 ComfyUI 起服务之前挂上去（启动后 router 会 frozen），
# 所以这里在 import 阶段就注册一次；失败也不影响离线节点。
try:  # noqa: SIM105
    from .bsai_comfyui_live import register as _register_live

    _register_live()
except Exception:  # noqa: BLE001
    pass


NODE_CLASS_MAPPINGS = {
    "BSAI_ViduS3_Engine": BSAI_ViduS3_Engine,
    "BSAI_ViduS3_Probe": BSAI_ViduS3_Probe,
    "BSAI_ViduS3_PromptTimeline": BSAI_ViduS3_PromptTimeline,
    "BSAI_ViduS3_Avatar": BSAI_ViduS3_Avatar,
    "BSAI_ViduS3_Editing": BSAI_ViduS3_Editing,
    "BSAI_ViduS3_VideoOut": BSAI_ViduS3_VideoOut,
    "BSAI_ViduS3_Live": BSAI_ViduS3_Live,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BSAI_ViduS3_Engine": "BSAI Vidu S3 引擎 (后端配置)",
    "BSAI_ViduS3_Probe": "BSAI Vidu S3 环境自检",
    "BSAI_ViduS3_PromptTimeline": "BSAI Vidu S3 提示词时间轴",
    "BSAI_ViduS3_Avatar": "BSAI Vidu S3 Avatar (数字人)",
    "BSAI_ViduS3_Editing": "BSAI Vidu S3 Editing (视频改写)",
    "BSAI_ViduS3_VideoOut": "BSAI Vidu S3 成片输出 (视频/带音轨)",
    "BSAI_ViduS3_Live": "BSAI Vidu S3 实时数字人 (麦克风对话/带货)",
}


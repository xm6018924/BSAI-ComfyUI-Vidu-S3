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
import math
import shutil
import time
from pathlib import Path

from .vidu_s3_engine import VARIANTS, make_engine, probe, run_offline
from .vidu_s3_media import (
    audio_duration,
    audio_to_wav,
    frames_to_mp4,
    mp4_to_frames,
    tensor_to_png,
)

NODE_CATEGORY = "BSAI/ViduS3"

try:  # ComfyUI 内运行时才有
    import folder_paths

    OUTPUT_ROOT = Path(folder_paths.get_output_directory()) / "vidu_s3"
    TEMP_ROOT = Path(folder_paths.get_temp_directory()) / "vidu_s3"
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
                "backend": (["wsl", "ssh", "local"], {"default": cfg["backend"]}),
                "engine_dir": ("STRING", {"default": cfg["engine_dir"]}),
                "python": ("STRING", {"default": cfg["python"]}),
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
            },
        }

    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("video_path", "frames")
    FUNCTION = "run"
    CATEGORY = NODE_CATEGORY

    def run(self, engine, image, audio, prompt, variant, duration,
            reference_image=None, filename_prefix="vidu_s3_avatar"):
        name = _job_name("avatar", variant)
        work = _job_temp(name)

        img_path = tensor_to_png(image, work / "portrait.png")
        wav_path = audio_to_wav(audio, work / "speech.wav")
        dur = _normalize_duration(duration, audio_duration(audio))

        prompt_text = (prompt or "").strip()
        if not prompt_text:
            raise ValueError("Avatar 需要 prompt 或 prompt 时间轴，不能为空")

        args = ["--variant", variant, "--image", str(img_path),
                "--audio", str(wav_path), "--duration", str(dur)]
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
        frames = mp4_to_frames(out)
        if frames is None:
            import torch

            frames = torch.zeros((1, 64, 64, 3))
            _log("提示：成片无法解码为帧（缺 av），仅返回路径")
        return (str(out), frames)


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
                "source_video_path": ("STRING", {"default": ""}),
                "fps": ("FLOAT", {"default": 25.0, "min": 1.0, "max": 120.0, "step": 1.0}),
                "duration": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 300.0, "step": 0.5,
                                       "tooltip": "0 = 处理整段源视频"}),
                "reference_image_1": ("IMAGE",),
                "reference_image_2": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "vidu_s3_editing"}),
            },
        }

    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("video_path", "frames")
    FUNCTION = "run"
    CATEGORY = NODE_CATEGORY

    def run(self, engine, prompt, variant, source_frames=None,
            source_video_path="", fps=25.0, duration=0.0,
            reference_image_1=None, reference_image_2=None,
            filename_prefix="vidu_s3_editing"):
        name = _job_name("editing", variant)
        work = _job_temp(name)

        src_path = (source_video_path or "").strip()
        if src_path:
            if not Path(src_path).is_file():
                raise FileNotFoundError(f"source_video_path 不存在：{src_path}")
            video_arg = src_path
        elif source_frames is not None:
            video_arg = str(frames_to_mp4(source_frames, work / "source.mp4", fps=fps))
        else:
            raise ValueError("Editing 需要 source_frames 或 source_video_path 其中之一")

        prompt_text = (prompt or "").strip()
        if not prompt_text:
            raise ValueError("Editing 需要一条静态编辑指令")
        pf = work / "edit.txt"
        pf.write_text(prompt_text, encoding="utf-8")

        args = ["--variant", variant, "--video", str(video_arg), "--prompt-file", str(pf)]

        refs = [img for img in (reference_image_1, reference_image_2) if img is not None]
        for i, ref in enumerate(refs, start=1):
            args += ["--reference-image", str(tensor_to_png(ref, work / f"reference_{i}.png"))]

        if duration and duration > 0:
            args += ["--duration", str(_normalize_duration(duration))]

        if engine.get("model_root"):
            args += ["--model-root", engine["model_root"]]

        local_out = OUTPUT_ROOT / f"{filename_prefix}_{name}.mp4"
        out = run_offline(engine, "editing", args, name, local_out, on_line=_log)
        _log(f"成片 -> {out}")
        frames = mp4_to_frames(out)
        if frames is None:
            import torch

            frames = torch.zeros((1, 64, 64, 3))
            _log("提示：成片无法解码为帧（缺 av），仅返回路径")
        return (str(out), frames)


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


NODE_CLASS_MAPPINGS = {
    "BSAI_ViduS3_Engine": BSAI_ViduS3_Engine,
    "BSAI_ViduS3_Probe": BSAI_ViduS3_Probe,
    "BSAI_ViduS3_PromptTimeline": BSAI_ViduS3_PromptTimeline,
    "BSAI_ViduS3_Avatar": BSAI_ViduS3_Avatar,
    "BSAI_ViduS3_Editing": BSAI_ViduS3_Editing,
    "BSAI_ViduS3_VideoOut": BSAI_ViduS3_VideoOut,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BSAI_ViduS3_Engine": "BSAI Vidu S3 引擎 (后端配置)",
    "BSAI_ViduS3_Probe": "BSAI Vidu S3 环境自检",
    "BSAI_ViduS3_PromptTimeline": "BSAI Vidu S3 提示词时间轴",
    "BSAI_ViduS3_Avatar": "BSAI Vidu S3 Avatar (数字人)",
    "BSAI_ViduS3_Editing": "BSAI Vidu S3 Editing (视频改写)",
    "BSAI_ViduS3_VideoOut": "BSAI Vidu S3 成片输出 (视频/带音轨)",
}
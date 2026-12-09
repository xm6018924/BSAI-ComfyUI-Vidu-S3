"""
素材编解码：ComfyUI 张量 <-> Vidu S3 引擎要的文件
=================================================

引擎只认文件（png / wav / mp4），ComfyUI 里流动的是张量与 AUDIO dict，
这一层负责在两者之间做无损转换。优先用 ComfyUI 自带依赖（torch / Pillow / av），
不额外拉第三方包。
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------
# 图片
# --------------------------------------------------------------------------

def tensor_to_png(image, path: Path) -> Path:
    """IMAGE [B,H,W,C] float 0..1 -> 取首帧存 PNG。"""
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if image is None:
        raise ValueError("image 输入为空")
    arr = image[0] if getattr(image, "dim", lambda: 0)() == 4 else image
    arr = arr.detach().cpu().float().numpy()
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)
    return path


# --------------------------------------------------------------------------
# 音频
# --------------------------------------------------------------------------

def audio_to_wav(audio: dict, path: Path, target_sr: int | None = None) -> Path:
    """
    ComfyUI AUDIO {"waveform": [B,C,N], "sample_rate": int} -> 16bit PCM WAV。

    默认保持原采样率不重采样：引擎侧 ``load_audio`` 会自己用 soundfile 读入并
    一次性重采样到 48k。这里再降一次采样会二次损失音质（DAC 音频 token 很敏感）。
    只有显式传 ``target_sr`` 时才在这里重采样。
    """
    if not isinstance(audio, dict) or "waveform" not in audio:
        raise ValueError("audio 输入不是 ComfyUI AUDIO 结构")

    wav = audio["waveform"]
    sr = int(audio.get("sample_rate") or 48000)
    wav = wav.detach().cpu().float().numpy() if hasattr(wav, "detach") else np.asarray(wav, dtype=np.float32)
    if wav.ndim == 3:
        wav = wav[0]                      # 去 batch
    if wav.ndim == 1:
        wav = wav[None, :]
    if wav.shape[0] > 1:
        wav = wav.mean(axis=0, keepdims=True)  # 混单声道

    if target_sr and sr != target_sr:
        # 线性重采样，够用且零依赖
        n_out = int(round(wav.shape[-1] * target_sr / sr))
        if n_out > 0:
            idx = np.linspace(0, wav.shape[-1] - 1, n_out)
            wav = np.interp(idx, np.arange(wav.shape[-1]), wav[0])[None, :]
        sr = target_sr

    pcm = np.clip(wav[0], -1.0, 1.0)
    pcm = (pcm * 32767.0).astype("<i2")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sr)
        fh.writeframes(pcm.tobytes())
    return path


def audio_duration(audio: dict) -> float:
    try:
        wav = audio["waveform"]
        sr = int(audio.get("sample_rate") or 16000)
        n = wav.shape[-1]
        return float(n) / float(sr)
    except Exception:  # noqa: BLE001
        return 0.0


# --------------------------------------------------------------------------
# 视频
# --------------------------------------------------------------------------

def frames_to_mp4(frames, path: Path, fps: float = 25.0) -> Path:
    """IMAGE [N,H,W,C] -> mp4（Editing 的源片入口用）。"""
    import av

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = frames.detach().cpu().float().numpy()
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)

    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=int(round(fps)))
        stream.width = arr.shape[2]
        stream.height = arr.shape[1]
        stream.pix_fmt = "yuv420p"
        for frame in arr:
            vf = av.VideoFrame.from_ndarray(frame, format="rgb24")
            for packet in stream.encode(vf):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def mp4_to_frames(path: Path, max_frames: int = 0):
    """mp4 -> IMAGE [N,H,W,C] float 0..1；解码失败返回 None。"""
    import torch

    try:
        import av
    except Exception:  # noqa: BLE001
        return None

    frames = []
    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            for frame in container.decode(stream):
                frames.append(frame.to_ndarray(format="rgb24"))
                if max_frames and len(frames) >= max_frames:
                    break
    except Exception as exc:  # noqa: BLE001
        print(f"[ViduS3] 成片解码失败，仅返回路径: {exc}")
        return None

    if not frames:
        return None
    arr = np.stack(frames).astype(np.float32) / 255.0
    return torch.from_numpy(arr)
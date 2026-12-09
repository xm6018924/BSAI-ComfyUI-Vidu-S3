#!/usr/bin/env python3
"""BSAI 单卡冒烟：把 T5Gemma 换成随机 caption 特征，跑通 backbone→refiner→VAE→MP4。

用途：T5Gemma 9B 在 HF 上是 gated（需授权），拿不到它也能先验证
"单卡 24GB + 块级卸载 + int8 GEMM + sageattention(sm120) + 精修 + 解码 + 封装"整条链路。

用法（在 ~/Vidu-S3 下，用 .venv/bin/python）：
    VIDU_S3_GPU_BLOCKS=16 python single_gpu/bsai_avatar_smoke.py \
        --task avatar --variant mini --model-root ~/Vidu-S3/models \
        --image assets/avatar_example_image.png --audio assets/avatar_example_audio.wav \
        --prompt "a person talking to the camera" --duration 1 --output /tmp/smoke.mp4

环境变量：
    VIDU_S3_GPU_BLOCKS=16     常驻显存的 block 数（24 块总量下 16 常驻 + 8 换入换出）
    BSAI_STUB_TOKENS=24       伪造的 caption token 数
"""
from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("VIDU_S3_NPROC", "1")
os.environ.setdefault("VIDU_S3_TEXT_ENCODER_DEVICE", "cpu")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402

from engine.apps import validate_transformers as vt  # noqa: E402


class _StubTextEncoder:
    """替代 T5Gemma：形状对（[B,T,3584]、bf16），数值随机，仅用于打通链路。"""

    dim = 3584

    def __init__(self, path=None, device="cpu", dtype="bf16", pipeline_parallel=False) -> None:
        self.tokens = int(os.environ.get("BSAI_STUB_TOKENS", "24"))
        print(f"[stub-text] 用随机 caption 特征代替 T5Gemma：T={self.tokens} dim={self.dim}", flush=True)

    def encode(self, prompts, return_attention_mask: bool = True):
        n = 1 if isinstance(prompts, str) else len(prompts)
        gen = torch.Generator().manual_seed(20261208)
        hidden = torch.randn(n, self.tokens, self.dim, generator=gen, dtype=torch.float32).to(torch.bfloat16) * 0.05
        mask = torch.ones(n, self.tokens, dtype=torch.long)
        return hidden, mask

    def release(self) -> None:
        pass


def _wrap_infer() -> None:
    from engine.transformer.models.dense_backbone import ViduS3DenseBackbone

    original = ViduS3DenseBackbone.infer
    state = {"i": 0}

    def timed(self, request):
        state["i"] += 1
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        out = original(self, request)
        dt = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 1024**3
        alloc = torch.cuda.memory_allocated() / 1024**3
        free, total = torch.cuda.mem_get_info()
        print(f"[chunk {state['i']:02d}] mode={getattr(request, 'mode', '?')} {dt:.2f}s "
              f"peak={peak:.2f}GB alloc={alloc:.2f}GB free={free/1024**3:.1f}GB", flush=True)
        return out

    ViduS3DenseBackbone.infer = timed


def main() -> int:
    vt.T5GemmaTextEncoder = _StubTextEncoder
    _wrap_infer()
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"[env] {p.name} sm={torch.cuda.get_device_capability(0)} "
              f"vram={p.total_memory/1024**3:.1f}GB torch={torch.__version__}", flush=True)
        print(f"[env] GPU_BLOCKS={os.environ.get('VIDU_S3_GPU_BLOCKS')} "
              f"NPROC={os.environ.get('VIDU_S3_NPROC')} "
              f"TEXT_ENC={os.environ.get('VIDU_S3_TEXT_ENCODER_DEVICE')}", flush=True)
    t0 = time.time()
    try:
        vt.main()
    finally:
        print(f"[done] 总耗时 {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
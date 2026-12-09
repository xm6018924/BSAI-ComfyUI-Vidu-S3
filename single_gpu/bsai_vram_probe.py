"""BSAI Vidu S3 —— 纯加载显存探针（不跑推理）。

在 ~/Vidu-S3 下执行：
    VIDU_S3_GPU_BLOCKS=12 .venv/bin/python <此文件> \
        --model-root ~/Vidu-S3/models --role backbone --variant mini

用途：在跑完整链路之前，先量出 blockswap 之后 backbone / refiner 的实际驻留显存，
以及各档常驻块数是否装得下 24GB。
"""

from __future__ import annotations

import argparse
import gc
import os
import time
from pathlib import Path

import torch


def gib(value: int) -> float:
    return value / 1024 ** 3


def report(tag: str) -> None:
    torch.cuda.synchronize()
    alloc = torch.cuda.memory_allocated()
    peak = torch.cuda.max_memory_allocated()
    free, total = torch.cuda.mem_get_info()
    print(f"[{tag}] 已分配 {gib(alloc):.2f}GiB / 峰值 {gib(peak):.2f}GiB / "
          f"剩余 {gib(free):.2f}GiB / 总量 {gib(total):.2f}GiB", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--role", choices=("backbone", "refiner"), default="backbone")
    parser.add_argument("--variant", default="mini")
    parser.add_argument("--gemm-backend", default="int8")
    args = parser.parse_args()

    torch.cuda.init()
    print(f"GPU: {torch.cuda.get_device_name(0)}  sm={torch.cuda.get_device_capability(0)}", flush=True)
    print(f"VIDU_S3_GPU_BLOCKS={os.environ.get('VIDU_S3_GPU_BLOCKS', '(未设)')}", flush=True)
    report("初始")

    if args.role == "backbone":
        path = args.model_root / f"avatar-{args.variant}" / "backbone" / "quantized"
        options = {"role": "backbone", "variant": args.variant}
    else:
        path = args.model_root / "refiner" / "avatar" / "quantized"
        options = {"role": "refiner"}
    options.update({
        "path": str(path),
        "device": torch.device("cuda"),
        "dtype": "bf16",
        "gemm_backend": args.gemm_backend,
        "cp_group": None,
    })

    started = time.time()
    from engine.transformer import build_vidu_s3_model
    model = build_vidu_s3_model(options, task="avatar")
    print(f"构建耗时 {time.time() - started:.1f}s", flush=True)
    report("加载后")

    blocks = getattr(getattr(model, "model", model), "vidu_blocks", None)
    if blocks is not None and hasattr(blocks, "bsai_report"):
        print(blocks.bsai_report(), flush=True)
        if hasattr(blocks, "bsai_probe"):
            blocks.bsai_probe()

    del model
    gc.collect()
    torch.cuda.empty_cache()
    report("释放后")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
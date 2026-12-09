#!/usr/bin/env python3
"""
BSAI · Vidu S3 单卡改造补丁
===========================

把官方 4 卡离线推理链路改成可在 1 张卡上跑（Mini 优先）。只动并行/设备相关的
四类代码，不碰模型结构与 Triton 算子。

改动清单
--------
1. engine/apps/offline_inference.py
   "--nproc_per_node=4" 硬编码 -> 读环境变量 VIDU_S3_NPROC（默认 4）

2. engine/apps/validate_transformers.py
   a. dist.get_world_size() != 4 的硬校验 -> 允许 1 / 2 / 4
   b. cp_group / tp_group 只在 world>1 时注入（单卡时模型内部自动退化为 None）
   c. T5Gemma 的 pipeline_parallel 由 world>1 决定，并新增 --text-encoder-device
      （单卡时把 9B 文本编码器放 CPU，省掉 18GB 显存峰值）
   d. 文本编码器释放后显式 empty_cache

3. engine/apps/video_server.py / editing_server.py
   Studio 链路的 "--nproc_per_node", "4" -> 读 VIDU_S3_NPROC

用法
----
    python3 bsai_s3_single_patch.py --repo ~/Vidu-S3 --check
    python3 bsai_s3_single_patch.py --repo ~/Vidu-S3
    python3 bsai_s3_single_patch.py --repo ~/Vidu-S3 --revert
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PATCHES = [
    # (相对路径, 原文, 替换文, 说明)
    (
        "engine/apps/offline_inference.py",
        '               "--local-addr=127.0.0.1", "--nproc_per_node=4",',
        '               "--local-addr=127.0.0.1",\n'
        '               f"--nproc_per_node={os.environ.get(\'VIDU_S3_NPROC\', \'4\')}",',
        "offline_inference: nproc 可配",
    ),
    (
        "engine/apps/validate_transformers.py",
        "    text = T5GemmaTextEncoder(str(args.text_encoder), device=\"cuda\", dtype=\"bf16\", pipeline_parallel=True)",
        "    world = dist.get_world_size() if dist.is_initialized() else 1\n"
        "    text = T5GemmaTextEncoder(str(args.text_encoder), device=args.text_encoder_device, dtype=\"bf16\",\n"
        "                              pipeline_parallel=world > 1)",
        "validate: 文本编码器按卡数决定 PP，并允许落 CPU",
    ),
    (
        "engine/apps/validate_transformers.py",
        "    del hidden, mask\n    text.release()",
        "    del hidden, mask\n    text.release()\n    gc.collect()\n    torch.cuda.empty_cache()",
        "validate: 文本编码器释放后回收显存",
    ),
    (
        "engine/apps/validate_transformers.py",
        '    options["tp_group" if args.variant == "pro" else "cp_group"] = dist.group.WORLD',
        "    if dist.get_world_size() > 1:\n"
        '        options["tp_group" if args.variant == "pro" else "cp_group"] = dist.group.WORLD',
        "validate: 单卡不注入 backbone 并行组",
    ),
    (
        "engine/apps/validate_transformers.py",
        '        "device": device, "dtype": "bf16", "cp_group": dist.group.WORLD,\n    }, task=args.task)',
        '        "device": device, "dtype": "bf16",\n'
        '        "cp_group": dist.group.WORLD if dist.get_world_size() > 1 else None,\n    }, task=args.task)',
        "validate: 单卡不注入 refiner 并行组",
    ),
    (
        "engine/apps/validate_transformers.py",
        '    parser.add_argument("--cpu-threads", type=int, default=16)',
        '    parser.add_argument("--cpu-threads", type=int, default=16)\n'
        '    parser.add_argument("--text-encoder-device", default=os.environ.get("VIDU_S3_TEXT_ENCODER_DEVICE", "cuda"),\n'
        '                        help="BSAI: put the 9B T5Gemma on cpu to save VRAM on one card")',
        "validate: 新增 --text-encoder-device",
    ),
    (
        "engine/apps/validate_transformers.py",
        '    if dist.get_world_size() != 4:\n        raise ValueError("Validation requires exactly four torchrun ranks")',
        '    if dist.get_world_size() not in (1, 2, 4):\n'
        '        raise ValueError("BSAI: torchrun ranks must be 1, 2 or 4")',
        "validate: 放开 world_size == 4 硬校验",
    ),
    (
        "engine/apps/video_server.py",
        '"--nproc_per_node", "4"',
        '"--nproc_per_node", os.environ.get("VIDU_S3_NPROC", "4")',
        "video_server: nproc 可配",
    ),
    (
        "engine/apps/editing_server.py",
        '"--nproc_per_node", "4"',
        '"--nproc_per_node", os.environ.get("VIDU_S3_NPROC", "4")',
        "editing_server: nproc 可配",
    ),
]

MARKER = "BSAI-SINGLEGPU"


def apply(repo: Path, write: bool) -> int:
    missing = 0
    changed = 0
    for rel, old, new, note in PATCHES:
        path = repo / rel
        if not path.is_file():
            print(f"[缺文件] {rel}")
            missing += 1
            continue
        text = path.read_text(encoding="utf-8")
        if MARKER in text and new in text:
            print(f"[已打过] {rel} · {note}")
            continue
        if new in text:
            print(f"[已就绪] {rel} · {note}")
            continue
        if old not in text:
            print(f"[跳过] {rel} · 锚点未命中，源码可能已变：{note}")
            missing += 1
            continue
        if not write:
            print(f"[待改] {rel} · {note}")
            changed += 1
            continue
        backup = path.with_suffix(path.suffix + ".bsai_orig")
        if not backup.exists():
            shutil.copy2(path, backup)
        text = text.replace(old, new, 1)
        # 顶部留一个标记，便于识别改过的文件
        if MARKER not in text:
            lines = text.splitlines(keepends=True)
            lines.insert(1, f"# {MARKER}: patched by BSAI-ComfyUI-Vidu-S3\n")
            text = "".join(lines)
        path.write_text(text, encoding="utf-8")
        print(f"[已改] {rel} · {note}")
        changed += 1

    # os 导入兜底（server 侧改动用到了 os.environ）
    for rel in ("engine/apps/video_server.py", "engine/apps/editing_server.py"):
        path = repo / rel
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if "os.environ.get(\"VIDU_S3_NPROC\"" in text and "\nimport os" not in text and "import os\n" not in text[:800]:
            if write:
                path.write_text("import os\n" + text, encoding="utf-8")
                print(f"[已改] {rel} · 补 import os")
            else:
                print(f"[待改] {rel} · 补 import os")

    print(f"\n合计：{changed} 处{'' if write else '待改'}，{missing} 处需人工确认")
    return 0 if missing == 0 else 1


def revert(repo: Path) -> int:
    restored = 0
    for backup in repo.rglob("*.bsai_orig"):
        target = backup.with_suffix("")
        shutil.copy2(backup, target)
        backup.unlink()
        print(f"[已还原] {target.relative_to(repo)}")
        restored += 1
    print(f"\n还原 {restored} 个文件")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Vidu S3 单卡改造补丁")
    ap.add_argument("--repo", type=Path, default=Path.home() / "Vidu-S3")
    ap.add_argument("--check", action="store_true", help="只检查不写入")
    ap.add_argument("--revert", action="store_true", help="从 .bsai_orig 还原")
    args = ap.parse_args()

    repo = args.repo.expanduser().resolve()
    if not (repo / "engine").is_dir():
        print(f"不是 Vidu-S3 仓库根目录：{repo}")
        return 2
    print(f"目标仓库：{repo}\n")
    if args.revert:
        return revert(repo)
    return apply(repo, write=not args.check)


if __name__ == "__main__":
    sys.exit(main())
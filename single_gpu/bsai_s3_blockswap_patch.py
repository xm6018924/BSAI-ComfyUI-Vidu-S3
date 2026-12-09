#!/usr/bin/env python3
"""Vidu S3 Mini —— 单卡 24GB 块级换入换出补丁（BSAI）

官方 Mini backbone 的量化权重总计 26.3GB（本地实测），比 5090 Laptop 的 24GB 显存还大，
所以"整模型 .to(cuda)"必然 OOM。本补丁不改变任何数值精度，只把全模型搬运改成
"按需换入"：前 N 个 block 常驻显存，其余 block 的权重以 pinned CPU 母版保存，
显存里只保留一个可复用的空壳；顺序前向访问到哪个 block 就把哪块拷进显存，
访问下一个 block 时把上一个的显存还回去（PyTorch 缓存分配器复用，不会反复 cudaMalloc）。

用法：
    python bsai_s3_blockswap_patch.py --check     # 只看锚点
    python bsai_s3_blockswap_patch.py             # 应用
    python bsai_s3_blockswap_patch.py --revert    # 回滚

环境变量：
    VIDU_S3_GPU_BLOCKS=16   # 常驻显存的 block 数；不设或 >=depth 表示全驻留（原行为）
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

MARK = "BSAI-SINGLE-GPU-BLOCKSWAP"
DEFAULT_TARGET = Path.home() / "Vidu-S3" / "engine" / "transformer" / "models" / "dense_backbone.py"

SWAP_CLASS = f'''
# ==== {MARK} begin ====
class _BSAISwapBlocks(nn.ModuleList):
    """按顺序访问自动换入换出的 Block 容器（单卡低显存用）。

    - 常驻段：[0, resident_prefix) 常驻 device。
    - 卸载段：pinned CPU 母版 + 显存空壳，_activate() 时拷入，_evict() 时释放。
    - 迭代顺序必须是 0..depth-1（Mini 的所有前向都是顺序遍历 block）。
    """

    def __init__(self, blocks) -> None:
        super().__init__(blocks)
        self._bsai_device = None
        self._bsai_resident = len(self)
        self._bsai_slots: dict[int, list] = {{}}
        self._bsai_ready = False
        self._bsai_live: int | None = None

    # ---- 属性 ----
    @property
    def bsai_all_resident(self) -> bool:
        return self._bsai_resident >= len(self)

    @property
    def bsai_resident_blocks(self) -> int:
        return self._bsai_resident

    # ---- 配置 ----
    def bsai_configure(self, device, gpu_blocks: int) -> None:
        import torch as _t

        depth = len(self)
        gpu_blocks = depth if gpu_blocks <= 0 else min(int(gpu_blocks), depth)
        self._bsai_device = _t.device(device)
        self._bsai_resident = gpu_blocks
        if gpu_blocks == depth:
            for idx in range(depth):
                self._modules[str(idx)].to(self._bsai_device)
            self._bsai_ready = True
            return

        for idx in range(gpu_blocks):
            self._modules[str(idx)].to(self._bsai_device)

        for idx in range(gpu_blocks, depth):
            blk = self._modules[str(idx)]
            slots = []
            tables = list(blk.named_parameters()) + list(blk.named_buffers())
            for name, tensor in tables:
                holder = _bsai_holder(blk, name)
                src = tensor.detach()
                if src.device.type != "cpu":
                    src = src.cpu()
                try:
                    src = src.pin_memory()
                except Exception:
                    pass
                holder.data = src
                slots.append((holder, src))
            self._bsai_slots[idx] = slots
        self._bsai_ready = True

    # ---- 换入换出 ----
    def _bsai_activate(self, idx: int) -> None:
        if not self._bsai_ready:
            return
        if self._bsai_live is not None and self._bsai_live != idx:
            self._bsai_evict(self._bsai_live)
        self._bsai_live = idx
        slots = self._bsai_slots.get(idx)
        if not slots:
            return
        import torch as _t

        with _t.no_grad():
            for holder, src in slots:
                dst = _t.empty_like(src, device=self._bsai_device)
                dst.copy_(src, non_blocking=True)
                holder.data = dst

    def _bsai_evict(self, idx: int) -> None:
        slots = self._bsai_slots.get(idx)
        if not slots:
            return
        import torch as _t

        for holder, _src in slots:
            holder.data = _t.empty(0, device=self._bsai_device, dtype=holder.dtype)

    def bsai_report(self) -> str:
        return (f"block-swap: 常驻 {{self._bsai_resident}}/{{len(self)}}，"
                f"卸载 {{len(self) - self._bsai_resident}} 块")

    # ---- 迭代器 ----
    def __iter__(self):
        for idx in range(len(self)):
            self._bsai_activate(idx)
            yield self._modules[str(idx)]

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(len(self)))]
        idx = int(idx)
        if idx < 0:
            idx += len(self)
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        self._bsai_activate(idx)
        return self._modules[str(idx)]


def _bsai_holder(block: nn.Module, name: str):
    """按点分名字拿到 Parameter / buffer 本体（保持对象身份，便于 .data 换血）。"""
    parts = name.split(".")
    obj = block
    for part in parts[:-1]:
        obj = obj._modules[part] if part in obj._modules else getattr(obj, part)
    leaf = parts[-1]
    if leaf in obj._parameters:
        return obj._parameters[leaf]
    if leaf in obj._buffers:
        return obj._buffers[leaf]
    return obj._parameters.get(leaf) or obj._buffers.get(leaf) or getattr(obj, leaf)


# ==== {MARK} end ====


'''

MOVE_METHOD = f'''    # ==== {MARK} move begin ====
    def _bsai_move_to_device(self) -> None:
        """把非 block 模块整体搬上卡，block 段按 VIDU_S3_GPU_BLOCKS 决定常驻数量。"""
        depth = len(self.vidu_blocks)
        raw = os.environ.get("VIDU_S3_GPU_BLOCKS", "").strip()
        gpu_blocks = int(raw) if raw else depth
        for mod in (self.patch_embed, self.c_embed, self.final_layer):
            if mod is not None:
                mod.to(self.device)
        if getattr(self, "a_embed", None) is not None:
            self.a_embed.to(self.device)
        self.vidu_blocks.bsai_configure(self.device, gpu_blocks)
        print(f"[BSAI] {{self.vidu_blocks.bsai_report()}}；device={{self.device}}", flush=True)
        if not self.vidu_blocks.bsai_all_resident:
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info()
            print(f"[BSAI] 显存占用后剩余 {{free / 1024**3:.1f}}/{{total / 1024**3:.1f}} GB", flush=True)

    # ==== {MARK} move end ====

'''


def _apply(text: str, checks: list) -> str:
    for desc, ok in checks:
        if not ok:
            print(f"  锚点缺失: {desc}")
    return text


def patch(root: Path, check_only: bool = False, revert: bool = False) -> int:
    path = root if root.suffix == ".py" else root / "engine/transformer/models/dense_backbone.py"
    if not path.exists():
        print(f"找不到 {path}")
        return 2
    text = path.read_text(encoding="utf-8")
    orig = path.with_suffix(".py.bsai_orig")

    if revert:
        if not orig.exists():
            print("没有 .bsai_orig 备份，无法回滚")
            return 2
        shutil.copy2(orig, path)
        print(f"已回滚 {path}")
        return 0

    if MARK in text:
        print("补丁已在位，无需重复应用")
        return 0
    if not orig.exists():
        if check_only:
            print("（检查模式，不写备份）")
        else:
            shutil.copy2(path, orig)
            print(f"备份 -> {orig}")

    anchors = {
        "import math": "import math\nfrom collections.abc import Sequence",
        "class 定义": "class ViduS3DenseBackbone(nn.Module):",
        "ModuleList 构造": "            self.vidu_blocks = nn.ModuleList(",
        "init 收尾 to(device)": "        self.timestep_embed = None\n        self.to(device=self.device).eval().requires_grad_(False)",
        "prepare_caption 定义": "    def prepare_caption(self, request:",
        "editing CUDA graph 条件": "            not prefill and len(cache) == self.sink_chunks + self.window_chunks and self.device.type == \"cuda\"",
    }
    missing = [k for k, v in anchors.items() if v not in text]
    if missing:
        print("锚点缺失，未做任何修改：" + ", ".join(missing))
        return 3

    if check_only:
        print("锚点全部命中，可安全应用")
        return 0

    # 1) import os
    text = text.replace("import math\nfrom collections.abc import Sequence",
                        "import math\nimport os\nfrom collections.abc import Sequence", 1)
    # 2) 换入换出容器类
    text = text.replace("class ViduS3DenseBackbone(nn.Module):",
                        SWAP_CLASS + "class ViduS3DenseBackbone(nn.Module):", 1)
    # 3) 用容器替换 ModuleList
    text = text.replace("            self.vidu_blocks = nn.ModuleList(",
                        "            self.vidu_blocks = _BSAISwapBlocks(", 1)
    # 4) 分阶段搬运
    text = text.replace(
        "        self.timestep_embed = None\n"
        "        self.to(device=self.device).eval().requires_grad_(False)",
        "        self.timestep_embed = None\n"
        "        self.eval().requires_grad_(False)\n"
        "        self._bsai_move_to_device()", 1)
    # 5) 搬运方法
    text = text.replace("    def prepare_caption(self, request:",
                        MOVE_METHOD + "    def prepare_caption(self, request:", 1)
    # 6) 卸载时禁用 CUDA Graph（地址不复用，捕获会写错）
    text = text.replace(
        "            not prefill and len(cache) == self.sink_chunks + self.window_chunks and self.device.type == \"cuda\"",
        "            not prefill and len(cache) == self.sink_chunks + self.window_chunks and self.device.type == \"cuda\"\n"
        "            and getattr(self.vidu_blocks, \"bsai_all_resident\", True)", 1)

    path.write_text(text, encoding="utf-8")
    print(f"已打补丁 -> {path}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("target", nargs="?", default=str(DEFAULT_TARGET))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--revert", action="store_true")
    a = ap.parse_args()
    sys.exit(patch(Path(a.target).expanduser(), a.check, a.revert))
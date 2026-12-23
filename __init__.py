"""
BSAI-ComfyUI-Vidu-S3
====================

生数科技 Vidu S3 开源权重（Avatar / Editing）的 BSAI ComfyUI 适配插件。

官方资产
  * 代码  https://github.com/shengshu-ai/Vidu-S3
  * 权重  https://huggingface.co/GensPI/Vidu-S3
  * 论文  https://arxiv.org/abs/2612.05429

形态说明：Vidu S3 是 4~8 张 32G 卡的 Linux 多卡推理系统（Pro 为 133B MoE，
W4A8；Mini 为 19.2B 稠密 + 12.9B refiner，INT8），单张消费卡塞不下。
所以本插件是"编排层"：ComfyUI 负责素材、提示词、时间轴与产物归档，
推理通过 WSL2 或 SSH 交给官方的 S3-Engine，不重复实现推理也不污染本机
torch/cu130 环境。
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
__version__ = "0.2.0"
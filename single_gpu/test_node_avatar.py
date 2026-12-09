"""用 ComfyUI 内置 python 走一遍真实节点代码路径（Avatar 1 秒）。

不启 ComfyUI 界面，但节点类、配置、命令拼装、WSL 执行、产物回传、成片解码
全部走 nodes.py 的真实实现，等价于在界面里点一次 Queue。

用法（Windows）：
    C:\\BSAI\\ComfyUI-BSAI_pro_v43\\python\\python.exe single_gpu\\test_node_avatar.py --duration 1
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch

PLUGIN = Path(__file__).resolve().parents[1]
PKG = "bsai_vidu_s3_pkg"


def load_plugin():
    spec = importlib.util.spec_from_file_location(
        PKG, PLUGIN / "__init__.py", submodule_search_locations=[str(PLUGIN)]
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[PKG] = mod
    spec.loader.exec_module(mod)
    return sys.modules[f"{PKG}.nodes"]


def load_image(path: Path) -> torch.Tensor:
    from PIL import Image

    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None]


def load_audio(path: Path) -> dict:
    import soundfile as sf

    data, sr = sf.read(str(path), always_2d=True, dtype="float32")
    return {"waveform": torch.from_numpy(data.T)[None], "sample_rate": sr}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=1.0)
    ap.add_argument("--prompt", default="角色正面看向镜头，自然说话，微笑，镜头固定")
    ap.add_argument("--variant", default="mini")
    ap.add_argument("--image", default=str(PLUGIN / "outputs/assets/avatar_example_image.png"))
    ap.add_argument("--audio", default=str(PLUGIN / "outputs/assets/avatar_example_audio.wav"))
    args = ap.parse_args()

    nodes = load_plugin()
    print("注册节点:", list(nodes.NODE_CLASS_MAPPINGS))

    engine_node = nodes.BSAI_ViduS3_Engine()
    cfg_defaults = engine_node.INPUT_TYPES()
    print("引擎节点默认值:", {k: v[1].get("default") for k, v in cfg_defaults["required"].items()})

    engine = engine_node.build(
        backend="wsl", engine_dir="/home/xm204/Vidu-S3",
        python="/home/xm204/Vidu-S3/.venv/bin/python", wsl_distro="Ubuntu",
        ssh_host="", ssh_port=22, model_root="/home/xm204/Vidu-S3/models",
        nproc=1, text_encoder_device="cpu", timeout_sec=14400, gpu_blocks=24,
    )[0]

    image = load_image(Path(args.image))
    audio = load_audio(Path(args.audio))
    print(f"输入: image {tuple(image.shape)} / audio {tuple(audio['waveform'].shape)} @ {audio['sample_rate']}Hz")

    avatar = nodes.BSAI_ViduS3_Avatar()
    started = time.time()
    path, frames = avatar.run(
        engine=engine, image=image, audio=audio, prompt=args.prompt,
        variant=args.variant, duration=args.duration, reference_image=None,
        filename_prefix="node_test",
    )
    elapsed = time.time() - started
    print(f"\n完成: {path}")
    print(f"耗时 {elapsed:.1f}s / 回传帧 {tuple(frames.shape) if hasattr(frames, 'shape') else frames}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
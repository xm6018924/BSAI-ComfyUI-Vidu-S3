# 权重目录清单 / Model Directory Inventory

> 数据来自本机实测（RTX 5090 Laptop 24GB 环境），单位 GiB，`+cache` 是块级卸载产生的中间分片，可删。
> Sizes are measured on the reference machine, in GiB. `+cache` = block-swap artifacts, safe to delete.

## 总计 / Totals

| 项 | 数值 |
| --- | --- |
| 真实权重（不含缓存） | **106.39 GiB** |
| 块卸载缓存 `.bsaidl/` | 10.94 GiB |
| 磁盘占用合计 | **117.33 GiB**（125,985,229,315 bytes） |
| 文件数 | 66 |
| 峰值显存（Mini 全驻留） | 20.34 GB |

## 目录树 / Tree

```
models/vidu_s3/
├── avatar-mini/                     24.49 GiB   + 1.79 cache
│   └── backbone/quantized/
│       ├── config.json                         344 B
│       ├── export_manifest.json                953 B   ← 扫盘判定锚点之一
│       ├── model.safetensors.index.json        74 KB
│       ├── model-00001-of-00004.safetensors    7.41 GiB
│       ├── model-00002-of-00004.safetensors    7.41 GiB
│       ├── model-00003-of-00004.safetensors    7.38 GiB
│       └── model-00004-of-00004.safetensors    2.30 GiB
├── editing-mini/                    16.78 GiB
│   ├── model_index.json                        535 B
│   └── backbone/quantized/
│       ├── config.json                         220 B
│       ├── export_manifest.json                366 B
│       ├── model.safetensors.index.json        46 KB
│       ├── model-00001-of-00003.safetensors    7.41 GiB
│       ├── model-00002-of-00003.safetensors    7.39 GiB
│       └── model-00003-of-00003.safetensors    1.98 GiB
├── refiner/
│   ├── avatar/quantized/            15.60 GiB   + 9.15 cache
│   │   ├── config.json / export_manifest.json
│   │   ├── model.safetensors.index.json        56 KB
│   │   ├── model-00001-of-00003.safetensors    7.37 GiB
│   │   ├── model-00002-of-00003.safetensors    7.33 GiB
│   │   └── model-00003-of-00003.safetensors    0.90 GiB
│   └── editing/quantized/            7.89 GiB
│       ├── config.json / export_manifest.json
│       ├── model.safetensors.index.json        31 KB
│       ├── model-00001-of-00002.safetensors    7.44 GiB
│       └── model-00002-of-00002.safetensors    0.45 GiB
├── local/                           40.89 GiB
│   ├── text_encoder/                37.91 GiB   T5Gemma-9B-9B-PrefixLM-IT
│   │   ├── config.json / generation_config.json / chat_template.jinja
│   │   ├── special_tokens_map.json / tokenizer_config.json
│   │   ├── tokenizer.json                      33 MB   ← 扫盘判定锚点之一
│   │   ├── tokenizer.model                     4.0 MB
│   │   ├── model.safetensors.index.json        107 KB
│   │   └── model-00001..00009-of-00009.safetensors   （9 片，合计 37.9 GiB）
│   ├── video_vae/
│   │   └── Wan2.2_VAE.pth           2.63 GiB   Wan2.2-TI2V-5B 的 VAE
│   └── wav2vec/                     0.35 GiB
│       ├── config.json / feature_extractor_config.json / preprocessor_config.json
│       └── model.safetensors                   360 MiB
├── lightvae/
│   ├── decoder.safetensors          0.26 GiB   轻量解码器
│   ├── config.json / NOTICE / README.md / LICENSE.Wan-Apache-2.0
└── audio_vae/
    ├── model.safetensors            498 MiB    音频 VAE（DAC 系）
    ├── config.json / NOTICE / README.md / LICENSE / LICENSE.DAC-MIT
```

## 每个目录干什么 / What each part does

| 目录 | 角色 | Avatar 需要 | Editing 需要 | 缺失后果 |
| --- | --- | --- | --- | --- |
| `avatar-mini/backbone/quantized` | 数字人主干 DiT（int8 groupwise） | ✅ | — | Avatar 起不来：`check()` 直接报缺 |
| `editing-mini/backbone/quantized` + `model_index.json` | 改写主干 DiT | — | ✅ | Editing 起不来 |
| `refiner/avatar/quantized` | 数字人精修（第二段 timestep） | ✅ | — | 出片糊、细节丢失，或直接报缺 |
| `refiner/editing/quantized` | 改写精修 | — | ✅ | 同上 |
| `local/text_encoder` | T5Gemma-9B，提示词编码（只加载 encoder 半） | ✅ | ✅ | 起不来；两条链路都要 |
| `local/video_vae/Wan2.2_VAE.pth` | 视频 VAE，潜空间 ↔ 像素 | ✅ | ✅ | 编解码全废 |
| `lightvae/decoder.safetensors` | 轻量解码器（低显存档位） | 视档位 | 视档位 | 切到 lightvae 档位时才报缺 |
| `audio_vae` | 音频 VAE（wav → 音频 token） | ✅ | ❌ | Avatar 起不来；Editing 不需要 |
| `local/wav2vec` | 音频特征提取 | ✅ | ❌ | Avatar 起不来；Editing 不需要 |

> 引擎侧的判定逻辑在 `engine/apps/example_weights.py`：`ExampleWeights.local()` 固定按 `root/local/...` 取，`check()` 对 editing **不校验** wav2vec / audio_vae。所以只跑改写可以省下 849MB。

## 一条命令自检 / One-shot probe

装好插件后在 ComfyUI 里跑 `BSAI Vidu S3 环境自检`，输出里会有：

```
== model root ==
  backbone      : /mnt/g/.../vidu_s3/avatar-mini/backbone/quantized  ok
  refiner       : /mnt/g/.../vidu_s3/refiner/avatar/quantized         ok
  text_encoder  : /mnt/g/.../vidu_s3/local/text_encoder               ok
  total         : 118G
```

任何一项 `missing` 都会在 verdict 里标红。命令行等价物：

```bash
python -m engine.apps.offline_inference editing --variant mini --check-only \
  --model-root /mnt/g/.../vidu_s3
```

## 从哪来 / Where to download

| 内容 | 来源 | 备注 |
| --- | --- | --- |
| 全部 S3 权重（avatar / editing / refiner / vae） | ModelScope `GensPI/Vidu-S3` | 实测 20–50 MB/s，比 HF 镜像快一个量级 |
| 同上（备用） | HuggingFace `GensPI/Vidu-S3` | 直连不稳，建议 `HF_ENDPOINT=https://hf-mirror.com` |
| `local/text_encoder` | `google/t5gemma-9b-9b-prefixlm-it` | HF 上 gated；ModelScope 有公开镜像（38GB）可直接下 |
| `local/video_vae` | `Wan-AI/Wan2.2-TI2V-5B` 的 VAE | 文件名保持 `Wan2.2_VAE.pth` |

下载脚本参考 `single_gpu/bsai_fast_dl.py`（多线程续传 + 尺寸校验）。**小文件不要用 `curl -C -` 续传**：如果本地已有占位文件，会拼出污染文件（实测 `tokenizer.json` 前 88 字节被占位内容覆盖，JSON 直接解析失败）。

## 清理 / Cleanup

- 删 `find . -name "*.bsaidl" -type d` 可回收 **10.94 GiB**，只影响块卸载缓存，下次运行会重建。
- 只跑 Avatar：`editing-mini`（16.78 GiB）可不放。
- 只跑 Editing：`audio_vae` + `local/wav2vec`（合计 0.84 GiB）可不放。
- 完整 30 秒改写不需要额外权重，显存峰值也不会随长度线性上升（KV cache 分块推进）。

## 许可提醒 / License

权重遵循 **Vidu S3 Community Model License Agreement**，以官方模型卡为准；美国 / 欧盟 / 英国 / 韩国使用需生数书面授权。本仓库不分发任何权重文件。
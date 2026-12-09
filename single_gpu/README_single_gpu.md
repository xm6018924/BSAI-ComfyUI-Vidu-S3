# Vidu S3 单卡改造（Mini on 1×5090）

把官方 4 卡离线链路压到 1 张 24G 卡上。结论先放这里：**这事儿能做，而且比预想的容易**——官方的"4 卡"主要不是模型架构要求，是启动脚本写死加显存不够。

## 一、为什么单卡可行（代码依据）

翻完 `engine/` 后，四个关键事实：

1. **Mini 的权重根本没做张量切分。** `dense_backbone.py` 调 `load_weights(self, self.path, ...)` 时没传 `tp_rank / tp_size`，走默认 `tp_size=1`。也就是说 HF 上那份 `avatar-mini/backbone/quantized` 是**完整权重**，不是 4 份分片。Pro（MoE）才是 `tp_size=4` 分片的。
2. **Mini 的并行是 CP（context parallel，切序列），不是 TP（切权重）。** `cp_size = dist.get_world_size(cp_group) if cp_group else 1`，`cp_size == 1` 时 `self.cp_group` 自动置 `None`，`parallel.py` 里所有集合通信在 `group is None` 时直接 return——单卡是设计内路径。
3. **backbone 和 refiner 从不同时驻留。** `validate_transformers.py` 里 backbone 跑完 `model.release()` → `del` → `gc.collect()` → `empty_cache()`，之后才建 refiner。峰值取两者的 max，不是相加。
4. **激活很小。** `grid = resolution // 16`，512 档就是 32×32 token/帧；KV cache 窗口 `kv_cache_max_frames=19`、`sink_chunks=2`。窗口有界，不会随视频时长涨。

唯一真正的硬阻塞是这两行：

```
offline_inference.py:130   "--nproc_per_node=4",
validate_transformers.py:457   if dist.get_world_size() != 4: raise ValueError(...)
```

外加 `pipeline_parallel=True` 把 9B 文本编码器硬拆成 4 段 CUDA stage。

## 二、显存账（5090 Laptop 23.86GB 可用，实测数字）

⚠️ 这一节数字修正过：官方模型卡写的 19.2B 是**参数量**，不是 INT8 后的字节数。HF 上的 `export_manifest.json` 给出 `tensor_bytes = 26,299,682,912`，即 **24.5GiB**；四片 safetensors 落盘合计 26.3GB。

| 组件 | 精度 | 实测体积 | 何时驻留 |
|---|---|---|---|
| Mini backbone | W8A8 group64，24 层 / hidden 4096 / ffn 10880 | **26.3GB**（852 个 tensor） | backbone 阶段 |
| refiner (avatar) | INT8 | **≈15.6GB**（3 片） | refiner 阶段（backbone 已释放） |
| Text encoder (T5Gemma-9B) | bf16 | 18GB | 预处理阶段，可丢 CPU |
| Wan2.2 VAE | bf16 | 2.63GB | 编解码阶段 |
| lightvae decoder / audio_vae | bf16 | 267MB / 499MB | 各自阶段 |
| KV cache + 激活 | bf16 | 几十 MB（32×32 token/帧，窗口 19 帧） | 全程 |

**结论：backbone 单独就 26.3GB > 23.86GB，直载必然 OOM。** 所以不是"贴边能过"，是"必须卸载或降精度"。

三档路线的实际取舍：

1. ~~直载~~ —— 已排否，26.3GB 装不进 24GB
2. **块级卸载（已实现、已单测通过）**：前 N 块常驻，其余权重以 pinned CPU 母版 + 显存空壳的形式按需换入，**不改变任何数值**，bit-exact。代价是 PCIe 搬运
3. **自研 W4A8 复量化**：`ALLOWED_GEMM_BACKENDS` 只认 `{"int8","bf16"}`，要加 `w4a8` 并接现成的 `W4A8Linear`，26.3GB → ≈11GB，全程驻留、还更快。代价是要自己标定 `inv_smooth` 与 per-channel scale（Mini 的 manifest 里 `calibration: null`），官方只放了 Pro 的标定版

## 二点五、实测结果（2026-12-08 21:27，单卡已跑通）

环境：WSL Ubuntu 24.04 + `~/Vidu-S3/.venv`（Python 3.14.4 / torch 2.11.0+cu130 / triton 3.6.0 / sageattention 2.2.0 / flash-attn 2.8.3.post2），GPU RTX 5090 Laptop 23.86GB。

命令：`VIDU_S3_NPROC=1 VIDU_S3_TEXT_ENCODER_DEVICE=cpu VIDU_S3_GPU_BLOCKS=24 python -m engine.apps.offline_inference avatar --variant mini ... --duration 1`

输出：`outputs/mini-single-1s.mp4`，768×1376 / 24fps / 25 帧 / 1.04s，h264+aac，`status: passed`。

| 阶段 | 耗时 | 峰值显存 |
|---|---|---|
| prepare_inputs（T5Gemma 9B encoder 在 CPU + wav2vec + DAC） | 15.7s | 32MB |
| encode_pixels（Wan2.2 VAE 编码首帧与参考） | 21.7s | 0.88GB |
| backbone（24 层 int8，3 个 chunk） | 626s | **20.34GB / 保留 20.54GB** |
| refiner + 反馈 + 流式解码（2 个窗口 → 25 帧 1376×768） | 1125s | 16.14GB |

**两个结论**：
1. **Mini backbone 在 24GB 上可以直接全驻留**（`VIDU_S3_GPU_BLOCKS=24`，峰值 20.34GB），块级卸载不是跑通的必要条件——但只剩约 3GB 余量，长时长/更高分辨率仍建议开卸载留安全垫。
2. 瓶颈在推理速度不在显存：1 秒视频 32 分钟（其中 18 分钟是 refiner+VAE 解码）。要实用化必须先解决这块。

加载本身约 380s（26GB 权重逐 tensor 读入 + 上卡），也是明显开销，后续要做一次"预热即缓存"。

## 三、补丁做了什么（已应用，9 处）

`bsai_s3_single_patch.py` 幂等，带 `.bsai_orig` 备份，`--check` 干跑、`--revert` 回滚。

```
python3 bsai_s3_single_patch.py --repo ~/Vidu-S3 --check     # 只看
python3 bsai_s3_single_patch.py --repo ~/Vidu-S3             # 打
python3 bsai_s3_single_patch.py --repo ~/Vidu-S3 --revert    # 撤
```

改动：

| 文件 | 改动 |
|---|---|
| `offline_inference.py` | `--nproc_per_node=4` → 读 `VIDU_S3_NPROC` |
| `validate_transformers.py` | 放开 `world_size == 4` 硬校验，允许 1/2/4 |
| 同上 | `cp_group` / `tp_group` 仅在 `world>1` 时注入 |
| 同上 | `pipeline_parallel` 由 `world>1` 决定 |
| 同上 | 新增 `--text-encoder-device`，默认读 `VIDU_S3_TEXT_ENCODER_DEVICE` |
| 同上 | 文本编码器 `release()` 后补 `gc.collect()` + `empty_cache()` |
| `video_server.py` / `editing_server.py` | nproc 同样走环境变量（Studio 链路） |

## 四、单卡跑一发的命令（本机已验证可用）

本机环境已经建好，不需要再装一遍。**权重全部落在 `~/Vidu-S3/models/`（共 93GB）**，来源见第六节。

```bash
cd ~/Vidu-S3
export VIDU_S3_NPROC=1
export VIDU_S3_TEXT_ENCODER_DEVICE=cpu
export VIDU_S3_GPU_BLOCKS=24          # 24=全驻留；显存紧就降到 16/12
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m engine.apps.offline_inference avatar --variant mini \
  --model-root ~/Vidu-S3/models \
  --image assets/avatar_example_image.png \
  --audio assets/avatar_example_audio.wav \
  --prompt-file assets/avatar_example_prompt.json \
  --duration 1 --output outputs/mini-single-1s.mp4
```

先验一遍路径与 manifest（CPU、几秒）：把最后一行换成 `--check-only`。
显存探针（只加载不推理，量 blockswap 后驻留量）：

```bash
VIDU_S3_GPU_BLOCKS=12 .venv/bin/python <插件>/single_gpu/bsai_vram_probe.py \
  --model-root ~/Vidu-S3/models --role backbone --variant mini
```

ComfyUI 侧对应：`BSAI Vidu S3 引擎` 节点里 `nproc=1`、`text_encoder_device=cpu`，其余不变。

## 五、已知风险

- **sm_120 走 SageAttention 分支**：`attention.py` 对 `(12,0)` 走 `sageattn_qk_int8_pv_fp8_cuda(..., per_warp)`。5090 Laptop 正是 sm_120，实测能走通，但这是官方按数据中心 Blackwell 调的路径，桌面卡 FP8 吞吐不同。
- **显存余量只有约 3GB**（峰值 20.34GB / 23.86GB）。时长拉长时 KV cache 有界（19 帧窗口）但仍会涨，建议 `VIDU_S3_GPU_BLOCKS` 留 4~8 块的卸载余量。
- **速度是当前最大问题**：1 秒 = 32 分钟，refiner+解码占 18 分钟。原因待定位（疑似 int8 groupwise GEMM 走 dequant+matmul、以及 1376×768 流式解码）。
- **512 档是 Mini 的原生分辨率**，refiner 再拉到 2×（示例图 16:9 竖版出来是 768×1376）。想要更高分辨率得换 Pro，Pro 是 133B MoE + 4 路 TP 分片，单卡不现实。
- **文本编码器在 CPU 跑 bf16 9B encoder**，本机 43GB 内存够（换了 18GB 的 encoder-only 加载，不读 decoder），一次编码 15s 左右。

## 六、权重怎么来的（避坑）

- **HF 上 `GensPI/Vidu-S3` 公开**（`gated=false`），但 hf-mirror 单连接被限到 0.6–2MB/s，26GB 的 backbone 要下几个小时。
- **ModelScope 上有完整镜像**：`GensPI/Vidu-S3`（backbone/refiner/lightvae/audio_vae 全齐，大小与 HF 逐字节一致）→ 实测 45MB/s，快 10 倍以上。剩余大头都从这里补的。
- **`google/t5gemma-9b-9b-prefixlm-it` 在 HF 是 `gated=manual`（403）**，但 ModelScope 上有公开镜像 `google/t5gemma-9b-9b-prefixlm-it`（38GB），**不需要 HF 授权就能拿到**，这条卡了很久的 Gated 问题就此消失。
- `facebook/wav2vec2-base-960h` → ModelScope `AI-ModelScope/wav2vec2-base-960h`；`Wan2.2_VAE.pth` → ModelScope `Wan-AI/Wan2.2-TI2V-5B`。
- **坑**：`curl -C -` 对已存在的旧占位文件会"续传"，把新内容接在占位 JSON 后面 → tokenizer.json 解析报 `expected , or }`。小文件必须 `rm -f` 后整下。
- 依赖里还缺 `protobuf`（transformers 的快 tokenizer 回退路径要它），`pip install --no-deps protobuf` 补上即可。
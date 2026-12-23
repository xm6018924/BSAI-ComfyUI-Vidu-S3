# BSAI-ComfyUI-Vidu-S3

[English](README_EN.md) | **中文**

把生数科技 **Vidu S3**（2026-12-07 开源的音频驱动数字人 / 视频改写模型）接进 ComfyUI，并且**在单张 24GB 消费级显卡上真的跑出视频**——不是调云端 API，是本地跑开源权重。

- 输入：一张肖像 + 一段语音 → 口型同步数字人 mp4（Avatar 链路）
- 输入：一段源视频 + 参考图 + 结构化提示词 → 保持原运动的人物/场景改写 mp4（Editing 链路）

两条链路都已端到端验证：`status: passed`，成片可播，单卡 24GB 显存装得下。

## 为什么能在单卡跑

ComfyUI 里原本那些 "Vidu" 节点（Q1–Q4 Preview）是**云端 API 节点**，跟开源权重无关。而官方给的硬指标看着劝退：

| 项 | 官方要求 | 本项目实测环境 |
| --- | --- | --- |
| GPU | CLI 4 张 / Studio 8 张，≥32GB | **1 张 RTX 5090 Laptop 24GB** |
| 权重 | 单模型 70–150GB | Mini 全链路 118GB（磁盘，不是显存） |
| 运行时 | Python 3.14 + torch 2.11 + CUDA 13.0，Linux | WSL2 Ubuntu 24.04 + Python 3.14.4 + torch 2.11 cu130 |

**那 4 张卡不是架构要求。** 翻完 `engine/` 后确认三件事：Mini 权重没做 TP 切分（发布的就是完整权重）；并行走的是 CP，`cp_size=1` 时集合通信直接 return；backbone 与 refiner 从不同时驻留。

真正的阻塞只有三处代码级硬编码，用 `single_gpu/bsai_s3_single_patch.py`（9 处锚点、幂等、自动备份）一次性拆掉：

1. `--nproc_per_node=4`
2. `world_size != 4` 直接 `raise`
3. `pipeline_parallel=True` 强制两段式并行

另外提供 `single_gpu/bsai_s3_blockswap_patch.py` 做块级卸载（显存不够时把 Transformer 块按需换进换出）。

实测显存：Mini backbone 全驻留峰值 **20.34GB**，24GB 卡留有余量；把 `gpu_blocks` 降到 12 时驻留降到 7.83GiB。

## 节点

全部在 `BSAI/ViduS3` 分类下。

| 节点 | 作用 |
| --- | --- |
| `BSAI Vidu S3 引擎 (后端配置)` | 选后端（wsl / ssh / local）、引擎目录、python、权重根、`nproc`、`gpu_blocks`，输出 engine 对象 |
| `BSAI Vidu S3 环境自检` | 查卡数、显存、torch.cuda、权重目录完整性、attention wheel |
| `BSAI Vidu S3 提示词时间轴` | `起始-结束 \| 描述` 多行 → 官方 timeline JSON |
| `BSAI Vidu S3 Avatar (数字人)` | 肖像 + 驱动音频 + 时间轴 → 口型同步数字人 mp4 |
| `BSAI Vidu S3 Editing (视频改写)` | 源片 + 结构化提示词 + 最多 2 张参考 → 保持原运动的改写视频 |

| `BSAI Vidu S3 成片输出 (视频/带音轨)` | 把成片当**视频**输出：归档到 `output/vidu_s3/`，前端用带播放条的播放器显示，声音直接能听 |

两个推理节点都输出 `video_path`（落在 `output/vidu_s3/`）和 `frames`（可直接接 VideoHelperSuite / SaveImage 系列）。

### 出口为什么是视频，不是帧网格

早期版本把 `frames` 接到 `PreviewImage`，跑完看到的是一格格缩略图——那只是**预览手段**，不是产物。Vidu S3 的成片 mp4 本身带 AAC 音轨（口型驱动声就在里面），所以默认出口改成 `BSAI Vidu S3 成片输出`：

- 不重编码、不丢音轨，只把后端产出的 mp4 摆进 ComfyUI 静态目录 `output/vidu_s3/`；
- 返回 `{"images":[...], "animated": true}`（与核心 `SaveVideo` 的 `PreviewVideo` 同构），前端渲染成带播放条的 `<video>`，点开就是音画同步的成片；
- 节点同时输出 `video_path` 字符串，想继续接视频处理节点照样能接。

`frames` 那条 IMAGE 输出保留着——要逐帧调色、接 VHS、做帧序列再加工，随时能接，只是它不再是工作流的默认终点。

## 安装

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/xm6018924/BSAI-ComfyUI-Vidu-S3.git
```

插件本身**没有额外 pip 依赖**，只用 ComfyUI 自带的 torch / numpy / Pillow / av。

剩下三件事在插件外面：

1. **引擎**：把官方 `Vidu-S3` 仓库放到能跑它的机器上（本项目实测用 WSL2 Ubuntu，路径 `~/Vidu-S3`），装 Python 3.14 + torch 2.11 cu130 的 venv。
2. **权重**：118GB 放到共享模型库，见 [MODELS.md](MODELS.md)。
3. **单卡补丁**：在引擎仓库里跑一次
   ```bash
   python single_gpu/bsai_s3_single_patch.py --repo ~/Vidu-S3 --check   # 先看能不能打
   python single_gpu/bsai_s3_single_patch.py --repo ~/Vidu-S3           # 打补丁（自动备份 .bsai_orig）
   ```
   回滚用 `--revert`。

然后把 `vidu_s3_config.example.json` 复制成 `vidu_s3_config.json`，按自己的路径改。或者直接在引擎节点上填，节点值优先。

> 节点里的默认值（`/home/xm204/Vidu-S3`、`Ubuntu`、`gpu_blocks=24` 等）是作者机器上的实测配置，换机器请改成自己的路径。

## 权重目录

插件不强绑死路径：`model_root` 填**相对名**（如 `vidu_s3`）或**留空**就会自动扫描；填绝对路径则先验证再用，失效回落扫描。

扫描顺序：`VIDU_S3_MODELS_DIR` 环境变量 → `<ComfyUI>/models` → `folder_paths.models_dir` 及 checkpoints 上级 → 已知共享库路径。
判定标准：目录里必须存在 `avatar-mini/backbone/quantized/export_manifest.json` 或 `local/text_encoder/config.json`，避免同名空目录误判。

完整清单、每个文件的作用、以及"少了会怎样"，见 **[MODELS.md](MODELS.md)**。

下面是实测的完整目录树（单位 GiB，数据来自本机 66 个文件、125,985,229,315 字节的实测）：

```
models/vidu_s3/                                             117.33 GiB   （真实权重 106.39 + 卸载缓存 10.94）
├── avatar-mini/                                             24.49 GiB   + 1.79 缓存
│   └── backbone/quantized/
│       ├── config.json                                          344 B
│       ├── export_manifest.json                                 953 B   ← 扫盘判定锚点
│       ├── model.safetensors.index.json                        74 KB
│       ├── model-00001-of-00004.safetensors                  7.41 GiB
│       ├── model-00002-of-00004.safetensors                  7.41 GiB
│       ├── model-00003-of-00004.safetensors                  7.38 GiB
│       ├── model-00004-of-00004.safetensors                  2.30 GiB
│       └── model-00004-….safetensors.bsaidl/                 1.79 GiB   ← 块卸载缓存，可删
├── editing-mini/                                            16.78 GiB
│   ├── model_index.json                                        535 B
│   └── backbone/quantized/
│       ├── config.json                                         220 B
│       ├── export_manifest.json                                366 B
│       ├── model.safetensors.index.json                        46 KB
│       ├── model-00001-of-00003.safetensors                  7.41 GiB
│       ├── model-00002-of-00003.safetensors                  7.39 GiB
│       └── model-00003-of-00003.safetensors                  1.98 GiB
├── refiner/
│   ├── avatar/quantized/                                    15.60 GiB   + 9.15 缓存
│   │   ├── config.json / export_manifest.json
│   │   ├── model.safetensors.index.json                        56 KB
│   │   ├── model-00001-of-00003.safetensors                  7.37 GiB
│   │   ├── model-00002-of-00003.safetensors                  7.33 GiB
│   │   ├── model-00003-of-00003.safetensors                  0.90 GiB
│   │   └── *.bsaidl/                                         9.15 GiB   ← 块卸载缓存，可删
│   └── editing/quantized/                                    7.89 GiB
│       ├── config.json / export_manifest.json
│       ├── model.safetensors.index.json                        31 KB
│       ├── model-00001-of-00002.safetensors                  7.44 GiB
│       └── model-00002-of-00002.safetensors                  0.45 GiB
├── local/                                                   40.89 GiB
│   ├── text_encoder/                                        37.91 GiB   T5Gemma-9B-9B-PrefixLM-IT
│   │   ├── config.json / generation_config.json / chat_template.jinja
│   │   ├── special_tokens_map.json / tokenizer_config.json
│   │   ├── tokenizer.json                                     32.8 MB   ← 扫盘判定锚点
│   │   ├── tokenizer.model                                    4.04 MB
│   │   ├── model.safetensors.index.json                        107 KB
│   │   └── model-00001..00009-of-00009.safetensors        9 片，37.91 GiB
│   │                                                      （4.57 / 4.61 / 4.62 / 3.42 / 4.59 / 4.61 / 4.65 / 4.64 / 2.17）
│   ├── video_vae/
│   │   └── Wan2.2_VAE.pth                                    2.63 GiB   Wan2.2-TI2V-5B
│   └── wav2vec/                                              0.35 GiB
│       ├── config.json / feature_extractor_config.json / preprocessor_config.json
│       └── model.safetensors                                  360 MB
├── lightvae/
│   ├── decoder.safetensors                                   0.26 GiB
│   └── config.json / NOTICE / README.md / LICENSE.Wan-Apache-2.0
└── audio_vae/                                                0.49 GiB
    ├── model.safetensors                                      498 MB
    └── config.json / NOTICE / README.md / LICENSE / LICENSE.DAC-MIT
```

放哪些就够：

- **只跑 Avatar**：`avatar-mini` + `refiner/avatar` + `local`（含 text_encoder / video_vae / wav2vec）+ `audio_vae` + `lightvae` → 不需要 `editing-mini`（省 16.78 GiB）
- **只跑 Editing**：`editing-mini` + `refiner/editing` + `local/text_encoder` + `local/video_vae` + `lightvae` → 不需要 `audio_vae` 和 `local/wav2vec`（省 0.84 GiB，引擎的 `check()` 对 editing 本来就不校验这两个）
- **两条都要**：全部 117.33 GiB；想瘦身就删所有 `*.bsaidl/`（省 10.94 GiB，下次运行自动重建）

## 后端怎么选

- `wsl`：Windows 上的 ComfyUI，靠 WSL2 发行版跑引擎。**本项目主力形态，已验证出片。**
- `local`：ComfyUI 本身就跑在那台 Linux GPU 机上。
- `ssh`：远程多卡服务器（官方推荐形态）。插件用 `BatchMode=yes`，不会弹交互。

产物通过 `cat` 二进制回传，不依赖共享盘或盘符映射。Windows 路径会自动翻译成 `/mnt/c/...` 再塞进命令，提示词之类的纯文本不受影响。

## 单卡怎么设

| 参数 | 值 | 说明 |
| --- | --- | --- |
| `nproc` | `1` | 关掉 4 进程，走单卡路径（需已打单卡补丁） |
| `gpu_blocks` | `24` | 全驻留，峰值 20.34GB；显存紧就降到 12~16 开块级卸载 |
| `text_encoder_device` | `cpu` | 9B T5Gemma 放 CPU，不抢显存 |

## 改写（Editing）怎么用才改得动

这是本项目踩坑最多的一条链路，照做能省下一晚上的白等：

1. **纯文本短指令 = 空转。** 写"把外套换成米色西装、背景换成咖啡馆"，输出 `status: passed`，但画面几乎原样（平均像素差 0.0235）。S3 Editing 是**多模态编辑器**，靠提示词里的 `<Video1>/<Image1>/<Image2>` 指代 + 参考图来定位改什么。
2. **必须给参考图**：`reference_image_1` = 主体 `<Image1>`，`reference_image_2` = 场景 `<Image2>`。
3. **提示词按官方六段式**：`# Multimodal Input Description` → `# Visual Style` → `# Static Description` → `# Retention Analysis`（`attribute_transfer` / `fully_preserved`）→ `# Shot Overview` → `# Frame Overlays`。模板见 `prompt_templates/editing.md`。
4. **主体参考图不能带原背景。** 直接拿源片首帧当 `<Image1>`，原房间会被"参考"回来，只多出一扇窗。要先把首帧背景换成纯色摄影棚底再喂。
5. 换人：`<Image1>` 给新角色图，提示词写 `<Subject1>: fully_preserved ... replace the main character`。
6. 换景：`<Image2>` 给**空景图（不能有人）**，写 `<Scene1>: fully_preserved ... replace the selected original background`。

现成工作流：`workflows/editing_multimodal.json`（引擎 + 两张 LoadImage + Editing + Preview）。

### 电影光影七档

Editing 节点的 `lighting_look` 是最后一项下拉（老工作流不填也能照旧跑）。命中某一档后，节点不再用你手写的提示词，而是直接喂该档的**完整六段式 caption**，只改光照、不改身份/动作/机位/场景：

| 档位 | 主光 | 色温 | 适合 |
| --- | --- | --- | --- |
| 黄金时刻逆光金边 | 右后方低角度硬光 | 3500 K | 情绪向、逆光轮廓 |
| 窗边柔光 | 左侧大面积柔光 | 5600 K | 人像、自然写实 |
| 冷调月夜 | 左上高位冷光 | 8000 K | 夜戏、悬疑 |
| 霓虹双色 | 左右洋红/青对打 | 洋红+青 | 赛博、潮流 |
| 烛光暖调 | 下方单一实用光 | 1900 K | 亲密、室内特写 |
| 顶光硬影 | 正上方单灯 | 5000 K | 暗黑、罪案 |
| 高调棚拍白 | 正面柔光 + 双侧补光 | 5600 K | 商业、带货 |

- 光影档是**纯打光指令**，不能和两张参考图同跑：同时挂图会直接报错退出，避免"打光 caption + 换装参考图"互相打架。
- Studio 的实时编辑面板里有同一批档位芯片，编辑进行中点一下就在下一块生效，不重开连接、不中断画面。
- 现成工作流：`workflows/BSAI-ViduS3-电影光影单档.json`、`workflows/BSAI-ViduS3-电影光影七连对比.json`（七档各一条成片，同一条 `vidu_edit_source.mp4`）。
- 拼对比条：`python Vidu-S3/scripts/lighting_reel.py --source <原片> --clips <成片目录>`（原片放第一格，七档按固定顺序排 4×2）。

### 实测耗时（RTX 5090 Laptop 24GB，gpu_blocks=24）

| 素材 | 输入 | 输出 | 总耗时 | prepare | backbone | refiner+解码 |
| --- | --- | --- | --- | --- | --- | --- |
| 自建 1s 换背景 | 1.04s | 25 帧 736×1344 | 287.0s | 69.4 | 136.1 | 77.1 |
| 官方裁 2s 换人+换景 | 2.0s | 48 帧 832×1248 | 343.1s | 88.1 | 150.9 | 92.5 |
| 官方裁 8s 换人+换景 | 8.0s | 192 帧 832×1248 | 417.9s | 75.0 | 164.4 | 159.9 |

8 秒那发抽 0.5s / 4s / 7.5s 三帧核对：同一角色、同一沙滩、动作跟随源片，无跳脸、无背景漂移。
**帧数 48 → 192，backbone 只从 150.9s 涨到 164.4s**——长片段走 KV cache 复用的分块推进，不是线性叠加，30 秒全量按此外推约 25～35 分钟。

## 精度档与超长口播

节点上的 `precision` 现在**不再只对 comfyui 后端生效**：选 `int4` 会把 `--backbone-gemm-backend w4a8` 透传给离线引擎，`bf16` 传 `bf16`，`quantized` 不传（由引擎自己按变体决定，pro 默认 W4A8、mini 默认 INT8）。`int6` 是 comfyui 单卡 mini 的内存内 MLP 压缩，走 wsl / ssh 时会直接报错拒绝，不做静默降级。

**注意 w4a8 要 pro 权重才有收益**：本地 `models/vidu_s3` 只有 `avatar-mini` / `editing-mini` 时，选 int4 也只是把 int8 换成 w4a8 的算子路径，体积和显存不会变小。要真吃到 INT4 量化带来的一次性加载与显存优势，得补 pro backbone。

长视频按 **24fps** 换算，帧数 = 24 × 秒 + 1，所以：

| 时长 | 帧数 | 说明 |
| --- | --- | --- |
| 8s | 193 | README 实测过的量级（单卡 mini，约 7 分钟） |
| 30s | 721 | 外推 25–35 分钟 |
| 108.5s | 2605 | 对应官方演示的"108 秒 / 2605 帧"量级，单文件直出，不分段拼接 |

`workflows/BSAI-ViduS3-超长口播-时间轴表演.json` 就是按 108.5s / 2605 帧建的：肖像 + 语音 + 内联三段提示词时间轴（0–36 / 36–72 / 72–108.5），Avatar 内部靠 KV cache 续推 + 分块 VAE 解码，全程一个任务、一个 mp4。

命令行实测用 `Vidu-S3/scripts/run_longform_when_idle.ps1`：它会先盯 ComfyUI 队列和显存，等渲染结束且 GPU 空出来再跑（先 mini 108.5s，再 pro 5s 冒烟），日志写 `Vidu-S3/logs/longform_run.log`。**108.5s 在 24GB 卡上是长时间占卡任务**，建议先跑 8–15s 确认表演对再拉长。

## Windows 本地后端（真·单卡直跑）

`backend=local` 之前在 Windows 上跑不起来，两个卡点都已修：

1. **torchrun 起不来**：本机 torch 编译时没带 libuv，而 elastic 的 c10d rendezvous 默认走 libuv，`USE_LIBUV=0` 这个环境变量也压不住。现在 `offline_inference.py` 在 win32 上**不走 torchrun**，直接按 `env://`（RANK/WORLD_SIZE/LOCAL_RANK/MASTER_ADDR/PORT）拉起 `engine.apps.validate_transformers`；多卡仍走 Linux/WSL 的 torchrun。
2. **NCCL 不存在**：Windows 版 torch 没有 NCCL，`init_process_group("nccl")` 必挂。`validate_transformers.py` 改成 `nccl` 可用就用 nccl，否则退 `gloo`（单卡下 barrier / broadcast_object_list / all_gather_object 都正常）。

入口：`Vidu-S3/scripts/run_avatar.py`（等价 `python -m engine.apps.offline_inference`，绕开该解释器 `-m` 找不到 cwd 的毛病）。

## pro 变体不能单卡跑（硬约束）

pro 是 MoE 骨干：Avatar 133B、Editing 125B，W4A8 量化后 **82.8 GB / 76.1 GB**。`moe_backbone.py` 是整模型 `self.to(device)`，**没有** mini 那套 `VIDU_S3_GPU_BLOCKS` 块级换入换出，所以 24GB 单卡必然 OOM。`vidu_s3_engine.run_offline` 现在会在启动前直接拦下来（提示改 `nproc=4` 走 TP4 或换 mini）；只做探测时设 `VIDU_S3_ALLOW_PRO_SINGLEGPU=1` 放行。

结论：本机 24GB 单卡能跑的只有 **mini（INT8）**；pro（W4A8）需要 ≥4×24GB 或单卡 ≥96GB。

## 目录结构

```
├── __init__.py                 节点注册
├── nodes.py                    5 个 ComfyUI 节点
├── vidu_s3_engine.py           后端抽象、命令构造、权重根扫描
├── vidu_s3_media.py            音频/图像/视频桥接
├── vidu_s3_config.example.json 配置模板
├── workflows/                  开箱工作流（avatar / editing / editing_multimodal）
├── prompt_templates/           Avatar / Editing 官方提示词模板
└── single_gpu/                 单卡化补丁、显存探针、冒烟脚本、下载器
```

## 已知边界

- 只接了**离线 CLI** 链路，没接 S3-Engine 的实时 WebSocket 推流。要"边说边出画"的实时数字人得等 v0.3。
- **速度还没优化**：1 秒 287s，其中 prepare（文本编码 + 像素编码）与 refiner 解码是主要开销。
- Avatar 的参考图时间轴目前只支持"从 0s 生效的一张"，多段多图（官方最多 3 张 / 段）在 `references.json` 手写可用，节点 UI 待补。
- 没做"自动抽首帧当主体参考"这个便利功能——实测那么干会把源片原背景一起拽回来，属于故意不做。
- Editing Pro 变体未验证（只下了 Mini；Pro backbone 是 bf16 56 片的体量，24GB 不在考虑范围）。
- **108.5s / 2605 帧没有实跑证据**：链路（分块 + KV cache + 流式解码）都在，但把 8s 的外推曲线拉长到 108s，24GB 上很可能 OOM 或耗时数小时，需要真跑一次才能给数。

## 路线图

1. **v0.2.1** — 提速：int8 groupwise GEMM 是否走了 dequant→matmul 慢路、refiner 解码分块
2. **v0.3** — S3-Engine 实时推流节点（WebSocket 接 Studio engine 端口，画布内流式预览）
3. **v0.4** — 参考图多段时间轴可视化编辑器 + Avatar 一次出多机位
4. **v0.5** — 与 `BSAI-ComfyUI-H3-Film-Factory` 打通：Vidu S3 做口播底层，H3 做镜头包装

## 许可

插件代码 MIT，见 [LICENSE](LICENSE)。

**模型权重不在本仓库内**，遵循 **Vidu S3 Community Model License Agreement**（含可接受使用政策），并以官方 HF 模型卡上的 License 为准——注意它和 arXiv 摘要里提到的 CC BY 4.0 不是一回事，商用前请自行核对。部分区域（美国 / 欧盟 / 英国 / 韩国）使用需生数书面授权。

Vidu S3 权重与引擎版权归生数科技所有；本项目只做 ComfyUI 侧的编排与单卡化适配。
# BSAI-ComfyUI-Vidu-S3

**English** | [中文](README.md)

ComfyUI integration for **Vidu S3** (Shengshu's audio-driven avatar / video editing model, open-weighted on 2026-12-07) that actually **runs the open weights on a single 24 GB consumer GPU** — no cloud API involved.

- Portrait + speech audio → lip-synced talking-head mp4 (Avatar pipeline)
- Source video + reference images + structured prompt → edited video that keeps the original motion (Editing pipeline)

Both pipelines are verified end-to-end: `status: passed`, playable output, fits in 24 GB VRAM.

## Why single-GPU works

The "Vidu" nodes you may have seen in ComfyUI (Q1–Q4 Preview) are **cloud API nodes** and have nothing to do with the open weights. The official requirements look prohibitive:

| Item | Official | This project (measured) |
| --- | --- | --- |
| GPU | 4 cards (CLI) / 8 cards (Studio), ≥32 GB | **1× RTX 5090 Laptop, 24 GB** |
| Weights | 70–150 GB per model | 118 GB on disk for the whole Mini stack (not VRAM) |
| Runtime | Python 3.14 + torch 2.11 + CUDA 13.0, Linux | WSL2 Ubuntu 24.04 + Python 3.14.4 + torch 2.11 cu130 |

**Those 4 cards are not an architectural requirement.** Reading through `engine/` shows three facts: the Mini weights are shipped unsharded (no tensor parallelism); distributed execution uses context parallelism, and `cp_size=1` makes the collective calls return immediately; backbone and refiner are never resident at the same time.

The only real blockers are three hard-coded assumptions, removed by `single_gpu/bsai_s3_single_patch.py` (9 anchors, idempotent, backs up to `.bsai_orig`):

1. `--nproc_per_node=4`
2. `world_size != 4` → `raise`
3. `pipeline_parallel=True`

A companion `single_gpu/bsai_s3_blockswap_patch.py` adds block-level offload if you want to trade speed for a lower VRAM ceiling.

Measured VRAM: fully resident Mini backbone peaks at **20.34 GB**; dropping `gpu_blocks` to 12 keeps only 7.83 GiB resident.

## Nodes

All under the `BSAI/ViduS3` category.

| Node | Purpose |
| --- | --- |
| `BSAI Vidu S3 Engine` | Backend (wsl / ssh / local), engine dir, python, weights root, `nproc`, `gpu_blocks` → engine handle |
| `BSAI Vidu S3 Probe` | GPU count, VRAM, torch.cuda, weights tree integrity, attention wheels |
| `BSAI Vidu S3 Prompt Timeline` | `start-end \| description` lines → official timeline JSON |
| `BSAI Vidu S3 Avatar` | Portrait + driving audio + timeline → lip-synced mp4 |
| `BSAI Vidu S3 Editing` | Source video + structured prompt + up to 2 references → motion-preserving edit |

Both inference nodes return `video_path` (written to `output/vidu_s3/`) and `frames` (feed any VideoHelperSuite / SaveImage node).

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/xm6018924/BSAI-ComfyUI-Vidu-S3.git
```

No extra pip packages — it only uses torch / numpy / Pillow / av that ComfyUI already ships.

Three things live outside the plugin:

1. **Engine** — clone the official `Vidu-S3` repo somewhere it can run (this project used WSL2 Ubuntu at `~/Vidu-S3`) with a Python 3.14 + torch 2.11 cu130 venv.
2. **Weights** — 118 GB into a shared model library, see [MODELS.md](MODELS.md).
3. **Single-GPU patch** — inside the engine repo:
   ```bash
   python single_gpu/bsai_s3_single_patch.py --repo ~/Vidu-S3 --check
   python single_gpu/bsai_s3_single_patch.py --repo ~/Vidu-S3
   ```
   Revert with `--revert`.

Then copy `vidu_s3_config.example.json` to `vidu_s3_config.json` and edit it, or simply fill the Engine node (node values win).

> Node defaults (`/home/xm204/Vidu-S3`, `Ubuntu`, `gpu_blocks=24`, …) are the author's measured setup. Change them to your own paths.

## Weights layout

`model_root` accepts a **relative name** (e.g. `vidu_s3`) or **empty** to trigger auto-scan; an absolute path is validated first and falls back to scanning if stale.

Scan order: `VIDU_S3_MODELS_DIR` → `<ComfyUI>/models` → `folder_paths.models_dir` and the parent of checkpoints paths → known shared-library paths.
A directory only qualifies if it contains `avatar-mini/backbone/quantized/export_manifest.json` or `local/text_encoder/config.json`, so empty same-name folders are ignored.

Full inventory (every file, its role, and what breaks without it): **[MODELS.md](MODELS.md)**.

```
models/vidu_s3/
├── avatar-mini/backbone/quantized/    26.3GB  avatar backbone (4 int8 shards)
├── editing-mini/backbone/quantized/   17.4GB  editing backbone (3 int8 shards)
├── refiner/avatar/quantized/          16.8GB  avatar refiner (3 shards)
├── refiner/editing/quantized/          7.9GB  editing refiner (2 shards)
├── local/text_encoder/                 38GB   T5Gemma-9B (encoder half only)
├── local/video_vae/Wan2.2_VAE.pth     2.6GB   video VAE
├── lightvae/decoder.safetensors       267MB   lightweight decoder
├── audio_vae/                         499MB   audio VAE (Avatar only)
└── local/wav2vec/                     360MB   audio features (Avatar only)
```

## Backends

- `wsl` — ComfyUI on Windows, engine inside a WSL2 distro. **Primary mode here, verified.**
- `local` — ComfyUI itself runs on the Linux GPU box.
- `ssh` — remote multi-GPU server (the official shape). Uses `BatchMode=yes`, never prompts.

Artifacts come back through `cat` over the binary channel, so no shared drive or mount mapping is needed. Windows paths are translated to `/mnt/c/...` before being placed on the command line; plain-text arguments (prompts) are untouched.

## Single-GPU settings

| Param | Value | Note |
| --- | --- | --- |
| `nproc` | `1` | disables the 4-process path (requires the patch) |
| `gpu_blocks` | `24` | fully resident, 20.34 GB peak; lower to 12–16 to enable block offload |
| `text_encoder_device` | `cpu` | keeps the 9B T5Gemma off the GPU |

## Making Editing actually edit

The most expensive pitfall in this project — follow these or waste an evening:

1. **A short text instruction is a no-op.** "Change the jacket to a beige suit, background to a sunny café" returns `status: passed` with an almost identical frame (mean abs pixel delta 0.0235). S3 Editing is a **multimodal** editor: it locates the edit through `<Video1>/<Image1>/<Image2>` references plus reference images.
2. **Reference images are mandatory**: `reference_image_1` = subject `<Image1>`, `reference_image_2` = scene `<Image2>`.
3. **Use the official six-section prompt**: `# Multimodal Input Description` → `# Visual Style` → `# Static Description` → `# Retention Analysis` (`attribute_transfer` / `fully_preserved`) → `# Shot Overview` → `# Frame Overlays`. Template in `prompt_templates/editing.md`.
4. **The subject reference must not contain the original background.** Feeding the source's first frame makes the model drag the old room back in (only a window appeared). Replace its background with a flat studio color first.
5. Subject swap: give a new character as `<Image1>` and declare `<Subject1>: fully_preserved ... replace the main character`.
6. Background swap: give an **empty** scene image as `<Image2>` and declare `<Scene1>: fully_preserved ... replace the selected original background`.

Ready-made graph: `workflows/editing_multimodal.json`.

### Measured runtime (RTX 5090 Laptop 24 GB, gpu_blocks=24)

| Material | Input | Output | Total | prepare | backbone | refiner+decode |
| --- | --- | --- | --- | --- | --- | --- |
| Own clip, background swap | 1.04s | 25 fr, 736×1344 | 287.0s | 69.4 | 136.1 | 77.1 |
| Official sample, 2s | 2.0s | 48 fr, 832×1248 | 343.1s | 88.1 | 150.9 | 92.5 |
| Official sample, 8s | 8.0s | 192 fr, 832×1248 | 417.9s | 75.0 | 164.4 | 159.9 |

Frames at 0.5s / 4s / 7.5s of the 8-second run show the same character, same beach, motion following the source — no identity flicker, no background drift.
**48 → 192 frames only moved backbone from 150.9s to 164.4s**: long clips use KV-cache-reusing chunked rollout rather than linear accumulation; a full 30s clip extrapolates to roughly 25–35 minutes.

## Layout

```
├── __init__.py                 node registration
├── nodes.py                    5 ComfyUI nodes
├── vidu_s3_engine.py           backends, command building, weights-root scan
├── vidu_s3_media.py            audio / image / video bridging
├── vidu_s3_config.example.json config template
├── workflows/                  ready-to-load graphs
├── prompt_templates/           official Avatar / Editing prompt templates
└── single_gpu/                 single-GPU patch, VRAM probe, smoke test, downloader
```

## Known limits

- Offline CLI only. No S3-Engine real-time WebSocket streaming yet (that is v0.3).
- **Not optimized for speed**: 287s for 1 second, dominated by prepare (text + pixel encoding) and refiner decode.
- Avatar reference timeline currently supports one image taking effect from 0s; multi-segment (up to 3 images per segment) works only by hand-writing `references.json`.
- The "auto-extract first frame as subject reference" convenience was **deliberately not implemented** — it pulls the original background back in, as measured.
- Editing Pro variant untested (Mini only; Pro is a 56-shard bf16 backbone, out of scope for 24 GB).

## Roadmap

1. **v0.2.1** — speed: check whether int8 groupwise GEMM falls onto a dequant→matmul slow path; chunk the refiner decode
2. **v0.3** — S3-Engine real-time streaming node (WebSocket to the Studio engine port, live canvas preview)
3. **v0.4** — visual timeline editor for reference images; multi-camera avatar in one pass
4. **v0.5** — bridge with `BSAI-ComfyUI-H3-Film-Factory`: Vidu S3 as the talking-head layer, H3 for shot packaging

## License

Plugin code: MIT, see [LICENSE](LICENSE).

**Model weights are not part of this repository.** They are governed by the **Vidu S3 Community Model License Agreement** (including its acceptable-use policy) — check the official HF model card, which is *not* the same as the CC BY 4.0 mentioned in the arXiv abstract. Commercial use may require written authorization from Shengshu in the US / EU / UK / Korea.

All rights to the Vidu S3 weights and engine remain with Shengshu; this project only provides the ComfyUI orchestration and single-GPU adaptation.